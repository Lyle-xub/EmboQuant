"""Attach the pinned public FlashRT GR00T default to the common CPU observation."""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from groot_native import (
    INTERNAL,
    NATIVE_DTYPE,
    action_array,
    digest,
    file_digest,
    load_policy,
    measure,
    native_source_identity,
    profile,
    requests,
    save,
    save_status,
)


UPSTREAM = "f0653da8ed18505d2bd2177c78f9eac6cb6626ee"
CUDA128_COMPAT_PATCH = "c0c315c119a58407abef87239e110916da643564db4a01f68f0424b7107be6ce"


class AuxAdapter:
    """Prepare the upstream stage inputs from fresh raw cameras and state."""

    def __init__(self, policy):
        self.policy = policy
        self.qwen = policy.model.backbone.model.model
        self.visual = self.qwen.visual
        self.position = None

    def __call__(self, obs):
        from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype

        self.policy.check_observation(obs)
        observation = self.policy._unbatch_observation(obs)[0]
        step = self.policy._to_vla_step_data(observation)
        item = self.policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        collated = _rec_to_dtype(self.policy.collate_fn([item]), dtype=NATIVE_DTYPE)["inputs"]
        backbone, action = self.policy.model.prepare_input(collated)
        if "pixel_values_videos" in backbone or backbone["image_grid_thw"].shape != (2, 3):
            raise ValueError("Upstream GR00T benchmark requires two still-camera views")
        if not backbone["attention_mask"].all():
            raise ValueError("The public FlashRT GR00T backbone route assumes unpadded tokens")
        grid = backbone["image_grid_thw"]
        pixels = backbone["pixel_values"]
        ids = backbone["input_ids"]
        raw_patch = []

        def save_patch(_module, args, kwargs):
            raw_patch.append(args[0] if args else kwargs["hidden_states"])

        tap = self.visual.blocks[0].register_forward_pre_hook(save_patch, with_kwargs=True)
        try:
            image_embeds, _ = self.qwen.get_image_features(pixels, grid)
        finally:
            tap.remove()
        if len(raw_patch) != 1:
            raise ValueError("Qwen native camera patch input was not read")
        embeds = self.qwen.get_input_embeddings()(ids)
        image_embeds = torch.cat(image_embeds, dim=0).to(embeds)
        mask, _ = self.qwen.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=image_embeds)
        embeds = embeds.masked_scatter(mask, image_embeds)
        pos, _ = self.qwen.get_rope_index(ids, grid, None, attention_mask=backbone["attention_mask"])
        cos, sin = self.qwen.language_model.rotary_emb(embeds, pos)
        aux = {
            "input_ids": ids,
            "llm_input_embeds": embeds,
            "pixel_features": raw_patch[0],
            "grid_thw": grid,
            "visual_pos_masks": mask[..., 0],
            "rope_cos": cos,
            "rope_sin": sin,
        }
        state = action["state"]
        if tuple(state.shape) != (1, 1, 132):
            raise ValueError(f"Invalid native padded normalized state {state.shape}")
        return aux, state


def imported_checkout(path):
    revision = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise RuntimeError(f"Expected pinned public FlashRT {UPSTREAM}, got {revision}")
    changed = subprocess.check_output(["git", "-C", path, "diff", "--name-only", "HEAD"], text=True).splitlines()
    patch = subprocess.check_output(["git", "-C", path, "diff"])
    patch_sha = hashlib.sha256(patch).hexdigest() if patch else None
    if changed and (
        changed != ["csrc/gemm/fp4/nvfp4_skinny_gemm_sm120.cu"] or patch_sha != CUDA128_COMPAT_PATCH
    ):
        raise RuntimeError(f"Tracked upstream files differ from the reviewed NVFP4 compatibility hunk: {changed}")
    sys.path.insert(0, str(path))
    import flash_rt
    import flash_rt.flash_rt_kernels as kernels

    if not Path(flash_rt.__file__).resolve().is_relative_to(path):
        raise RuntimeError(f"Wrong public FlashRT module: {flash_rt.__file__}")
    if not Path(kernels.__file__).resolve().is_relative_to(path):
        raise RuntimeError(f"Wrong public FlashRT extension: {kernels.__file__}")
    return flash_rt, kernels, patch_sha


def diagnose_fp8_vit(kernels, pixels):
    rows, inner = map(int, pixels.shape)
    cols = 3 * inner
    result = {}
    lhs = torch.ones((rows, inner), dtype=torch.float16, device="cuda").to(torch.float8_e4m3fn)
    weight = torch.ones((inner, cols), dtype=torch.float16, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.ones(1, dtype=torch.float32, device="cuda")
    for name, dtype, values in (
        ("fp8_descale_fp16", torch.float16, weight),
        ("fp8_nt_dev", torch.bfloat16, weight.T.contiguous()),
    ):
        op = getattr(kernels.GemmRunner(), name)
        output = torch.empty((rows, cols), dtype=dtype, device="cuda")
        try:
            op(lhs.data_ptr(), values.data_ptr(), output.data_ptr(), rows, cols, inner, scale.data_ptr(), scale.data_ptr())
            torch.cuda.synchronize()
        except RuntimeError as error:
            result[name] = {"status": "FAILED", "error": str(error)}
        else:
            exact = bool((output == inner).all())
            result[name] = {"status": "PASS" if exact else "FAILED", "expected_all_output_values": inner,
                            "actual_first_output": float(output[0, 0]), "matches_reference": exact}
    lib = ctypes.CDLL("libcublasLt.so.12")
    lib.cublasLtGetVersion.restype = ctypes.c_size_t
    return {
        "M_N_K": [rows, cols, inner],
        "cublaslt_version": int(lib.cublasLtGetVersion()),
        "loaded_libraries": sorted({
            row.split()[-1] for row in Path("/proc/self/maps").read_text().splitlines()
            if "libcublas" in row
        }),
        "synchronized_operator_checks": result,
        "note": "Matching-shape operator diagnosis without serving timings",
    }


class CompatibleFp8Gemm:
    """Keep the frontend FP8 operands and FP16 result on a supported TN layout."""

    def __init__(self, underlying, library):
        self.underlying=underlying
        self.library=ctypes.CDLL(str(library))
        self.weights={}
        self.calls={}
        self.handle=ctypes.c_void_p()
        p,i=ctypes.c_void_p,ctypes.c_int
        specs={"flashrt_tn_create":[ctypes.POINTER(p)],"flashrt_tn_transpose":[p,p,i,i,p],
               "flashrt_tn_fp16":[p,p,p,p,i,i,i,p,p,p]}
        for name,args in specs.items():
            function=getattr(self.library,name)
            function.argtypes,function.restype=args,i
        self.call("flashrt_tn_create",ctypes.byref(self.handle))

    def __getattr__(self, name):
        return getattr(self.underlying,name)

    def call(self,name,*args):
        code=getattr(self.library,name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with status {code}")

    def fp8_descale_fp16(self,a,w,out,m,n,k,ag,wg,stream=0):
        key=(w,n,k)
        if key not in self.weights:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("A new fixed FP8 weight reached Graph capture")
            nk=torch.empty((n,k),device="cuda",dtype=torch.uint8)
            self.call("flashrt_tn_transpose",w,nk.data_ptr(),n,k,stream)
            self.weights[key]=nk
        shape=(m,n,k)
        self.calls[shape]=self.calls.get(shape,0)+1
        self.call("flashrt_tn_fp16",self.handle,a,self.weights[key].data_ptr(),out,m,n,k,ag,wg,stream)

    fp8_nn_dev_fp16=fp8_descale_fp16


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("attempt", type=Path)
    cli.add_argument("--reps", type=int, default=3)
    cli.add_argument("--checkout", type=Path)
    cli.add_argument("--diagnose-kernel", action="store_true")
    cli.add_argument("--compat-tn", type=Path)
    a = cli.parse_args()
    checkout = (a.checkout or a.run / "code/upstream/FlashRT").resolve()
    out = a.attempt / "C"
    out.mkdir()
    checkpoint = Path(os.environ.get("VLA_GROOT_CHECKPOINT") or a.run / "checkpoints/groot-libero_10")
    spec = checkpoint / "manifest.json"
    if not spec.is_file():
        raise FileNotFoundError(spec)
    cache_dir = a.attempt / "xdg-cache"
    (cache_dir / "torch/kernels").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("This experiment requires a physical RTX 5090")
    torch.set_num_threads(4)
    flash_rt, kernels, patch_sha = imported_checkout(checkout)
    from flash_rt.core.quant import calibrator

    calibrator.CACHE_DIR = out / "upstream-calibration-cache"
    begin = time.perf_counter()
    source = native_source_identity()
    policy, load_details = load_policy(checkpoint)
    payload, input_receipt = requests(a.run, policy)
    bridge = AuxAdapter(policy)
    official = flash_rt.load_model(
        str(checkpoint), framework="torch", config="groot_n17", hardware="rtx_sm120",
        num_views=2, embodiment_tag="libero_sim", use_fp4=True,
    )
    runtime = official._pipe
    model_load = time.perf_counter() - begin
    if type(runtime).__name__ != "GrootN17TorchFrontendRtxFP4":
        raise ValueError(f"Resolved upstream frontend differs from requested public FP4: {type(runtime)}")
    tn=None
    if a.compat_tn:
        tn=CompatibleFp8Gemm(kernels.GemmRunner(),a.compat_tn)
        runtime._fvk=kernels
        runtime._gemm=tn
    from factory_groot import checkpoint_backbone

    with checkpoint_backbone():
        runtime._hf_processor()
    first_aux, _ = bridge(payload[0][1])
    startup = {
        "upstream_revision": UPSTREAM,
        "upstream_cuda128_nvfp4_compatibility_patch_sha256": patch_sha,
        "implementation": type(runtime).__name__,
        "libero_request_archive_sha256": input_receipt,
        "observation_hashes": [row[0] for row in payload],
        "checkpoint_manifest_sha256": file_digest(spec),
        "calibration_aux_shapes": {k: list(t.shape) for k, t in first_aux.items()},
        "calibration_views_grid": first_aux["grid_thw"].tolist(),
        "fused_backbone_flag": os.environ.get("FLASHRT_GROOT_N17_BB_FUSED", "1"),
        "fp8_tn_compatibility": bool(tn),
    }
    save(out / "startup.json", startup)
    warmup = time.perf_counter()
    try:
        official.set_prompt(aux=first_aux, prompt=payload[0][0]["instruction"])
    except RuntimeError:
        if a.diagnose_kernel:
            save(out / "fp8-vit-diagnostic.json", diagnose_fp8_vit(kernels, first_aux["pixel_features"]))
        raise
    calibration = time.perf_counter() - warmup

    def infer(i, _rep, *, audit=False, observation=None, noise=None):
        _, source, eps, _ = payload[i]
        source = source if observation is None else observation
        eps = eps if noise is None else noise
        aux, state = bridge(source)
        internal = official.infer(state, aux=aux, initial_noise=eps,
                                 num_inference_timesteps=4, action_horizon=40)
        if tuple(internal.shape) != INTERNAL or runtime._k_nsteps != 4:
            raise ValueError("Public FlashRT changed the requested action shape or denoising count")
        states = {f"state.{key}": value for key, value in source["state"].items()}
        decoded = runtime.denormalize_action(internal, state_dict=states)
        value = action_array(policy, decoded)
        if audit:
            hashes = {
                key: digest(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
                for key, tensor in {**aux, "normalized_state": state, "injected_noise": eps}.items()
            }
            return value, hashes
        return value

    warmup = time.perf_counter()
    audits = []
    for i in range(len(payload)):
        _, hashes = infer(i, -1, audit=True)
        audits.append(hashes)
    if len({row["pixel_features"] for row in audits}) < 2:
        raise ValueError("The public FlashRT aux bridge did not consume the frozen changing cameras")
    captures = (id(runtime._kbb_graph), id(runtime._k_dit_graph))
    original = infer(0, -1)
    other_obs = {**payload[0][1], "video": payload[-1][1]["video"]}
    changed = infer(0, -1, observation=other_obs)
    repeated = infer(0, -1)
    camera_delta = float(np.abs(original - changed).mean())
    if camera_delta <= float(np.abs(original - repeated).mean()):
        raise ValueError("Changing only the input images did not reach the public Graph actions")
    torch.cuda.synchronize()
    warmup = time.perf_counter() - warmup
    rows = measure(out, payload, infer, reps=a.reps)
    if captures != (id(runtime._kbb_graph), id(runtime._k_dit_graph)):
        raise ValueError("Public FlashRT graph was rebuilt during timed calls")
    graph = profile(out / "graph-trace.json.gz", lambda: infer(0, -2), minimum_launches=2)
    sites = getattr(runtime, "_dit_nvfp4_sites", None)
    cross = getattr(runtime, "_ck_nvfp4", None)
    if not sites or not cross or runtime._k_nsteps != 4:
        raise RuntimeError("Expected native NVFP4 DiT sites, NVFP4 cross-K/V and four steps")
    site_counts = {name: len(entries) for name, entries in sites.items()}
    if site_counts != {"qkv": 16, "q": 16, "o": 32, "ff_up": 32, "ff_down": 32}:
        raise RuntimeError(f"Unexpected DiT NVFP4 sites: {site_counts}")
    prepared = [(bridge(obs), eps) for _, obs, eps, _ in payload]
    torch.cuda.synchronize()
    gpu_rows = []
    for rep in range(a.reps):
        for i, ((aux, state), eps) in enumerate(prepared):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            normalized = official.infer(state, aux=aux, initial_noise=eps,
                                        num_inference_timesteps=4, action_horizon=40)
            end.record()
            end.synchronize()
            if tuple(normalized.shape) != INTERNAL:
                raise ValueError("Prepared-aux action shape changed")
            gpu_rows.append({"rep": rep, "index": i, "ms": start.elapsed_time(end)})
    save(out / "gpu-infer-aux-samples.json", gpu_rows)
    print("Prepared-aux CUDA-event P50 ms", np.median([row["ms"] for row in gpu_rows]), flush=True)
    receipt = {
        "model": "groot",
        "arm": "C",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "implementation": type(runtime).__name__,
        "upstream_revision": UPSTREAM,
        "upstream_cuda128_nvfp4_compatibility_patch_sha256": patch_sha,
        "fp8_kernel_compatibility": None if tn is None else {
            "library_sha256": file_digest(a.compat_tn),
            "operation": "column-major TN with once-transposed NK bytes and FP16 output",
            "fixed_weight_count": len(tn.weights),
            "fp8_tn_shapes_and_calls": [[*s,v] for s,v in sorted(tn.calls.items())],
        },
        "flashrt_module": flash_rt.__file__,
        "flashrt_native_extension": kernels.__file__,
        "flashrt_native_extension_sha256": file_digest(Path(kernels.__file__)),
        "runtime_precision": {
            "backbone": "FP8 with FP16 descale",
            "action_head": "NVFP4 W4A4 selected projections plus NVFP4 cross-K/V",
            "dit_nvfp4_sites": site_counts,
            "cross_kv_nvfp4": bool(cross),
        },
        "denoise_steps": int(runtime._k_nsteps),
        "embodiment": runtime.embodiment_tag,
        "embodiment_index": int(runtime._embodiment_id),
        "action_noise_dtype": str(NATIVE_DTYPE),
        "internal_action_shape": list(INTERNAL[1:]),
        "decoded_action_shape": list(original.shape),
        "observation_hashes": [row[0] for row in payload],
        "libero_request_archive_sha256": input_receipt,
        "checkpoint_manifest_sha256": file_digest(spec),
        "aux_hashes": audits,
        "model_load_s": model_load,
        "set_prompt_and_calibration_s": calibration,
        "compile_graph_and_warmup_s": warmup,
        "actual_inference_implementation": "FP8 backbone CUDA Graph and NVFP4 action CUDA Graph",
        "alternate_gpu_timing_boundary": "CUDA-event infer with prepared CUDA aux, before action decoding",
        "upstream_calibration_cache": str(calibrator.CACHE_DIR),
        "upstream_aux_preprocessing": (
            "Native NVIDIA image/state processor, fresh BF16 Qwen ViT and fused input embeddings "
            "required by the public infer(aux=...) interface. This per-query work is timed."
        ),
        "measurement_boundary": "decoded CPU LIBERO observations to decoded CPU actions",
        "camera_change_only_action_mae": camera_delta,
        "native_loading_info": load_details,
        "native_source": source,
        **graph,
    }
    save(out / "config.json", receipt)
    save_status(out, rows, "C")


if __name__ == "__main__":
    main()
