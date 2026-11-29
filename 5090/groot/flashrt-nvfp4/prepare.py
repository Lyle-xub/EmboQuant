"""Select the public FP4 frontend in the pinned LIBERO comparison runner."""

import argparse
import hashlib
from pathlib import Path


ROOT_SHA256 = "fd74683a734692ea253dbdd7c74f7743e8ce2b861a2ba2edd436b81ec02dc3dd"


def derive(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ROOT_SHA256:
        raise ValueError("The confirmed FP8 LIBERO runner hash changed")
    source = data.decode()
    changes = {
        'num_views=2, embodiment_tag="libero_sim",':
            'num_views=2, embodiment_tag="libero_sim", use_fp4=True,',
        'type(runtime).__name__ != "GrootN17TorchFrontendRtxFP8"':
            'type(runtime).__name__ != "GrootN17TorchFrontendRtxFP4"',
        'Resolved upstream frontend differs from default:':
            'Resolved upstream frontend differs from requested public FP4:',
        'reviewed unused NVFP4 compatibility hunk':
            'reviewed NVFP4 compatibility hunk',
        '    dit_fp8 = getattr(runtime, "_dit_ff_fp8_keep", None)\n    dit_dtype = "FP8 selected FFN/QKV projections with BF16 action tensors" if dit_fp8 else "BF16 action head"':
            '''    sites = getattr(runtime, "_dit_nvfp4_sites", None)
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
    print("Prepared-aux CUDA-event P50 ms", np.median([row["ms"] for row in gpu_rows]), flush=True)''',
        '"action_head": dit_dtype,\n            "dit_quant_flag": runtime._DIT_QUANT,\n            "dit_fp8_implementation": runtime._DIT_FP8_IMPL,\n            "dit_fp8_buffers": bool(dit_fp8),\n            "dit_quantized_buffer_dtypes": sorted({str(t.dtype) for t in dit_fp8}) if dit_fp8 else [],':
            '"action_head": "NVFP4 W4A4 selected projections plus NVFP4 cross-K/V",\n'
            '            "dit_nvfp4_sites": site_counts,\n            "cross_kv_nvfp4": bool(cross),',
        '"actual_inference_implementation": "FP8 backbone CUDA Graph and action CUDA Graph",':
            '"actual_inference_implementation": "FP8 backbone CUDA Graph and NVFP4 action CUDA Graph",\n'
            '        "alternate_gpu_timing_boundary": "CUDA-event infer with prepared CUDA aux, before action decoding",',
    }
    for before, after in changes.items():
        if source.count(before) != 1:
            raise ValueError(f"Unexpected source at {before!r}")
        source = source.replace(before, after)
    compile(source, str(path), "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    with args.target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(derive(args.source))
