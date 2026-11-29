"""Ablate three FFN changes on a dedicated Pi0.5 SBQ process."""

import argparse
import ctypes
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import sys
import textwrap
from types import MethodType, SimpleNamespace

import numpy as np
import torch

import pi05_sbq_v3 as sbq


def patch_method(pipe, name, rewrite, extra_globals=None):
    original = getattr(pipe, name).__func__
    source = textwrap.dedent(inspect.getsource(original))
    new_source = rewrite(source)
    namespace = dict(original.__globals__, **(extra_globals or {}))
    exec(compile(new_source, f"<Pi05 SBQ FFN experiment {name}>", "exec"), namespace)
    setattr(pipe, name, MethodType(namespace[name], pipe))


def joined_method(source, stage, rows, hidden, dim, features):
    gate, up = (f'{stage}_ffn_{key}_w' for key in ("gate", "up"))
    out, merged = f"{stage}_hidden", f"{stage}_gate_merged"
    pattern = (
        r'(?m)^(?P<indent> +)gemm\.bf16_nn\(\s*'
        + re.escape(f'B["{features}"].ptr.value, W["{gate}"][i],')
        + r'\s*' + re.escape(f'B["{merged}"].ptr.value,')
        + r'\s*' + re.escape(f'{rows}, {hidden}, {dim}, stream=stream)')
        + r'\n(?P=indent)gemm\.bf16_nn\(\s*'
        + re.escape(f'B["{features}"].ptr.value, W["{up}"][i],')
        + r'\s*' + re.escape(f'B["{out}"].ptr.value,')
        + r'\s*' + re.escape(f'{rows}, {hidden}, {dim}, stream=stream)')
    )
    source, projections = re.subn(
        pattern, lambda match: (
            f'{match["indent"]}gemm.bf16_nn(B["{features}"].ptr.value, W["{gate}"][i], '
            f'B["{merged}"].ptr.value, {rows}, 2 * {hidden}, {dim}, stream=stream)'
        ), source)
    pattern = (r'(?m)^(?P<indent> +)fvk\.gate_geglu\(\s*'
               + re.escape(f'B["{merged}"].ptr.value,') + r'\s*'
               + re.escape(f'B["{out}"].ptr.value,') + r'\s*'
               + re.escape(f'B["{out}"].ptr.value,') + r'\s*'
               + re.escape(f'{rows} * {hidden}, stream=stream)'))
    source, gate_ops = re.subn(
        pattern, lambda match: (
            f'{match["indent"]}fvk.gate_geglu_merged(B["{merged}"].ptr.value, '
            f'B["{out}"].ptr.value, {rows}, {hidden}, stream=stream)'
        ), source)
    if projections != 1 or gate_ops != 1:
        raise ValueError((stage, "Unrecognized matched BF16 branch", projections, gate_ops))
    return source


def padded_vision(model, bank):
    from flash_rt.core.cuda_buffer import CudaBuffer
    from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear

    pipe = model.pipeline
    for label in ("up", "down"):
        key = f"vision_ffn_{label}_w"
        for layer, pointer in enumerate(pipe.weights[key]):
            site = bank.by_ptr[pointer]
            if not isinstance(site.bank, PaddedFragmentSliceLinear):
                raise ValueError("Expected the original SigLIP tail adapter")
            physical = site.bank.bank
            updated = replace(site, bank=physical, k=physical.in_features, n=physical.out_features)
            bank.by_ptr[pointer] = bank.by_name[key, layer] = updated
    bias = torch.nn.functional.pad(model._ckpt_bf16["vision_ffn_up_b"], (0, 4352 - 4304)).contiguous()
    pipe._experiment_padded_bias = bias
    pipe.weights["vision_ffn_up_b"] = [row.data_ptr() for row in bias]
    previous = pipe.bufs["vision_hidden"]
    pipe.bufs["vision_hidden"] = CudaBuffer.device_empty(pipe.vision_seq * 4352, np.uint16)
    # The baseline executable Graphs still reference the old CudaBuffer.
    pipe._experiment_original_hidden = previous
    patch_method(pipe, "vision_encoder", lambda source: source, {"VIS_H": 4352})
    patch_method(pipe, "_vision_layer", lambda source: source, {"VIS_H": 4352})


def merge_gate_up(model, bank, archived_by_name):
    from flash_rt.core.fragment_slice import FragmentSliceLinear
    from planes import Planes

    pipe = model.pipeline
    joined = {}
    for stage in ("encoder", "decoder"):
        gate_key, up_key = (f"{stage}_ffn_{key}_w" for key in ("gate", "up"))
        gate_ptrs = pipe.weights[gate_key]
        up_ptrs = pipe.weights[up_key]
        # The final prefix layer exits before attention output and FFN.
        layers = len(gate_ptrs) - int(stage == "encoder")
        group = []
        for layer in range(layers):
            pointer, other_ptr = gate_ptrs[layer], up_ptrs[layer]
            gate, up = (bank.by_ptr[ptr] for ptr in (pointer, other_ptr))
            if (gate.k, gate.n) != (up.k, up.n) or (
                    stage == "encoder" and bank.width(gate, -1) != bank.width(up, -1)):
                raise ValueError(("Cannot join differently shaped or quantized projections", stage, layer))
            planes = []
            for name in (gate_key, up_key):
                part = Planes.encode(model._ckpt_bf16[name][layer].T.float().contiguous())
                saved = archived_by_name[(name, layer)]["planes_sha256"]
                for field in ("words", "scale", "zero"):
                    if sbq.digest(getattr(part, field).contiguous().view(torch.uint8).cpu().numpy()) != saved[field]:
                        raise ValueError(("Joined input quantization disagrees with checked baseline", stage, name, layer, field))
                planes.append(part)
            words, scale, zero = (torch.cat([getattr(part, field) for part in planes], dim=-1)
                                  for field in ("words", "scale", "zero"))
            physical = FragmentSliceLinear.from_packed_planes(words, scale, zero, gate.k, model="pi05")
            if not isinstance(physical, FragmentSliceLinear):
                raise ValueError(("Expected one joined SM120 fragment", stage, layer, type(physical)))
            physical.prepare()
            site = replace(gate, name=f"{stage}_ffn_gate_up_w", members=gate.members + up.members,
                           bank=physical, n=2 * gate.n)
            bank.by_ptr[pointer] = bank.by_name[site.name, layer] = site
            group.append(physical)
        joined[stage] = group
    patch_method(pipe, "_encoder_layer", lambda s: joined_method(s, "encoder", "seq", "ENC_H", "ENC_D", "encoder_x_norm"))
    patch_method(pipe, "_decoder_layer", lambda s: joined_method(s, "decoder", "ds", "DEC_H", "DEC_D", "x_normed_buf"))
    return joined


def launch(group, x, y, rows, bits, stream):
    for physical in group:
        physical.launch_into(x.data_ptr(), y.data_ptr(), rows, bits, stream.cuda_stream)


def choose_fragments(group, rows, candidates, stream, graph_class):
    """Measure alternate kernels on actual packed layers, then bind one per width."""
    k, n = group[0].in_features, group[0].out_features
    device = group[0].words.device
    # Several distinct layers limit warm-cache bias. All candidates see the same inputs.
    selection = group[::max(len(group) // 6, 1)][:6]
    x = torch.randn((rows, k), device=device, dtype=torch.bfloat16) * 0.025
    y = torch.empty((rows, n), device=device, dtype=torch.bfloat16)
    recorded = []
    raw = ctypes.c_void_p(stream.cuda_stream)
    for bits in (2, 4, 6, 8):
        baseline = selection[0].entry(rows, bits)[0]
        proposed = [entry for entry in candidates if (entry["rows"], entry["k"], entry["n"], entry["bits"]) == (rows, k, n, bits)]
        choices = list(dict.fromkeys([baseline] + [entry["sha256"] for entry in proposed]))
        fragment_results = []
        selection[0].launch_into(x.data_ptr(), y.data_ptr(), rows, bits, stream.cuda_stream)
        expected = y.clone()
        for sha in choices:
            for physical in selection:
                physical.exact.setdefault(bits, {})[rows] = sha
            selection[0].launch_into(x.data_ptr(), y.data_ptr(), rows, bits, stream.cuda_stream)
            err = float((expected.float() - y.float()).abs().max())
            ref_peak = float(expected.float().abs().max())
            if not np.isfinite(err) or err > max(0.02, 0.012 * ref_peak):
                fragment_results.append(dict(sha256=sha, maximum_abs_error=err if np.isfinite(err) else None,
                                             rejected="GEMM reference mismatch"))
                continue
            launch(selection, x, y, rows, bits, stream)
            stream.synchronize()
            graph = graph_class()
            graph.begin_capture(raw)
            for _ in range(4):
                launch(selection, x, y, rows, bits, stream)
            graph.end_capture(raw)
            graph.replay(raw)
            trials = []
            for _ in range(5):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for _ in range(3):
                    graph.replay(raw)
                end.record(stream)
                end.synchronize()
                trials.append(begin.elapsed_time(end) * 1000 / (12 * len(selection)))
            fragment_results.append(dict(sha256=sha, us=trials, median_us=statistics.median(trials),
                                         maximum_abs_error=err))
        best = min((result for result in fragment_results if "median_us" in result), key=lambda result: result["median_us"])
        for physical in group:
            physical.exact.setdefault(bits, {})[rows] = best["sha256"]
        recorded.append(dict(rows=rows, k=k, n=n, bits=bits, baseline_sha256=baseline, chosen=best["sha256"],
                             chosen_is_generated=any(row["sha256"] == best["sha256"] for row in proposed),
                             physical=group[0].describe(rows, bits), candidates=fragment_results))
    return recorded


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("model_root", type=Path)
    args = cli.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("Expected a single physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.append(str(args.model_root / "pi05/matched"))
    archive = args.run / "inputs/requests.npz"
    metadata = json.loads(archive.with_name("manifest.json").read_text())
    if sbq.file_sha(archive) != metadata["archive_sha256"]:
        raise ValueError("Frozen request archive differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    original, widths, ids = sbq.setup(args, data, metadata)
    baseline = args.out / "baseline"
    baseline.mkdir()
    install = json.loads((args.out / "installation.json").read_text())
    sbq.save(baseline / "installation.json", install)
    for arm in ("D2", "D1"):
        sbq.measure(SimpleNamespace(out=baseline), original, data, metadata, widths, ids, arm)
    model, bank, stream = original.model, original.bank, original.stream
    results = args.out / "optimized"
    results.mkdir()
    programs = json.loads(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"]).with_name("candidates.json").read_text())["programs"]
    by_name = {(row["name"], row["layer"]): row for row in install["banks"]}
    with torch.cuda.stream(stream):
        padded_vision(model, bank)
        joined = merge_gate_up(model, bank, by_name)
        tuned = []
        for label, rows, physical in [
            ("vision_up", 512, [site.bank for (name, _), site in bank.by_name.items() if name == "vision_ffn_up_w"]),
            ("vision_down", 512, [site.bank for (name, _), site in bank.by_name.items() if name == "vision_ffn_down_w"]),
            ("prefix_down", 526, [site.bank for (name, layer), site in bank.by_name.items()
                                  if name == "encoder_ffn_down_w" and layer < 17]),
            ("prefix_joined_gate_up", 526, joined["encoder"]),
            ("action_joined_gate_up", 10, joined["decoder"]),
        ]:
            print(f"Tuning {label} at {rows} rows", flush=True)
            for row in choose_fragments(physical, rows, programs, stream, original.graph_class):
                tuned.append(dict(site=label, **row))
        sbq.save(results / "tuning.json", tuned)
        sbq.save(results / "installation.json", dict(install, experiment={
            "vision_hidden_physical_cols": 4352,
            "prefix_joined_gate_up_layers": len(joined["encoder"]),
            "action_joined_gate_up_layers": len(joined["decoder"]),
            "tuning": "tuning.json",
        }))
        runtime = sbq.PointerQuery(model, bank, stream, original.norm)
        for field in ("d2_reference", "d2_reference_repeat"):
            runtime.feed(data["front224"][0], data["wrist224"][0], data["noise_pi05"][0])
            runtime.pipe.run_pipeline(stream=stream.cuda_stream)
            setattr(runtime, field, runtime.read().copy())
    for arm in ("D2", "D1"):
        sbq.measure(SimpleNamespace(out=results), runtime, data, metadata, widths, ids, arm)
        with (np.load(baseline / arm / "actions.npz") as old, np.load(results / arm / "actions.npz") as new):
            delta = np.stack([new[key].astype(np.float64) - old[key] for key in old.files])
            sbq.save(results / arm / "baseline-action-comparison.json", dict(
                n=len(delta), mae=float(np.abs(delta).mean()), max_abs=float(np.abs(delta).max())))


if __name__ == "__main__":
    main()
