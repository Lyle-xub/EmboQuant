"""Check original FlashRT A16 fragment projections and canonical fallbacks."""

import argparse
import json
import os
from pathlib import Path
import platform
import sys

from rebuild_fragments import ROOT, sha256, verify_sources


VENDOR = ROOT / "vendor" / "flashrt"
WIDTHS = (2, 4, 6, 8)
CPU_FIXTURES = ((7, 7), (65, 13), (259, 67))
FRAGMENT_FIXTURES = (
    (50, 1024, 8192, False),
    (256, 1152, 4304, True),
    (256, 4304, 1152, True),
)


def pack_codes(torch, codes):
    k, n = codes.shape
    padded = torch.nn.functional.pad(codes, (0, 0, 0, (-k) % 16))
    shifts = 2 * torch.arange(16, dtype=torch.int64, device=codes.device).view(1, 16, 1)
    return torch.stack([
        ((padded >> offset & 3).reshape(-1, 16, n).bitwise_left_shift(shifts)).sum(dim=1).int()
        for offset in (6, 4, 2, 0)
    ])


def unpack_prefix(torch, planes, k, width):
    shifts = 2 * torch.arange(16, dtype=torch.int64, device=planes.device).view(1, 16, 1)
    prefix = torch.zeros((k, planes.size(2)), dtype=torch.int64, device=planes.device)
    for plane in planes[: width // 2]:
        digits = (plane.long().unsqueeze(1) >> shifts) & 3
        prefix = (prefix << 2) | digits.flatten(0, 1)[:k]
    return prefix


def dense_weights(prefix, scale, zero, width):
    # Match the kernel's BF16 s0 and BF16 (2-z0)*s0 conversion and one affine rounding.
    centered = (prefix.float() + 0.5) / (1 << (width - 2)) - 2
    scales = scale.bfloat16().float().repeat_interleave(128, dim=0)
    centers = ((2 - zero) * scale).bfloat16().float().repeat_interleave(128, dim=0)
    k = prefix.size(0)
    return (centered * scales[:k] + centers[:k]).bfloat16()


def fixture(torch, k, n, device):
    rng = torch.Generator(device=device).manual_seed(19748 + k)
    codes = torch.randint(0, 256, (k, n), generator=rng, device=device)
    codes[0, 0] = 0
    codes[-1, -1] = 255
    if k >= 16:
        codes[15, 0] = 255  # Exercise signed int32 storage of the first word.
    shape = ((k + 127) // 128, n)
    scale = 0.03125 + 0.0625 * torch.rand(shape, generator=rng, device=device)
    zero = 1.5 + torch.rand(shape, generator=rng, device=device)
    return codes, pack_codes(torch, codes), scale, zero, rng


def rrms(actual, expected):
    actual, expected = actual.float(), expected.float()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-8))


def verify_fixture(torch, codes, packed, scale, zero, width):
    prefix = unpack_prefix(torch, packed, codes.size(0), width)
    torch.testing.assert_close(prefix, codes >> (8 - width), atol=0, rtol=0)
    return dense_weights(prefix, scale, zero, width)


def cpu_checks(torch):
    results = []
    for k, n in CPU_FIXTURES:
        codes, packed, scale, zero, rng = fixture(torch, k, n, "cpu")
        x = torch.randn((5, k), generator=rng).bfloat16()
        for width in WIDTHS:
            weights = verify_fixture(torch, codes, packed, scale, zero, width)
            output = x.float() @ weights.float()
            if not torch.isfinite(output).all() or output.shape != (5, n):
                raise AssertionError((k, n, width))
            results.append({"K": k, "M": n, "width": width})
    return results


def cuda_checks(torch, catalog):
    os.environ["FLASHRT_FRAGMENT_CATALOG"] = str(catalog.resolve())
    sys.path.insert(0, str(VENDOR))
    from flash_rt.core.fragment_slice import FragmentSliceLinear
    from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear
    from flash_rt.core.slice_aware import SliceAwareLinear

    native = SliceAwareLinear.__module__
    if not Path(sys.modules[native].__file__).is_relative_to(VENDOR):
        raise RuntimeError("The selected FlashRT import must come from the exported source")
    results = []
    for rows, k, n, has_bias in FRAGMENT_FIXTURES:
        codes, packed, scale, zero, rng = fixture(torch, k, n, "cuda")
        bias = torch.randn(n, generator=rng, device="cuda").bfloat16() if has_bias else None
        args = (packed, scale, zero, k, bias)
        native_bank = SliceAwareLinear.from_packed_planes(*args).prepare()
        ported = PaddedFragmentSliceLinear.from_packed_planes(*args, model="pi05", rows=rows)
        if not isinstance(ported, (FragmentSliceLinear, PaddedFragmentSliceLinear)):
            raise RuntimeError(f"Shape {(rows, k, n)} fell back to the native path")
        ported.prepare()
        x = torch.randn((rows, 2 * k), generator=rng, device="cuda").bfloat16()[:, ::2]
        positions = torch.arange(rows, device="cuda") * 227 % k
        marker = torch.nn.functional.one_hot(positions, k).bfloat16()
        zero_input = torch.zeros_like(marker)
        capture_stream = torch.cuda.Stream()
        for width in WIDTHS:
            weights = verify_fixture(torch, codes, packed, scale, zero, width)
            ref = x.float() @ weights.float()
            expected_marker = weights[positions].float()
            expected_zero = zero_input.new_zeros((rows, n))
            if bias is not None:
                ref += bias.float()
                expected_marker += bias.float()
                expected_zero.copy_(bias.expand_as(expected_zero))
            expected_marker = expected_marker.bfloat16()
            direct = native_bank.bind(width, prepared=False)
            projected = ported.bind(width)
            raw = ported.bind(width, prepared=False)
            eager = projected(x)
            native_error = rrms(direct(x), ref)
            err = rrms(eager, ref)
            binding_error = rrms(eager, raw(x))
            if not torch.isfinite(eager).all() or max(err, native_error) > 0.025 or binding_error > 0.006:
                raise AssertionError((rows, k, n, width, err, native_error, binding_error))
            torch.testing.assert_close(projected(marker), expected_marker, atol=0, rtol=0)

            static_x = x.contiguous()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                projected(static_x)
            capture_stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                replay = projected(static_x)
            graph_error = 0.0
            for trial in (x, marker, zero_input):
                static_x.copy_(trial)
                graph.replay()
                graph_error = max(graph_error, rrms(replay, projected(trial)))
            if graph_error > 0.006:
                raise AssertionError(("graph/eager", rows, k, n, width, graph_error))
            torch.testing.assert_close(replay, expected_zero, atol=0, rtol=0)
            del graph, replay

            spec = ported.describe(rows, width)
            if spec["compiled_weight_width"] != width or not spec["exact_rows"]:
                raise AssertionError(("unexpected frozen route", spec))
            spec.pop("base_ptr")
            results.append(dict(spec, dense_relative_l2=err, canonical_relative_l2=native_error,
                                prepared_vs_raw_relative_l2=binding_error,
                                graph_vs_eager_relative_l2=graph_error, graph_replays=3))
    if any(name == "humming" or name.startswith("humming.") for name in sys.modules):
        raise RuntimeError("Humming Python runtime appeared in the original FlashRT process")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--catalog", type=Path, default=ROOT / "build" / "fragments" / "catalog.json")
    parser.add_argument("--json", type=Path, help="Write raw evidence to a new file")
    args = parser.parse_args()
    manifest = verify_sources()
    if args.verify_sources:
        print(f"PASS: {len(manifest['files'])} source SHA-256 hashes")
        return
    import torch

    cuda = args.device == "cuda"
    if cuda and (sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0)):
        parser.error("CUDA checks NOT RUN. Use Linux or WSL2 with CUDA-enabled PyTorch on NVIDIA SM120.")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    with torch.inference_mode():
        cases = cuda_checks(torch, args.catalog) if cuda else cpu_checks(torch)
    report = {
        "status": "PASS",
        "source_commit": manifest["source_commit"],
        "device": args.device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "catalog_sha256": sha256(args.catalog) if cuda else None,
        "canonical_cubin_sha256": sha256(VENDOR / "flash_rt" / "libflashrt_slice_sm120.cubin") if cuda else None,
        "cuda": "PASS" if cuda else "NOT RUN",
        "cases": cases,
    }
    if args.json:
        with args.json.open("x", encoding="utf-8") as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write("\n")
    print(f"PASS: {len(cases)} {'fragment projection' if cuda else 'CPU packing/reference'} cases. CUDA {report['cuda']}.")
    if cuda:
        print(f"Maximum fragment relative L2: {max(row['dense_relative_l2'] for row in cases):.6g}.")


if __name__ == "__main__":
    main()
