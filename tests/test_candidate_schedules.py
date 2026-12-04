import pytest

from emboquant.config import ENGINE_IDS
from emboquant.tuner import KernelChoice, ShapeKernelTuner, candidates
from kernel_comparisons import MEDIUM_LARGE, performance_gate


@pytest.mark.parametrize("engine,group,shape,invalid", [
    ("register_stream_e0m3_split", 1, (256, 1152, 1152), (256, 1160, 1152)),
    ("register_stream_e0m3_overlap", 1, (512, 1152, 1152), (512, 1152, 1024)),
    ("persistent_register_async", 1, (287, 4096, 4096), (287, 4096, 2048)),
    ("persistent_register_async", 2, (149, 12288, 2048), (149, 12289, 2048)),
    ("persistent_flip_panel", 1, (287, 4096, 4096), (512, 4096, 2048)),
    ("register_stream_e0m3_early", 2, (256, 1152, 1152), (256, 1152, 1024)),
    ("register_stream_e0m3_early_deep", 2, (512, 1152, 1152), (512, 1160, 1152)),
    ("register_stream_e0m3_prime_direct", 2, (512, 1152, 1152), (512, 1160, 1152)),
    ("persistent_register_depth", 2, (149, 12288, 2048), (149, 12288, 4096)),
    ("persistent_register_stream_k", 2, (287, 4096, 4096), (287, 22016, 4096)),
    ("persistent_register_stream_k_compact", 2, (287, 4096, 4096), (287, 22016, 4096)),
    ("persistent_flip_paired208", 2, (512, 6144, 2048), (512, 6144, 4096)),
    ("persistent_flip_panel", 2, (512, 6144, 2048), (256, 6144, 2048)),
    ("persistent_flip_split_decode", 2, (287, 4096, 4096), (287, 4097, 4096)),
    ("persistent_flip_panel_k128", 2, (512, 6144, 2048), (512, 6144, 4096)),
    ("persistent_register_prefetch", 1, (287, 4096, 4096), (287, 4096, 2048)),
    ("persistent_flip_lookahead", 2, (512, 6144, 2048), (149, 6144, 4096)),
    ("register_stream_e0m3_kstream", 1, (512, 1152, 1152), (512, 1152, 1024)),
    ("persistent_register_wide", 2, (287, 4096, 4096), (149, 4096, 4096)),
    ("persistent_flip_wide", 2, (512, 6144, 2048), (287, 6144, 2048)),
    ("persistent_register_cached_x", 2, (149, 12288, 2048), (287, 12288, 2048)),
    ("persistent_flip_tail32", 1, (287, 22016, 4096), (287, 22016, 2048)),
    ("register_stream_e0m3_lookahead", 1, (256, 1152, 1152), (256, 1160, 1152)),
    ("persistent_flip_streaming", 2, (512, 6144, 2048), (512, 6144, 4096)),
    ("register_stream_e0m3_panel", 1, (256, 1152, 1152), (512, 1152, 1152)),
    ("persistent_register_tma_epilogue", 2, (287, 4096, 4096), (287, 4096, 2048)),
    ("persistent_register_rotated", 1, (149, 12288, 2048), (149, 12288, 4096)),
    ("persistent_flip_rotated", 2, (287, 22016, 4096), (287, 22016, 2048)),
    ("register_stream_e0m3_panel_lookahead", 2, (512, 1152, 1152), (256, 1152, 1152)),
    ("register_stream_e0m3_early", 1, (512, 1152, 1152), (512, 1152, 1024)),
])
def test_schedule_profile_round_trip(engine, group, shape, invalid, tmp_path):
    choice = KernelChoice(engine, group)
    options = candidates(*shape)
    assert len(set(options)) == len(options)
    assert choice in options and choice not in candidates(*invalid)
    assert list(ENGINE_IDS.values()).count(ENGINE_IDS[engine]) == 1
    assert choice.producer_options() == {"fp4": True, "fp4_sums": True, "fp8": False}
    path = tmp_path / "profile.json"
    ShapeKernelTuner({"x".join(map(str, shape)): [vars(choice)]}).save(path)
    assert ShapeKernelTuner.load(path).choose(shape) == choice


def test_exclusive_eight_shape_screen():
    cases = []
    for m, n, k in sorted(MEDIUM_LARGE | {(256, 1152, 1152), (512, 1152, 1152)}):
        rows = {r: {"p50_us": t, "p90_us": t, "samples_us": [t, t]}
                for r, t in zip(("W2", "W4", "W6", "W8", "mix", "FlashRT_W8A8", "FlashRT_W4A4"),
                                (1, 2, 3, 4, 2.5, 3, 2))}
        cases.append({
            "m": m, "n": n, "k": k,
            "regimes": {regime: {"timings": rows} for regime in ("cold", "hot", "hot_runtime_profile")},
            "visible_cuda_contexts_before_after": [1, 1],
            "host_cuda_context_samples_before_after": [{"peak": 1}, {"peak": 1}],
        })
    assert performance_gate(cases)["eight_shape_screen_passed"]
    assert not performance_gate(cases)["passed"]
    assert not performance_gate(cases, shared_host=True)["eight_shape_screen_passed"]
    cases[0]["host_cuda_context_samples_before_after"][1]["peak"] = 2
    assert not performance_gate(cases)["eight_shape_screen_passed"]
    cases[0]["host_cuda_context_samples_before_after"][1]["peak"] = 1
    for case in [c for c in cases if (c["m"], c["n"], c["k"]) in MEDIUM_LARGE][:2]:
        # Equality to the W8A8 baseline is a miss.
        case["regimes"]["cold"]["timings"]["FlashRT_W8A8"]["p50_us"] = 2.5
    gate = performance_gate(cases)
    assert gate["cold"]["joint"]["both_p50"] == 6
    assert not gate["eight_shape_screen_passed"]
