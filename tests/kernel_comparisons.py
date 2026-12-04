"""Scoring helpers for checking shape-ranking regressions."""

import itertools
import statistics

ROUTES = ("W2", "W4", "mix")


MEDIUM_LARGE = {
    (149, 12288, 2048),
    (512, 6144, 2048),
    (287, 4096, 4096),
    (512, 16384, 2048),
    (287, 22016, 4096),
    (40, 6144, 1536),
}


def ordered(rows):
    return all(
        rows[a]["p50_us"] < rows[b]["p50_us"]
        for a, b in itertools.pairwise(("W2", "W4", "W6", "W8"))
    )


def tuning_key(shape, regime, hot, cold, fixed):
    """Rank the deployable cold schedule on its paired P50 targets and width order."""
    rows = cold if regime == "cold" else hot
    fp8 = fixed[regime]["FlashRT_W8A8"]
    limit4 = 1.25 * fixed[regime]["FlashRT_W4A4"]["p50_us"]
    slowest = max(rows[r]["p50_us"] for r in ROUTES)
    beat8 = slowest < fp8["p50_us"]
    paired = beat8 and slowest <= limit4
    width_order = ordered(rows) and (regime != "cold" or ordered(hot))
    worst_ratio = max(slowest / fp8["p50_us"], slowest / limit4)
    p10 = statistics.quantiles(fp8["samples_us"], n=10, method="inclusive")[0]
    decisive = max(rows[r]["p90_us"] for r in ROUTES) < p10
    mean_p50 = statistics.mean(rows[r]["p50_us"] for r in ROUTES)
    hot_p50 = max(hot[r]["p50_us"] for r in ROUTES)
    return (
        not (paired and width_order), not width_order, not paired, not beat8,
        max(1.0, worst_ratio), not decisive, mean_p50, hot_p50,
    )


def counts(cases, regime):
    timings = [c["regimes"][regime]["timings"] for c in cases]
    gates = {}
    for mode in (*ROUTES, "joint"):
        chosen = ROUTES if mode == "joint" else (mode,)
        faster = decisive = close = paired = decisive_paired = 0
        for t in timings:
            fp8 = t["FlashRT_W8A8"]
            p10 = statistics.quantiles(fp8["samples_us"], n=10, method="inclusive")[0]
            beat8 = all(t[m]["p50_us"] < fp8["p50_us"] for m in chosen)
            beat8_decisive = all(t[m]["p90_us"] < p10 for m in chosen)
            near4 = all(t[m]["p50_us"] <= 1.25 * t["FlashRT_W4A4"]["p50_us"] for m in chosen)
            faster += beat8
            decisive += beat8_decisive
            close += near4
            paired += beat8 and near4
            decisive_paired += beat8_decisive and near4
        gates[mode] = {
            "beat_w8a8_p50": faster,
            "beat_w8a8_p90_vs_p10": decisive,
            "within_1_25_w4a4": close,
            "both_p50": paired,
            "decisive_and_within_1_25_w4a4": decisive_paired,
        }
    gates["strict_width_order"] = sum(ordered(t) for t in timings)
    gates["num_shapes"] = len(cases)
    return gates


def performance_gate(cases, *, shared_host=False):
    cold = counts(cases, "cold")
    hot = counts(cases, "hot_runtime_profile")
    named = [c for c in cases if (c["m"], c["n"], c["k"]) in MEDIUM_LARGE]
    hot_targets = counts(named, "hot_runtime_profile")
    cold_targets = counts(named, "cold")
    siglip = [c for c in cases if c["m"] in (256, 512) and c["n"] == c["k"] == 1152]
    target_shapes = MEDIUM_LARGE | {(256, 1152, 1152), (512, 1152, 1152)}
    is_screen = len(cases) == 8 and {(c["m"], c["n"], c["k"]) for c in cases} == target_shapes
    screen_passed = (
        is_screen and not shared_host
        and all(c["strict_width_order"] == 8 for c in (cold, hot))
        and cold["joint"]["both_p50"] >= 6 and cold_targets["joint"]["both_p50"] >= 5
        and all(c.get("visible_cuda_contexts_before_after") == [1, 1]
                and len(c.get("host_cuda_context_samples_before_after", ())) == 2
                and all(s["peak"] == 1 for s in c["host_cuda_context_samples_before_after"]) for c in cases)
    )
    all_ordered = all(c["strict_width_order"] == 15 for c in (cold, hot))
    full_sweep = len({(c["m"], c["n"], c["k"]) for c in cases}) == len(cases) == 15
    passed = (
        full_sweep and all_ordered and len(named) == 6
        and cold["joint"]["both_p50"] >= 13 and cold_targets["joint"]["both_p50"] >= 5
    )
    baseline_latency_gate = (
        len(cases) == 15
        and cold["joint"]["beat_w8a8_p90_vs_p10"] >= 13
        and cold["joint"]["within_1_25_w4a4"] >= 12
        and len(named) == 6
        and hot_targets["joint"]["beat_w8a8_p50"] == 6
        and hot_targets["joint"]["within_1_25_w4a4"] == 6
        and all_ordered
    )
    return {
        "passed": passed,
        "clean_host_performance_signoff": passed and not shared_host,
        **({"eight_shape_screen_passed": screen_passed} if is_screen else {}),
        "baseline_latency_gate_passed": baseline_latency_gate,
        "cold": cold,
        "hot_runtime_profile": hot,
        "hot": counts(cases, "hot"),
        "hot_six_requested_shapes": hot_targets,
        "cold_six_requested_shapes": cold_targets,
        "cold_siglip_shapes": counts(siglip, "cold"),
    }

