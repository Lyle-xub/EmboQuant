import json
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm
from benchmarks.timing import measure_many
from benchmarks.benchmark_gemm import benchmark_case, save_result


def test_graph_equivalence(cuda):
    x = torch.randn(33, 127, device=cuda)
    w = torch.randint(-1,2,(67,127),device=cuda,dtype=torch.int8)
    p = pack_weights(w, 5)
    for impl in ("fused_v1", "fused_tiled", "fused_s2", "fused_topo", "fused_staged", "fused_fp16lut", "global_lut"):
        expected = vec_lut_mm(x, p, impl=impl)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                vec_lut_mm(x, p, impl=impl)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = vec_lut_mm(x, p, impl=impl)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)


def test_benchmark_schema(cuda, tmp_path):
    result = benchmark_case(3,13,17,4,
        implementations=["torch_fp32_gemm","direct_naive","direct_tiled","global_lut","fused_v1","fused_staged"],
        warmup=2, repetitions=3, graph_batch=2)
    assert len(result["rows"]) == 24
    for row in result["rows"]:
        assert row["correct"] and row["status"] == "PASS" and row["median_us"] > 0
        assert row["p10_us"] <= row["median_us"] <= row["p90_us"]
        assert len(row["samples_us"]) == 3
        assert row["speedup_vs_direct"] > 0 and row["speedup_vs_torch"] > 0
        if row["impl"] == "direct_tiled":
            assert row["speedup_vs_direct"] == 1
    path = tmp_path / "smoke.json"
    save_result(dict(rows=result["rows"]), path)
    assert len(json.loads(path.read_text())["rows"]) == 24
    assert "speedup_vs_direct" in path.with_suffix(".csv").read_text()
