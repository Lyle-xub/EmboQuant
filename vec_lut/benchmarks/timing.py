import gc
import random
import statistics
import torch


def summarize(samples):
    values = sorted(samples)
    def percentile(p):
        pos = p * (len(values) - 1)
        lo = int(pos)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)
    return dict(median_us=statistics.median(values), p10_us=percentile(.1),
                p90_us=percentile(.9), samples_us=samples)


@torch.no_grad()
def measure_many(functions, *, warmup=20, repetitions=100, mode="graph_replay", graph_batch=4, seed=123):
    """Matched conditions, randomized interleaved order, CUDA events on one stream.

    launch_included is GPU stream elapsed time, and can include host launch gaps.
    graph_replay measures a batch of captured calls, divided by graph_batch.
    """
    if warmup < 1 or repetitions < 1 or graph_batch < 1:
        raise ValueError("positive warmup/repetitions/graph_batch required")
    if mode not in ("launch_included", "graph_replay"):
        raise ValueError("unsupported timing mode")
    for fn in functions.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    graphs, captured_outputs = {}, {}
    if mode == "graph_replay":
        for key, fn in functions.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [fn() for _ in range(graph_batch)]
            graphs[key], captured_outputs[key] = graph, outputs
            for _ in range(warmup):
                graph.replay()
        torch.cuda.synchronize()
    pairs = {(key, i): (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for key in functions for i in range(repetitions)}
    # Initialize CUDA events before timing to remove first-record creation effects.
    for start, end in pairs.values():
        start.record()
        end.record()
    torch.cuda.synchronize()
    rng, orders = random.Random(seed), []
    for i in range(repetitions):
        keys = list(functions)
        rng.shuffle(keys)
        orders.append(keys)
        for key in keys:
            start, end = pairs[key, i]
            start.record()
            if mode == "graph_replay":
                graphs[key].replay()
            else:
                functions[key]()
            end.record()
    torch.cuda.synchronize()
    divisor = graph_batch if mode == "graph_replay" else 1
    result = {key: summarize([pairs[key, i][0].elapsed_time(pairs[key, i][1]) * 1000 / divisor
                              for i in range(repetitions)]) for key in functions}
    # Graphs own allocator pools; release them before the next shape.
    graphs.clear()
    captured_outputs.clear()
    return result


@torch.no_grad()
def peak_memory(fn):
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    absolute = torch.cuda.max_memory_allocated()
    return dict(peak_memory_bytes=absolute, incremental_peak_bytes=absolute - baseline,
                resident_memory_bytes=baseline, output_bytes=output.numel() * output.element_size())
