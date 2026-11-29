"""Measure unforced D2 dispatch using the captured CUDA branches of each model."""

import json
import time

import numpy as np
import torch


def measure(out, requests, query, executed, slots):
    for item in requests:
        query(item)
    torch.cuda.synchronize()
    rows = []
    for rep in range(3):
        for index, item in enumerate(requests):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            action = query(item)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            actual = executed()
            if len(actual) != slots or not set(actual) <= {2, 4, 6, 8} or not np.isfinite(action).all():
                raise ValueError(f"Invalid unforced CUDA execution on request {index}")
            rows.append(dict(rep=rep, index=index, wall_ms=elapsed, selected_widths=actual))
    (out / "live-router-samples.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def pi05(out, router, requests, query, action_slots):
    if not bool(torch.all(router.forced == -1)):
        raise ValueError("Expected an unforced π0.5 router")

    def executed():
        chosen = router.desired.tolist()
        if [chosen[index] for index in action_slots] != router.executed[action_slots].tolist():
            raise ValueError("The π0.5 action kernels executed widths other than the live selection")
        return chosen

    measure(out, requests, query, executed, slots=55)


def groot(out, session, requests):
    graphs = session.graphs
    capture_count = len(graphs.graphs)
    session.enabled = False
    for graph in graphs.audit_by_label.values():
        graph.pin(False)

    def query(item):
        action = session.query(item, -5)
        if len(graphs.graphs) != capture_count:
            raise ValueError("The GR00T live probe captured an additional graph")
        return action

    def executed():
        return [bit for _, graph in graphs.query_audits for bit in graph.check(locked=False)["selected"]]

    graphs.use_audit = True
    try:
        measure(out, requests, query, executed, slots=48)
    finally:
        graphs.use_audit = False
        for graph in graphs.audit_by_label.values():
            graph.pin(True)


def cogact(out, engine, controller, requests):
    capture_count = len(engine.entries)
    for graph in engine.audit_graphs:
        graph.pin(False)

    def query(item):
        action, _ = engine.query(item, -5, controller)
        if len(engine.entries) != capture_count:
            raise ValueError("The CogACT live probe captured an additional graph")
        return action

    engine.use_audit = True
    try:
        measure(out, requests, query, lambda: engine.last_router.check(locked=False)["selected"], slots=93)
    finally:
        engine.use_audit = False
        for graph in engine.audit_graphs:
            graph.pin(True)
