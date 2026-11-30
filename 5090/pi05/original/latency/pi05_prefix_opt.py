"""Interleave current SBQ D2 with independent prefix Gate/Up and O variants."""


import numpy as np

import pi05_sbq_v3 as sbq


LABELS = ("baseline", "gateup", "attention_o")


def frozen_request(data, index):
    return tuple(data[key][index] for key in ("front224", "wrist224", "noise_pi05"))


def qualify(runtime, data, metadata, ids, graph):
    audited = []
    for index, row in enumerate(metadata["observations"]):
        front, wrist, noise = frozen_request(data, index)
        runtime.feed(front, wrist, noise)
        source = {key: sbq.digest(data[key][index]) for key in ("front224", "wrist224", "noise_pi05", "state")}
        if any(row["sha256"][key] != sha for key, sha in source.items()):
            raise ValueError("A frozen request does not match its recorded bytes")
        audited.append(dict(index=index, source_sha256=source, prompt_token_ids=ids, **runtime.input_witness(noise)))
        graph.replay(runtime.raw)
        action = runtime.read()
        if action.shape != (10, 7) or not np.isfinite(action).all():
            raise ValueError("Expected a finite CPU action")
    return audited


def run_query(runtime, graph, data, index):
    runtime.feed(*frozen_request(data, index))
    graph.replay(runtime.raw)
    return runtime.read()
