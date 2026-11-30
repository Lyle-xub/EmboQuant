"""Causal CogACT residuals from real producers of the same selected width."""

import hashlib

import torch
from bindings.qmq_bindings import extension
from thor_residual import QueryGate


class Residuals:
    def __init__(self, library):
        self.ops = extension("_qmq_cogact_residual", "cogact_residual.cpp", (str(library),))
        self.gate = QueryGate(("front",), (12, 16))
        self.tags = torch.zeros(10, device="cuda", dtype=torch.int32)
        self.kinds = torch.zeros_like(self.tags)
        self.sources = torch.zeros_like(self.tags)
        self.cross = torch.zeros_like(self.tags[:1])
        self.storage = None

    def prepare(self, hidden):
        if self.storage is None:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("CogACT residuals must be allocated before capture")
            self.storage = torch.zeros((10, *hidden.shape), dtype=hidden.dtype, device=hidden.device)
            self.published = torch.zeros_like(self.storage)
            self.consumed = torch.zeros_like(self.storage)
            self.before = torch.zeros_like(self.storage)
        if self.storage.shape[1:] != hidden.shape or self.storage.dtype != hidden.dtype:
            raise ValueError("Unexpected CogACT residual geometry")

    def prefix_finished(self):
        self.before.copy_(self.storage)

    def byte_receipt(self):
        def fingerprints(tensor):
            values = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
            return [hashlib.sha256(memoryview(row).cast("B")).hexdigest() for row in values]

        return dict(
            computed_at_publication=fingerprints(self.published),
            consumed_in_hit_branch=fingerprints(self.consumed),
            after_next_prefix=fingerprints(self.before),
            live_cache_after_query=fingerprints(self.storage),
            kinds=self.kinds.cpu().tolist(),
            sources=self.sources.cpu().tolist(),
        )

    def observe(self, query):
        self.cross.fill_(int(self.gate.observe(query)))

    def capture(self, route, step, hidden, bits, adjacent, compute):
        graph = route.builder
        name = f"denoise.{step}"
        slot = graph.slot(name, bits)
        if slot != 83 + step or not route.strict:
            raise ValueError("Unexpected strict CogACT residual route")
        value = hidden.bfloat16().contiguous()
        graph.stop_parent()
        children = self.ops.split(
            graph.handle, value.data_ptr(), value.numel(), graph.weights.data_ptr(), graph.scale.data_ptr(),
            graph.bias.data_ptr(), slot, graph.desired.data_ptr(), graph.features.data_ptr(),
            graph.forced[slot].data_ptr(), self.cross.data_ptr(), self.tags.data_ptr(),
            self.kinds.data_ptr(), self.sources.data_ptr(), adjacent,
        )
        result = torch.empty_like(hidden)
        for branch, child in enumerate(children):
            graph.call(graph.api.ir_branch_start, graph.raw, child)
            try:
                if branch < 4:
                    route.action_family = "nvfp4" if branch < 2 else "e4m3"
                    width = route.action_width = 2 * (branch + 1)
                    try:
                        current = compute()
                    finally:
                        route.action_family = route.action_width = None
                    self.storage[step].copy_(current - hidden)
                    self.published[step].copy_(self.storage[step])
                    result.copy_(current)
                    graph.call(graph.api.ir_record, graph.executed.data_ptr(), slot, width, graph.raw)
                else:
                    source = self.storage[max(0, step - 1) if branch == 4 else step]
                    self.consumed[step].copy_(source)
                    result.copy_(hidden + source)
                    graph.executed[slot].copy_(self.sources[step])
                    route.receipts[slot].fill_(-1)
            finally:
                graph.call(graph.api.ir_branch_stop, graph.raw)
        graph.branches.append(dict(slot=name, compute_or_reuse=["compute", "adjacent-step", "previous-query"],
                                   same_actual_width_required=True, source_must_be_computed=True))
        graph.start_parent()
        return result
