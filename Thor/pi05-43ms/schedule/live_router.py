"""Capture complete CUDA graph switches with a fixed one-to-one depth mapping."""
from native_router import NativeRouter, WIDTHS


STAGE_START = {"vision": 0, "prefix": 27, "action": 45}
SLOT_COUNT = 55


class LiveRouter(NativeRouter):
    def __init__(self, run, dense, frontend, weights, calibration):
        super().__init__(run,dense,frontend,weights,calibration)
        self.record = self.api.thor_record_live_route
        self.residual = None

    def visit(self, stage, index, pointer, count, body, stream):
        slot = STAGE_START[stage] + index
        saved = self.width,self.slot
        self.slot = slot
        if stage == "action":
            weights = [self.banks["action",layer,part] for layer in range(18) for part in range(4)]
        elif stage == "prefix" and index == 17:
            weights = [self.banks["prefix",index,0]]
        else:
            weights = [self.banks[stage,index,part] for part in range(4)]

        def execute(width):
            self.width = width
            with self.dense.group(weights,width,stream):
                body()

        try:
            graph = self.active
            if graph is None:
                return execute(8)
            if stream != graph.stream.cuda_stream:
                raise ValueError("Routed segment used a different CUDA graph capture stream")
            graph.seen.append(slot)
            self.dense.check(self.api.ir_stop(graph.handle), "Stop QMQ graph capture")
            branches = self.api.activation_switch(graph.handle, pointer, count, self.network.data_ptr(),
                                                  self.scales.data_ptr(), self.bias.data_ptr(), slot,
                                                  self.picked.data_ptr(), self.force.data_ptr() + slot*4)
            for width, branch in zip(WIDTHS,branches,strict=True):
                self.dense.check(self.api.ir_branch_start(stream, branch), "Start QMQ precision branch")
                if stage == "action" and self.residual is not None:
                    if count != self.residual.elements:
                        raise ValueError("Unexpected PI0.5 action residual size")
                    self.residual.capture(stream, index, width, pointer, lambda: execute(width))
                else:
                    execute(width)
                self.dense.check(self.record(self.executed.data_ptr(),slot,width,stream),
                                 "Record actual fixed-width CUDA branch")
                self.dense.check(self.api.ir_branch_stop(stream), "End QMQ precision branch")
            self.dense.check(self.api.ir_start(graph.handle), "Resume QMQ graph capture")
        finally:
            self.width,self.slot = saved
