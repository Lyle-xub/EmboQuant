"""Capture complete CUDA graph switches with a fixed one-to-one depth mapping."""
import ctypes as ct

from native_router import NativeRouter, P, I, WIDTHS


STAGE_START = {"vision": 0, "prefix": 27, "action": 45}
SLOT_COUNT = 55


class LiveRouter(NativeRouter):
    def __init__(self, run, dense, frontend, weights, calibration):
        super().__init__(run,dense,frontend,weights,calibration)
        self.marker_library = ct.CDLL(str(run/"liblive_route.so"))
        self.record = self.marker_library.thor_record_live_route
        self.record.argtypes = [P,I,I,P]
        self.record.restype = I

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
            self.api("ir_stop",graph.handle)
            branches = (P*len(WIDTHS))()
            self.api("ir_activation_mlp_switch",graph.handle,pointer,count,self.network.data_ptr(),
                     self.scales.data_ptr(),self.bias.data_ptr(),slot,self.picked.data_ptr(),
                     None,self.force.data_ptr()+slot*4,branches)
            for width, branch in zip(WIDTHS,branches,strict=True):
                self.api("ir_branch_start",stream,branch)
                execute(width)
                self.dense.check(self.record(self.executed.data_ptr(),slot,width,stream),
                                 "Record actual fixed-width CUDA branch")
                self.api("ir_branch_stop",stream)
            self.api("ir_start",graph.handle)
        finally:
            self.width,self.slot = saved
