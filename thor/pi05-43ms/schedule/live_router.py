"""Capture complete CUDA graph switches with a fixed one-to-one depth mapping."""
from collections import Counter
import ctypes as ct
import re

from native_router import NativeRouter, P, I, WIDTHS


STAGE_START = {"vision": 0, "prefix": 27, "action": 45}
SLOT_COUNT = 55
VLM_SLOTS = range(45)
MARKER = re.compile(r"record_route\s*<\s*(\d+)\s*,\s*(\d+)\s*>")
MANGLED_MARKER = re.compile(r"record_routeILi(\d+)ELi(\d+)EE")


class LiveRouter(NativeRouter):
    def __init__(self, run, dense, frontend, weights, known_routes, calibration):
        super().__init__(run,dense,frontend,weights,known_routes,calibration,"full")
        if any(tuple(allowed) != WIDTHS for allowed in self.allowed.values()):
            raise ValueError("A routed slot is missing a CUDA graph branch")
        self.marker_library = ct.CDLL(str(run / "build/liblive_route.so"))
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


def slot_identity(slot):
    if slot < 27:
        return "vision",slot
    if slot < 45:
        return "prefix",slot-27
    return "action",slot-45


def kernel_class(name):
    if "float_e2m1" in name:
        return "nvfp4_gemm"
    if "action_register_gemm" in name:
        return "packed_a16_gemm"
    if "float_e4m3" in name and "cutlass" in name.lower() and "2x1SM" in name:
        return "e4m3_2sm_gemm"
    if any(part in name for part in ("qg128_nk_window","gate_pack_tiled",
                                    "bank_decode_lane_corrections","decode_residual",
                                    "pack_selected_fp4","qg128_to_nvfp4","::pack<")):
        return "weight_transcode"
    return None


def trace_route_intervals(events, passes, known_widths, selected):
    """Join completed device markers to preceding layer compute on all graph streams."""
    kernels = sorted((event for event in events if event.get("cat")=="kernel"),
                     key=lambda event: event["ts"])
    graph_launches = sum(e.get("name")=="cudaGraphLaunch" for e in events)
    if graph_launches != 2*len(passes):
        raise ValueError(f"Expected {2*len(passes)} actual graph launches, saw {graph_launches}")
    start = float("-inf")
    cursor = 0
    audit = []
    for event in kernels:
        marker = MARKER.search(event["name"]) or MANGLED_MARKER.search(event["name"])
        if not marker:
            continue
        slot,width = map(int,marker.groups())
        replay, expected_slot = divmod(len(audit),SLOT_COUNT)
        if replay >= len(passes) or slot != expected_slot or width != passes[replay]["executed"][slot]:
            raise ValueError(("CUPTI branch order or depth",replay,slot,width,expected_slot))
        stage,layer = slot_identity(slot)
        counts = Counter()
        interval = event["ts"]
        while cursor < len(kernels) and kernels[cursor]["ts"] < interval:
            match = kernels[cursor]
            if match["ts"] >= start and kernel_class(match["name"]):
                counts[match["name"]] += 1
            cursor += 1
        classes = Counter()
        for name, count in counts.items():
            classes[kernel_class(name)] += count
        use_nvfp4 = bool(selected(stage,layer,width))
        expected_native_count = 2 if use_nvfp4 else 0
        if classes["nvfp4_gemm"] != expected_native_count or not (
            classes["e4m3_2sm_gemm"] or classes["nvfp4_gemm"] or classes["packed_a16_gemm"]
        ):
            raise ValueError(("Actual branch kernel mismatch",replay,stage,layer,width,dict(classes)))
        if not use_nvfp4 and stage != "action" and not classes["e4m3_2sm_gemm"]:
            raise ValueError(("Missing same-depth E4M3 fallback kernel",stage,layer,width))
        audit.append(dict(replay=replay,query=passes[replay]["query"],slot=slot,stage=stage,layer=layer,
                          requested_width=passes[replay]["picked"][slot],executed_width=width,
                          previously_unseen=width not in known_widths[slot],kernels=dict(counts),
                          kernel_classes=dict(classes),
                          backend="native_nvfp4" if use_nvfp4 else "packed_a16" if stage=="action" else "e4m3_fp8",
                          precision_changed=use_nvfp4))
        start = event["ts"] + event["dur"]
    if len(audit) != len(passes)*SLOT_COUNT:
        raise ValueError(f"Only {len(audit)} executed CUDA branch markers observed")
    return audit
