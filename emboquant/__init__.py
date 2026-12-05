"""Public EmboQuant API. Importing the package does not initialize CUDA."""

from importlib import import_module


_EXPORTS = {
    "assets": ("Assets",),
    "sdk": ("load_model",),
    "models.libero_io": ("QueryRecord",),
    "slice_bank": ("SingleSliceBank", "EmboQuantCheckpoint", "audit_slice_banks",
                   "load_fused_weights", "load_weight", "pack_weight", "pack_weights"),
    "config": ("ComputeConfig", "SliceLayerConfig", "ThorTuningConfig"),
    "router": ("PrecisionRouter", "RMSCrestRouter", "FixedBitRouter", "ScheduleRouter",
               "CallableRouter", "QueryRouter", "RouterContext", "register_router", "get_router", "build_router"),
    "reuse": ("ActionBoundaryReuse", "AlternatingDenoisingReuse", "HierarchicalReuseController",
              "MultimodalPrefixReuse", "VLMDepthReuse"),
    "graph_runtime": ("FusedResidualSliceRuntime", "FlatGraphRunner", "GraphStage", "StaticWorkspaceArena"),
    "residual_slice": ("ResidualSliceLinear", "FusedQKVSliceLinear", "FusedKVSliceLinear",
                       "FusedGateUpSliceLinear"),
    "producer": ("calibrate_thresholds", "prepare_producer", "produce_into"),
    "tuner": ("ShapeKernelTuner",),
    "attention": ("prepare_attention", "resize_normalize_into", "rope_kv_into"),
    "_ops": ("gemm_into", "prepare_gemm"),
}
_MODULES = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = list(_MODULES)


def __getattr__(name):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
