import torch
from .reference import check_x, check_group, check_matrix, pack_ternary_reference, unpack_ternary_reference
from ._ext import extension
from ._nvrtc import launch
from .config import FusedConfig, config_for_impl

pack_weights = pack_ternary_reference


@torch.no_grad()
def direct_ternary_mm(X, packed, *, impl="direct_naive"):
    check_x(X, packed, cuda=True)
    if impl in ("direct_split","direct_tuned"):
        from .v2 import direct_split,direct_config
        return direct_split(X, packed, **(direct_config(*X.shape) if impl=="direct_tuned" else {}))
    if impl == "direct_tiled":
        N, K = X.shape
        y = torch.empty((N, packed.M), device=X.device, dtype=torch.float32)
        launch("direct_tiled.cu", "direct_tiled", [X, packed.data, packed.alpha, y],
               [N, packed.M, K], ((packed.M + 127) // 128, (N + 3) // 4, 1), device=X.device,
               definitions=(("GROUP", packed.group_size),))
        return y
    if impl != "direct_naive":
        raise ValueError("impl must be direct_naive, direct_tiled, direct_split or direct_tuned")
    native = extension()
    if native is not None:
        return native.direct(X, packed.data, packed.alpha, packed.group_size)
    N, K = X.shape
    y = torch.empty((N, packed.M), device=X.device, dtype=torch.float32)
    launch("direct_ternary.cu", "direct_naive", [X, packed.data, packed.alpha, y],
           [N, packed.M, K, packed.group_size], ((N * packed.M + 127) // 128, 1, 1), device=X.device)
    return y


def dense_weights(packed):
    """Prepare once, outside timing. Scale is applied to output for fair comparison."""
    return unpack_ternary_reference(packed).float().T


@torch.no_grad()
def torch_fp32_gemm(X, dense_W_T, alpha=None):
    y = X @ dense_W_T
    return y if alpha is None else y * alpha


@torch.no_grad()
def build_global_lut(X, group_size=5, *, max_bytes=256 * 1024**2):
    check_group(group_size)
    check_matrix(X, "X", torch.float32)
    if not X.is_cuda or X.requires_grad:
        raise ValueError("build_global_lut requires CUDA X without gradients")
    N, K = X.shape
    G, Q = (K + group_size - 1) // group_size, 3**group_size
    required = G * Q * N * 4
    if required > max_bytes:
        raise ValueError(f"global LUT requires {required} bytes, exceeding max_bytes={max_bytes}")
    native = extension()
    if native is not None:
        return native.build_lut(X, group_size, max_bytes)
    lut = torch.empty((G, Q, N), device=X.device, dtype=torch.float32)
    launch("build_lut.cu", "build_global_lut", [X, lut], [N, K, group_size],
           ((lut.numel() + 127) // 128, 1, 1), device=X.device)
    return lut


@torch.no_grad()
def lookup_global_lut(L, packed):
    packed.validate(values=False)
    if (not L.is_cuda or L.device != packed.device or L.dtype != torch.float32 or
        L.ndim != 3 or L.shape[:2] != (packed.data.shape[0], 3**packed.group_size) or
        L.shape[2] <= 0 or not L.is_contiguous() or L.requires_grad):
        raise ValueError("L must be contiguous CUDA FP32 [G,3**g,N] on packed device without gradients")
    native = extension()
    if native is not None:
        return native.lookup_lut(L, packed.data, packed.alpha, packed.group_size, packed.original_K)
    N = L.shape[2]
    y = torch.empty((N, packed.M), device=L.device, dtype=torch.float32)
    launch("lookup_lut.cu", "lookup_global_lut", [L, packed.data, packed.alpha, y],
           [N, packed.M, packed.data.shape[0], packed.group_size],
           ((y.numel() + 127) // 128, 1, 1), device=L.device)
    return y


@torch.no_grad()
def vec_lut_mm(X, packed, *, impl="fused", config=None, max_lut_bytes=256 * 1024**2):
    check_x(X, packed, cuda=True)
    if impl=="fused_auto_v3":
        from .v3 import previous_auto_impl
        if config is not None:
            raise ValueError("fused_auto_v3 is a frozen default; select an explicit implementation for config")
        impl=previous_auto_impl(X.shape[0],packed.M,X.shape[1],packed.group_size)
    if impl in ("fused","fused_auto"):
        from .v3 import auto_impl
        # Explicit V2 config keeps its historical meaning.
        impl="fused_fast" if config is not None else auto_impl(X.shape[0],packed.M,X.shape[1],packed.group_size)
    if impl == "fused_n128":
        from .v4 import fused_v4,n128_config
        return fused_v4(X,packed,config if config is not None else n128_config(packed.group_size,X.device),
                        max_lut_bytes=max_lut_bytes)
    if impl in ("fused_large","fused_reuse","fused_vector","fused_word"):
        from .v3 import fused_large
        return fused_large(X,packed,config,impl=impl)
    if impl in ("fused_fast", "fused_v2_full", "fused_factorized", "fused_batched", "fused_coalesced", "fused_split"):
        from .v2 import fused_v2
        return fused_v2(X, packed, config, impl=impl)
    if impl == "global_lut":
        if config is not None:
            raise ValueError("config requires an optimized fused implementation")
        return lookup_global_lut(build_global_lut(X, packed.group_size, max_bytes=max_lut_bytes), packed)
    if impl == "fused_v1":
        if config is not None:
            raise ValueError("config requires an optimized fused implementation")
        return fused_transposed(X.T.contiguous(), packed).T.contiguous()
    default_cfg = config_for_impl(impl)  # validate impl even with explicit config
    cfg = config if config is not None else default_cfg
    if not isinstance(cfg, FusedConfig):
        raise TypeError("config must be FusedConfig")
    if cfg.row_major:
        return optimized_raw(X, packed, cfg)
    return optimized_raw(X.T.contiguous(), packed, cfg).T.contiguous()


@torch.no_grad()
def fused_transposed(XT, packed):
    """Kernel-only layout API: XT[K,N] -> YT[M,N]. Copies are the caller's responsibility."""
    check_matrix(XT, "XT", torch.float32)
    packed.validate(values=False)
    if (not XT.is_cuda or XT.device != packed.device or XT.shape[0] != packed.original_K
            or XT.requires_grad):
        raise ValueError("XT must be CUDA [K,N] on packed device without gradients")
    shared = 3**packed.group_size * 32 * 4
    if shared > torch.cuda.get_device_properties(XT.device).shared_memory_per_block:
        raise ValueError("fused_v1 requires more shared memory than this GPU supports")
    native = extension()
    if native is not None:
        return native.fused(XT, packed.data, packed.alpha, packed.group_size)
    K, N = XT.shape
    yt = torch.empty((packed.M, N), device=XT.device, dtype=torch.float32)
    launch("fused_vec_lut.cu", "fused_v1", [XT, packed.data, packed.alpha, yt],
           [N, packed.M, K, packed.group_size], ((packed.M + 15) // 16, (N + 31) // 32, 1),
           device=XT.device, shared=shared)
    return yt


@torch.no_grad()
def optimized_raw(X, packed, config=FusedConfig()):
    """Explicit layout API: config.row_major=False requires [K,N], returns [M,N].

    All P4 specializations use NVRTC, even when P1–P3 have an AOT extension.
    """
    check_matrix(X, "X", torch.float32)
    packed.validate(values=False)
    if not X.is_cuda or X.device != packed.device or X.requires_grad:
        raise ValueError("optimized_raw requires CUDA operands on the same device without gradients")
    cfg = config.validate(packed.group_size, X.device)
    N, K = X.shape if cfg.row_major else (X.shape[1], X.shape[0])
    if K != packed.original_K:
        raise ValueError("input layout K mismatch")
    y = torch.empty((N, packed.M) if cfg.row_major else (packed.M, N), device=X.device, dtype=torch.float32)
    launch("optimized_vec_lut.cu", "fused_optimized", [X, packed.data, packed.alpha, y],
           [N, packed.M, K], ((packed.M + cfg.m_tile - 1) // cfg.m_tile,
                            (N + cfg.n_tile - 1) // cfg.n_tile, 1),
           device=X.device, shared=cfg.shared_bytes(packed.group_size), definitions=cfg.definitions(packed.group_size))
    return y
