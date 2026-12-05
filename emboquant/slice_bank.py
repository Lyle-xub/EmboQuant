"""Bounded row streaming into one progressive bank, including fused projections."""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from ._ops import check, lib, ptr, stream
from .config import SliceLayerConfig

_DEFAULT_CONFIG = SliceLayerConfig()
_CODES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


@dataclass(frozen=True)
class SingleSliceBank:
    n: int
    k: int
    planes: torch.Tensor
    scales: torch.Tensor
    neg_sz: torch.Tensor
    palette: torch.Tensor
    plane_rows: int = 0
    hadamard_block: int = 0

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.planes, self.scales, self.neg_sz, self.palette))

    def output_rows(self, start: int, stop: int) -> "SingleSliceBank":
        if start < 0 or stop <= start or stop > self.n or start % 8 != 0:
            raise ValueError(f"invalid 8-row aligned output slice [{start}, {stop}) for n={self.n}")
        if start == 0 and stop == self.n:
            return self
        total_rows = self.plane_rows or self.n
        tile_start = start // 8
        tile_stop = (stop + 7) // 8
        meta_stop = tile_stop * 8
        return SingleSliceBank(
            stop - start,
            self.k,
            self.planes[:, tile_start:tile_stop],
            self.scales[start:meta_stop],
            self.neg_sz[start:meta_stop],
            self.palette[start:meta_stop],
            plane_rows=total_rows,
            hadamard_block=self.hadamard_block,
        )


def bank_bytes(n, k):
    return ((n + 7) // 8) * 8 * ((k + 127) // 128) * 135


def _weight_chunks(sources, shapes, rows, dtype, interleave):
    if not interleave:
        offset = 0
        for source, shape in zip(sources, shapes, strict=True):
            for start in range(0, shape[0], rows):
                yield offset + start, source[start:min(start + rows, shape[0])].to(dtype=dtype)
            offset += shape[0]
        return
    if len(shapes) != 2 or shapes[0] != shapes[1] or shapes[0][0] % 128:
        raise ValueError("gate/up interleave requires two equal projections with H divisible by 128")
    # Assemble bounded host chunks in physical order. The CUDA packer writes
    # immediately to the final bank even when the staging budget is < 64 rows.
    n, k = 2 * shapes[0][0], shapes[0][1]
    staging = torch.empty((rows, k), dtype=dtype)
    for first in range(0, n, rows):
        count = min(rows, n - first)
        pos = 0
        while pos < count:
            physical = first + pos
            stripe, subrow = divmod(physical, 64)
            take = min(64 - subrow, count - pos)
            index = stripe // 2 * 64 + subrow
            staging[pos:pos + take].copy_(sources[stripe % 2][index:index + take])
            pos += take
        yield first, staging[:count]


def _encode(sources, *, device, config, interleave=False):
    """Sources can be safetensors slice handles on different checkpoint shards."""
    if not sources or torch.device(device).type != "cuda":
        raise ValueError("supply at least one source and a CUDA device")
    shapes = [s.shape if isinstance(s, torch.Tensor) else s.get_shape() for s in sources]
    if any(len(shape) != 2 or min(shape) < 1 for shape in shapes):
        raise ValueError("expected nonempty projection matrices [N,K]")
    k = shapes[0][1]
    if any(shape[1] != k for shape in shapes):
        raise ValueError("all fused projections must share input width K")
    hb = getattr(config, "hadamard_block", 0)
    if hb and k % hb != 0:
        raise ValueError(f"hadamard_block={hb} must divide K={k}")
    dtypes = [s[:0].dtype for s in sources]
    if any(dtype not in _CODES for dtype in dtypes):
        raise ValueError("weights must be FP32, BF16 or FP16")
    dtype = dtypes[0] if len(set(dtypes)) == 1 else torch.float32
    n = sum(shape[0] for shape in shapes)
    groups, tiles = (k + 127) // 128, (n + 7) // 8
    with torch.cuda.device(device):
        device = torch.device("cuda", torch.cuda.current_device())
        dims = (tiles * 8, groups)
        planes = torch.empty((4, tiles, groups, 256), device=device, dtype=torch.uint8)
        scales = torch.empty(dims, device=device, dtype=torch.float16)
        offsets = torch.empty_like(scales)
        palette = torch.empty((*dims, 3), device=device, dtype=torch.uint8)
        # Limit the staging allocation both absolutely and relative to the layer.
        # Small irregular matrices may grow after mandatory 8N/128K padding.
        bytes_per_row = k * dtype.itemsize
        if bytes_per_row > config.max_staging_bytes:
            raise ValueError("one weight row exceeds max_staging_bytes")
        stage_budget = min(
            config.max_staging_bytes, max(bytes_per_row, (2 * n * k - bank_bytes(n, k)) // 2)
        )
        rows = min(config.chunk_rows, n, max(1, stage_budget // bytes_per_row))
        stage = torch.empty((rows, k), device=device, dtype=dtype)
        status = torch.zeros((), device=device, dtype=torch.int32)
        library = lib()
        clip = config.weight_clip_ratio
        default_clip = 0.9820137619972229
        if hb:
            if not hasattr(library, "ms_pack_transformed"):
                raise RuntimeError("rebuild the Thor library to use block Hadamard slice packing")
            pack, clip_args = library.ms_pack_transformed, (default_clip if clip is None else clip, hb)
        elif clip is None:
            pack, clip_args = library.ms_pack, ()
        else:
            if not hasattr(library, "ms_pack_with_clip"):
                raise RuntimeError("rebuild the Thor library to use a custom slice weight clip ratio")
            pack, clip_args = library.ms_pack_with_clip, (clip,)
        for first, chunk in _weight_chunks(sources, shapes, rows, dtype, interleave):
            count = len(chunk)
            stage[:count].copy_(chunk)
            check(pack(ptr(stage), ptr(planes), ptr(scales), ptr(offsets), ptr(palette), ptr(status),
                       n, k, first, count, _CODES[dtype], *clip_args, stream(device)))
        flags = status.item()
        if flags & 1:
            raise ValueError("weights must be finite")
        if flags & 2:
            raise ValueError("QG128 affine offset exceeds the finite FP16 storage range")
    return SingleSliceBank(n, k, planes, scales, offsets, palette, hadamard_block=hb)


def pack_weights(weights, *, device="cuda", config=_DEFAULT_CONFIG, interleave_gate_up=False):
    weights = tuple(weights)
    if any(w.device.type != "cpu" for w in weights):
        raise ValueError("pass CPU weight matrices")
    return _encode(weights, device=device, config=config, interleave=interleave_gate_up)


def pack_weight(weight, *, device="cuda", config=_DEFAULT_CONFIG):
    return pack_weights((weight,), device=device, config=config)


def resolve_weight_file(path, key):
    """Resolve a safetensors reference in a single-file or indexed checkpoint."""
    path = Path(path)
    if path.is_file() and path.suffix == ".safetensors":
        return path
    if path.is_dir():
        indexes = list(path.glob("*.safetensors.index.json"))
        if not indexes:
            files = list(path.glob("*.safetensors"))
            if len(files) == 1:
                return files[0]
            raise ValueError(f"{path} requires a shard index or an explicit safetensors filename")
        if len(indexes) != 1:
            raise ValueError(f"multiple shard indexes in {path}")
        path = indexes[0]
    if path.name.endswith(".safetensors.index.json"):
        shard = (path.parent / json.loads(path.read_text())["weight_map"][key]).resolve()
        if not shard.is_relative_to(path.parent.resolve()):
            raise ValueError("shard path escapes checkpoint directory")
        return shard
    raise FileNotFoundError(f"cannot resolve safetensors weight {key} in {path}")


def load_fused_weights(references, *, device="cuda", config=_DEFAULT_CONFIG, interleave_gate_up=False):
    """Encode an ordered sequence of (safetensors file, key) directly into one bank."""
    from safetensors import safe_open

    with ExitStack() as stack:
        shards, sources = {}, []
        for path, key in references:
            path = str(resolve_weight_file(path, key))
            if path not in shards:
                shards[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            sources.append(shards[path].get_slice(key))
        return _encode(sources, device=device, config=config, interleave=interleave_gate_up)


def load_weight(path, key, *, device="cuda", config=_DEFAULT_CONFIG):
    return load_fused_weights(((path, key),), device=device, config=config)


def __getattr__(name):
    if name in ("EmboQuantCheckpoint", "audit_slice_banks"):
        from . import checkpoint

        return getattr(checkpoint, name)
    raise AttributeError(name)
