"""Build the adapter's full checkpoint inventory while streaming projection groups."""

from collections.abc import Mapping
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from ..checkpoint import checkpoint_files, routable
from ..config import SliceLayerConfig
from ..residual_slice import FusedKVSliceLinear, FusedQKVSliceLinear, FusedGateUpSliceLinear, ResidualSliceLinear
from ..slice_bank import load_fused_weights, pack_weights


class _Source:
    def __init__(self, path):
        self.files, self.shapes, self.state = {}, {}, {}
        directory = path / "checkpoints"
        archives = [directory / name for name in ("CogACT-Base.pt", "cogact-libero.pt")]
        archive = next((candidate for candidate in archives if candidate.is_file()), None)
        if archive is None:
            candidates = [candidate for candidate in directory.glob("*.pt") if candidate.is_file()]
            if len(candidates) == 1:
                archive = candidates[0]
        if archive is not None:
            state = torch.load(archive, map_location="cpu", weights_only=True, mmap=True)
            self._flatten("", state)
        else:
            for file in checkpoint_files(path):
                with safe_open(str(file), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if key in self.files:
                            raise ValueError(f"duplicate checkpoint key {key}")
                        self.shapes[key] = tuple(f.get_slice(key).get_shape())
                        self.files[key] = file

    def _flatten(self, prefix, node):
        for key, value in node.items():
            name = prefix + key
            if isinstance(value, dict):
                self._flatten(name + ".", value)
            elif isinstance(value, torch.Tensor):
                self.state[name] = value
                self.shapes[name] = tuple(value.shape)
            else:
                raise ValueError(f"invalid checkpoint entry {name}")

    def pack(self, names, **options):
        if self.state:
            return pack_weights((self.state[key] for key in names), **options)
        return load_fused_weights(((self.files[key], key) for key in names), **options)

    def native(self, key):
        if self.state:
            return self.state[key]
        with safe_open(str(self.files[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)


def resolve_hadamard_block(names, in_features: int, spec) -> int:
    """Resolve the block Walsh-Hadamard width (0, 16, 32, or 128) for a projection."""
    if not spec:
        return 0
    if isinstance(spec, bool):
        raise ValueError("tuning.hadamard must be 0/false, an integer block size, or a mapping")
    if isinstance(spec, int):
        block = spec
        include = ("*",)
        exclude = ()
        overrides = {}
    elif isinstance(spec, Mapping):
        block = int(spec.get("block_size", 0))
        include = tuple(spec.get("include", ("*",)))
        exclude = tuple(spec.get("exclude", ()))
        overrides = dict(spec.get("overrides", {}))
    else:
        raise ValueError("tuning.hadamard must be 0/false, an integer block size, or a mapping")

    keys = (names,) if isinstance(names, str) else tuple(names)
    if any(fnmatchcase(name, pat) for name in keys for pat in exclude):
        return 0
    selected = block if any(fnmatchcase(name, pat) for name in keys for pat in include) else 0
    for pat, override_block in overrides.items():
        if any(fnmatchcase(name, pat) for name in keys):
            selected = int(override_block)
    if selected not in (0, 16, 32, 128):
        raise ValueError(f"unsupported Hadamard block size {selected}")
    if selected and (in_features < selected or in_features % selected != 0):
        return 0
    return selected


class AdapterWeights(nn.Module):
    """Owns the checkpoint's banks, bias vectors and nonprojected tensors once."""

    def __init__(self, path, fusion_groups, *, device, chunk_rows, interleave_gate_up=False,
                 preserve_native_dtype=False, weight_clip_ratio=None, hadamard=None):
        super().__init__()
        source = _Source(Path(path))
        self.projections = nn.ModuleDict()
        self.lookup = {}
        self.inventory = source.shapes
        self.logical_banks = {}
        self.native_dtypes = {}

        def pack_opts(names, k):
            hb = resolve_hadamard_block(names, k, hadamard)
            return dict(
                device=device,
                config=SliceLayerConfig(
                    chunk_rows=chunk_rows,
                    weight_clip_ratio=weight_clip_ratio,
                    hadamard_block=hb,
                ),
            )

        keys = source.shapes.keys()
        groups = list(fusion_groups(keys))
        grouped = {k for _, group in groups for k in group}
        groups += [("linear", (k,)) for k in keys if k not in grouped and routable(k, source.shapes[k])]

        def bias_for(names):
            pieces = []
            for name in names:
                bias = name.removesuffix("weight") + "bias"
                pieces.append(source.native(bias) if bias in keys else None)
            if all(p is None for p in pieces):
                return None
            return torch.cat([p.to(torch.bfloat16) if p is not None
                              else torch.zeros(source.shapes[k][0], dtype=torch.bfloat16)
                              for k, p in zip(names, pieces, strict=True)])

        for kind, group in groups:
            if len(set(group)) != len(group) or any(
                k in self.lookup or not routable(k, source.shapes[k]) for k in group
            ):
                raise ValueError(f"invalid checkpoint fusion group {group}")
            owner = f"p{len(self.projections)}"
            if kind in ("qkv", "kv"):
                split = FusedQKVSliceLinear if kind == "qkv" else FusedKVSliceLinear
                widths = [source.shapes[key][0] for key in group]
                k_in = source.shapes[group[0]][1]
                layer = split(source.pack(group, **pack_opts(group, k_in)), widths, bias=bias_for(group))
            elif kind == "linear":
                k_in = source.shapes[group[0]][1]
                layer = ResidualSliceLinear(source.pack(group, **pack_opts(group, k_in)), bias=bias_for(group))
            elif kind in ("geglu", "geglu_tanh", "swiglu"):
                widths = [source.shapes[key][0] for key in group[:2]]
                if widths != [source.shapes[group[2]][1]] * 2:
                    raise ValueError("gate and up widths must both match down.in_features")
                down_k = source.shapes[group[2]][1]
                down_names = (group[0] + "/down", group[2])
                down = ResidualSliceLinear(source.pack(group[2:], **pack_opts(down_names, down_k)), bias=bias_for(group[2:]))
                interleave = (
                    interleave_gate_up
                    and down.hadamard_block in (0, 16)
                    and source.shapes[group[0]] in (
                        (16384, 2048), (11008, 4096), (6144, 2048), (2560, 960), (2048, 720)
                    )
                )
                gate_k = source.shapes[group[0]][1]
                layer = FusedGateUpSliceLinear(
                    source.pack(group[:2], interleave_gate_up=interleave, **pack_opts(group[:2], gate_k)),
                    down, activation=kind, bias=bias_for(group[:2]), interleave_gate_up=interleave)
            else:
                raise ValueError(f"invalid fusion kind {kind}")
            self.projections[owner] = layer
            self.logical_banks[group[0]] = owner
            offset = 0
            for i, k in enumerate(group):
                down = isinstance(layer, FusedGateUpSliceLinear) and i == 2
                n = source.shapes[k][0]
                self.lookup[k] = (owner, "down" if down else "bank", 0 if down else offset, n)
                bias_key = k.removesuffix("weight") + "bias"
                if bias_key in keys:
                    self.lookup[bias_key] = (owner, "down_bias" if down else "bias", 0 if down else offset, n)
                offset += n
        for key in keys:
            if key not in self.lookup:
                value = source.native(key)
                attr = f"v{len(self._buffers)}"
                dtype = torch.bfloat16 if value.is_floating_point() and not preserve_native_dtype else value.dtype
                self.register_buffer(attr, value.to(device=device, dtype=dtype).contiguous())
                self.native_dtypes[attr] = dtype
                self.lookup[key] = (attr, "native", 0, 0)
        self.verify_inventory()

    def cast_native(self, name, dtype):
        owner, kind, _, _ = self.lookup[name]
        if kind != "native":
            raise ValueError(f"{name} must be a native checkpoint tensor")
        setattr(self, owner, getattr(self, owner).to(dtype=dtype))
        self.native_dtypes[owner] = dtype

    def verify_inventory(self):
        if self.lookup.keys() != self.inventory.keys() or set(self._modules) != {"projections"}:
            raise ValueError("adapter checkpoint inventory mismatch")
        if set(self.projections) != set(self.logical_banks.values()) or self.projections._buffers:
            raise ValueError("unexpected projection bank")
        if set(self._buffers) != {owner for owner, kind, _, _ in self.lookup.values() if kind == "native"}:
            raise ValueError("unexpected native checkpoint buffer")
        rows = {}
        for key, shape in self.inventory.items():
            owner, kind, offset, width = self.lookup[key]
            if routable(key, shape) != (kind in ("bank", "down")):
                raise ValueError(f"checkpoint projection ownership differs for {key}")
            if kind in ("bank", "down"):
                proj = self.projections[owner]
                if kind == "down":
                    proj = proj.down
                if shape != (width, proj.in_features):
                    raise ValueError(f"projection dimensions differ for {key}")
                rows.setdefault(proj, []).append((offset, width))
            elif kind == "native":
                value = getattr(self, owner)
                if (value.shape != shape or value.dtype != self.native_dtypes[owner]
                        or not value.is_cuda or not value.is_contiguous()
                        or value.storage_offset() or value.untyped_storage().nbytes() != value.nbytes):
                    raise ValueError(f"invalid native storage for {key}")
        for proj, segments in rows.items():
            end = 0
            for offset, width in sorted(segments):
                if offset != end:
                    raise ValueError("non-contiguous projection row ownership")
                end += width
            if end != proj.out_features:
                raise ValueError("checkpoint inventory does not cover the packed rows")

    def __getitem__(self, name):
        owner, kind, offset, width = self.lookup[name]
        if kind == "native":
            return getattr(self, owner)
        layer = self.projections[owner]
        if kind.startswith("down"):
            layer = layer.down
        if kind.endswith("bias"):
            return layer.bias.narrow(0, offset, width)
        return layer
