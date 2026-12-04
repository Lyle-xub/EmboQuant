"""Layerwise checkpoint storage for adapter construction and full-weight memory audits."""

import json
from collections import defaultdict
from math import prod
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .config import SliceLayerConfig
from .residual_slice import FusedGateUpSliceLinear, ResidualSliceLinear
from .slice_bank import bank_bytes, load_weight


def routable(name, shape):
    # Embedding tables use token lookups. Keep small or padded projections in
    # their native representation if a bank cannot save space.
    return (
        len(shape) == 2
        and name.endswith(".weight")
        and min(shape) >= 128
        and not any(
            tag in name.lower() for tag in ("embed_tokens", "embedding", "pos_embed", "lm_head")
        )
        and bank_bytes(*shape) < prod(shape) * 2
    )


def checkpoint_files(path):
    """Enumerate and verify the exact tensor inventory of an indexed checkpoint."""
    path = Path(path)
    if path.name.endswith(".safetensors.index.json"):
        index = path
    else:
        directory = path if path.is_dir() else path.parent
        indexes = list(directory.glob("*.safetensors.index.json"))
        if len(indexes) > 1:
            raise ValueError(f"multiple checkpoint indexes in {directory}")
        if not indexes:
            files = sorted(directory.glob("*.safetensors")) if path.is_dir() else [path]
            if len(files) != 1 or "-of-" in files[0].name:
                raise ValueError("a sharded full-checkpoint audit requires a safetensors index")
            yield files[0]
            return
        index = indexes[0]
    grouped = defaultdict(set)
    for name, file in json.loads(index.read_text())["weight_map"].items():
        shard = (index.parent / file).resolve()
        if not shard.is_relative_to(index.parent.resolve()):
            raise ValueError("shard path escapes checkpoint directory")
        grouped[shard].add(name)
    if not grouped:
        raise ValueError("empty checkpoint index")
    for shard, keys in grouped.items():
        with safe_open(str(shard), framework="pt", device="cpu") as source:
            if set(source.keys()) != keys:
                raise ValueError(f"tensor inventory differs from index for {shard.name}")
        yield shard


class EmboQuantCheckpoint(nn.Module):
    """Owns each checkpoint tensor once; names survive across file shards."""

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleDict()
        self.index = {}
        self.native_shapes = {}
        self.bias_owners = {}

    def add_shard(self, path, *, device, config, sample=None):
        with safe_open(str(path), framework="pt", device="cpu") as source:
            for name in source.keys():  # noqa: SIM118 -- safe_open is not iterable
                if name in self.index:
                    raise ValueError(f"duplicate checkpoint key {name}")
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                key = f"tensor_{len(self.index)}"
                dtype = view.get_dtype()
                if dtype in ("F32", "F16", "BF16") and routable(name, shape):
                    self.projections[key] = ResidualSliceLinear(
                        load_weight(path, name, device=device, config=config)
                    )
                else:
                    # Non-routed tensors (embedding, convolution, norm, expert
                    # tables and small heads) stay at native inference precision.
                    value = source.get_tensor(name)
                    cast = torch.bfloat16 if value.is_floating_point() else value.dtype
                    self.register_buffer(key, value.to(device=device, dtype=cast))
                    self.native_shapes[key] = (shape, cast)
                self.index[name] = key
                if sample is not None:
                    sample()

    def __getitem__(self, name):
        if name in self.bias_owners:
            return self.projections[self.bias_owners[name]].bias
        key = self.index[name]
        return self.projections[key] if key in self.projections else getattr(self, key)

    @classmethod
    def load(cls, shards, *, device="cuda", config=None, sample=None):
        store = cls()
        if isinstance(shards, (str, Path)):
            shards = checkpoint_files(shards)
        for shard in shards:
            store.add_shard(
                shard, device=device, config=config or SliceLayerConfig(), sample=sample
            )
        if not store.index:
            raise ValueError("checkpoint contains no tensors")
        # Weight and bias may arrive in different shards. Attach the native
        # vector once; both checkpoint names remain addressable.
        for name, key in store.index.items():
            bias_name = name.removesuffix("weight") + "bias"
            if key in store.projections and bias_name in store.index:
                bias_key = store.index[bias_name]
                bias = getattr(store, bias_key)
                if bias.shape != (store.projections[key].out_features,):
                    raise ValueError(f"incompatible bias for {name}")
                store.projections[key].bias = bias
                delattr(store, bias_key)
                del store.native_shapes[bias_key]
                store.bias_owners[bias_name] = key
        return store


def _check_extra_tensors(owner, allowed, weight_shapes=()):
    visited = set()

    def extra(obj):
        if isinstance(obj, torch.Tensor):
            possible_weight = obj.is_floating_point() and tuple(obj.shape) in weight_shapes
            return (obj.is_cuda or possible_weight) and obj.untyped_storage().data_ptr() not in allowed
        if id(obj) in visited:
            return False
        visited.add(id(obj))
        if isinstance(obj, dict):
            return any(extra(v) for v in obj.values())
        if isinstance(obj, (tuple, list, set, frozenset)):
            return any(extra(v) for v in obj)
        if isinstance(obj, nn.Module):
            # Registered child modules are traversed independently by modules().
            return any(extra(v) for v in (*obj.parameters(), *obj.buffers()))
        if hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
            return any(extra(v) for v in vars(obj).values())
        return False

    for name, value in vars(owner).items():
        if name not in ("_parameters", "_buffers", "_modules") and extra(value):
            raise ValueError(f"unregistered device tensor in {name}")


def audit_slice_banks(module):
    """Validate packed bytes, ownership and absence of dense shadow weights."""
    seen, groups, logical = set(), 0, 0
    for layer in module.modules():
        if not isinstance(layer, ResidualSliceLinear):
            continue
        n, k = layer.out_features, layer.in_features
        tiles, kg = (n + 7) // 8, (k + 127) // 128
        meta = (tiles * 8, kg)
        specs = {
            "planes": ((4, tiles, kg, 256), torch.uint8),
            "scales": (meta, torch.float16),
            "neg_sz": (meta, torch.float16),
            "palette": ((*meta, 3), torch.uint8),
        }
        if layer.bias is not None:
            specs["bias"] = ((n,), torch.bfloat16)
        children = {"down"} if isinstance(layer, FusedGateUpSliceLinear) else set()
        if set(layer._modules) != children:
            raise ValueError("unexpected child module attached to a packed projection")
        actual = dict(layer.named_buffers(recurse=False, remove_duplicate=False))
        if actual.keys() != specs.keys() or list(layer.parameters(recurse=False)):
            raise ValueError("projection owns unexpected parameters or buffers")
        for key, (shape, dtype) in specs.items():
            value = actual[key]
            if (
                tuple(value.shape) != shape
                or value.dtype != dtype
                or not value.is_cuda
                or not value.is_contiguous()
            ):
                raise ValueError(f"invalid {key} layout")
            storage = value.untyped_storage()
            if (
                value.storage_offset()
                or storage.nbytes() != value.nbytes
                or storage.data_ptr() in seen
            ):
                raise ValueError(f"unexpected storage ownership for {key}")
            seen.add(storage.data_ptr())

        _check_extra_tensors(layer, seen)
        groups += 1
        logical += bank_bytes(n, k)
    if not groups:
        raise ValueError("no progressive weight banks found")
    if isinstance(module, EmboQuantCheckpoint):
        if any(True for _ in module.parameters()) or module.projections._buffers:
            raise ValueError("unexpected checkpoint parameters or extra projection buffers")
        if set(module._modules) != {"projections"}:
            raise ValueError("unexpected child module attached to the checkpoint store")
        if set(module.projections) | set(module.native_shapes) != {
            v for k, v in module.index.items() if k not in module.bias_owners
        }:
            raise ValueError("checkpoint inventory mismatch")
        native = dict(module.named_buffers(recurse=False))
        if native.keys() != module.native_shapes.keys():
            raise ValueError("unexpected checkpoint buffer")
        for key, (shape, dtype) in module.native_shapes.items():
            tensor = native[key]
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_cuda
                or tensor.storage_offset()
                or tensor.untyped_storage().nbytes() != tensor.nbytes
            ):
                raise ValueError(f"invalid native tensor {key}")
            seen.add(tensor.untyped_storage().data_ptr())
        _check_extra_tensors(module, seen)
        _check_extra_tensors(module.projections, seen)
    # Apply the full store checks even when the store is nested in an adapter.
    # All runtime tensor views must alias a registered buffer in this tree.
    allowed = {t.untyped_storage().data_ptr() for t in module.buffers()}
    weight_shapes = {
        (layer.out_features, layer.in_features) for layer in module.modules()
        if isinstance(layer, ResidualSliceLinear)
    }
    for child in module.modules():
        if hasattr(child, "inventory") and isinstance(child.inventory, dict):
            weight_shapes.update(shape for key, shape in child.inventory.items() if routable(key, shape))
    for child in module.modules():
        if isinstance(child, EmboQuantCheckpoint) and child is not module:
            audit_slice_banks(child)
        if hasattr(child, "verify_inventory"):
            child.verify_inventory()
        if list(child.parameters(recurse=False)):
            raise ValueError("unexpected parameters in inference-only adapter")
        _check_extra_tensors(child, allowed, weight_shapes)
        if any(routable(key, tuple(t.shape))
               for key, t in child.named_buffers(recurse=False)):
            raise ValueError("unexpected dense projection in adapter")
    return {
        "banks": groups,
        "derived_copies": 0,
        "derived_banks": 0,  # Every projection passed the exact storage inventory above.
        "bank_bytes": logical,
        "resident_buffer_bytes": sum(t.nbytes for t in module.buffers()),
    }
