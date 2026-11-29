"""Install the checkpoint-verified exact-v8 banks outside fixed Llama FP8."""

import hashlib
import re

import torch

from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear
from language_fp8 import is_replaced_language_bank
from planes import Planes
from qg128_native_port import supported
from qg128_port_graph import WIDTHS


STEPS = (8, 6, 6, 4, 4, 2, 2, 4, 6, 8)
VISION_GROUP = re.compile(r"(vlm\.vision_backbone\.(?:dino|siglip)_featurizer\.blocks\.\d+)\.")


def tensor_float_bytes_sha(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def install_forwards(modules, calls, state, port, default, *, action, vision_fragment):
    cache = {}
    parts = [module.out_features for module in modules]

    def apply(value, index):
        if action:
            bits = STEPS[state.current]
        elif vision_fragment and port.active_width is not None:
            bits = port.active_width
        else:
            bits = default
        target = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else value.dtype
        if len(parts) == 1:
            return calls[bits](value).to(target)
        if not cache or cache["input"] is not value or cache["bits"] != bits or index in cache["used"]:
            cache.update(input=value, bits=bits, used=set(), values=calls[bits](value).to(target).split(parts, dim=-1))
        cache["used"].add(index)
        result = cache["values"][index]
        if len(cache["used"]) == len(parts):
            cache.clear()
        return result

    for index, module in enumerate(modules):
        module.forward = lambda value, j=index: apply(value, j)
        module.weight = torch.nn.Parameter(module.weight.new_empty(0), requires_grad=False)
        if module.bias is not None:
            module.bias = torch.nn.Parameter(module.bias.new_empty(0), requires_grad=False)


def install_non_language(core, state, port, entries):
    if len(entries) != 261 or any(is_replaced_language_bank(entry) for entry in entries):
        raise ValueError("Expected 261 verified West banks outside the 128 grouped Llama projections")
    vision_defaults = {}
    installed = []
    for entry in entries:
        members = entry["members"]
        modules = [core.get_submodule(name) for name in members]
        weight = torch.cat([module.weight.detach() for module in modules])
        bias_presence = {module.bias is not None for module in modules}
        if tuple(weight.shape) != (entry["M"], entry["K"]) or bias_presence != {bool(entry["has_bias"])}:
            raise ValueError(f"Archived CogACT projection geometry changed for {members}")
        bias = torch.cat([module.bias.detach() for module in modules]) if entry["has_bias"] else None
        planes = Planes.encode(weight)
        canonical = {name: tensor_float_bytes_sha(getattr(planes, name)) for name in ("words", "scale", "zero")}
        if canonical != entry["canonical_planes_sha256"]:
            raise ValueError(f"Checkpoint quantization provenance differs for {members}")

        depths = tuple(entry["depths"])
        default = depths[0]
        group = VISION_GROUP.match(members[0])
        action = len(depths) > 1
        if group is not None:
            name = group[1]
            if action or vision_defaults.setdefault(name, default) != default:
                raise ValueError(f"Exact-v8 visual reference width disagrees inside {name}")
        if action and (not members[0].startswith("action_model.") or depths != WIDTHS):
            raise ValueError(f"The archived action bank lacks the four original widths for {members}")

        use_fragment = (not supported(entry["K"], entry["M"])
                        or members[0].startswith("action_model.net.blocks."))
        bank_widths = WIDTHS if group is not None and use_fragment else depths
        if use_fragment:
            bank = PaddedFragmentSliceLinear.from_packed_planes(planes.words, planes.scale, planes.zero, planes.k,
                                                               bias, model="cogact", rows=entry["rows"])
        else:
            # PortBank prepares all four encoded depths when routed. Retain the
            # old default width for its ungated calls and fixed boundaries.
            bank = port.make("+".join(members), planes.words, planes.scale, planes.zero, planes.k, bias, depths,
                             skinny=members[0].startswith("action_model."), bands=False)
        bank.prepare(bank_widths)
        calls = {width: bank.bind(width) for width in bank_widths}
        install_forwards(modules, calls, state, port, default, action=action,
                         vision_fragment=group is not None and use_fragment)
        installed.append(dict(members=members, default_bits=default, canonical_planes_sha256=canonical,
                              routed_widths=list(WIDTHS if group is not None or action else depths),
                              backend=type(bank).__name__, prepared_binding_widths=list(bank_widths)))
    port.hybrid_vision_defaults = vision_defaults
    port.freeze()
    return installed
