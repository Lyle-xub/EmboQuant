"""Load one pinned CogACT checkpoint and prepare the matching West bank manifest."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import torch


HERE = Path(__file__).resolve().parent
WEST_BANKS_SHA = "9599dbcd5127754f00d49760e7e0f98c05a2b7fd639eaa329c98b5781b77f3c9"
BASE_SHA = "1d35ec754c5c1ed7ab9ac22c9aba478e7269bab7db5b40df2703b2dc1e1009c0"
LIBERO_SHA = "e8ba4c6d08edc5284727c9650e814e7461265ebdd38fb0a62e1c789fd152c9bd"
PLANES_SHA = "9d3dd3848d5c46b3aa9deca02b0eabe55896fa426f1c5952345b13bbbf37b9df"
LLAMA_LAYER = re.compile(r"vlm\.llm_backbone\.llm\.model\.layers\.\d+\.")


def _file_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _tensor_hash(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(memoryview(raw)).hexdigest()


def _save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def _checkpoint_tensor(state, module_name, kind):
    # The release stores VLM groups separately and the entire DiT under action_model.
    component, key = module_name.removeprefix("vlm.").split(".", 1)
    return state[component][key+"."+kind]


def _checked_weight(state, core, member, kind):
    actual = getattr(core.get_submodule(member), kind).detach()
    checkpoint = _checkpoint_tensor(state, member, kind)
    # The reference loader converts VLM to BF16 and retains the original FP32 DiT.
    expected = checkpoint.to(dtype=actual.dtype, device="cpu")
    if tuple(actual.shape) != tuple(expected.shape) or _tensor_hash(actual) != _tensor_hash(expected):
        raise ValueError(f"Loaded {member}.{kind} differs from its pinned checkpoint after native dtype conversion")
    return actual


@torch.inference_mode()
def _derive_libero_entries(core, entries, checkpoint):
    import planes

    if _file_hash(planes.__file__) != PLANES_SHA:
        raise ValueError("Unexpected MoBiQuant QG128 encoder source")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    result, receipts = [], []
    for old in entries:
        weights = [_checked_weight(state, core, member, "weight") for member in old["members"]]
        if any((core.get_submodule(member).bias is not None) != old["has_bias"] for member in old["members"]):
            raise ValueError(("Bias configuration differs from the archived geometry", old["members"]))
        biases = [_checked_weight(state, core, member, "bias") for member in old["members"]] if old["has_bias"] else []
        weight = torch.cat(weights, dim=0) if len(weights)>1 else weights[0]
        if tuple(weight.shape) != (old["M"], old["K"]):
            raise ValueError(("Effective projection shape differs from the West manifest", old["members"], weight.shape))
        packed = planes.Planes.encode(weight)
        hashes = {name:_tensor_hash(getattr(packed,name)) for name in ("words","scale","zero")}
        result.append(dict(old, canonical_planes_sha256=hashes))
        receipts.append(dict(members=old["members"], effective_weight_sha256=list(map(_tensor_hash,weights)),
                             effective_bias_sha256=list(map(_tensor_hash,biases)), effective_dtype=str(weight.dtype),
                             changed_from_base={name: val!=old["canonical_planes_sha256"][name] for name,val in hashes.items()}))
        del weight, weights, packed
    return result, receipts


def load_checkpoint(model, run_root, out):
    """Return the real model, identity/action metadata and 261 checked projection groups."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    geometry = HERE/"west-banks.json"
    if _file_hash(geometry) != WEST_BANKS_SHA:
        raise ValueError("The archived West bank geometry changed")
    template = json.loads(geometry.read_bytes())
    groups = [r for r in template if not any(LLAMA_LAYER.match(m) for m in r["members"])]
    if len(template) != 389 or len(groups) != 261:
        raise ValueError("Unexpected CogACT projection bank layout")
    if model == "installed-base":
        from cogact import checkpoint_identity, load_policy

        pinned = checkpoint_identity()
        if pinned["sha256"] != BASE_SHA or pinned["repo"] != "CogACT/CogACT-Base":
            raise ValueError("Unexpected Base checkpoint")
        core = load_policy()
        info = dict(model_id=pinned["repo"],revision=pinned["revision"],checkpoint_sha256=pinned["sha256"],
                    checkpoint_path=pinned["path"],unnorm_key="fractal20220817_data",
                    bank_source="Original West canonical QG128 manifest for this Base checkpoint")
    elif model == "libero":
        from libero_policy import load_policy

        policy = load_policy(HERE/"libero-profile.json")
        core = policy.model
        pinned = policy.profile["model"]
        checkpoint = Path(pinned["directory"])/pinned["checkpoint"]
        if pinned["checkpoint_sha256"] != LIBERO_SHA or pinned["id"] != "guanweifan/CogACT-LIBERO":
            raise ValueError("Unexpected LIBERO checkpoint")
        groups, receipts = _derive_libero_entries(core, groups, checkpoint)
        _save(out/"qg128-libero-source-weights.json",receipts)
        info = dict(model_id=pinned["id"],revision=pinned["revision"],checkpoint_sha256=LIBERO_SHA,
                    checkpoint_path=str(checkpoint),unnorm_key=policy.profile["libero"]["action_statistics_keys"]["libero_10"],
                    bank_source="New QG128 planes independently derived from the verified LIBERO model weights")
    else:
        raise ValueError(f"Expected installed-base or libero, got {model}")
    path = out/"qg128-checkpoint-banks.json"
    _save(path,groups)
    info.update(id=info["model_id"], run_root=str(run_root), projection_groups=len(groups), language_groups_excluded=128,
                west_geometry_sha256=_file_hash(geometry), canonical_manifest_sha256=_file_hash(path))
    _save(out/"hybrid-checkpoint.json",info)
    return core, info, path
