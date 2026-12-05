"""Integrity-checked LIBERO queries in the same order as the native action archive."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from ..presets import MODELS, canonical_model


MANIFEST_SHA256 = "18523dbebc411451084105ca0fb71591cdb7da67fd42e6481d23812902711bfc"
NOISE_SHAPES = {"pi05": (10, 32), "groot": (40, 132), "cogact": (16, 7), "smolvla": (50, 32)}
ACTION_SHA256 = {
    "pi05": "97dee290b03bbb621edf83e2b5a71c8a2e7e883100f26c62a630a3d795d21434",
    "groot": "b0f330d0dfd943b867dd4e0a7e989361d44daa3f41384ea96555c78c4bb8badb",
    "cogact": "03f36ec74d51efb5a80720cba591d254d4dbabd7cec37087a2d2e2332972d6c2",
}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class QueryRecord:
    id: str
    sequence: int
    frame: int
    sequence_start: bool
    seed: int
    instruction: str
    front: np.ndarray
    wrist: np.ndarray
    front224: np.ndarray
    wrist224: np.ndarray
    state: np.ndarray
    noise: np.ndarray
    source: dict
    repetition: int = 0
    normalized_state: np.ndarray | None = None
    prepared: dict | None = None
    decode_actions: bool = True


@dataclass(frozen=True)
class QueryResult:
    actions: np.ndarray
    elapsed_ms: float
    vision_language_ms: float
    action_ms: float
    reused: bool
    executed_action: np.ndarray
    stage_inputs_ms: float = 0.0
    postprocess_ms: float = 0.0


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_libero_queries(manifest_path, model):
    """Return all 24 independent inputs, including the leading noise batch dimension."""
    model = MODELS[canonical_model(model)]["adapter"]
    manifest_path = Path(manifest_path)
    if file_sha(manifest_path) != MANIFEST_SHA256:
        raise ValueError("frozen LIBERO manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    rows = manifest["observations"]
    if len(rows) != 8 or manifest["repetitions"] != 3:
        raise ValueError("invalid frozen query count")
    path = manifest_path.with_name(manifest["archive"])
    if file_sha(path) != manifest["archive_sha256"]:
        raise ValueError("LIBERO requests archive SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if set(arrays) != manifest["arrays"].keys():
        raise ValueError("unexpected archive fields")
    for name, a in arrays.items():
        spec = manifest["arrays"][name]
        if (list(a.shape), str(a.dtype), _digest(a)) != (
            spec["shape"], spec["dtype"], spec["sha256"]
        ):
            raise ValueError(f"invalid LIBERO array {name}")
    observations = []
    previous = None
    for i, row in enumerate(rows):
        meta = {k: arrays[k][i].item() for k in ("sequence", "frame", "sequence_start", "seed", "instruction")}
        if any(row[k] != v for k, v in meta.items()):
            raise ValueError(f"unpaired metadata at row {i}")
        key = (row["sequence"], row["frame"])
        if (previous is not None and key <= previous) or row["sequence_start"] != (
            previous is None or key[0] != previous[0]
        ):
            raise ValueError(f"invalid episode order at row {i}")
        previous = key
        for field, sha in row["sha256"].items():
            digest = (hashlib.sha256(row["instruction"].encode()).hexdigest()
                      if field == "instruction_utf8" else _digest(arrays[field][i]))
            if digest != sha:
                raise ValueError(f"invalid {field} at row {i}")
        fields = {k: arrays[k][i] for k in ("front", "wrist", "front224", "wrist224", "state")}
        shape = (1, *NOISE_SHAPES[model])
        noise_key = "noise_" + model
        if model == "smolvla" and noise_key not in arrays:
            noise = np.random.default_rng(meta["seed"]).standard_normal(shape, dtype=np.float32)
        else:
            noise = arrays[noise_key][i:i + 1]
        if noise.shape != shape or not np.isfinite(noise).all():
            raise ValueError(f"invalid {model} noise")
        observations.append(QueryRecord(f"ep{key[0]}-f{key[1]}", **meta, **fields, noise=noise, source=row))
    return tuple(replace(q, repetition=r) for r in range(3) for q in observations)


def load_reference(manifest_path, model, records):
    model = MODELS[canonical_model(model)]["adapter"]
    if model not in ACTION_SHA256:
        raise FileNotFoundError(f"No frozen native action archive is registered for {model}")
    arm = Path(manifest_path).parents[1] / "arms" / model / "A"
    path = arm / "actions.npy"
    if file_sha(path) != ACTION_SHA256[model]:
        raise ValueError(f"{model} native action archive SHA-256 mismatch")
    actions = np.load(path, allow_pickle=False)
    metadata = {k: json.loads((arm / (k + ".json")).read_text())
                for k in ("samples", "status", "config") if (arm / (k + ".json")).is_file()}
    if actions.shape != (24, 10 if model == "pi05" else 16, 7) or not np.isfinite(actions).all():
        raise ValueError("invalid native actions")
    for i, (q, s) in enumerate(zip(records, metadata["samples"], strict=True)):
        if (s["action_index"], s["query"], s["repetition"], s["sequence"], s["frame"]) != (
            i, q.id, q.repetition, q.sequence, q.frame
        ):
            raise ValueError(f"native actions are misaligned at index {i}")
    return actions, metadata


def paired_accuracy(actual, reference):
    """Flatten each action chunk and average the per-query cosine over matching rows."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (actual, reference))
    if a.shape != b.shape or a.ndim != 3 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("expected finite paired [queries, steps, axes] arrays of identical shape")
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    delta = a - b
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.divide((a * b).sum(1), denom, out=np.zeros(len(a)), where=denom > 0)
    return dict(cosine_similarity=float(cos.mean()), mae=float(np.abs(delta).mean()),
                rmse=float(np.sqrt((delta ** 2).mean())), max_abs=float(np.abs(delta).max()),
                rel_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(b), np.finfo(float).tiny)))
