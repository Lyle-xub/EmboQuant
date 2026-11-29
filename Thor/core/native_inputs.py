"""Load and verify external LIBERO requests for a Thor model."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


NOISE_SHAPES = {"pi05": (10, 32), "groot": (40, 132), "cogact": (16, 7)}
FIELDS = ("front", "wrist", "front224", "wrist224", "state")
CAMERAS = {
    "pi05": ("front224", "wrist224"),
    "groot": ("front", "wrist"),
    "cogact": ("front",),
}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@dataclass(frozen=True)
class Query:
    id: str
    sequence: int
    frame: int
    sequence_start: bool
    seed: int
    instruction: str
    front: np.ndarray | None
    wrist: np.ndarray | None
    front224: np.ndarray | None
    wrist224: np.ndarray | None
    state: np.ndarray
    noise: np.ndarray
    source: dict


def load_queries(manifest_path, model):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive_name = manifest["archive"]
    if Path(archive_name).name != archive_name:
        raise ValueError(f"Archive must be next to the input manifest: {archive_name}")
    archive = manifest_path.with_name(archive_name)
    if file_sha(archive) != manifest["archive_sha256"]:
        raise ValueError(f"Input archive SHA-256 mismatch: {archive}")
    records = manifest["observations"]
    noise_key = "noise_" + model
    metadata = ("sequence", "frame", "instruction", "seed", "sequence_start")
    with np.load(archive, allow_pickle=False) as data:
        expected = manifest["arrays"]
        if set(data.files) != set(expected):
            raise ValueError("Input archive fields differ from the manifest")
        required = {*metadata, *CAMERAS[model], "state", noise_key}
        if missing := required.difference(data.files):
            raise ValueError(f"Missing {model} input fields: {', '.join(sorted(missing))}")
        arrays = dict(data)
        for key, array in arrays.items():
            proof = expected[key]
            if (
                len(array) != len(records)
                or list(array.shape) != proof["shape"]
                or str(array.dtype) != proof["dtype"]
                or array_sha(array) != proof["sha256"]
            ):
                raise ValueError(f"Input archive field differs from its manifest: {key}")
    samples = []
    previous = None
    seen = set()
    for index, row in enumerate(records):
        if any(arrays[key][index].item() != row[key] for key in metadata):
            raise ValueError(f"Input row differs from its manifest: {index}")
        sequence, frame = row["sequence"], row["frame"]
        if row["sequence_start"] != (previous is None or previous[0] != sequence):
            raise ValueError(f"Invalid sequence start: {row}")
        if (sequence, frame) in seen or (previous is not None and (sequence, frame) <= previous):
            raise ValueError(f"Query order is not strictly increasing: {row}")
        seen.add((sequence, frame))
        previous = sequence, frame
        instruction = row["instruction"]
        for key in (*CAMERAS[model], "state", noise_key):
            if array_sha(arrays[key][index]) != row["sha256"][key]:
                raise ValueError(f"Query {index} differs from the manifest for {key}")
        if hashlib.sha256(instruction.encode("utf-8")).hexdigest() != row["sha256"]["instruction_utf8"]:
            raise ValueError(f"Query {index} has a changed instruction")
        fields = {key: arrays[key][index] if key in arrays else None for key in FIELDS}
        noise = arrays[noise_key][index]
        for camera in CAMERAS[model]:
            image = fields[camera]
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Query {index} has invalid HWC RGB data: {camera}")
            if camera.endswith("224") and image.shape != (224, 224, 3):
                raise ValueError(f"Query {index} has incorrect 224px crop shape: {camera}")
        if fields["state"].shape != (8,) or fields["state"].dtype != np.float32 or not np.isfinite(fields["state"]).all():
            raise ValueError(f"Query {index} has an invalid LIBERO state")
        if noise.shape != NOISE_SHAPES[model] or noise.dtype != np.float32 or not np.isfinite(noise).all():
            raise ValueError(f"Query {index} has invalid initial diffusion noise for {model}")
        samples.append(Query(
            id=f"ep{sequence}-f{frame}", sequence=sequence, frame=frame,
            sequence_start=row["sequence_start"], seed=row["seed"], instruction=instruction,
            noise=noise[None], source=row, **fields,
        ))
    if not samples:
        raise ValueError("Input manifest contains no observations")
    return manifest, tuple(samples)
