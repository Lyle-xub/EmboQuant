"""Check the redistributed source closure and real fixtures without CUDA imports."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURE = ROOT / "evidence/cogact-libero/inputs/frozen-sequences.npz"
FIXTURE_SHA = "8b4e487c0b47f2bb853ef155be94abf51b7e9f61d14b9421e01af81aaa767b59"
CHECKPOINT_SHA = "e8ba4c6d08edc5284727c9650e814e7461265ebdd38fb0a62e1c789fd152c9bd"


def sha_file(path):
    value = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_dependencies():
    checked = 0
    for line in (HERE / "dependencies.sha256").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        if sha_file(ROOT / relative) != expected:
            raise ValueError(f"Dependency differs from the recorded SHA256: {relative}")
        checked += 1
    if checked < 20:
        raise ValueError("Incomplete replay dependency inventory")
    source = HERE / "src"
    for path in source.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    geometry = json.loads((source / "west-banks.json").read_text(encoding="utf-8"))
    widths = Counter(tuple(bank["depths"]) for bank in geometry if bank["members"][0].startswith("vlm.projector."))
    if len(geometry) != 389 or widths != {(8,): 3}:
        raise ValueError("The historical bank geometry or the three fixed W8 projectors changed")
    settings = json.loads((source / "libero-profile.json").read_text(encoding="utf-8"))
    if (settings["model"]["checkpoint_sha256"] != CHECKPOINT_SHA or settings["model"]["checkpoint_bytes"] != 30521308170
            or settings["runtime"]["ddim_steps"] != 10 or settings["libero"]["execute_actions"] != 8):
        raise ValueError("Pinned publisher action/model protocol differs")
    return checked


def unpack_array(archive, key, shape, kind, item_bytes):
    with archive.open(key + ".npy") as member:
        header = member.read(8)
        if header[:6] != b"\x93NUMPY" or header[6] not in (1, 2, 3):
            raise ValueError(f"Incorrect NumPy header for {key}")
        fmt = "<H" if header[6] == 1 else "<I"
        length, = struct.unpack(fmt, member.read(struct.calcsize(fmt)))
        info = ast.literal_eval(member.read(length).decode("utf-8"))
        if info != {"descr": kind, "fortran_order": False, "shape": shape}:
            raise ValueError(f"Unexpected dtype/shape/order for {key}: {info}")
        payload = member.read()
    size = item_bytes
    for dimension in shape:
        size *= dimension
    if len(payload) != size:
        raise ValueError(f"The recorded {key} array is truncated")
    stride = size // shape[0]
    return [sha256(payload[i:i+stride]).hexdigest() for i in range(0, size, stride)]


def check_fixture(path):
    source = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha_file(path) != FIXTURE_SHA or source["archive_sha256"] != FIXTURE_SHA:
        raise ValueError("Expected the measured 20-frame frozen input SHA-256")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != {"front.npy", "state.npy", "noise.npy"}:
            raise ValueError("Unexpected physical fixture array inventory")
        front = unpack_array(archive, "front", (20, 256, 256, 3), "|u1", 1)
        state = unpack_array(archive, "state", (20, 8), "<f8", 8)
        noise = unpack_array(archive, "noise", (20, 1, 16, 7), "<f4", 4)
    rows = source["queries"]
    if len(rows) != 20 or len(set(front)) != 20:
        raise ValueError("The fixture must contain twenty distinct real camera frames")
    groups = {}
    for case, row in enumerate(rows):
        if (row["case"] != case or row["raw_front_sha256"] != front[case] or row["state_sha256"] != state[case]
                or row["noise_sha256"] != noise[case]):
            raise ValueError(f"The per-observation RGB, state or noise hash differs at case {case}")
        groups.setdefault(row["sequence"], []).append((row["query_index"], row["action_index"]))
    if len(groups) != 4 or any(q != list(zip(range(5), range(0, 40, 8))) for q in groups.values()):
        raise ValueError("Unexpected four-sequence H8 input order")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURE)
    args = parser.parse_args()
    assets = check_dependencies()
    cases = check_fixture(args.fixtures)
    print(f"CPU smoke passed: {assets} pinned assets, {cases} distinct observed frames, 4 ordered H8 sequences")


if __name__ == "__main__":
    main()
