"""Rebuild historical FlashRT A16 fragment device programs and check their ELF code."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "fragment_sources"
# (model, K, M, bias). The last two are the physical SigLIP tail geometries.
SMOKE_SHAPES = (
    ("pi05", 1024, 8192, False),
    ("pi05", 1152, 4352, True),
    ("pi05", 4352, 1152, True),
)


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_sources():
    manifest = read_json(ROOT / "SOURCE_MANIFEST.json")
    for entry in manifest["files"]:
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Source SHA-256 mismatch for {entry['path']}")
    return manifest


def executable_sha256(blob):
    # This digest matches the historical evidence protocol for CUDA ELF .text data.
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", blob)
    sections = []
    for index in range(header[12]):
        offset = header[6] + index * header[11]
        _, kind, flags, _, start, size, *_ = struct.unpack_from("<IIQQQQIIQQ", blob, offset)
        if kind == 1 and flags & 4 and size:
            sections.append((size, hashlib.sha256(blob[start : start + size]).hexdigest()))
    if not sections:
        raise ValueError("Built ELF has no executable sections")
    return hashlib.sha256(json.dumps(sorted(sections), separators=(",", ":")).encode()).hexdigest()


def get_nvrtc(cuda):
    default = cuda / "lib64" / "libnvrtc.so.12"
    if default.is_file():
        return default
    try:
        package = importlib.util.find_spec("nvidia.cuda_nvrtc")
    except ModuleNotFoundError:
        package = None
    if package is not None:
        for location in package.submodule_search_locations:
            path = Path(location) / "lib" / "libnvrtc.so.12"
            if path.is_file():
                return path
    raise FileNotFoundError("CUDA 12.8 libnvrtc.so.12. Provide its path with --nvrtc.")


def compile_one(work, recorded, headers, cuda, nvrtc, builders, output):
    original = Path(recorded[recorded.index("--input") + 1]).parent
    header_id = next(index for index, path in enumerate(headers) if f"-I{path}" in recorded)
    include = work / "include" / str(header_id)
    if header_id not in builders:
        builder = work / f"nvrtc_compile_{header_id}"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"), "-std=c++17", "-O2", f"-I{cuda / 'include'}",
                f"-I{nvrtc.parent.parent / 'include'}", str(include / "nvrtc_compile.cpp"),
                "-o", str(builder), "-ldl",
            ],
            check=True,
        )
        builders[header_id] = builder
    source = work / "spec" / output.stem
    command = [str(builders[header_id])]
    for argument in recorded[1:]:
        if argument.startswith("-I"):
            command.append(f"-I{include if argument[2:] in headers else cuda / 'include'}")
        else:
            command.append(argument.replace(str(original), str(source)))
    command[command.index("--nvrtc-path") + 1] = str(nvrtc)
    command[command.index("--output") + 1] = str(output)
    subprocess.run(command, check=True)


def rebuild(cuda, nvrtc, output, full, official_images=None):
    catalog_name = "catalog-plus-historical.json" if official_images else "catalog.json"
    reference = read_json(SOURCES / catalog_name)
    recipe = read_json(SOURCES / "compiler-inputs.json")
    raw_recipes = {entry["sha"]: entry["cmd"] for entry in recipe["specs"]}
    catalogs = {
        name: [
            route for route in reference[name]
            if full or (route["model"], route["K"], route["M"], route["bias"]) in SMOKE_SHAPES
        ]
        for name in ("routes", "exact_overrides")
    }
    hashes = sorted({entry["sha256"] for group in catalogs.values() for entry in group})
    output.mkdir(parents=True, exist_ok=False)
    (output / "bin").mkdir()
    builders = {}
    images = {}
    rebuilt_hashes = {}
    receipt = []
    with tempfile.TemporaryDirectory(prefix="flashrt-a16-nvrtc-") as tmp:
        work = Path(tmp)
        with tarfile.open(SOURCES / "compiler-inputs.tar.gz", "r:gz") as archive:
            members = archive.getmembers()
            if any(not (member.isfile() or member.isdir()) for member in members):
                raise RuntimeError("Compiler source archive contains a filesystem link or special file")
            archive.extractall(work, members=members, filter="data")
        for original in hashes:
            image = reference["images"][original]
            name = f"{original}.cubin"
            if original in raw_recipes:
                generated = work / name
                compile_one(work, raw_recipes[original], recipe["headers"], cuda, nvrtc, builders, generated)
                origin = "rebuilt_from_archived_nvrtc_source"
            elif official_images is not None:
                generated = official_images / name
                if sha256(generated) != original:
                    raise RuntimeError(f"Archived official CUBIN SHA-256 differs: {name}")
                origin = "verified_archived_official_binary"
            else:
                raise RuntimeError(f"No archived compiler recipe for {name}")
            executable = executable_sha256(generated.read_bytes())
            if executable != image["executable_sha256"]:
                raise RuntimeError(f"Rebuilt executable SHA-256 differs for {original}: {executable}")
            binary = sha256(generated)
            target = output / "bin" / f"{binary}.cubin"
            target.write_bytes(generated.read_bytes())
            description = dict(image, file=f"bin/{binary}.cubin", historical_sha256=original)
            images[binary] = description
            rebuilt_hashes[original] = binary
            receipt.append({
                "historical_elf_sha256": original,
                "rebuilt_elf_sha256": binary,
                "executable_sha256": executable,
                "identical_elf": binary == original,
                "origin": origin,
            })
    for group in catalogs.values():
        for route in group:
            route["sha256"] = rebuilt_hashes[route["sha256"]]
    for name, content in {
        "catalog.json": dict(catalogs, images=images),
        "rebuild-receipt.json": {"programs": receipt},
    }.items():
        (output / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {len(receipt)} fragment executable SHA-256 matches in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "fragments")
    parser.add_argument("--cuda", type=Path, default=os.environ.get("CUDA_HOME", "/usr/local/cuda-12.8"))
    parser.add_argument("--nvrtc", type=Path, help="Path to CUDA 12.8 libnvrtc.so.12")
    parser.add_argument("--full", action="store_true", help="Build all historical base programs")
    parser.add_argument("--official-images", type=Path, help="Historical fragment-plus/generated CUBIN directory")
    args = parser.parse_args()
    if args.official_images is not None and not args.full:
        parser.error("--official-images requires --full")
    verify_sources()
    rebuild(
        args.cuda.resolve(), (args.nvrtc or get_nvrtc(args.cuda)).resolve(), args.out.resolve(),
        args.full, args.official_images,
    )


if __name__ == "__main__":
    main()
