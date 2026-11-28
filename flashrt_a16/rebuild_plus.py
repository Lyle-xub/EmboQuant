"""Compile the 32 extra SM120 fragment programs for the original VLA frontends."""

import argparse
import json
from pathlib import Path
import shutil
import sys

from rebuild_fragments import ROOT, SOURCES, executable_sha256, read_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "plus-images")
    args = parser.parse_args()

    base = read_json(SOURCES / "catalog.json")["images"]
    extended = read_json(SOURCES / "catalog-plus-historical.json")["images"]
    extras = set(extended) - set(base)
    specs = {path.stem: read_json(path) for path in sorted((SOURCES / "plus_specs").glob("*.json"))}
    if len(specs) != 32 or {entry["cubin_sha256"] for entry in specs.values()} != extras:
        raise RuntimeError("Frozen compilation specs disagree with the historical fragment-plus catalog")

    import torch

    if sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Compilation needs CUDA-enabled PyTorch on an SM120 GPU under Linux or WSL2")

    sys.path.insert(0, str(ROOT.parent / "humming_sliceaware"))
    from humming.kernel.humming import HummingKernel

    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {}
    for shape, spec in specs.items():
        table = HummingKernel.prepare_kernels(spec["config"], tuning_config=spec["tuning"], device=0)
        program = HummingKernel._id2kernel[table.reshape(4)[2].item()]
        source = Path(program.kernel_filename)
        expected = spec["cubin_sha256"]
        binary = sha256(source)
        executable = executable_sha256(source.read_bytes())
        if binary != expected or executable != extended[expected]["executable_sha256"]:
            raise RuntimeError(f"{shape}: historical CUBIN {expected}, rebuilt CUBIN {binary}")
        shutil.copyfile(source, args.out / f"{binary}.cubin")
        receipt[shape] = {"elf_sha256": binary, "executable_sha256": executable, "identical_elf": True}

    (args.out / "rebuild-plus-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
    )
    print(f"PASS: {len(receipt)} historical fragment-plus CUBIN files rebuilt byte-for-byte.")


if __name__ == "__main__":
    main()
