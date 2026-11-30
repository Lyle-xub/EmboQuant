#!/usr/bin/env python3
"""Assemble a replay directory from the current RTX 5090 checkout."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .source_layout import SOURCE_PATHS
else:
    from source_layout import SOURCE_PATHS


BUNDLE = Path(__file__).resolve().parents[1]
ASSETS = BUNDLE / "assets"
ASSET_PATHS = {
    "5090/cogact-libero/src/libero-profile.json": "cogact-libero/libero-profile.json",
    "5090/cogact-libero/src/mlp-weights.npz": "cogact-libero/mlp-weights.npz",
    "5090/cogact-libero/src/router-calibration-exact-v8.json": "cogact-libero/router-calibration-exact-v8.json",
    "5090/cogact-libero/src/west-banks.json": "cogact-libero/west-banks.json",
    "5090/evidence/cogact-libero/inputs/frozen-sequences.json": "cogact-libero/fixtures/frozen-sequences.json",
    "5090/evidence/cogact-libero/inputs/frozen-sequences.npz": "cogact-libero/fixtures/frozen-sequences.npz",
    "5090/fragment/pi05-image-route.json": "fragment/pi05-image-route.json",
}


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def restore(output, assets_from=None):
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    output = output.resolve()
    if output.is_relative_to(BUNDLE):
        raise ValueError("Choose an output directory outside the 5090 source tree")
    assets = Path(assets_from).expanduser().resolve(strict=True) if assets_from is not None else ASSETS
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qmq-5090-", dir=output.parent) as temporary:
        tree = Path(temporary) / "tree"
        bindings = BUNDLE.parent / "Kernal/bindings"
        if bindings.is_dir():
            shutil.copytree(bindings, tree / "Kernal/bindings")
        shutil.copytree(assets / "runtime", tree / "5090/original/runtime")
        for relative, local in ASSET_PATHS.items():
            copy_file(assets / local, tree / relative)
        for relative, local in SOURCE_PATHS.items():
            if relative.startswith(("5090/original/", "5090/fragment/", "5090/cogact-libero/")):
                copy_file(BUNDLE / local, tree / relative)
        tree.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the runnable 5090 tree")
    parser.add_argument("--assets-from", type=Path, metavar="DIRECTORY", help="Alternate local 5090 assets directory")
    args = parser.parse_args()
    try:
        print(restore(args.output, args.assets_from))
    except (OSError, ValueError) as error:
        parser.exit(1, f"QMQ: {error}\n")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
