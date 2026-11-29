#!/usr/bin/env python3
"""Assemble a disposable RTX 5090 runtime from the current QMQ source layout."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile

if __package__:
    from .source_layout import SOURCE_PATHS
else:
    from source_layout import SOURCE_PATHS


BUNDLE = Path(__file__).resolve().parents[1]
REPO = BUNDLE.parent
# This is the last release with all 332 runtime manifest entries. Its blobs
# supply frozen inputs, measured runtime libraries and support files.
ASSET_REVISION = "5ba4859e35469c161e6f2f876f2859e7a1693c65"
MANIFESTS = {
    "5090/original/runtime.sha256": "5090/original/runtime",
    "5090/cogact-libero/dependencies.sha256": "5090",
}
REFERENCE_PATHS = (
    *MANIFESTS,
    "5090/original/runtime",
    "5090/cogact-libero/src/libero-profile.json",
    "5090/cogact-libero/src/west-banks.json",
    "5090/evidence/cogact-libero/inputs/frozen-sequences.json",
    "5090/evidence/cogact-libero/inputs/frozen-sequences.npz",
    "5090/fragment/pi05-image-route.json",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return ["git", "-C", str(REPO), *args]


def copy_git_assets(target):
    # A full clone already has these objects. A shallow clone downloads the
    # fixed commit once, without checking it out or switching branches.
    present = subprocess.run(
        git("cat-file", "-e", f"{ASSET_REVISION}^{{tree}}"), capture_output=True
    ).returncode == 0
    if not present:
        subprocess.run(
            git("fetch", "--no-tags", "--depth=1", "origin", ASSET_REVISION), check=True
        )
    with TemporaryFile() as archive:
        subprocess.run(
            git("archive", "--format=tar", ASSET_REVISION, "--", *REFERENCE_PATHS),
            stdout=archive, check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as contents:
            for item in contents:
                if not item.isfile() or item.name in SOURCE_PATHS:
                    continue
                destination = target / item.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with contents.extractfile(item) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)


def copy_external_assets(checkout, target):
    """Accept the same pinned files from an explicitly supplied offline checkout."""
    for relative in REFERENCE_PATHS:
        source = checkout / relative
        if source.is_dir():
            shutil.copytree(source, target / relative, dirs_exist_ok=True)
        else:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)


def verify_manifests(tree):
    """Check frozen files and record the hashes of the current mapped sources."""
    for manifest, prefix in MANIFESTS.items():
        manifest_path = tree / manifest
        rows = []
        for row in manifest_path.read_text(encoding="utf-8").splitlines():
            expected, name = row.split("  ", 1)
            relative = (Path(prefix) / name).as_posix()
            path = tree / relative
            # Removed historical documentation is not a runtime dependency.
            if not path.is_file() and path.suffix == ".md":
                continue
            actual = digest(path)
            if relative not in SOURCE_PATHS and actual != expected:
                raise ValueError(f"Pinned RTX 5090 dependency SHA-256 differs: {relative}")
            rows.append(f"{actual}  {name}")
        manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def restore(output, assets_from=None):
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    output = output.resolve()
    if output.is_relative_to(BUNDLE):
        raise ValueError("Choose an output directory outside the 5090 source tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qmq-5090-", dir=output.parent) as temporary:
        tree = Path(temporary) / "tree"
        if assets_from is None:
            copy_git_assets(tree)
        else:
            copy_external_assets(assets_from.expanduser().resolve(strict=True), tree)
        for relative, local in SOURCE_PATHS.items():
            if not relative.startswith(("5090/original/", "5090/fragment/", "5090/cogact-libero/")):
                continue
            destination = tree / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BUNDLE / local, destination)
        verify_manifests(tree)
        tree.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the runnable 5090 tree")
    parser.add_argument("--assets-from", type=Path, metavar="QMQ_CHECKOUT",
                        help="Offline checkout containing the pinned RTX 5090 runtime files")
    args = parser.parse_args()
    try:
        print(restore(args.output, args.assets_from))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"QMQ: {error}\n")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
