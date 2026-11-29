#!/usr/bin/env python3
"""Restore the original QMQ 5090 paths in a fresh directory.

Supply --assets-from with a full checkout of the pinned QMQ revision to
link its runtime configuration, replay fixtures and compiled libraries.
The original launchers still require their Linux/RTX 5090 model environment.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
from source_layout import QMQ_REVISION, SOURCE_PATHS


BUNDLE = Path(__file__).resolve().parents[1]


def link_assets(base, target):
    """Link the rest of the QMQ tree without replacing restored source files."""
    for source in base.iterdir():
        destination = target / source.name
        if not destination.exists():
            destination.symlink_to(source, target_is_directory=source.is_dir())
        elif destination.is_dir() and source.is_dir():
            link_assets(source, destination)


def update_source_checksums(tree, manifest, prefix):
    """Retain the checksums of external assets and update only bundled sources."""
    rows = []
    for row in (tree / manifest).read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        relative = (Path(prefix) / name).as_posix()
        path = tree / relative
        if relative in SOURCE_PATHS:
            with path.open("rb") as stream:
                expected = hashlib.file_digest(stream, "sha256").hexdigest()
        elif path.suffix == ".md" and not path.exists():
            # The upstream runtime manifest also lists retired documentation.
            continue
        rows.append(f"{expected}  {name}")
    manifest_path = tree / manifest
    manifest_path.unlink()
    manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the 5090 tree")
    parser.add_argument(
        "--assets-from", type=Path, metavar="QMQ_CHECKOUT",
        help=f"Link runtime files from QMQ {QMQ_REVISION[:7]} on a symlink-enabled filesystem",
    )
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")
    output = output.resolve()
    if output.is_relative_to(BUNDLE):
        parser.error("Choose an output directory outside the source bundle")

    assets = None
    if args.assets_from is not None:
        assets = args.assets_from.resolve() / "5090"
        if not (assets / "original/runtime.sha256").is_file():
            parser.error(f"Expected a full QMQ checkout at {assets.parent}")
        if output.is_relative_to(assets):
            parser.error("Choose an output directory outside the checkout's 5090 tree")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qmq-5090-", dir=output.parent) as temporary:
        restored = Path(temporary) / "tree"
        for relative, local in SOURCE_PATHS.items():
            destination = restored / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BUNDLE / local, destination)
        if assets is not None:
            link_assets(assets, restored / "5090")
            update_source_checksums(
                restored, "5090/original/runtime.sha256", "5090/original/runtime",
            )
            update_source_checksums(
                restored, "5090/cogact-libero/dependencies.sha256", "5090",
            )
        if output.exists() or output.is_symlink():
            parser.error(f"Output already exists: {output}")
        restored.rename(output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
