"""Offline compiler cache adapted from Humming jit/compiler.py (Apache-2.0).

Compile host-launchable SM110a specializations for tuning and diagnostics.
The release runtime calls the selected kernels in libemboquant_thor.so.
"""

import hashlib
import os
import subprocess
from pathlib import Path

from filelock import FileLock


def compile_shared(source, signature_inputs, include_dirs, cache_root, extra_flags=(), *, compiler="nvcc"):
    """Cache by code, header content, compiler version, includes and compile flags."""
    flags = [
        "-O3",
        "-std=c++17",
        "-arch=sm_110a",
        "--cudart",
        "shared",
        "-Xcompiler=-fPIC",
        "--shared",
        *(f"-I{Path(i).resolve()}" for i in include_dirs),
        *extra_flags,
    ]
    signature = hashlib.sha256()
    signature.update(subprocess.check_output([compiler, "--version"]))
    for s in (*flags, source):
        signature.update(s.encode() + b"\0")
    for p in sorted(map(Path, signature_inputs)):
        signature.update(str(p).encode() + b"\0" + p.read_bytes())
    folder = Path(cache_root).resolve() / signature.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    artifact = folder / "kernel.so"
    with FileLock(str(folder / "compile.lock")):
        if artifact.is_file():
            return artifact
        src = folder / "kernel.cu"
        src.write_text(source)
        tmp = folder / "kernel_tmp.so"
        with (folder / "compiler.log").open("w") as log:
            result = subprocess.run(
                [compiler, *flags, src, "-o", tmp],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=folder,
                check=False,
            )
        if result.returncode:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"nvcc failed. See {folder / 'compiler.log'}")
        os.replace(tmp, artifact)
    return artifact
