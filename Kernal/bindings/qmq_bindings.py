"""Compile the checked-in QMQ Python extensions against the selected native libraries."""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).resolve().parent
PI05_LIBRARIES = (
    "libaction_cast.so", "libaction_io.so", "libbank_fast.so", "libcompact_gate_scalar.so",
    "libdense_2sm.so", "libgemm_window.so", "liblive_route.so", "libpack_nk_window.so",
    "libprefix_qg128_nvfp4_palette.so", "librouter_fp16.so", "libsingle_bank.so",
    "libthor_action_register.so", "libthor_gate_pack_tiled.so", "libthor_pack_e4m3.so",
    "libthor_skinny_a16.so", "libvisual_tail.so", "libvisual_up.so", "prefix-cache.so",
)


@lru_cache(maxsize=None)
def extension(module, source, libraries, defines=()):
    """Link the exact libraries selected for a run and import the resulting module once."""
    compiler = shlex.split(os.environ.get("QMQ_CXX") or os.environ.get("CXX") or "c++")
    with TemporaryDirectory(prefix="qmq-binding-") as directory:
        target = Path(directory) / (module + sysconfig.get_config_var("EXT_SUFFIX"))
        include = sysconfig.get_path("include")
        link_dirs = dict.fromkeys(str(Path(path).parent) for path in libraries if Path(path).is_absolute())
        command = [*compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-I", include,
                   *(f"-D{name}" for name in defines), str(SOURCE / source),
                   *libraries, *(f"-Wl,-rpath,{directory}" for directory in link_dirs), "-o", str(target)]
        subprocess.run(command, check=True)
        spec = importlib.util.spec_from_file_location(module, target)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        return native


def sm120(*, nvfp4=None, fp8=None, prefill=False):
    selected = [(str(Path(path).resolve(strict=True)), define) for path, define in (
        (nvfp4, "QMQ_SM120_NVFP4"), (fp8, "QMQ_SM120_FP8")
    ) if path is not None]
    if not selected:
        raise ValueError("Select at least one SM120 consumer library")
    libraries, defines = zip(*selected)
    return extension("_qmq_sm120", "sm120_consumers.cpp", libraries,
                     (*defines, "QMQ_SM120_PREFILL") if prefill else defines)


def pi05(directory, *, palette=True):
    if not palette:
        names = tuple(name.replace("_nvfp4_palette.so", "_nvfp4.so") for name in PI05_LIBRARIES)
    else:
        names = PI05_LIBRARIES
    root = Path(directory).resolve(strict=True)
    return extension("_qmq_pi05", "pi05.cpp", tuple(str(root / name) for name in names))


def router(library, features=("preferred", "device_tail", "depth", "timer")):
    path = str(Path(library).resolve(strict=True))
    defines = tuple(f"QMQ_ROUTER_{feature.upper()}" for feature in features)
    return extension("_qmq_router", "router.cpp", (path,), defines)
