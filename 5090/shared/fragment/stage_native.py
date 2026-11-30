"""Stage the Fragment overlay for a disposable GR00T or CogACT run."""

import os
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent


def prepare_native(*, model, run, source, env):
    if model not in {"groot", "cogact"}:
        raise ValueError(f"Unexpected NativePort model {model}")
    native = source / "qg128_native_port.py"
    graph = source / "qg128_port_graph.py"
    prefetch = source / "qg128_port_prefetch.py"
    for path in (native, graph, prefetch):
        if not path.is_file() or not path.resolve().is_relative_to(run.resolve()):
            raise ValueError(f"Expected an isolated NativePort source at {path}")

    env["QMQ_FRAGMENT_MODEL"] = model
    env["QMQ_FRAGMENT_RECEIPT"] = str(run / "provenance" / f"{model}-fragment-dispatch.json")
    if env.get("QMQ_STAGE_ONLY") != "1":
        configure_library(run, env)
    for name in ("qmq_native_fragment.py", "qmq_fragment.py"):
        shutil.copyfile(HERE / name, source / name)

def configure_library(run, env):
    if not env.get("QMQ_FRAGMENT_LIBRARY"):
        if not env.get("VLA_NATIVE_RUNTIME"):
            raise ValueError("Set QMQ_FRAGMENT_LIBRARY or VLA_NATIVE_RUNTIME for the Fragment loader")
        env["QMQ_FRAGMENT_LIBRARY"] = str(
            Path(env["VLA_NATIVE_RUNTIME"]) / "matched-platform/FlashRT/flash_rt/libflashrt_fragment_sm120.so"
        )
    if not Path(env["QMQ_FRAGMENT_LIBRARY"]).is_file():
        raise FileNotFoundError(env["QMQ_FRAGMENT_LIBRARY"])
    cuda_home = env.get("VLA_CUDA_HOME") or env.get("CUDA_HOME") or os.environ.get("CUDA_HOME")
    nvcc = env.get("QMQ_NVCC") or (str(Path(cuda_home) / "bin/nvcc") if cuda_home else shutil.which("nvcc"))
    if not nvcc:
        raise ValueError("Set QMQ_NVCC or CUDA_HOME for the Fragment build")
    cxx = env.get("QMQ_CXX") or env.get("QMQ_CUDA_CXX")
    build = run / "fragment-build"
    build.mkdir(exist_ok=True)
    library = build / "libqmq_fragment_ingress.so"
    if not library.is_file():
        cmd = [nvcc, "-O3", "-std=c++17", "-arch=sm_120a", "-shared", "-cudart=shared", "-Xcompiler=-fPIC",
               "--ftz=true", "--prec-div=false", "--prec-sqrt=false"]
        if cxx:
            cmd += ["-ccbin", cxx]
        cmd += [str(HERE / "native_ingress.cu"), "-o", str(library)]
        subprocess.run(cmd, env=env, check=True)
    env["QMQ_FRAGMENT_GLUE"] = str(library)
