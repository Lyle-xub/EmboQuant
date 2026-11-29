"""Stage the Fragment overlay for a disposable GR00T or CogACT run."""

import os
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent


def xubo_path(env, expression):
    return subprocess.check_output([
        "bash", "-ec", f'source "$HOME/Code/docs/operations/paths.sh"; printf %s "{expression}"'
    ], text=True, env=env)


def prepare_native(*, campaign, model, run, source, launcher, env):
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
    if not env.get("QMQ_FRAGMENT_LIBRARY"):
        env["QMQ_FRAGMENT_LIBRARY"] = xubo_path(
            env, "$VLA_NATIVE_RUNTIME/matched-platform/FlashRT/flash_rt/libflashrt_fragment_sm120.so"
        )
    if not Path(env["QMQ_FRAGMENT_LIBRARY"]).is_file():
        raise FileNotFoundError(env["QMQ_FRAGMENT_LIBRARY"])
    cuda_home = env.get("VLA_CUDA_HOME") or env.get("CUDA_HOME") or os.environ.get("CUDA_HOME")
    nvcc = str(Path(cuda_home) / "bin/nvcc") if cuda_home else shutil.which("nvcc")
    if not nvcc:
        nvcc = xubo_path(env, "$VLA_CUDA_HOME/bin/nvcc")
    cxx = env.get("QMQ_CUDA_CXX")
    if not cxx and (Path.home() / "Code/docs/operations/paths.sh").is_file():
        cxx = xubo_path(env, "$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++")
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
    for name in ("qmq_native_fragment.py", "qmq_fragment.py"):
        shutil.copyfile(HERE / name, source / name)
    native.write_bytes(native.read_bytes() + b"\nfrom qmq_native_fragment import install as _qmq_install\n_qmq_install(NativePort, PortBank)\n")

    text = graph.read_text(encoding="utf-8")
    signature = "    def capture(self,f):\n"
    if text.count(signature) != 1:
        raise ValueError(f"The archived CUDA Graph capture boundary changed at {graph}")
    graph.write_text(text.replace(signature, signature +
                     "        self.port.qmq_prepare_capture_stream(self.raw)\n"), encoding="utf-8")

    text = prefetch.read_text(encoding="utf-8")
    declaration = "        self.port,self.plan=port,tuple(plan)\n"
    if text.count(declaration) != 1:
        raise ValueError(f"The archived weight prefetch boundary changed at {prefetch}")
    prefetch.write_text(text.replace(declaration, "        self.port = port\n"
        "        self.plan = tuple(item for item in plan\n"
        "                          if item[1] > 4 or not hasattr(item[0], 'qmq_fragment'))\n"), encoding="utf-8")
