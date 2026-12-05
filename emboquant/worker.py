"""Binary transport for a single trusted local EmboQuant worker."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from contextlib import ExitStack
import os
from pathlib import Path
import pickle
import subprocess
import sys
from threading import Lock
import traceback


_METHODS = frozenset({
    "set_prompt", "infer", "predict", "run_query", "set_router", "set_router_context",
    "reset_episode", "route_summary", "audit_slice_banks", "set_unnorm_key",
    "collect_route_histogram", "verify_minimum_route_bits",
})
_READY = b"EMBOQUANT WORKER\n"


@dataclass(frozen=True)
class _Array:
    shape: tuple
    dtype: str
    data: bytes


@dataclass(frozen=True)
class _Record:
    kind: str
    fields: dict


@dataclass(frozen=True)
class _CustomRouter:
    data: bytes


def _pack(value):
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        cpu = value.detach().cpu()
        value = (cpu.float() if cpu.dtype == torch.bfloat16 else cpu).numpy()
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise TypeError("worker arrays must have ordinary NumPy dtypes")
        return _Array(value.shape, value.dtype.str, value.tobytes(order="C"))
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if type(value).__module__ == "emboquant.models.libero_io":
        return _Record(type(value).__name__, _pack({field.name: getattr(value, field.name) for field in fields(value)}))
    if isinstance(value, Mapping):
        return {key: _pack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_pack(item) for item in value)
    if isinstance(value, list):
        return [_pack(item) for item in value]
    return value


def _unpack(value):
    if isinstance(value, _Array):
        import numpy as np

        return np.frombuffer(value.data, dtype=value.dtype).reshape(value.shape).copy()
    if isinstance(value, _Record):
        from .models.libero_io import QueryRecord, QueryResult

        return {"QueryRecord": QueryRecord, "QueryResult": QueryResult}[value.kind](**_unpack(value.fields))
    if isinstance(value, _CustomRouter):
        import cloudpickle

        return cloudpickle.loads(value.data)
    if isinstance(value, dict):
        return {key: _unpack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_unpack(item) for item in value)
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    return value


def _pack_router(router):
    if router is None:
        return router
    if isinstance(router, (str, Path, Mapping)):
        kind = router.get("type") if isinstance(router, Mapping) else router
        module, separator, attr = kind.partition(":") if isinstance(kind, str) else ("", "", "")
        if separator and attr and module.lower() not in ("fixed", "schedule", "__main__"):
            # Only the worker needs the dependencies of an importable factory.
            return dict(router) if isinstance(router, Mapping) else router
        from .router import build_router

        if module == "__main__" and separator:
            router = build_router(router)
        elif isinstance(router, Path) or isinstance(router, str) and (
            router.startswith("schedule:") or router.endswith(".json")
        ) or isinstance(router, Mapping) and "schedule" in router:
            return build_router(router)
        if isinstance(router, str):
            try:
                configured = build_router(router)
            except (ImportError, ValueError):
                return router
            if type(configured).__module__ != "emboquant.router":
                router = configured
            else:
                return router
        else:
            return dict(router)
    try:
        # Importable classes and built-ins transport across Python minor versions.
        pickle.dumps(router, protocol=4)
    except (AttributeError, pickle.PicklingError, TypeError):
        try:
            import cloudpickle
        except ImportError as error:
            raise TypeError("local router functions in WorkerSession require cloudpickle in both environments") from error
        return _CustomRouter(cloudpickle.dumps(router, protocol=4))
    if type(router).__module__ != "emboquant.router" and getattr(router, "__module__", None) == "__main__":
        import cloudpickle

        return _CustomRouter(cloudpickle.dumps(router, protocol=4))
    return router


class WorkerSession:
    """Keep the model loaded in a selected external Python or container."""

    def __init__(self, profile, options, temporary):
        self._temporary = temporary
        self._mutex = Lock()
        self._process = None
        self._resources = ExitStack()
        self._log = Path(temporary.name) / "worker.log"
        script = Path(__file__).with_name("_worker_entry.py")
        try:
            from .launch import ROOT, scoped_environment

            staged = self._resources.enter_context(profile.stage_for_launch())
            options = {**options, "assets": staged, "router": _pack_router(options["router"])}
            env = scoped_environment(Path(temporary.name))
            paths = profile.paths("python_paths")
            python_paths = [str(ROOT), *map(str, paths)]
            if inherited := os.environ.get("PYTHONPATH"):
                python_paths.append(inherited)
            env["PYTHONPATH"] = os.pathsep.join(python_paths)
            if paths:
                env["EMBOQUANT_FA4_DEPS"] = str(paths[0])
            command, environment = profile.python_command(script, env=env)
            with self._log.open("wb") as log:
                self._process = subprocess.Popen(
                    command, cwd=ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                )
            self._send(options)
            while True:
                line = self._process.stdout.readline()
                if not line:
                    raise self._stopped()
                if line.rstrip(b"\r\n").endswith(_READY.rstrip()):
                    break
            if self._receive() != "ready":
                raise self._stopped()
        except BaseException:
            self.close()
            raise

    def _stopped(self):
        diagnostics = self._log.read_text(errors="replace")[-4000:] if self._log.exists() else ""
        return RuntimeError("the EmboQuant worker stopped" + (f"\n{diagnostics.strip()}" if diagnostics else ""))

    def _send(self, value):
        try:
            pickle.dump(_pack(value), self._process.stdin, protocol=4)
            self._process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise self._stopped() from exc

    def _receive(self):
        try:
            success, result = pickle.load(self._process.stdout)
        except (EOFError, pickle.UnpicklingError) as error:
            raise self._stopped() from error
        if not success:
            raise RuntimeError(result)
        return _unpack(result)

    def _call(self, name, *args, **kwargs):
        with self._mutex:
            if self._process is None:
                raise RuntimeError("the EmboQuant model session is closed")
            self._send((name, args, kwargs))
            return self._receive()

    def set_prompt(self, prompt=None, *, aux=None):
        return self._call("set_prompt", prompt, aux=aux)

    def infer(self, observation_or_state, instruction=None, *, aux=None, state=None, initial_noise=None):
        return self._call("infer", observation_or_state, instruction, aux=aux, state=state, initial_noise=initial_noise)

    def predict(self, observation, *, initial_noise=None):
        return self._call("predict", observation, initial_noise=initial_noise)

    def run_query(self, query):
        return self._call("run_query", query)

    def set_router(self, router):
        return self._call("set_router", _pack_router(router))

    def set_router_context(self, context):
        return self._call("set_router_context", context)

    def set_unnorm_key(self, key):
        return self._call("set_unnorm_key", key)

    def reset_episode(self):
        return self._call("reset_episode")

    def route_summary(self):
        return self._call("route_summary")

    @property
    def last_graph_replayed(self):
        return self.route_summary()["graph_replayed"]

    @property
    def capture_count(self):
        return self.route_summary()["capture_count"]

    def collect_route_histogram(self):
        return self._call("collect_route_histogram")

    def verify_minimum_route_bits(self, minimum):
        return self._call("verify_minimum_route_bits", minimum)

    def audit_slice_banks(self):
        return self._call("audit_slice_banks")

    def close(self):
        with self._mutex:
            process, self._process = self._process, None
            try:
                if process is not None:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    finally:
                        process.stdout.close()
            finally:
                try:
                    self._resources.close()
                finally:
                    self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def serve():
    # Redirect both Python and native stdout before any CUDA setup.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as pipe:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        pipe.write(_READY)
        pipe.flush()

        def reply(success, value):
            pickle.dump((success, _pack(value)), pipe, protocol=4)
            pipe.flush()

        def report(error):
            reply(False, f"{type(error).__name__} in the EmboQuant worker: {error}\n{traceback.format_exc()}")

        try:
            from .sdk import load_model

            options = _unpack(pickle.load(sys.stdin.buffer))
            with load_model(**options) as model:
                reply(True, "ready")
                while True:
                    try:
                        name, args, kwargs = pickle.load(sys.stdin.buffer)
                    except EOFError:
                        break
                    try:
                        if name not in _METHODS:
                            raise ValueError(f"unknown worker method {name!r}")
                        reply(True, getattr(model, name)(*_unpack(args), **_unpack(kwargs)))
                    except Exception as error:
                        report(error)
        except (BrokenPipeError, EOFError, KeyboardInterrupt):
            pass
        except Exception as error:
            report(error)
