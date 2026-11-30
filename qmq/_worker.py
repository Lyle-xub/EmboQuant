"""Private local IPC for a QMQ model process."""

import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qmq._wire import pack, unpack


def serve(spec_path, source):
    # Keep CUDA and launcher diagnostics off the request/response pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        def send(ok, value):
            pickle.dump((ok, pack(value)), reply, protocol=5)
            reply.flush()

        model = None
        try:
            sys.path.insert(0, str(source.parent))
            spec = importlib.util.spec_from_file_location("qmq_session_adapter", source)
            loader = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = loader
            spec.loader.exec_module(loader)
            model = loader.load_session(json.loads(spec_path.read_bytes()))
            send(True, "ready")
            methods = {
                name: getattr(model, name, None) for name in ("set_prompt", "infer", "predict")
            }
            while True:
                try:
                    name, args, kwargs = pickle.load(sys.stdin.buffer)
                except EOFError:
                    break
                try:
                    method = methods.get(name)
                    if not callable(method):
                        raise ValueError(f"This QMQ model does not expose {name}()")
                    send(True, method(*unpack(args), **unpack(kwargs)))
                except Exception as error:
                    traceback.print_exc()
                    send(False, f"{type(error).__name__}: {error}")
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        except Exception as error:
            traceback.print_exc()
            send(False, f"{type(error).__name__}: {error}")
        finally:
            if callable(close := getattr(model, "close", None)):
                close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]).resolve(strict=True))
