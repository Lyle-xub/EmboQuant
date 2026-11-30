"""Persistent Thor native Eager and TorchInductor/Graph reference sessions."""

from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __package__:
    from .flashrt16 import _inference
else:
    from flashrt16 import _inference


ROOT = Path(__file__).resolve().parents[2]
MODELS = {"pi05": "pi05", "groot": "groot", "groot_n17": "groot", "cogact": "cogact"}
STATE_NAMES = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def prepare_session(profile, model, arm):
    model = MODELS.get(model)
    if model is None or arm not in ("A", "B"):
        raise ValueError("Thor native sessions support π0.5, GR00T and CogACT for A/B")
    script = profile.path("script")
    if not script.is_file():
        raise FileNotFoundError(script)
    if not (script.parent / "native_models.py").is_file():
        raise FileNotFoundError(script.parent / "native_models.py")
    if model == "pi05" and not (script.parent / "native_openpi.py").is_file():
        raise FileNotFoundError(script.parent / "native_openpi.py")
    env = {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "QMQ_AB_NATIVE_SCRIPT": str(script), "QMQ_AB_XUBO_ROOT": str(profile.path("xubo_root")),
        "PYTHONPATH": os.pathsep.join(map(str, (script.parent, *profile.paths("python_paths")))),
    }
    if arm == "B" and model != "pi05":
        graph = profile.path("graph_source")
        if not (graph / "native-graph-fa2-metadata-runtime/runtime.py").is_file():
            raise FileNotFoundError(f"Missing native CUDA Graph runtime under {graph}")
        env["QMQ_AB_GRAPH_SOURCE"] = str(graph)
    return Path(__file__).resolve(), env


def _native_harness():
    source = Path(os.environ["QMQ_AB_NATIVE_SCRIPT"])
    spec = importlib.util.spec_from_file_location("qmq_archived_native_reference", source)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    return harness


def _image(value, label):
    import numpy as np

    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 RGB {label} frame")
    return image


class NativeSession:
    def __init__(self, model, invoke, contexts):
        self.model = model
        self.invoke = invoke
        self.contexts = contexts
        self.prompt = None

    def set_prompt(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Supply a task instruction")
        self.prompt = prompt

    @_inference
    def infer(self, observation, *, initial_noise=None):
        import numpy as np

        if self.contexts is None:
            raise RuntimeError("The native reference session is closed")
        if not isinstance(observation, Mapping):
            raise ValueError("Native references expect a raw observation mapping")
        if self.model == "groot" and "video" in observation:
            image = _image(observation["video"]["image"][0, 0], "front")
            wrist = _image(observation["video"]["wrist_image"][0, 0], "wrist")
            state = np.concatenate([np.asarray(observation["state"][name]).reshape(-1) for name in STATE_NAMES])
            language = observation.get("language")
            prompt = next(iter(language.values()))[0][0] if language else self.prompt
        else:
            image = _image(observation["image"] if "image" in observation else observation["front"], "front")
            wrist = None if self.model == "cogact" else _image(observation["wrist_image"], "wrist")
            state = observation.get("state")
            prompt = observation.get("instruction", self.prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Supply a task instruction")
        if self.model == "groot":
            state = np.asarray(state, dtype=np.float32)
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError("Native GR00T expects the unnormalized eight-coordinate LIBERO state")
        shape = (1, 40, 132) if self.model == "groot" else (1, 16, 7)
        if initial_noise is None:
            noise = np.random.default_rng().standard_normal(shape, dtype=np.float32)
        else:
            noise = np.asarray(initial_noise, dtype=np.float32)
            if noise.shape == shape[1:]:
                noise = noise[None]
            if noise.shape != shape or not np.isfinite(noise).all():
                raise ValueError(f"Expected finite diffusion noise of shape {shape}")
        sample = SimpleNamespace(id="sdk", sequence=0, frame=0, seed=0, front=image, wrist=wrist,
                                 state=state, instruction=prompt, noise=noise)
        result = np.asarray(self.invoke(sample))
        if result.shape != (16, 7) or not np.isfinite(result).all():
            raise ValueError("Native reference returned an invalid 16×7 action")
        return result.copy()

    predict = infer

    def close(self):
        if self.contexts is not None:
            self.contexts.close()
            self.contexts = None
            self.invoke = None


def _pi05_session(root, checkpoint, arm, work):
    from native_openpi import load_pi05

    native = load_pi05(root, checkpoint, [], "native" if arm == "A" else "bf16")
    path = str(ROOT / "5090/pi05/native")
    if path not in sys.path:
        sys.path.insert(0, path)
    from pi05_native import NativeSession as OpenPISession

    return OpenPISession(native.owner, arm, work)


def _cogact_policy(spec, checkpoint, arm):
    import torch

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from Kernal.workspace import Assets

    assets = Assets.load(spec["assets"], model="cogact")
    loader = importlib.import_module("Thor.cogact-82ms.frontend.cogact_model")
    model = loader.load_cogact(checkpoint, assets.path("tokenizer"), assets.path("cogact_source"),
                               assets.path("openvla_source"))
    if arm == "B":
        model.action_model.net.to(dtype=torch.bfloat16)
    path = str(ROOT / "5090/cogact/dependencies")
    if path not in sys.path:
        sys.path.insert(0, path)
    from cogact_base import native_predict
    from PIL import Image

    predict = native_predict(model)

    def query(sample):
        precision = torch.autocast("cuda", dtype=torch.bfloat16) if arm == "B" else nullcontext()
        with precision:
            result, _ = predict(Image.fromarray(sample.front), sample.instruction, unnorm_key="fractal20220817_data",
                                cfg_scale=1.5, use_ddim=True, num_ddim_steps=10,
                                initial_noise=torch.from_numpy(sample.noise))
        return result

    return SimpleNamespace(core=model, owner=model, query=query, protocol={"steps": 10})


@_inference
def load_session(spec):
    import torch

    model, arm = MODELS[spec["config"]], spec["arm"]
    if arm not in ("A", "B") or spec["hardware"] != "thor":
        raise ValueError("Expected Thor native reference A or B")
    if torch.cuda.get_device_capability() != (11, 0):
        raise ValueError("Expected Jetson AGX Thor SM110")
    checkpoint = Path(spec["checkpoint"])
    root = Path(os.environ["QMQ_AB_XUBO_ROOT"])
    work = Path(spec["work_dir"])
    if model == "pi05":
        return _pi05_session(root, checkpoint, arm, work)
    torch.set_num_threads(4)
    if model == "cogact":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        policy = _cogact_policy(spec, checkpoint, arm)
    else:
        from native_models import load_groot

        policy = load_groot(root, checkpoint, [], "native" if arm == "A" else "bf16")
    contexts = ExitStack()
    invoke = policy.query
    if arm == "B":
        harness = _native_harness()
        graph = Path(os.environ["QMQ_AB_GRAPH_SOURCE"])
        compiler = harness.Compiler()
        try:
            graph_invoke, receipts, _ = contexts.enter_context(harness.staged_graph(model, policy, graph, compiler))
        except BaseException:
            contexts.close()
            raise

        def invoke(sample):
            action, replays = graph_invoke(sample)
            if not compiler.graphs or receipts()["capture_count"] == 0 or replays != policy.protocol["steps"]:
                raise RuntimeError("Native B must compile the denoiser and replay every action step")
            return action
    return NativeSession(model, invoke, contexts)
