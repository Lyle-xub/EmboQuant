"""Graph-safety changes scoped to the original OpenPI PyTorch policy instance."""

from contextlib import ExitStack, contextmanager
import inspect
from textwrap import dedent
from types import MethodType
from unittest.mock import patch


REPLACEMENTS = {
    "embed_prefix": (
        ("torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)",
         "torch.zeros(len(att_masks), dtype=torch.bool, device=pad_masks.device)"),
    ),
    "embed_suffix": (
        ("att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)",
         "att_masks = torch.zeros(len(att_masks), dtype=embs.dtype, device=embs.device)\n"
         "    att_masks[:1 if self.pi05 else 2].fill_(1)"),
    ),
    "sample_actions": (
        ("torch.tensor(dt, dtype=torch.float32, device=device)",
         "torch.full((), dt, dtype=torch.float32, device=device)"),
        ("torch.tensor(1.0, dtype=torch.float32, device=device)",
         "torch.full((), 1.0, dtype=torch.float32, device=device)"),
        ("while time >= -dt / 2:", "for _ in range(num_steps):"),
    ),
}


def graph_method(method, changes):
    """Reuse the installed method and fail if the reviewed source has changed."""
    body = inspect.unwrap(method)
    source = dedent(inspect.getsource(body))
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected source for {body.__name__}: {old}")
        source = source.replace(old, new)
    namespace = {}
    exec(compile(source, inspect.getsourcefile(body), "exec"), body.__globals__, namespace)
    return namespace[body.__name__]


@contextmanager
def enable_openpi_graph(model):
    """Keep the native projector, attention, and Euler equations in the captured call."""
    if not model.pi05:
        raise ValueError("This capture patch is qualified for pi0.5")
    methods = {
        name: graph_method(getattr(model, name), changes)
        for name, changes in REPLACEMENTS.items()
    }
    with ExitStack() as stack:
        for name, function in methods.items():
            stack.enter_context(patch.object(model, name, MethodType(function, model)))
        yield model.sample_actions
