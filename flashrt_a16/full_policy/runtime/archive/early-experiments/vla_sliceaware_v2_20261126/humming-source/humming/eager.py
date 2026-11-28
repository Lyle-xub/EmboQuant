"""Opt-in host binding for the SM120 BF16 MoBiQuant GEMM."""
from functools import lru_cache
import hashlib
from pathlib import Path

import torch
from torch.nn.modules import module as nn_modules

from humming.utils.jit import get_humming_cache_dir


@lru_cache(maxsize=1)
def load_bound_projection():
    from torch.utils.cpp_extension import load

    source = Path(__file__).resolve().parent / "csrc/bound_projection.cpp"
    stamp = hashlib.sha256(source.read_bytes() + torch.__version__.encode()).hexdigest()[:14]
    name = "humming_eager_" + stamp
    build_dir = Path(get_humming_cache_dir()) / "bound_projection" / name
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(name, [str(source)], extra_cflags=["-O3"], with_cuda=True, build_directory=str(build_dir))


class BoundSlice:
    """Keep the prepared width's operands and operator handle together for eager inference."""

    def __init__(self, bank, bits, prepared):
        self.bank = bank
        self.bits = bits
        self.prepared = prepared
        self._refresh()

    def _refresh(self):
        bank = self.bank
        if self.bits not in bank._entries:
            bank.prepare([self.bits])
        self.entry = bank._entries[self.bits]
        table, words = self.entry
        self.context = load_bound_projection().BoundProjection(
            table, words, bank.scale, bank.center, bank.bias, bank.in_features,
            bank.out_features, bank.words.shape[1] * 16, 2048, self.prepared,
        )
        self.call = self.context.run

    def __call__(self, x):
        if (self.bank._forward_pre_hooks or self.bank._forward_hooks or
                nn_modules._global_forward_pre_hooks or nn_modules._global_forward_hooks):
            return self.bank(x, self.bits)
        if self.bank._entries.get(self.bits) is not self.entry:
            self._refresh()
        return self.call(x)
