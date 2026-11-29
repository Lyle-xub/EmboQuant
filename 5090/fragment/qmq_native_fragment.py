"""Replace only the low-depth NativePort path used in GR00T and CogACT."""

import ctypes as ct
import atexit
from functools import wraps
import json
import os
from pathlib import Path
from weakref import WeakSet

import torch

from qmq_fragment import FragmentProjection


def install(port_type, bank_type):
    model = os.environ["QMQ_FRAGMENT_MODEL"]
    if model not in {"groot", "cogact"}:
        raise ValueError(f"Unknown NativePort model {model}")

    library = ct.CDLL(os.environ["QMQ_FRAGMENT_GLUE"])
    activate = library.qmq_fragment_activate
    activate.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
    activate.restype = ct.c_int
    make = port_type.make
    join_pair = port_type.join_pair
    launch_into = bank_type.launch_into
    report = bank_type.describe
    report_path = Path(os.environ["QMQ_FRAGMENT_RECEIPT"])
    dispatches = {}

    def record_receipt():
        report_path.parent.mkdir(parents=True, exist_ok=True)
        temp = report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(list(dispatches.values()), indent=2) + "\n", encoding="utf-8")
        temp.replace(report_path)

    def pack(port, bank, name):
        widths = tuple(sorted({2, 4}.intersection(bank.gains)))
        if not widths:
            return
        if not hasattr(port, "qmq_fragment_banks"):
            port.qmq_fragment_banks = WeakSet()
            port.qmq_fragment_scratch = {}
        try:
            bank.qmq_fragment = FragmentProjection(
                bank.words, bank.scale, bank.center, bank.k, model=model, widths=widths, bias=bank.bias,
                scratch=port.qmq_fragment_scratch,
            )
        except ValueError as exc:
            raise ValueError(f"Original Fragment coverage for {model} {name}: {exc}") from exc
        bank.qmq_name = name
        port.qmq_fragment_banks.add(bank)

    @wraps(make)
    def make_fragment(self, name, *args, **kwargs):
        bank = make(self, name, *args, **kwargs)
        pack(self, bank, name)
        return bank

    @wraps(join_pair)
    def join_fragment(self, left, right):
        bank = join_pair(self, left, right)
        if {2, 4}.intersection(bank.gains):
            # GR00T's joined catalog entry keeps Gate and Up in one output.
            pack(self, bank, f"{left.qmq_name}+{right.qmq_name}")
            self.qmq_fragment_banks.discard(left)
            self.qmq_fragment_banks.discard(right)
            del left.qmq_fragment, right.qmq_fragment
        return bank

    def prepare_stream(self, stream):
        for bank in getattr(self, "qmq_fragment_banks", ()):
            bank.qmq_fragment.prepare_capture_stream(stream)

    @wraps(launch_into)
    def launch_fragment(self, x, y, rows, bits, stream, producer=None, consumer=None, fp8_input=None):
        selected = int(bits if self.ctx.active_width is None else self.ctx.active_width)
        if selected > 4:
            return launch_into(self, x, y, rows, bits, stream, producer, consumer, fp8_input)
        if consumer is not None or fp8_input is not None or not y:
            raise ValueError("Unsupported Fragment split consumer or packed-activation boundary")
        fragment = self.qmq_fragment
        if self.ctx.weight_discovery is not None:
            # Keep the logical site so the planner can derive the FP8 sibling branch.
            self.ctx.weight_discovery.append((self, selected, 0, False, rows))
        if producer is not None:
            up, dtype = producer
            bf16 = torch.empty((rows, self.k), device=self.words.device, dtype=torch.bfloat16)
            status = activate(x, up, bf16.data_ptr(), rows * self.k, dtype, stream)
            if status:
                raise RuntimeError(f"Fragment activation ingress CUDA status {status}")
            x = bf16.data_ptr()
        fragment.launch_into(x, y, rows, selected, stream)
        key = self.qmq_name, rows, selected
        if key not in dispatches:
            dispatches[key] = {"site": self.qmq_name, **fragment.describe(rows, selected)}
            # This executes only when a shape/width is first seen, during setup or capture.
            # Registering an exit callback once avoids file I/O during the timed replay.
            if len(dispatches) == 1:
                atexit.register(record_receipt)

    @wraps(report)
    def describe(self, rows, bits):
        if bits <= 4:
            return {**report(self, rows, bits), **self.qmq_fragment.describe(rows, bits)}
        return report(self, rows, bits)

    port_type.make = make_fragment
    port_type.join_pair = join_fragment
    port_type.qmq_prepare_capture_stream = prepare_stream
    bank_type.launch_into = launch_fragment
    bank_type.describe = describe
