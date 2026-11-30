"""Select a typed CogACT operator group from its native library."""

from pathlib import Path

if __package__:
    from .qmq_bindings import extension
else:
    from qmq_bindings import extension


def library(path, family):
    native = str(Path(path).resolve(strict=True))
    return extension("_qmq_cogact", "cogact.cpp", (native,), (f"QMQ_COGACT_{family.upper()}",))
