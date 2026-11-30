"""Install the optional FP8 packet cache after the Fragment port is staged."""

from pathlib import Path
import shutil


def install_packet_cache(source, run, env):
    env.setdefault("QMQ_COGACT_FP8_PACKET_CACHE_RECEIPT", str(run / "provenance/cogact-fp8-packet-cache.json"))
    module = Path(__file__).with_name("qmq_cogact_packet_cache.py")
    shutil.copyfile(module, source / module.name)
