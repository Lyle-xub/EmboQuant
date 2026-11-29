"""Install the optional FP8 packet cache after the Fragment port is staged."""

from pathlib import Path
import shutil


def install_packet_cache(source, run, env):
    env.setdefault("QMQ_COGACT_FP8_PACKET_CACHE_RECEIPT", str(run / "provenance/cogact-fp8-packet-cache.json"))
    module = Path(__file__).with_name("qmq_cogact_packet_cache.py")
    shutil.copyfile(module, source / module.name)
    port = source / "qg128_native_port.py"
    text = port.read_text(encoding="utf-8")
    if text.count("_qmq_install(NativePort, PortBank)") != 1 or "_qmq_packet_install" in text:
        raise ValueError("Expected a single staged CogACT Fragment port installation")
    text += "\nfrom qmq_cogact_packet_cache import install as _qmq_packet_install\n_qmq_packet_install(NativePort)\n"
    compile(text, str(port), "exec")
    port.write_text(text, encoding="utf-8")
