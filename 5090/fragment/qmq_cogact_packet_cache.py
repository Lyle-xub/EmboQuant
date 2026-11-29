"""Prepack a bounded set of CogACT's default FP8 prefix weights for replay."""

from functools import wraps
import json
import os
from pathlib import Path

import torch


MIB = 1024 * 1024
ROW8 = 2
PREFIX = ("vlm.llm_backbone.llm.model.layers.", "vlm.vision_backbone.")


def _build(port, original_packet, budget):
    if not port.routed or port.prefetch or port.device_depth:
        raise ValueError("The CogACT FP8 packet cache requires conditional routing without weight prefetch")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FP8 packets must be prepared and checked before CUDA Graph capture")

    candidates = [
        (name, bank, bits)
        for name, (bank, bits) in port.sites.items()
        if name.startswith(PREFIX) and bits in (6, 8) and not bank.use_skinny
    ]
    candidates.sort(key=lambda site: -(site[1].k * site[1].out_features))
    packets = {}
    receipt = []
    remaining = budget
    for name, bank, bits in candidates:
        size = bank.k * bank.out_features
        if size > remaining:
            continue
        bands = bool(bank.bands)
        key = (bank, bits, ROW8, bands)
        if key in packets:
            continue
        stream = torch.cuda.current_stream(bank.words.device).cuda_stream
        stock_weights, stock_scales = port.workspace(stream)[0]
        stock = stock_weights[:size]
        cached = torch.full_like(stock, 0x55)

        # Different initial bytes make the equality check reject short writes.
        stock.fill_(0xAA)
        weights, _ = original_packet(port, bank, bits, ROW8, bands, 1, stream)
        if weights != stock.data_ptr():
            raise RuntimeError("Expected the original native FP8 workspace for packet validation")
        bank.encode_packet(bits, ROW8, bands, cached.data_ptr(), stock_scales.data_ptr(), stream)
        if not torch.equal(cached, stock):
            raise RuntimeError(f"Cached FP8 weight bytes differ at {name} (W{bits})")

        packets[key] = cached
        receipt.append({"site": name, "bits": bits, "k": bank.k, "n": bank.out_features,
                        "bands": bands, "layout": ROW8, "verified_bytes": size})
        remaining -= size

    if not packets:
        raise ValueError("The CogACT FP8 packet budget covered no native VLM projection")
    return packets, {
        "status": "PASS",
        "budget_bytes": budget,
        "resident_bytes": budget - remaining,
        "eligible_packets": len(candidates),
        "packets": receipt,
    }


def install(port_type):
    """Wrap the exact native port, leaving all cache misses on the stock path."""
    mib = int(os.environ.get("QMQ_COGACT_FP8_PACKET_CACHE_MIB", "0"))
    if mib == 0:
        return
    if mib < 0 or os.environ.get("QMQ_FRAGMENT_MODEL") != "cogact":
        raise ValueError("The FP8 packet cache is scoped to CogACT with a nonnegative memory budget")
    freeze = port_type.freeze
    packet = port_type.packet

    @wraps(freeze)
    def freeze_packets(self):
        result = freeze(self)
        if not hasattr(self, "qmq_fp8_packets"):
            self.qmq_fp8_packets, proof = _build(self, packet, mib * MIB)
            if receipt := os.environ.get("QMQ_COGACT_FP8_PACKET_CACHE_RECEIPT"):
                path = Path(receipt)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(proof, indent=2) + "\n")
        return result

    @wraps(packet)
    def cached_packet(self, bank, bits, layout, bands, rows, stream):
        if self.weight_pipeline is None and self.weight_discovery is None:
            if (packets := getattr(self, "qmq_fp8_packets", None)) is not None:
                cached = packets.get((bank, bits, layout, bands))
                if cached is not None:
                    # Row8 consumes no packed scale buffer. The gain is still bank.gains[bits].
                    return cached.data_ptr(), 0
        return packet(self, bank, bits, layout, bands, rows, stream)

    port_type.freeze = freeze_packets
    port_type.packet = cached_packet
