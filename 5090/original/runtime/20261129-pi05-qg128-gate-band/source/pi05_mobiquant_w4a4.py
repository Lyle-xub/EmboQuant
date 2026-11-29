"""Benchmark native W4A4 with weights derived from the original MoBiQuant W4 prefix."""

import json
import os
from pathlib import Path
import sys

import torch
from torch.nn.functional import pad

import pi05_w4a4_skinny as paired
from pi05_full_w4a4 import sbq


class MoBiQuantW4Bank(paired.SkinnyBank):
    evidence = []
    archived = {}

    def pack(self, weight, name, layer=None):
        from planes import Planes

        if name == "smoke":
            return super().pack(weight, name, layer)
        k, n = weight.shape
        # Match D2's quantization before adding physical zeros to the vision tail.
        if name == "vision_ffn_up_w":
            weight = weight[:, :4304]
        elif name == "vision_ffn_down_w":
            weight = weight[:4304]
        planes = Planes.encode(weight.T.float().contiguous())
        peers = [(name, 0, planes.n)]
        if name.endswith("_ffn_gate_up_w"):
            peers = [(name.replace("_gate_up_", "_gate_"), 0, planes.n // 2),
                     (name.replace("_gate_up_", "_up_"), planes.n // 2, planes.n)]
        for peer, start, end in peers:
            expected = self.archived.get((peer, layer))
            hashes = {key: sbq.digest(getattr(planes, key)[..., start:end].contiguous().view(torch.uint8).cpu().numpy())
                      for key in ("words", "scale", "zero")} if expected else {}
            if expected and hashes != expected:
                raise ValueError(f"MoBiQuant weight bank differs from D2 at {(peer, layer)}")
            self.evidence.append(dict(name=peer, layer=layer, canonical_d2_match=bool(expected), hashes=hashes))

        return self.pack_planes(planes, name, layer, k, n)

    def pack_planes(self, planes, name, layer, k, n):
        return super().pack(dense_prefix(planes, 4, k, n), name, layer)


def dense_prefix(planes, bits, k, n):
    # Reconstruct the BF16 affine grid from the requested radix-four prefix.
    q, _, _ = planes.unpack(bits)
    scale = planes.scale.T.bfloat16().float()[..., None]
    center = ((2 - planes.zero.T) * planes.scale.T).bfloat16().float()[..., None]
    padded_k = planes.scale.shape[0] * 128
    q = pad(q, (0, padded_k - planes.k)).reshape(planes.n, -1, 128)
    unit = 4.**(1-bits//2)
    dense = torch.addcmul(center, q.float().mul_(unit).sub_(2.-.5*unit), scale).bfloat16()
    dense = dense.flatten(1)[:, :planes.k].T.contiguous()
    return pad(dense, (0, n - planes.n, 0, k - planes.k))


def main():
    sys.path.insert(0, os.environ["PI05_PLANES_ROOT"])
    root, out = map(Path, sys.argv[1:3])
    prior = root.parent / "20261128-pi05-d2-uniform-w2/arms/pi05/paired-v1/installation.json"
    archived = json.loads(prior.read_text())["banks"]
    MoBiQuantW4Bank.archived = {(row["name"], row["layer"]): row["planes_sha256"] for row in archived}
    paired.SkinnyBank = MoBiQuantW4Bank
    paired.main()
    evidence = MoBiQuantW4Bank.evidence
    if {row["name"] for row in evidence if not row["canonical_d2_match"]} != {"vision_patch_embedding_w"}:
        raise ValueError("Every projection other than the newly quantized patch must match D2's planes")
    sbq.save(out / "weight-source-proof.json", evidence)
    config = json.loads((out / "actual-config.json").read_text())
    config["weight_quantization"] = "D2's canonical MoBiQuant W4 prefix, A16 BF16 affine reconstruction, then NVFP4 E2M1 re-encoding at load"
    config["weight_width"] = 4
    config["activation_width"] = 4
    sbq.save(out / "actual-config.json", config)


if __name__ == "__main__":
    main()
