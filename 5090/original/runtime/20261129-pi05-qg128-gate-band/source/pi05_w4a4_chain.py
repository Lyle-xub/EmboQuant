"""Calibrated consumer ablations for the fixed W4A4 skinny decoder."""

import ctypes as ct
import hashlib
import json

import numpy as np
import torch

from pi05_uniform_w4a4_fused import ATTN_OUT, DOWN, GATE, full


BASELINE = "split-kv"
QKV = "qkv-rope"
O = "o-onload"
GEGLU = "geglu-calibrated"
ALL = "all-three"
ARMS = (BASELINE, QKV, O, GEGLU, ALL)
SCALES = (ATTN_OUT, DOWN)
SEED = 2026112807
DIVISOR = 448.0


class Chain:
    def __init__(self, bank, native):
        self.bank = bank
        self.arm, self.calibrating = BASELINE, False
        self.lib = lib = ct.CDLL(str(native))
        p, i = ct.c_void_p, ct.c_int
        lib.pi05_chain_rope.argtypes = [p]*8 + [i, i, p]
        lib.pi05_chain_geglu.argtypes = [p]*6 + [i, p]
        lib.pi05_chain_residual.argtypes = [p]*5 + [i, i, p]
        lib.pi05_chain_peak.argtypes = [p, p, i, p]
        self.peaks = torch.zeros((len(SCALES), 10, 18), device="cuda", dtype=torch.float32)
        self.scales = None
        self.config = dict(chain_sha256=full.sbq.file_sha(native),
                           chain={arm: [op for op in (QKV, O, GEGLU) if arm in (ALL, op)] for arm in ARMS})

    def enabled(self, option):
        return self.arm in (option, ALL)

    def defer(self, name):
        return ((name == "decoder_attn_qkv_w" and self.enabled(QKV)) or (name == GATE and self.enabled(GEGLU)))

    def offset(self, name, layer):
        step = self.bank.pipe._fp8_current_decoder_step
        if not (0 <= step < 10 and 0 <= layer < 18):
            raise ValueError("Invalid scale site")
        return 4 * (180*SCALES.index(name) + 18*step + layer)

    def observe(self, name, layer, x, count, stream):
        self.bank.call(self.lib.pi05_chain_peak, x, self.peaks.data_ptr()+self.offset(name, layer), count, stream)

    def scale(self, name, layer):
        return self.scales.data_ptr() + self.offset(name, layer)

    def calibrate(self, args, runtime, data, signature):
        archive = args.run / "calibration/calibration.npz"
        proof = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8"))
        if full.sbq.file_sha(archive) != proof["sha256"]:
            raise ValueError("Calibration archive hash differs")
        def digest(pic):
            return hashlib.sha256(pic.tobytes()).hexdigest()

        evaluation = {digest(a) for name in ("front224", "wrist224") for a in data[name]}
        rng = np.random.default_rng(SEED)
        self.calibrating = True
        try:
            with np.load(archive, allow_pickle=False) as frames:
                if int(frames["n"]) != 8 or len(proof["records"]) != 8:
                    raise ValueError("Expected eight independently archived calibration observations")
                for i, record in enumerate(proof["records"]):
                    front, wrist = frames[f"img_{i}"], frames[f"wrist_{i}"]
                    for pic, key in ((front, "img_sha256"), (wrist, "wrist_sha256")):
                        checksum = digest(pic)
                        if checksum in evaluation or checksum != record[key] or pic.shape != (224, 224, 3):
                            raise ValueError("Calibration image is invalid or appears in the evaluation cohort")
                    runtime.feed(front, wrist, rng.standard_normal((10, 32), dtype=np.float32))
                    runtime.body(signature, set())
                    runtime.read()
        finally:
            self.calibrating = False
        if not torch.isfinite(self.peaks).all() or not (self.peaks > 0).all():
            raise ValueError("Missing or nonfinite activation calibration")
        self.scales = (self.peaks / DIVISOR).contiguous()
        self.config.update(calibration_sha256=proof["sha256"], calibration_noise_seed=SEED, calibration_divisor=DIVISOR)
        full.sbq.save(args.out / "calibration-scales.json", dict(**self.config, sources=proof["records"],
                      amax_by_site=dict(zip(SCALES, self.peaks.cpu().tolist(), strict=True)),
                      scale_by_site=dict(zip(SCALES, self.scales.cpu().tolist(), strict=True))))

    def _rope(self, qkv, rope, q, k, v, pos, rows, q_dim, k_dim, v_dim, hd, stream):
        bank = self.bank
        source, m, n, splits, a, scalar, w, _, _ = bank.partial
        if (source, m, n) != (qkv, rows, q_dim+k_dim+v_dim) or scalar or (rows,q_dim,k_dim,v_dim,hd) != (10,2048,256,256,256):
            raise ValueError("QKV partials do not match the RoPE consumer")
        bank.call(self.lib.pi05_chain_rope, bank.parts.data_ptr(), a, w, rope, q, k, v, pos, rows, splits, stream)
        bank.partial = None

    def qkv_split_rope(self, qkv, rope, q, k, v, rows, q_dim, k_dim, v_dim, hd, stream):
        if self.enabled(QKV):
            self._rope(qkv, rope, q, k, v, 0, rows, q_dim, k_dim, v_dim, hd, stream)
        else:
            self.bank.fvk.qkv_split_rope(qkv, rope, q, k, v, rows, q_dim, k_dim, v_dim, hd, stream=stream)

    def qkv_split_rope_devpos(self, qkv, rope, q, k, v, pos, rows, q_dim, k_dim, v_dim, hd, stream):
        if self.enabled(QKV):
            self._rope(qkv, rope, q, k, v, pos, rows, q_dim, k_dim, v_dim, hd, stream)
        else:
            self.bank.fvk.qkv_split_rope_devpos(qkv, rope, q, k, v, pos, rows, q_dim, k_dim, v_dim, hd, stream=stream)
