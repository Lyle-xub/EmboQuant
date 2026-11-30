"""The measured publisher-native and fixed FP8 reference recipe."""

from pathlib import Path

import numpy as np

from accelerated import AcceleratedCogACTLiberoPolicy
from fp8_linear import FP8LlamaProjectionBank
from libero_policy import load_policy, validate_session_checkpoint


def load_subject(args):
    if args.model != "libero":
        raise ValueError("The reference launcher is for the pinned CogACT-LIBERO release")
    return load_policy(Path(__file__).with_name("libero-profile.json"))


def build(base, variant):
    if variant != "fp8-all-bf16":
        raise ValueError("Expected the archived full-token fixed reference recipe")
    bank = FP8LlamaProjectionBank(base.model.vlm.llm_backbone.llm.model, scope="all", mode="fp8", scaling="tensor")
    return AcceleratedCogACTLiberoPolicy(base, compile_dit=True, action_dtype="bfloat16", ddim_steps=10,
                                         prefill_context=bank.installed), bank


def load_session(spec):
    validate_session_checkpoint(spec["checkpoint"])
    engine, _ = build(load_policy(), "fp8-all-bf16")
    return engine


def measures(reference, actual):
    expected = np.asarray(reference, np.float64)
    result = np.asarray(actual, np.float64)
    if expected.shape != result.shape or expected.shape != (16, 7) or not np.isfinite(result).all():
        raise ValueError("Expected finite, paired 16×7 LIBERO actions")
    if not np.isin(result[:, -1], (-1., 1.)).all():
        raise ValueError("Unexpected signed LIBERO gripper")
    delta = np.abs(result[:, :6] - expected[:, :6])
    return dict(pose_mae=float(delta.mean()), pose_max=float(delta.max()), first8_pose_mae=float(delta[:8].mean()),
                first8_gripper_mismatches=int((expected[:8, 6] != result[:8, 6]).sum()))
