"""Select one engine for all device routes at a given shape, before graph capture."""

import json
import math
import os
import statistics
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .model_config import CONFIGS

from .config import (
    COOPERATIVE_NVFP4_ENGINES, STREAM_K_ENGINES,
    ASYNC_REGISTER_ENGINES, ENGINE_IDS, PANEL_RING_ENGINES, PERSISTENT_FLIP_ENGINES,
    REGISTER_NVFP4_ENGINES, SIGLIP_STREAM_ENGINES,
)


@dataclass(frozen=True)
class KernelChoice:
    engine: str
    cta_group: int = 1

    def __post_init__(self):
        if self.engine == "auto" or self.engine not in ENGINE_IDS or self.cta_group not in (1, 2):
            raise ValueError("unsupported progressive engine or CTA group")
        single_cta = (
            "humming_umma", "centered", "quad", "quad_split", "quad_transposed", "quad_transposed_wide",
            "quad_transposed_prefetch", "quad_transposed_shared", "humming_split", "mxf8", "register_stream_e0m3_startup", "register_stream_e0m3_packed_sums",
        )
        single_siglip = self.engine in SIGLIP_STREAM_ENGINES and self.engine != "register_stream_e0m3_early"
        if (self.engine in single_cta or single_siglip) and self.cta_group != 1:
            raise ValueError(f"{self.engine} requires CTA group 1")

        if self.engine in (
            "persistent_register_pair", "persistent_flip_e0m3_single", "persistent_flip_multicast",
            "persistent_flip_split_decode", "persistent_flip_panel_k128",
            "persistent_flip_wide", "persistent_register_cached_x", "persistent_register_depth",
            *STREAM_K_ENGINES, "persistent_down_aligned",
            "persistent_flip_paired208", "register_stream_e0m3_early_deep", "register_stream_e0m3_prime_direct",
            "persistent_flip_streaming", "persistent_flip_rotated", "persistent_register_tma_epilogue",
            "persistent_flip_cached_sfa", "persistent_register_e0m3_k256",
        ) and self.cta_group != 2:
            raise ValueError(f"{self.engine} requires CTA group 2")

    def producer_options(self):
        if self.engine == "register_stream_e0m3_packed_sums":
            return {"fp8": False, "fp4": True, "fp4_sums": True, "fp4_sums_layout": "siglip"}
        if self.engine in ("centered", *REGISTER_NVFP4_ENGINES):
            return {"fp8": False, "fp4": True, "fp4_sums": True}
        if self.engine == "accurate_tc":
            return {"fp8": True, "fp4": False, "fp8_layout": "int8_tc"}
        if self.engine == "mxf8":
            return {"fp8": True, "fp4": False, "fp8_layout": "row", "fp8_sums": True}
        if self.engine in ("accurate", "persistent_i8"):
            return {"fp8": True, "fp4": False, "fp8_layout": "int8_row"}
        if self.engine in ("quad", "quad_split", "quad_transposed", "quad_transposed_wide", "quad_transposed_prefetch", "quad_transposed_shared"):
            return {"fp8": True, "fp4": False, "fp8_layout": "int8_quad"}
        if self.engine in ("humming", "humming_split"):
            return {"fp8": True, "fp4": False, "fp8_layout": "int8"}
        if self.engine == "skinny":
            return {"fp8": True, "fp4": False, "fp8_layout": "mma"}
        return {"fp8": False, "fp4": True}

    def accepts(self, producer):
        if self.engine in ("centered", *REGISTER_NVFP4_ENGINES):
            layout = "siglip" if self.engine == "register_stream_e0m3_packed_sums" else "row"
            return (producer.fp4 is not None and producer.fp4_group_sums is not None
                    and producer.fp4_sums_layout == layout)
        if self.engine == "accurate_tc":
            return producer.fp8_layout == 5 and producer.fp8 is not None
        if self.engine == "mxf8":
            return producer.fp8_layout == 0 and producer.fp8 is not None
        if self.engine in ("accurate", "persistent_i8"):
            return producer.fp8_layout == 3 and producer.fp8 is not None
        if self.engine in ("quad", "quad_split", "quad_transposed", "quad_transposed_wide", "quad_transposed_prefetch", "quad_transposed_shared"):
            return producer.fp8_layout == 4 and producer.fp8_group_sums is not None
        if self.engine in ("humming", "humming_split"):
            return producer.fp8_layout == 2 and producer.fp8_group_sums is not None
        if self.engine == "skinny":
            return producer.fp8 is not None and producer.fp8_layout in (0, 1)
        return producer.fp4 is not None


def supports_transposed(m, n, k):
    return 0 < m <= 64 and n > 0 and n % 16 == 0 and k > 0


def supports_persistent_register(k):
    groups = (k + 127) // 128
    return groups <= 32 and groups % 2 == 0


def supports_paged_e0m3(m, k, group):
    groups = (k + 127) // 128
    return group == 2 and m >= 64 and 32 < groups <= 128 and groups % 2 == 0


def supports_stream_e0m3(m, n, k, cta_group=1):
    if m == 10:
        return cta_group == 1 and n % 8 == 0 and k in (1024, 2048, 4096)
    return k > 0 and ((m >= 64 and k <= 1152) or (m >= 32 and n % 8 == 0))


def supports_persistent_flip(m, n, k, group):
    return n % 8 == 0 and k in (2048, 4096) and m in ((287,) if group == 1 else (149, 287, 512))


def supports_down_projection(m, n, k):
    return ((513 <= m <= 544 and (n, k) == (2048, 16384))
            or (m, n, k) in ((287, 4096, 11008), (149, 2048, 6144), (149, 2048, 8192),
                             (512, 1152, 4304), (256, 1152, 4304), (261, 1024, 4096)))


def supports_quad_prefetch(m, n, k, *, shared):
    groups = (k + 127) // 128
    return n > 0 and n % (64 if shared else 16) == 0 and groups in {
        10: (8, 16, 32), 34: (6, 24), 41: (12, 24, 48), 50: (6, 8, 12, 16),
    }.get(m, ())


def cooperative_choices(m, n, k):
    """Shape restrictions shared by tuning and explicit graph preparation."""
    if n % 8:
        return
    if 512 < m <= 544 and k == 2048:
        yield KernelChoice("persistent_flip_streaming", 2)
        yield KernelChoice("persistent_flip_rotated", 2)
    if m == 287 and k == 4096 and n >= 12288:
        yield KernelChoice("persistent_flip_paired208", 2)
    if n % 128 == 0 and k == 1152 and m in (256, 512):
        for engine in SIGLIP_STREAM_ENGINES:
            yield KernelChoice(engine)
        if m == 256:
            yield KernelChoice("register_stream_e0m3_startup")
        yield KernelChoice("register_stream_e0m3_packed_sums")
        yield KernelChoice("register_stream_e0m3_early", 2)
        yield KernelChoice("register_stream_e0m3_early_deep", 2)
        yield KernelChoice("register_stream_e0m3_prime_direct", 2)
        for engine in ("register_stream_e0m3_panel", "register_stream_e0m3_panel_lookahead"):
            yield KernelChoice(engine, 1 if m == 256 else 2)
    if (m, n, k) == (512, 6144, 2048):
        yield KernelChoice("persistent_flip_cached_sfa", 2)
    if (m, k) == (149, 2048):
        yield KernelChoice("persistent_register_depth", 2)
    if (m, n, k) == (149, 12288, 2048):
        yield KernelChoice("persistent_register_stream_k_149", 2)
    if (m, n, k) == (287, 4096, 4096):
        yield KernelChoice("persistent_register_stream_k", 2)
        yield KernelChoice("persistent_register_stream_k_compact", 2)
        yield KernelChoice("persistent_flip_stream_k", 2)
    if (m, k) == (512, 2048):
        yield KernelChoice("persistent_flip_paired208", 2)
    for group in (1, 2):
        if (m, k) in ((149, 2048), (287, 4096)):
            for engine in ASYNC_REGISTER_ENGINES:
                yield KernelChoice(engine, group)
            if m == 287:
                yield KernelChoice("persistent_register_wide", group)
                yield KernelChoice("persistent_flip_tail32", group)
            elif group == 2:
                yield KernelChoice("persistent_register_cached_x", group)
            else:
                yield KernelChoice("persistent_flip_tail32")
            if group == 2:
                yield KernelChoice("persistent_register_tma_epilogue", group)
        if supports_persistent_flip(m, n, k, group):
            if m == 287 or k == 2048:
                for engine in PANEL_RING_ENGINES:
                    yield KernelChoice(engine, group)
            if group == 2:
                yield KernelChoice("persistent_flip_split_decode", group)
                if (m, k) in ((149, 2048), (512, 2048), (287, 4096)):
                    yield KernelChoice("persistent_flip_streaming", group)
                    yield KernelChoice("persistent_flip_rotated", group)
                if k == 2048 and m in (149, 512):
                    yield KernelChoice("persistent_flip_wide", group)
                if (m, k) == (512, 2048):
                    yield KernelChoice("persistent_flip_panel_k128", group)


def supports_transposed_wide(m, n, k):
    return supports_transposed(m, n, k) and n % 32 == 0


def candidates(m, n, k, *, extended=True):
    if min(m, n, k) <= 0:
        raise ValueError("GEMM dimensions must be positive")
    options = [
        KernelChoice("humming"),
        KernelChoice("humming_umma"),
        KernelChoice("tma"),
        KernelChoice("tma", 2),
        KernelChoice("umma"),
        KernelChoice("umma", 2),
    ]
    if extended:
        options += [
            KernelChoice("persistent"),
            KernelChoice("persistent", 2),
            KernelChoice("centered"),
            KernelChoice("register_nvfp4"),
            KernelChoice("register_nvfp4", 2),
            KernelChoice("accurate"),
            KernelChoice("accurate", 2),
            KernelChoice("accurate_tc"),
            KernelChoice("accurate_tc", 2),
            KernelChoice("quad"),
            KernelChoice("mxf8"),
            KernelChoice("persistent_i8"),
            KernelChoice("persistent_i8", 2),
        ]
        if m >= 40:
            options.append(KernelChoice("register_nvfp4_stream"))
            if m >= 64:
                options.append(KernelChoice("register_nvfp4_stream", 2))
            if m >= 64 and k <= 1152:
                options.extend(KernelChoice("register_stream_e0m3_single", g) for g in (1, 2))
            if m >= 64 and (k + 127) // 128 == 9:
                options.extend(KernelChoice("register_stream_e0m3_batch", g) for g in (1, 2))
            if n == k == 1152 and m in (256, 512):
                options.extend(KernelChoice("register_nvfp4_full_k", g) for g in (1, 2))
                options.extend(KernelChoice("register_nvfp4_stream_direct", g) for g in (1, 2))
        options.extend(cooperative_choices(m, n, k))
        for group in (1, 2):
            if m >= 64 and supports_stream_e0m3(m, n, k):
                options.append(KernelChoice("register_stream_e0m3", group))
            if supports_persistent_flip(m, n, k, group):
                for engine in PERSISTENT_FLIP_ENGINES:
                    if group == 1 and engine in ("persistent_flip_e0m3_single", "persistent_flip_multicast"):
                        continue
                    if engine == "persistent_flip_e0m3_single" and m == 149:
                        continue  # The primary group-2 engine already uses this geometry.
                    options.append(KernelChoice(engine, group))
        if supports_paged_e0m3(m, k, 2):
            options.extend(KernelChoice(name, 2) for name in (
                "persistent_register_e0m3", "persistent_register_e0m3_k256"))
        if m >= 64 and supports_persistent_register(k):
            for engine in ("persistent_register_nvfp4", "persistent_register_e0m3"):
                options.extend(KernelChoice(engine, g) for g in (1, 2))
            if m >= 256:
                options.append(KernelChoice("persistent_register_pair", 2))
        if m >= 64:
            options.extend((
                KernelChoice("register_nvfp4_single"),
                KernelChoice("register_nvfp4_wide"),
                KernelChoice("register_nvfp4_wide", 2),
                KernelChoice("register_nvfp4_tma"),
            ))
            if m >= 384:
                options.append(KernelChoice("register_nvfp4_tma", 2))
            if m > 256:
                options.append(KernelChoice("register_nvfp4_single", 2))
        if m <= 64:
            if n >= 640:
                options.extend((KernelChoice("quad_split"), KernelChoice("humming_split")))
            if supports_transposed(m, n, k):
                options.append(KernelChoice("quad_transposed"))
            if supports_transposed_wide(m, n, k):
                options.append(KernelChoice("quad_transposed_wide"))
    if m <= 64:
        options.insert(0, KernelChoice("skinny"))
    return list(dict.fromkeys(options))


@lru_cache(maxsize=256)
def model_candidates(m, n, k, *, include_lifted=False, include_accurate_tc=False):
    """Eligible launch geometries for the per-model tuning experiment, fallback first."""
    if min(m, n, k) <= 0:
        raise ValueError("GEMM dimensions must be positive")
    if m < 64:
        choices = []
        if supports_transposed(m, n, k):
            choices.append(KernelChoice("quad_transposed"))
        if supports_transposed_wide(m, n, k):
            choices.append(KernelChoice("quad_transposed_wide"))
        for name, shared in (("quad_transposed_prefetch", False), ("quad_transposed_shared", True)):
            if supports_quad_prefetch(m, n, k, shared=shared):
                choices.append(KernelChoice(name))
        if supports_stream_e0m3(m, n, k):
            choices.append(KernelChoice("register_stream_e0m3"))
        if 32 <= m < 64 and n % 8 == 0:
            choices.append(KernelChoice("register_stream_e0m3", 2))
            groups = (k + 127) // 128
            if groups % 2 == 0 and groups <= 128:
                choices.append(KernelChoice("persistent_register_e0m3", 2))
                choices.append(KernelChoice("persistent_register_e0m3_k256", 2))
        if m == 50 and k in (720, 960, 1440, 2048) and n % 8 == 0:
            choices.extend(KernelChoice("register_nvfp4_tma", group) for group in (1, 2))
            if include_accurate_tc:
                choices.extend(KernelChoice("accurate_tc", group) for group in (1, 2))
        return tuple(choices + [KernelChoice("skinny")])
    cogact_language = m == 287 and (n, k) in (
        (12288, 4096), (4096, 4096), (22016, 4096), (4096, 11008),
    )
    choices = []
    if m == 2048 and k in (768, 3072) and n in (768, 2304, 3072):
        choices.extend(KernelChoice("register_nvfp4_tma", group) for group in (1, 2))
    if supports_stream_e0m3(m, n, k):
        choices.append(KernelChoice("register_stream_e0m3", 2 if cogact_language else 1))
    # These schedules all issue integer-weight UMMA. Two-CTA split-decode
    # and multicast use independent one-SM MMAs and are excluded for LLaMA.
    integer_engines = {
        *COOPERATIVE_NVFP4_ENGINES, "persistent_register_e0m3", "persistent_register_e0m3_k256",
        "persistent_flip_e0m3", "persistent_flip_e0m3_single", "persistent_flip_multicast",
        "register_stream_e0m3", "register_stream_e0m3_single", "register_stream_e0m3_batch",
    }
    for choice in candidates(m, n, k):
        if choice.engine not in integer_engines:
            continue
        if cogact_language and (choice.cta_group != 2 or choice.engine in (
            "persistent_flip_split_decode", "persistent_flip_multicast",
        )):
            continue
        choices.append(choice)
    if supports_down_projection(m, n, k):
        choices.extend(KernelChoice(e, 2) for e in ("persistent_down_aligned", "persistent_down_stream_k"))
    if include_lifted and n % 8 == 0:
        choices.extend(KernelChoice("register_stream_e0m3_lifted", g)
                       for g in ((2,) if cogact_language else (1, 2)))
    if include_accurate_tc and n % 8 == 0:
        choices.extend(KernelChoice("accurate_tc", group) for group in (1, 2))
    if not choices:
        raise ValueError(f"no E0M3 launch supports model shape {(m, n, k)}")
    return tuple(dict.fromkeys(choices))


class ShapeKernelTuner:
    """Offline measured balanced-route P50. The table contains launch choices only."""

    def __init__(self, table=None, *, fallback=None, model_tuning=False, prefer_lifted=False, prefer_a8=False):
        self.table = {} if table is None else dict(table)
        self.gate_up_shapes = set()
        self.gate_up_engines = {}
        if model_tuning and fallback is not None:
            raise ValueError("per-model tuning selects its fallback by shape")
        self.fallback = fallback
        self.model_tuning = model_tuning
        if prefer_lifted and not model_tuning:
            raise ValueError("weight-scale lifting requires a per-model tuning profile")
        if prefer_a8 and not model_tuning:
            raise ValueError("A8 selection requires a per-model tuning profile")
        self.prefer_lifted = prefer_lifted
        self.prefer_a8 = prefer_a8

    def choose(self, shape, *, activation="identity", producer=None, default_group=1, activation_layout=None):
        m, n, k = shape
        key = "x".join(map(str, shape))
        fallback = self.fallback or (KernelChoice("skinny") if m <= 64 else KernelChoice("umma", default_group))
        ranking = [KernelChoice(**e) for e in self.table.get(key, ())]
        activation_engines = ("skinny", "humming", "quad", "humming_split", "quad_split", "quad_transposed", "quad_transposed_wide", "quad_transposed_prefetch", "quad_transposed_shared")
        eligible = (model_candidates(m, n, k, include_lifted=True, include_accurate_tc=True) if self.model_tuning
                    else (fallback, *candidates(m, n, k)))
        if self.model_tuning and any(c not in eligible for c in ranking):
            raise ValueError(f"invalid model engine ranking for {key}")
        packed_gate = producer is not None and producer.gate_epilogue_output
        for choice in (*ranking, *eligible):
            if activation_layout is not None and choice.producer_options().get("fp8_layout") != activation_layout:
                continue
            if self.model_tuning and m >= 64 and n % 8 == 0 and not packed_gate:
                if (choice.engine == "accurate_tc") != self.prefer_a8:
                    continue
                if not self.prefer_a8 and (choice.engine == "register_stream_e0m3_lifted") != self.prefer_lifted:
                    continue
            if (activation == "identity" or choice.engine in activation_engines) and (
                producer is None or choice.accepts(producer)
            ):
                return choice
        raise ValueError("no compatible engine for this producer/epilogue")

    def fit(self, shape, measurements, *, fp8_baseline_us=None):
        """measurements maps candidates to four lists of graph times in µs (W2..W8)."""
        eligible = set(model_candidates(*shape, include_lifted=True, include_accurate_tc=self.prefer_a8)
                       if self.model_tuning else candidates(*shape))
        if not measurements or any(
            c not in eligible
            or len(v) != 4
            or any(not run or any(not math.isfinite(t) or t <= 0 for t in run) for run in v)
            for c, v in measurements.items()
        ):
            raise ValueError("invalid candidate measurements")

        def cost(choice):
            times = [statistics.median(s) for s in measurements[choice]]
            mix = statistics.mean(times)
            if fp8_baseline_us is None:
                return mix
            ordered = all(lo < hi for lo, hi in zip(times, times[1:]))
            beats_w8 = times[1] < fp8_baseline_us
            return (
                not (ordered and beats_w8),
                not beats_w8,
                times[1],
                not ordered,
                mix,
            )

        ordered = sorted(measurements, key=cost)
        self.table["x".join(map(str, shape))] = [vars(c) for c in ordered]
        return ordered[0]

    @classmethod
    def load(cls, path, *, fallback=None, model_tuning=False, prefer_lifted=False, prefer_a8=False):
        profile = json.loads(Path(path).read_text())
        if profile["arch"] != "sm_110a" or profile["format"] != 1:
            raise ValueError("incompatible tuning profile")
        for key, ranking in profile["shapes"].items():
            shape = tuple(map(int, key.split("x")))
            allowed = set(model_candidates(*shape, include_lifted=True, include_accurate_tc=True)
                          if model_tuning else candidates(*shape))
            if not ranking or any(KernelChoice(**entry) not in allowed for entry in ranking):
                raise ValueError(f"invalid engine ranking for {key}")
        tuner = cls(profile["shapes"], fallback=fallback, model_tuning=model_tuning,
                    prefer_lifted=prefer_lifted, prefer_a8=prefer_a8)
        tuner.gate_up_shapes.update(profile.get("gate_up_shapes", ()))
        tuner.gate_up_engines.update(profile.get("gate_up_engines", {}))
        if any(s not in tuner.gate_up_shapes or engine not in ("gate_up_e0m3", "persistent_gate_up_e0m3")
               for s, engine in tuner.gate_up_engines.items()):
            raise ValueError("invalid gate/up profile")
        return tuner

    def to_json(self, *, library_sha256=None):
        data = {"format": 1, "arch": "sm_110a", "shapes": self.table}
        if self.gate_up_shapes:
            data["gate_up_shapes"] = sorted(self.gate_up_shapes)
        if self.gate_up_engines:
            data["gate_up_engines"] = self.gate_up_engines
        if library_sha256 is not None:
            data["library_sha256"] = library_sha256
        return json.dumps(data, indent=2) + "\n"

    def save(self, path, *, library_sha256=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            tmp.write(self.to_json(library_sha256=library_sha256))
        os.chmod(tmp.name, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp.name, path)


@lru_cache(maxsize=1)
def default_tuner():
    return ShapeKernelTuner.load(CONFIGS / "kernel_tuning.json")
