from dataclasses import dataclass
import torch
from .reference import check_group


@dataclass(frozen=True)
class FusedConfig:
    n_tile: int = 32
    m_tile: int = 64
    k_groups_per_tile: int = 1
    builder: str = "enum"
    row_major: bool = False
    lut_dtype: str = "float32"

    def validate(self, g, device):
        check_group(g)
        if self.n_tile not in (8, 16, 32, 64) or self.m_tile not in (4, 8, 16, 32, 64, 128):
            raise ValueError("unsupported n_tile/m_tile")
        if self.k_groups_per_tile not in (1, 2) or self.builder not in ("enum", "topo"):
            raise ValueError("unsupported k_groups_per_tile/builder")
        if self.lut_dtype not in ("float32", "float16"):
            raise ValueError("lut_dtype must be float32 or float16")
        if self.builder == "topo" and self.lut_dtype != "float32":
            raise ValueError("topological builder uses FP32 intermediate tables")
        props = torch.cuda.get_device_properties(device)
        limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
        if self.shared_bytes(g) > limit:
            raise ValueError(f"shared memory {self.shared_bytes(g)} exceeds device limit {limit}")
        return self

    def shared_bytes(self, g):
        table = self.k_groups_per_tile * 3**g * self.n_tile * (2 if self.lut_dtype == "float16" else 4)
        staging = self.k_groups_per_tile * g * self.n_tile * 4 if self.row_major else 0
        return table + staging

    def definitions(self, g):
        return tuple(dict(GROUP=g, NT=self.n_tile, MT=self.m_tile, S=self.k_groups_per_tile,
                          TOPO=int(self.builder == "topo"), ROW_MAJOR=int(self.row_major),
                          HALF_LUT=int(self.lut_dtype == "float16")).items())


def config_for_impl(impl):
    mapping = {
        "fused_tiled": FusedConfig(),
        "fused_s2": FusedConfig(k_groups_per_tile=2),
        "fused_topo": FusedConfig(builder="topo"),
        "fused_staged": FusedConfig(row_major=True),
        "fused_fp16lut": FusedConfig(lut_dtype="float16"),
    }
    if impl not in mapping:
        raise ValueError(f"unsupported impl {impl}")
    return mapping[impl]
