import pytest
import torch

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into


@pytest.mark.parametrize("m,group", [(149, 1), (149, 2), (287, 1), (287, 2), (513, 2)])
def test_swizzled_store_matches_bias_epilogue_across_column_generations(m, group):
    # Both cluster sizes advance three weight columns, and the final N tile
    # stores only eight channels. M=513 wraps the sums queue within a column.
    n, k = 5128, 768
    torch.manual_seed(715)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    producer = prepare_producer(x, fp8=False, fp4=True, fp4_sums=True, forced_bits=2)
    config = dict(compute=ComputeConfig("persistent_register_e0m3"), tuning=ThorTuningConfig(group))
    plain = prepare_gemm(producer, bank, **config)
    with_bias = prepare_gemm(producer, bank, bias=torch.zeros(n, device="cuda", dtype=x.dtype), **config)
    for bits in (2, 4, 6, 8):
        producer.forced_bits.fill_(bits)
        produce_into(producer)
        plain.out.fill_(float("nan"))
        actual = gemm_into(plain)
        expected = gemm_into(with_bias)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
