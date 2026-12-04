import pytest
import torch

from emboquant.producer import calibrate_thresholds, prepare_producer, produce_into


def random_bf16(shape):
    return torch.randn(shape, device="cuda").bfloat16()


def unpack_scales(p, m, blocks):
    rows = torch.arange(m, device="cuda")[:, None]
    cols = torch.arange(blocks, device="cuda")[None, :]
    offsets = (
        (rows // 128 * p.sfa.shape[1] + cols // 4) * 512
        + rows % 32 * 16
        + (rows % 128 // 32) * 4
        + cols % 4
    )
    return p.sfa.flatten()[offsets].view(torch.float8_e4m3fn).float()


@pytest.mark.parametrize(
    "mode", ["identity", "rmsnorm", "layernorm", "adaln", "geglu", "swiglu", "gelu", "geglu_tanh", "gelu_tanh"]
)
def test_fused_values_and_quantization(mode):
    torch.manual_seed(47)
    m, k = 149, 259
    x = random_bf16((m, k))
    ref = x.float()
    options = {}
    if mode in ("rmsnorm", "layernorm", "adaln"):
        if mode != "rmsnorm":
            ref = ref - ref.mean(-1, keepdim=True)
        ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-5)
        options.update(weight=random_bf16((k,)), bias=random_bf16((k,)))
        ref = ref * options["weight"].float() + options["bias"].float()
        if mode == "adaln":
            options.update(
                shift=random_bf16((k,)), mod_scale=random_bf16((k,)), gate=random_bf16((k,))
            )
            ref = ref * (1 + options["mod_scale"].float()) + options["shift"].float()
    if mode in ("geglu", "gelu"):
        ref = torch.nn.functional.gelu(ref)
    if mode in ("geglu_tanh", "gelu_tanh"):
        ref = torch.nn.functional.gelu(ref, approximate="tanh")
    if mode == "swiglu":
        ref = torch.nn.functional.silu(ref)
    if mode in ("geglu", "geglu_tanh", "swiglu"):
        options["aux"] = random_bf16((m, k))
        ref = ref * options["aux"].float()

    p = prepare_producer(x, mode=mode, **options, value_out=True)
    produce_into(p)
    torch.testing.assert_close(p.value_out.float(), ref, atol=3e-4, rtol=0.005)
    if mode == "adaln":
        torch.testing.assert_close(p.gate_out, options["gate"].expand_as(x), atol=0, rtol=0)
    padded = torch.nn.functional.pad(ref, (0, p.fp8.shape[-1] - k))
    row_peak = ref.abs().amax(-1)
    torch.testing.assert_close(p.row_scale, row_peak / 448, atol=1e-8, rtol=2e-5)
    fp8 = p.fp8.view(torch.float8_e4m3fn).float() * p.row_scale[:, None]
    torch.testing.assert_close(fp8, padded, atol=0.0004, rtol=0.064)

    sf = unpack_scales(p, m, p.fp8.shape[-1] // 16)
    group_peak = padded.reshape(m, -1, 16).abs().amax(-1)
    ideal_sf = torch.where(group_peak > 0, (group_peak / 6).clamp_min(1 / 512), 0.0)
    # Near an exact FP8 rounding boundary adjacent scale values are valid.
    torch.testing.assert_close(sf, ideal_sf, atol=1 / 1024, rtol=0.063)
    codes = torch.stack((p.fp4 & 15, p.fp4 >> 4), -1).flatten(1).long()
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    decoded = table[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)
    # Half of the largest E2M1 gap is one. A rounded-down subnormal
    # scale may also clip the largest value in a block.
    err = (decoded * sf.repeat_interleave(16, 1) - padded).abs()
    bound = torch.maximum(sf, group_peak - 6 * sf)
    assert torch.all(err <= bound.repeat_interleave(16, 1) + 1e-5)


def test_packed_codes_and_swizzled_scales():
    # Distinct exponents across tile and atom boundaries exercise every index.
    m, k = 259, 384
    r = torch.arange(m, device="cuda")[:, None]
    g = torch.arange(k // 16, device="cuda")[None, :]
    scales = torch.exp2(((r * 3 + g) % 12 - 5).float())
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    levels = torch.cat((levels, -levels))
    x = (scales[:, :, None] * levels).reshape(m, k).bfloat16()
    p = produce_into(prepare_producer(x))
    torch.testing.assert_close(unpack_scales(p, m, k // 16), scales, rtol=0, atol=0)
    packed = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], device="cuda", dtype=torch.uint8
    )
    assert torch.equal(p.fp4, packed.repeat(m, k // 16))
    expected = (
        (x.float() * p.row_scale.reciprocal()[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    assert torch.equal(p.fp8, expected)


def test_router_graph_replay_and_zero():
    x = torch.zeros((513, 333), device="cuda", dtype=torch.bfloat16)
    route = torch.full((4,), -1, device=x.device, dtype=torch.int32)
    p = prepare_producer(x, forced_bits=0, route=route[2:3])
    produce_into(p)
    assert p.route.item() == 2
    assert torch.count_nonzero(p.fp8).item() == torch.count_nonzero(p.fp4).item() == 0
    assert torch.count_nonzero(p.sfa).item() == 0
    assert torch.all(p.row_scale == 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(p)
    initial = torch.cuda.memory_allocated()
    x[-1, -1].fill_(32)
    for forced, expected in ((0, 8), (2, 2), (4, 4), (6, 6), (8, 8)):
        p.forced_bits.fill_(forced)
        graph.replay()
        assert p.route.item() == expected
    p.forced_bits.zero_()
    x.zero_()
    graph.replay()
    assert p.route.item() == 2
    assert torch.cuda.memory_allocated() == initial
    assert route.tolist() == [-1, -1, 2, -1]


def test_wide_swiglu_and_calibration():
    torch.manual_seed(17)
    x = random_bf16((10, 22016))
    aux = random_bf16(x.shape)
    p = produce_into(prepare_producer(x, "swiglu", aux=aux, value_out=True, fp4=False))
    ref = torch.nn.functional.silu(x.float()) * aux.float()
    torch.testing.assert_close(p.value_out.float(), ref, rtol=0.005, atol=1e-5)
    scores = calibrate_thresholds([torch.full_like(x, i) for i in range(1, 9)])
    torch.testing.assert_close(scores, torch.tensor([4.1, 6.2, 7.95], device=x.device))


def test_adaln_per_row_and_fp4_only():
    x = random_bf16((7, 257))
    gate = random_bf16(x.shape)
    z = torch.zeros_like(x)
    p = produce_into(
        prepare_producer(x, "adaln", shift=z, mod_scale=z, gate=gate, fp8=False, value_out=True)
    )
    torch.testing.assert_close(p.gate_out, gate, rtol=0, atol=0)
    ref = torch.nn.functional.layer_norm(x.float(), (257,))
    torch.testing.assert_close(p.value_out.float(), ref, rtol=0.005, atol=1e-5)


@pytest.mark.parametrize("m,k", [(1, 1), (10, 1024), (32, 768), (40, 1539), (64, 259)])
def test_fragment_layout_and_group_sums(m, k):
    x = random_bf16((m, k))
    p = produce_into(prepare_producer(x, fp4=False))
    flat = produce_into(prepare_producer(x, fp4=False, fp8_layout="row"))
    assert p.fp8_layout == 1 and flat.fp8_layout == 0 and flat.fp8_group_sums is None
    k_pad = (k + 127) // 128 * 128
    codes = p.fp8.reshape(-1, k_pad // 32, 8, 4, 2, 2, 4).permute(0, 5, 2, 1, 4, 3, 6)
    codes = codes.reshape(-1, k_pad)
    codes = codes.reshape(-1, k_pad // 32, 2, 4, 4).permute(0, 1, 3, 4, 2).reshape(-1, k_pad)
    assert torch.equal(codes[:m], flat.fp8)
    assert torch.count_nonzero(codes[m:]).item() == 0
    values = codes[:m].view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(p.fp8_group_sums, values.reshape(m, -1, 128).sum(-1), rtol=0, atol=0)
