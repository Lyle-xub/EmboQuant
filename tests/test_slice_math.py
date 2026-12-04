"""Float32 reference recurrence from TruncPTQQuantizer, independent of CUDA packing."""

import pytest
import torch
import torch.nn.functional as F

from emboquant import SliceLayerConfig, load_weight, pack_weight


def reference(weight, clip=None):
    n, k = weight.shape
    x = F.pad(weight.float(), (0, -k % 128, 0, -n % 8)).reshape((n + 7) // 8 * 8, -1, 128)
    clip = torch.tensor(4.0).sigmoid() if clip is None else clip
    lo = x.amin(-1, keepdim=True) * clip
    hi = x.amax(-1, keepdim=True) * clip
    s = ((hi - lo) / 4).clamp(1e-5, 1e4)
    z = (-lo / s).clamp(-1e4, 1e4)
    residual = x
    digits, terms = [], []
    for p in range(4):
        scale = s / 4**p
        zp = z if p == 0 else 2
        q = (residual / scale + zp).floor().clamp(0, 3)
        term = scale * (q - zp + 0.5)
        residual = residual - term
        digits.append(q.byte())
        terms.append(term)
    return s, -s * z, digits, terms


def unpack_plane(plane):
    tiles, groups, _ = plane.shape
    # Invert the stripe permutation, then unpack four low-to-high digits.
    b = plane.cpu().reshape(tiles, groups, 8, 8, 4).permute(0, 3, 1, 2, 4)
    b = b.reshape(tiles * 8, groups, 32, 1)
    return ((b >> (torch.arange(4) * 2)) & 3).reshape(tiles * 8, groups, 128)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("clip", [None, 1.0])
def test_slice_recurrence(dtype, clip):
    torch.manual_seed(919)
    w = torch.randn(19, 315).to(dtype)
    w[0].zero_()
    w[1, :128] = 2.0
    w[2, :128] = -1.0
    w[3, :128] *= 1e-6
    w[4] = torch.arange(315) % 17 - 8
    s, offset, digits, terms = reference(w, clip=clip)
    bank = pack_weight(w, config=SliceLayerConfig(chunk_rows=3, weight_clip_ratio=clip))
    assert bank.planes.is_contiguous()
    assert bank.nbytes == bank.scales.numel() * (128 + 4 + 3)
    assert torch.equal(bank.scales.cpu(), s.squeeze(-1).half())
    assert torch.equal(bank.neg_sz.cpu(), offset.squeeze(-1).half())
    prefix = 0
    for p, expected in enumerate(digits):
        q = unpack_plane(bank.planes[p])
        assert torch.equal(q, expected)
        prefix = prefix * 4 + q.float()
        torch.testing.assert_close(
            (s / 4**p) * (prefix + 0.5) + offset, sum(terms[: p + 1]), rtol=2e-6, atol=1e-6
        )
    # Verify the metadata actually encodes the four reconstructed levels.
    base = bank.scales.cpu().float()
    off = bank.neg_sz.cpu().float()
    levels = (torch.arange(4) + 0.5) * base[..., None] + off[..., None]
    sf = (levels.abs().amax(-1) / 6).clamp_min(1 / 512).to(torch.float8_e4m3fn)
    pal = bank.palette.cpu()
    assert torch.equal(sf.view(torch.uint8), pal[..., 2])
    code = torch.stack((pal[..., 0] & 15, pal[..., 0] >> 4, pal[..., 1] & 15, pal[..., 1] >> 4), -1)
    # FP4 round-to-nearest; allow both signs on values rounded to zero.
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    scaled = levels / sf.float()[..., None]
    err = (grid[code.long() & 7] - scaled.abs()).abs()
    optimal = (grid - scaled.abs()[..., None]).abs().amin(-1)
    torch.testing.assert_close(err, optimal, atol=1e-6, rtol=1e-6)
    assert torch.all((code & 7 == 0) | ((code >= 8) == (scaled < 0)))


def test_checkpoint_chunks(tmp_path):
    from safetensors.torch import save_file

    w = torch.randn(21, 129).bfloat16()
    path = tmp_path / "weights.safetensors"
    save_file({"layer.weight": w}, path)
    streamed = load_weight(path, "layer.weight", config=SliceLayerConfig(chunk_rows=2))
    other = pack_weight(w)
    for name in ("planes", "scales", "neg_sz", "palette"):
        assert torch.equal(getattr(streamed, name), getattr(other, name))


def test_upstream_truncptq():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "third_party/mobiquant/quantize/quantizer.py"
    spec = importlib.util.spec_from_file_location("upstream_quantizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(918)
    w = torch.randn(13, 512)
    quant = module.TruncPTQQuantizer(
        n_bits=2, group_size=128, shape=w.shape, dynamic_method="per_channel", lwc=True
    )
    bank = pack_weight(w)
    with torch.no_grad():
        quant.per_token_dynamic_calibration(w)
        residual = w
        for p in range(4):
            step = quant.scale / 4**p
            z = quant.round_zero_point if p == 0 else torch.full_like(step, 2.0)
            term = quant.fake_quant(residual, step, z)
            q = unpack_plane(bank.planes[p])[: len(w)].reshape(-1, 128)
            # Compare the reconstruction one term at a time, before the
            # deliberate cast of the affine metadata to FP16 for storage.
            assert torch.equal((step * (q.float() - z + 0.5)).reshape_as(w), term)
            residual = residual - term


@pytest.mark.parametrize("nonfinite", [False, True])
def test_unrepresentable_bank(nonfinite):
    w = torch.linspace(100000.0, 110000.0, 128)[None, :]
    if nonfinite:
        w[0, 32] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        pack_weight(w)
