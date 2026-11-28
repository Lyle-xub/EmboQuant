from unittest import SkipTest, TestCase
import torch
from torch.nn import functional as F

from humming import ops
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.mobiquant import MoBiQuantLinear


def pack(digits):
    n, k = digits.shape[-2:]
    values = F.pad(digits.long(), (0, (-k) % 16)).reshape(4, n, -1, 16)
    shifts = torch.arange(16, device=digits.device) * 2
    return (values << shifts).sum(-1).to(torch.int32).transpose(1, 2).contiguous()


def close(y, ref, limit=.02):
    error = torch.linalg.vector_norm(y.float() - ref.float()) / torch.linalg.vector_norm(ref.float()).clamp_min(1e-8)
    assert torch.isfinite(y).all() and error.item() < limit


@torch.inference_mode()
def test_stock_and_shared_planes_in_one_process():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SkipTest("The sliced B layout targets SM120")
    torch.manual_seed(817)
    n, k = 93, 173
    digits = torch.randint(0, 4, (4, n, k), dtype=torch.uint8, device="cuda")
    s = torch.rand(2, n, device="cuda") + .25
    z = torch.rand_like(s) + 1.4
    bias = torch.randn(n, device="cuda") * .02
    module = MoBiQuantLinear.from_packed_planes(pack(digits), s, z, k, bias).prepare()
    refs = {}
    code = torch.zeros(n, k, dtype=torch.int32, device="cuda")
    for i in range(4):
        code = code * 4 + digits[i]
        norm = (code.float() + .5) / (4 ** i)
        refs[(i + 1) * 2] = ((norm - z.T.repeat_interleave(128, 1)[:, :k]) * s.T.repeat_interleave(128, 1)[:, :k])
    ptr = module.words.data_ptr()
    assert all(v.data_ptr() == ptr for _, v in module._entries.values())
    assert module.words.untyped_storage().nbytes() == 128 * 256
    assert [module._entries[b][1].nbytes for b in (2, 4, 6, 8)] == [128 * 256 * i // 4 for i in (1, 2, 3, 4)]
    cfg = dict(dtype="uint4", group_size=128, has_zero_point=True, is_fp_zero_point=True)
    stock = HummingLayer(128, 256, cfg, has_bias=False, torch_dtype=torch.bfloat16).cuda()
    q = torch.randint(0, 16, (128, 256), dtype=torch.uint8, device="cuda")
    stock.load_from_tensors(dict(weight=ops.pack_weight(q, 4), weight_scale=torch.ones(128, 2, device="cuda", dtype=torch.bfloat16),
                                 zero_point=torch.full((128, 2), 8., device="cuda", dtype=torch.bfloat16)))
    stock.transform()
    x = torch.randn(1, 31, 256, device="cuda", dtype=torch.bfloat16)
    for width in (2, 4, 6, 8, 2):
        y = module(x[..., :k], width)
        close(y, F.linear(x[..., :k].float(), refs[width], bias))
        close(stock(x[0]), F.linear(x[0].float(), q.float() - 8))
    # The same launch registry must contain both layouts and separate cached IDs.
    assert {bool(v.mobiquant_slices) for v in HummingKernel._id2kernel.values()} >= {True, False}
    with TestCase().assertRaises(ValueError):
        module(x[..., :k], 3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for b in (2, 4, 6, 8):
            module(x[..., :k], b)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = [module(x[..., :k], b) for b in (8, 2, 6, 4)]
    for _ in range(2):
        x.normal_()
        graph.replay()
        for b, y in zip((8, 2, 6, 4), outputs):
            close(y, F.linear(x[..., :k].float(), refs[b], bias))


if __name__ == "__main__":
    test_stock_and_shared_planes_in_one_process()
    print("PASS mixed stock/slice Humming, tails, one bank, four widths and changed Graph inputs")
