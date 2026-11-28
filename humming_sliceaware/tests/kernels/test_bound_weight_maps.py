"""A prepared specialization must follow the actual bank, stream, input and reload."""
from unittest import SkipTest

import torch

from humming.mobiquant import MoBiQuantLinear


@torch.inference_mode()
def test_prepared_binding_follows_weight_storage():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SkipTest("The shared-plane kernel targets SM120")
    k, n, tokens = 512, 512, 128
    banks = []
    for code, scale, center in ((0x55555555, .25, 1.25), (0, .5, 2.25)):
        words = torch.full((4, k // 16, n), code, dtype=torch.int32, device="cuda")
        s = torch.full((k // 128, n), scale, device="cuda")
        z = torch.full_like(s, center)
        bias = torch.arange(n, device="cuda", dtype=torch.float32) / 1024
        banks.append(MoBiQuantLinear.from_packed_planes(words, s, z, k, bias).prepare())
    binds = [{width: bank.bind(width) for width in (2,4,6,8)} for bank in banks]
    x = torch.zeros(tokens, k, dtype=torch.bfloat16, device="cuda")
    x[:, 3] = 1
    original = binds[0][4](x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for width in (2,4,6,8):
            for i in (1,0,1):
                torch.testing.assert_close(binds[i][width](x), banks[i](x,width), atol=0,rtol=0)
    stream.synchronize()
    banks[0].load_state_dict(banks[1].state_dict(), assign=True)
    refreshed = binds[0][4](x)
    torch.testing.assert_close(refreshed, banks[1](x,4), atol=0,rtol=0)
    assert not torch.equal(original, refreshed)


if __name__=="__main__":
    test_prepared_binding_follows_weight_storage()
    print("PASS prepared parameter maps, four widths, changing stream and bank reload")
