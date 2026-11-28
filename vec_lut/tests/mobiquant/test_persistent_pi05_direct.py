"""Packed Direct route and projection parity for the resident PI0.5 task ABI."""

import struct

import pytest
import torch

from gpu_vec_lut import _nvrtc
from gpu_vec_lut.mobiquant.api import PreparedAMV
from gpu_vec_lut.mobiquant.packed import pack_mobislices
from gpu_vec_lut.mobiquant.token_routed_ae import activation_rms_mask


SOURCE = 'mobiquant/persistent_pi05.cu'
TASK = struct.Struct('<8Q8i')


def descriptor(pointers, args):
    addresses = [0 if tensor is None else tensor.data_ptr() for tensor in pointers]
    return TASK.pack(*addresses, *([0] * (8 - len(addresses))),
                     *args, *([0] * (8 - len(args))))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')
@pytest.mark.parametrize('resident', [False, True])
@pytest.mark.parametrize('shape,bf16', [((5, 129, 67), False), ((1, 1, 1), True)])
@torch.inference_mode()
def test_direct_route_and_projection_tasks(resident, shape, bf16):
    n, k, m = shape
    device = torch.device('cuda')
    generator = torch.Generator().manual_seed(12)
    sample = torch.randn(n, k, generator=generator) * torch.arange(1, n + 1).unsqueeze(1)
    x = sample.to(device)
    q = torch.randint(4, (4, m, k), dtype=torch.uint8, generator=generator)
    shape_s = (4, m, (k + 127) // 128)
    scale = torch.rand(shape_s, generator=generator) * .1 + .01
    offset = -torch.rand(shape_s, generator=generator) * .1
    bias = torch.randn(m, generator=generator) if n > 1 else None
    packed = pack_mobislices(q, scale, offset, bias=bias).to(device)
    direct = PreparedAMV(x, packed, impl='direct_packed_coalesced')
    output = torch.empty(n, m, device=device)
    rms = torch.empty(n, device=device)
    mask = torch.empty(n, 4, device=device, dtype=torch.bool)
    routed = mask if n > 1 else None
    records = []
    if routed is not None:
        records.extend([descriptor([x, rms], [1, n, k]),
                        descriptor([rms, mask], [2, n])])
    records.append(descriptor([x, packed.codes, direct.scales, direct.offsets, packed.bias, routed, output],
                              [3, n, k, m, packed.E, int(bf16)]))
    schedule = torch.tensor(list(b''.join(records)), dtype=torch.uint8, device=device)
    state = torch.zeros(2, dtype=torch.int32, device=device)
    launch_options = dict(grid=(2, 1, 1), device=device, threads=128, shared=512 * 4)

    for index, values in enumerate((sample, -sample.flip(0)), 1):
        x.copy_(values)
        if resident:
            _nvrtc.launch(SOURCE, 'pi05_persistent_ae', [schedule, state, None], [len(records)],
                          cooperative=True, **launch_options)
        else:
            for task_index in range(len(records)):
                _nvrtc.launch(SOURCE, 'pi05_staged_task', [schedule], [task_index], **launch_options)
        expected_mask = activation_rms_mask(x) if n > 1 else None
        if expected_mask is not None:
            torch.testing.assert_close(rms, x.square().mean(dim=-1).sqrt())
            assert torch.equal(mask, expected_mask)
        expected = direct.kernel(direct.layout(x), _trusted_mask=expected_mask)
        if bf16:
            expected = expected.bfloat16().float()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if resident:
            assert state.tolist() == [0, index * len(records)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')
@pytest.mark.parametrize('shape,bf16', [((5, 129, 67), False), ((1, 1, 1), True)])
@torch.inference_mode()
def test_fixed8_naive_tasks_match_standalone(shape, bf16):
    n, k, m = shape
    generator = torch.Generator().manual_seed(22)
    sample = torch.randn(n, k, generator=generator)
    x = sample.cuda()
    q = torch.randint(4, (4, m, k), dtype=torch.uint8, generator=generator)
    metadata_shape = (4, m, (k + 127) // 128)
    scale = torch.rand(metadata_shape, generator=generator) * .1 + .01
    offset = torch.randn(metadata_shape, generator=generator) * .1
    bias = torch.randn(m, generator=generator) if n > 1 else None
    packed = pack_mobislices(q, scale, offset, bias=bias).to(x.device)
    direct = PreparedAMV(x, packed, fixed_slices=4, impl='direct_packed_naive')
    out = torch.empty(n, m, device=x.device)
    xt = torch.empty(k, n, device=x.device) if n > 1 else x
    records = [descriptor([x, xt], [14, n, k])] if n > 1 else []
    records.append(descriptor([xt, packed.codes, packed.scales, packed.offsets, packed.bias, None, out],
                              [13, n, k, m, packed.E, int(bf16)]))
    schedule = torch.tensor(list(b''.join(records)), dtype=torch.uint8, device=x.device)
    state = torch.zeros(2, dtype=torch.int32, device=x.device)
    launch = dict(grid=(2, 1, 1), device=x.device, threads=128, shared=512 * 4,
                  definitions=(('PI05_FIXED8_NAIVE', 1),))

    for resident, values in ((False, sample), (True, -sample.flip(0))):
        x.copy_(values)
        if resident:
            _nvrtc.launch(SOURCE, 'pi05_persistent_ae', [schedule, state, None], [len(records)],
                          cooperative=True, **launch)
        else:
            for index in range(len(records)):
                _nvrtc.launch(SOURCE, 'pi05_staged_task', [schedule], [index], **launch)
        expected = direct(x)
        if bf16:
            expected = expected.bfloat16().float()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
