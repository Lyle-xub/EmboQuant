"""Independent numerical and topology checks for the CUDA test suite."""

from collections import Counter
import ctypes as C

import torch


def unpack_nvfp4_input(p):
    """Independently decode the producer's actual E2M1 bytes and swizzled SFA."""
    m, k = p.x.shape
    packed = p.fp4
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=codes.device)
    values = magnitudes[(codes & 7).long()] * (1 - 2 * (codes.long() >> 3))
    rows = torch.arange(m, device=codes.device)[:, None]
    blocks = torch.arange(codes.shape[1] // 16, device=codes.device)[None, :]
    offsets = (
        (rows // 128 * p.sfa.shape[1] + blocks // 4) * 512
        + rows % 32 * 16
        + (rows % 128 // 32) * 4
        + blocks % 4
    )
    scales = p.sfa.flatten()[offsets].view(torch.float8_e4m3fn).float()
    return (values * scales.repeat_interleave(16, 1))[:, :k]


def exact_progressive_outputs(w, x, chunk_rows=128):
    """Full CPU FP32 oracle using the original BF16 X and TruncPTQ recurrence.

    Only output matrices are transferred to CUDA. CPU weight reconstruction
    is bounded to one row chunk for each width; the production bank is never
    repacked or decoded in device memory for validation.
    """
    n, k = w.shape
    x_cpu = x.detach().to(device="cpu", dtype=torch.float32)
    outputs = {bits: torch.empty((len(x_cpu), n), dtype=torch.float32) for bits in (2, 4, 6, 8)}
    clip = torch.tensor(4.0, dtype=torch.float32).sigmoid()
    for start in range(0, n, chunk_rows):
        stop = min(n, start + chunk_rows)
        group = torch.nn.functional.pad(w[start:stop].float(), (0, -k % 128)).reshape(
            stop - start, -1, 128
        )
        low = clip * group.amin(-1, keepdim=True)
        s = ((clip * group.amax(-1, keepdim=True) - low) / 4).clamp(1e-5, 1e4)
        z = (-low / s).clamp(-1e4, 1e4)
        prefix = 0
        for p, (bits, out) in enumerate(outputs.items()):
            step = s / (4**p)
            zp = z if p == 0 else 2.0
            digit = (group / step + zp).floor().clamp(0, 3)
            group = group - step * (digit - zp + 0.5)
            prefix = 4 * prefix + digit
            weight = (step * (prefix + 0.5) - s * z).flatten(1)[:, :k]
            out[:, start:stop] = x_cpu @ weight.T
    return {b: o.to(x.device) for b, o in outputs.items()}



class KernelNodeParams(C.Structure):
    _fields_ = ([("func", C.c_void_p), ("dimensions", C.c_uint * 7)]
                + [(key, C.c_void_p) for key in ("params", "extra", "kernel", "context")])


def graph_kernels(graph):
    driver = C.CDLL("libcuda.so.1")
    handle = C.c_void_p(graph.raw_cuda_graph())
    count = C.c_size_t()

    def check(code):
        if code:
            raise RuntimeError(f"CUDA graph kernel inspection failed with CUresult {code}")

    check(driver.cuGraphGetNodes(handle, None, C.byref(count)))
    nodes = (C.c_void_p * count.value)()
    check(driver.cuGraphGetNodes(handle, nodes, C.byref(count)))
    functions, frequencies = {}, Counter()
    for address in nodes:
        node, kind = C.c_void_p(address), C.c_int()
        check(driver.cuGraphNodeGetType(node, C.byref(kind)))
        if kind.value != 0:
            continue
        params = KernelNodeParams()
        check(driver.cuGraphKernelNodeGetParams_v2(node, C.byref(params)))
        kernel = params.func or params.kernel
        if kernel not in functions:
            name = C.c_char_p()
            lookup = driver.cuFuncGetName if params.func else driver.cuKernelGetName
            check(lookup(C.byref(name), C.c_void_p(kernel)))
            functions[kernel] = name.value.decode()
        frequencies[functions[kernel]] += 1
    return dict(sorted(frequencies.items()))

