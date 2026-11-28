"""Same-source CUDA fallback, no nvcc or host compiler required.

Compilation is cached by source, compiler version, architecture and flags.
Modules are context-specific; launches use the current PyTorch stream.
"""
import ctypes as ct
import ctypes.util
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import torch

SOURCE = Path(__file__).parent / "csrc"
CACHE = Path(os.getenv("GPU_VEC_LUT_CACHE", Path.home() / ".cache" / "gpu-vec-lut"))
_dll_handles = []


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation}: CUDA/NVRTC error {code}")


@lru_cache(None)
def libraries():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; GPU tests NOT RUN. CPU references remain usable.")
    torch.cuda.init()
    directory = Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        _dll_handles.append(os.add_dll_directory(str(directory)))
        paths = sorted(p for p in directory.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        driver = ct.WinDLL("nvcuda.dll")
    else:
        paths = sorted(directory.glob("libnvrtc.so*"))
        paths += sorted((directory.parent.parent / "nvidia" / "cuda_nvrtc" / "lib").glob("libnvrtc.so*"))
        driver = ct.CDLL("libcuda.so.1")
    library = str(paths[0]) if paths else ctypes.util.find_library("nvrtc")
    if not library:
        raise RuntimeError("NVRTC not found; build CUDAExtension with CUDA Toolkit or install CUDA PyTorch")
    nvrtc = ct.CDLL(library)
    nvrtc.nvrtcVersion.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
    nvrtc.nvrtcCreateProgram.argtypes = [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p,
                                       ct.c_int, ct.c_void_p, ct.c_void_p]
    nvrtc.nvrtcCompileProgram.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
    for name in ("nvrtcGetProgramLogSize", "nvrtcGetCUBINSize"):
        getattr(nvrtc, name).argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    for name in ("nvrtcGetProgramLog", "nvrtcGetCUBIN"):
        getattr(nvrtc, name).argtypes = [ct.c_void_p, ct.c_void_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
    driver.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
    driver.cuLaunchKernel.argtypes = [ct.c_void_p, *([ct.c_uint] * 7), ct.c_void_p,
                                    ct.POINTER(ct.c_void_p), ct.c_void_p]
    driver.cuFuncGetAttribute.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_void_p]
    driver.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    driver.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ct.POINTER(ct.c_int), ct.c_void_p, ct.c_int, ct.c_size_t]
    return nvrtc, driver


def _source(filename, definitions):
    common = (SOURCE / "common.cuh").read_text(encoding="utf-8")
    path = SOURCE / filename
    body = path.read_text(encoding="utf-8").replace('#include "common.cuh"', "")
    body = re.sub(r'^#include "([\w]+\.cuh)"$',
                  lambda match: path.with_name(match[1]).read_text(encoding="utf-8"), body, flags=re.M)
    return "\n".join(f"#define {k} {v}" for k, v in definitions) + "\n" + common + "\n" + body


@lru_cache(None)
def _kernel(filename, name, definitions, device_index, context):
    nvrtc, driver = libraries()
    major, minor = torch.cuda.get_device_capability(device_index)
    a, b = ct.c_int(), ct.c_int()
    check(nvrtc.nvrtcVersion(ct.byref(a), ct.byref(b)), "nvrtcVersion")
    source = _source(filename, definitions)
    options = [f"--gpu-architecture=sm_{major}{minor}", "--std=c++17",
               "--fmad=false", "--generate-line-info"]
    identity = hashlib.sha256((source + json.dumps(options) + f"{a.value}.{b.value}").encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (identity + ".cubin")
    if not path.exists():
        program = ct.c_void_p()
        check(nvrtc.nvrtcCreateProgram(ct.byref(program), source.encode(), filename.encode(), 0, None, None), "create")
        try:
            opts = (ct.c_char_p * len(options))(*[s.encode() for s in options])
            status = nvrtc.nvrtcCompileProgram(program, len(options), opts)
            size = ct.c_size_t()
            check(nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "log size")
            log = ct.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetProgramLog(program, log), "log")
            (CACHE / (identity + ".log")).write_bytes(log.value)
            if status:
                raise RuntimeError(f"NVRTC compilation of {filename} failed:\n{log.value.decode(errors='replace')}")
            check(nvrtc.nvrtcGetCUBINSize(program, ct.byref(size)), "cubin size")
            binary = ct.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetCUBIN(program, binary), "cubin")
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_bytes(binary.raw)
            temp.replace(path)
        finally:
            nvrtc.nvrtcDestroyProgram(ct.byref(program))
    binary = ct.create_string_buffer(path.read_bytes())
    module, function = ct.c_void_p(), ct.c_void_p()
    check(driver.cuModuleLoadData(ct.byref(module), binary), "cuModuleLoadData")
    check(driver.cuModuleGetFunction(ct.byref(function), module, name.encode()), "cuModuleGetFunction")
    carveout=dict(definitions).get("AMV_CARVEOUT",-1)
    if carveout>=0:
        check(driver.cuFuncSetAttribute(function,9,carveout),"preferred shared memory carveout")
    attrs = {"source_hash": identity, "backend": "nvrtc"}
    for label, attr in (("static_shared_bytes", 1), ("local_bytes", 3), ("registers", 4)):
        value = ct.c_int()
        check(driver.cuFuncGetAttribute(ct.byref(value), attr, function), "cuFuncGetAttribute")
        attrs[label] = value.value
    return module, function, attrs


def get_kernel(filename, name, device, definitions=()):
    with torch.cuda.device(device):
        _, driver = libraries()
        context = ct.c_void_p()
        check(driver.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
        return _kernel(filename, name, tuple(sorted(definitions)), torch.cuda.current_device(), context.value)


def resources(filename, name, device, definitions=(), shared=0, threads=128):
    with torch.cuda.device(device):
        _, function, attrs = get_kernel(filename, name, device, definitions)
        driver = libraries()[1]
        if shared > 48 * 1024:
            check(driver.cuFuncSetAttribute(function, 8, shared), "opt-in dynamic shared memory")
        blocks = ct.c_int()
        check(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(ct.byref(blocks), function,
                                                               threads, shared), "occupancy")
        return dict(attrs, dynamic_shared_bytes=shared, active_blocks_per_sm=blocks.value)


def launch(filename, name, tensors, integers, grid, *, device, threads=128, shared=0, definitions=(),
           cooperative=False):
    with torch.cuda.device(device):
        _, function, _ = get_kernel(filename, name, device, definitions)
        driver = libraries()[1]
        if shared > 48 * 1024:
            check(driver.cuFuncSetAttribute(function, 8, shared), "opt-in dynamic shared memory")
        values = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in tensors]
        values += [ct.c_int(v) for v in integers]
        args = (ct.c_void_p * len(values))(*[ct.cast(ct.byref(v), ct.c_void_p) for v in values])
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        if cooperative:
            submit = driver.cuLaunchCooperativeKernel
            submit.argtypes = driver.cuLaunchKernel.argtypes[:-1]
            check(submit(function, *grid, threads, 1, 1, shared, stream, args), name)
        else:
            check(driver.cuLaunchKernel(function, *grid, threads, 1, 1, shared, stream, args, None), name)
