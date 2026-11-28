import os
import platform
import shutil
import subprocess
import sys
import torch


def command(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return (r.stdout or r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def environment():
    from torch.utils.cpp_extension import CUDA_HOME
    nvcc = shutil.which("nvcc")
    if not nvcc and CUDA_HOME:
        candidate = os.path.join(CUDA_HOME, "bin", "nvcc.exe" if os.name == "nt" else "nvcc")
        if os.path.isfile(candidate):
            nvcc = candidate
    info = dict(os=platform.platform(), python=sys.version, executable=sys.executable,
                torch=torch.__version__, cuda_runtime=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), cuda_home=CUDA_HOME,
                nvcc=nvcc, nvcc_version=command([nvcc, "--version"]) if nvcc else None,
                host_compiler=shutil.which("cl" if os.name == "nt" else "c++"),
                compute_sanitizer=shutil.which("compute-sanitizer"), ncu=shutil.which("ncu"),
                driver=command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                gpu_state=command(["nvidia-smi", "--query-gpu=name,pstate,clocks.sm,power.draw,power.limit,temperature.gpu",
                                   "--format=csv,noheader"]), gpus=[])
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append(dict(index=i, name=p.name, sm=f"{p.major}{p.minor}",
                total_memory=p.total_memory, multiprocessors=p.multi_processor_count,
                shared_memory_per_block=p.shared_memory_per_block,
                shared_memory_per_block_optin=getattr(p, "shared_memory_per_block_optin", None),
                shared_memory_per_multiprocessor=getattr(p, "shared_memory_per_multiprocessor", None)))
    info["note"] = ("CUDA device usable; AOT compilation needs Toolkit and host compiler"
                    if info["cuda_available"] else "GPU tests NOT RUN; CPU reference remains available")
    return info
