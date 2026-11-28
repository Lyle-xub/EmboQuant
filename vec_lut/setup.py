"""CPU-safe installation. Build against the active Torch with --no-build-isolation."""
import os
from pathlib import Path
from setuptools import setup, find_packages

extensions, commands = [], {}
mode = os.getenv("GPU_VEC_LUT_BUILD_CUDA", "auto")
if mode != "0":
    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
        if CUDA_HOME and (Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).exists():
            sources = ["bindings.cpp", "launchers.cu"]
            extensions = [CUDAExtension(
                "gpu_vec_lut._C", [f"gpu_vec_lut/csrc/{s}" for s in sources],
                extra_compile_args={"cxx": ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"],
                                    "nvcc": ["-O3", "--std=c++17", "--fmad=false", "-lineinfo"]})]
            extensions.append(CUDAExtension(
                "gpu_vec_lut._amv_C", ["gpu_vec_lut/csrc/mobiquant/bindings.cpp", "gpu_vec_lut/csrc/mobiquant/launchers.cu"],
                extra_compile_args={"cxx": ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"],
                                    "nvcc": ["-O3", "--std=c++17", "--fmad=false", "-lineinfo"]}))
            commands["build_ext"] = BuildExtension
        elif mode == "1":
            raise RuntimeError("GPU_VEC_LUT_BUILD_CUDA=1 requires CUDA Toolkit/nvcc")
    except ImportError:
        if mode == "1":
            raise RuntimeError("Install PyTorch and use --no-build-isolation to build CUDA")

setup(name="gpu-vec-lut", version="0.8.0",
      description="FP32 packed ternary and Adaptive Multi-Slice Vec-LUT CUDA research backends",
      packages=find_packages(include=["gpu_vec_lut", "gpu_vec_lut.*"]),
      package_data={
          "gpu_vec_lut": ["csrc/*.cu", "csrc/*.cuh", "csrc/*.cpp", "csrc/mobiquant/*.cu", "csrc/mobiquant/*.cuh", "csrc/mobiquant/*.cpp"],
          "gpu_vec_lut.mobiquant": ["_official_mobiquant/LICENCE", "_official_mobiquant/quantize/*.py"],
      },
      python_requires=">=3.10", install_requires=["torch>=2.4"],
      ext_modules=extensions, cmdclass=commands)
