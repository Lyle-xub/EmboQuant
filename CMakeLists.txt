cmake_minimum_required(VERSION 3.20)
include(cmake/ThorSM110a.cmake)
project(emboquant_thor LANGUAGES CXX CUDA)
find_package(CUDAToolkit 13 REQUIRED)
add_library(emboquant_thor SHARED
    csrc/bindings.cpp csrc/slice_pack_transform.cu csrc/precision_router.cu csrc/groot_pixels.cu
    csrc/slice_gemm_down_stream_k.cu csrc/slice_gemm_umma.cu csrc/slice_gemm_skinny.cu csrc/slice_gemm_tma.cu
    csrc/slice_gemm_register_nvfp4.cu csrc/slice_gemm_persistent_register.cu csrc/slice_gemm_persistent_flip.cu
    csrc/slice_gemm_persistent.cu csrc/slice_gemm_accurate.cu csrc/slice_gemm_mxf8.cu csrc/slice_gemm_quad.cu
    csrc/slice_gemm_humming.cu csrc/slice_gemm_humming_umma.cu csrc/attention_bridge.cu csrc/hierarchical_reuse.cu
    csrc/smolvla_fusions.cu csrc/pi05_expert_attention.cu
    third_party/flashrt/attention/emboquant_fmha.cu third_party/flashrt/vision/resize_norm.cu)
target_include_directories(emboquant_thor PRIVATE include third_party/humming/include
    third_party/flashrt/cutlass/include third_party/flashrt/attention third_party/flashrt/attention/cutlass_example)
target_link_libraries(emboquant_thor PRIVATE CUDA::cudart CUDA::cuda_driver)
set_target_properties(emboquant_thor PROPERTIES CUDA_RUNTIME_LIBRARY Shared
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(emboquant_thor PRIVATE -O3
    $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_110a;--expt-relaxed-constexpr;--extended-lambda;-lineinfo>)
set_source_files_properties(csrc/slice_gemm_down_stream_k.cu csrc/slice_gemm_register_nvfp4.cu csrc/slice_gemm_quad.cu
    csrc/attention_bridge.cu csrc/groot_pixels.cu csrc/precision_router.cu
    csrc/slice_gemm_persistent_flip.cu csrc/slice_gemm_persistent_register.cu
    csrc/slice_pack_transform.cu csrc/slice_gemm_umma.cu csrc/slice_gemm_skinny.cu
    csrc/slice_gemm_tma.cu csrc/slice_gemm_persistent.cu csrc/slice_gemm_accurate.cu
    csrc/slice_gemm_mxf8.cu csrc/slice_gemm_humming.cu csrc/slice_gemm_humming_umma.cu
    csrc/hierarchical_reuse.cu csrc/smolvla_fusions.cu csrc/pi05_expert_attention.cu third_party/flashrt/attention/emboquant_fmha.cu
    third_party/flashrt/vision/resize_norm.cu
    PROPERTIES COMPILE_OPTIONS "-Xptxas=-v")
if(UNIX)
    target_link_options(emboquant_thor PRIVATE "LINKER:--no-undefined"
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
endif()


# Optional Python transport reuses the C ABI. Kernel code exists only in
# libemboquant_thor, which has no Python or PyTorch dependency.
option(EMBOQUANT_BUILD_PYBIND "Build raw descriptor Python transport" ON)
if(EMBOQUANT_BUILD_PYBIND)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE)
    find_package(pybind11 CONFIG REQUIRED HINTS "${pybind11_hint}")
    pybind11_add_module(_emboquant_thor MODULE csrc/python_module.cpp)
    target_include_directories(_emboquant_thor PRIVATE include)
    target_link_libraries(_emboquant_thor PRIVATE emboquant_thor)
    set_target_properties(_emboquant_thor PROPERTIES BUILD_RPATH_USE_ORIGIN TRUE)
endif()
