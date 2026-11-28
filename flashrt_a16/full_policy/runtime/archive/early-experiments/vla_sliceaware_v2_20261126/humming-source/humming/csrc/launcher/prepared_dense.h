#pragma once

#include "tensor.h"
#include <unordered_map>

// A dense QG128 specialization fixes the extents, strides, tile and swizzle of
// its packed B, group parameters and bias. Only their addresses vary by layer.
struct DenseWeightMaps {
  CUtensorMap b{}, scale{}, zero{}, bias{};
};

struct PreparedDenseFunction {
  DenseWeightMaps maps;
  CUcontext context{};
  int optional_mask = -1;
};

inline void prepare_dense_launch(
    CUcontext context, CUfunction func, KernelData &kernel, Tensor &b, Tensor &scale,
    std::optional<Tensor> &zero, std::optional<Tensor> &bias, DenseWeightMaps &out) {
  // The cache owns only host descriptor templates. Each call supplies every
  // current address again, even on allocator address reuse or weight reload.
  static thread_local std::unordered_map<CUfunction, PreparedDenseFunction> cache;
  auto it = cache.find(func);
  if (it == cache.end()) {
    if (cache.size() >= 1024) cache.clear();
    it = cache.try_emplace(func).first;
  }
  auto &entry = it->second;
  const int mask = int(zero.has_value()) | (int(bias.has_value()) << 1);
  if (entry.context != context || entry.optional_mask != mask) {
    DenseWeightMaps fresh{make_tma_desc_b(b, kernel), make_tma_desc_bs(scale, kernel),
                          make_tma_desc_bzp(zero, kernel), make_tma_desc_bias(bias, kernel)};
    check_curesult(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel.smem_size),
                   "cuFuncSetAttribute");
    entry = {fresh, context, mask};
    out = fresh;
    return;
  }
  out = entry.maps;
  if (kernel.use_tma_b)
    check_curesult(cuTensorMapReplaceAddress(&out.b, b.data_ptr()), "replace packed weight address");
  if (kernel.use_tma_bs)
    check_curesult(cuTensorMapReplaceAddress(&out.scale, scale.data_ptr()), "replace group scale address");
  if (kernel.use_tma_bzp && zero)
    check_curesult(cuTensorMapReplaceAddress(&out.zero, zero->data_ptr()), "replace group zero address");
  if (kernel.use_tma_bias && bias)
    check_curesult(cuTensorMapReplaceAddress(&out.bias, bias->data_ptr()), "replace bias address");
}
