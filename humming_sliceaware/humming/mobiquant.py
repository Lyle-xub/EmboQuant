"""SM120 Humming GEMM with one resident bank for four MoBiQuant weight widths."""
import torch
from torch import nn
from torch.nn import functional as F

from humming import dtypes
from humming.config import LayerConfig, WeightScaleType
from humming.kernel.humming import HummingKernel
from humming.transform import transform_humming_bias, transform_humming_weight, transform_humming_weight_scale


class MoBiQuantLinear(nn.Module):
    """Consume a prefix of 1–4 W2 planes. The width is chosen independently for each call.

    For prefix integer q at depth d, the real weight is s0*((q+.5)/4**(d-1)-z0).
    This backend stores s0 and (2-z0)*s0 in BF16 group order, and accumulates in FP32.
    Pass the output of from_packed_planes() to prepare() before capturing a CUDA graph.
    """

    def __init__(self, words, scale, center, bias, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("words", words)
        self.register_buffer("scale", scale)
        self.register_buffer("center", center)
        self.register_buffer("bias", bias)
        self._entries = {}
        self._locks = {}
        self.register_load_state_dict_post_hook(self._reset_after_load)

    @classmethod
    @torch.no_grad()
    def from_packed_planes(cls, planes, scale, zero, in_features, bias=None):
        """Pack a [4,ceil(K/16),N] int32 bank; 16 little-endian two-bit digits per word.

        scale and zero are the original MoBiQuant base group parameters [ceil(K/128),N].
        Neither a dense dequantized weight nor a packed copy per width is retained.
        """
        if planes.ndim != 3 or planes.shape[0] != 4 or planes.dtype != torch.int32:
            raise ValueError("planes must be int32 [4,ceil(K/16),N], base first")
        k, n = in_features, planes.shape[2]
        if min(k, n) <= 0 or planes.shape[1] != (k + 15) // 16:
            raise ValueError("Incompatible logical dimensions and packed K")
        if not planes.is_cuda or torch.cuda.get_device_capability(planes.device) != (12, 0):
            raise ValueError("MoBiQuantLinear requires an SM120 CUDA device")
        if scale.shape != ((k + 127) // 128, n) or zero.shape != scale.shape:
            raise ValueError("scale and zero must have shape [ceil(K/128),N]")
        if any(not t.is_floating_point() or t.device != planes.device for t in (scale, zero)):
            raise ValueError("Group parameters must be floating point on the bank's device")
        if bias is not None and (bias.shape != (n,) or not bias.is_floating_point() or bias.device != planes.device):
            raise ValueError("bias must be a floating-point vector [N] on the bank's device")
        pn, pk = (n + 63) // 64 * 64, (k + 127) // 128 * 128
        s0 = F.pad(scale.T.float().contiguous(), (0, 0, 0, pn - n), value=1)
        center = F.pad(((2.0 - zero.float()) * scale.float()).T.contiguous(), (0, 0, 0, pn - n))
        words = planes.new_empty((4, pk // 16, pn))
        with torch.cuda.device(planes.device):
            for p in range(4):
                source = F.pad(planes[p].T.contiguous(), (0, pk // 16 - planes.shape[1], 0, pn - n))
                words[p].copy_(transform_humming_weight(source, dtypes.uint2, dtypes.bfloat16, zero_point=center,
                                                       packed=True, interleave_mode=3))
            packed_bias = None if bias is None else transform_humming_bias(F.pad(bias.bfloat16(), (0, pn - n)))
            return cls(words, transform_humming_weight_scale(s0.bfloat16(), False),
                       transform_humming_weight_scale(center.bfloat16(), False), packed_bias, k, n)

    def _reset_after_load(self, module, incompatible_keys):
        self._entries.clear()
        self._locks.clear()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._reset_after_load(self, None)
        return result

    def prepare(self, widths=(2, 4, 6, 8)):
        """Compile and bind width-specific schedules. All views start at the same address."""
        if self.scale.dtype != torch.bfloat16 or self.center.dtype != torch.bfloat16:
            raise TypeError("Packed MoBiQuant group parameters must remain BF16")
        if not self.words.is_cuda or torch.cuda.get_device_capability(self.words.device) != (12, 0):
            raise ValueError("Move this bank to an SM120 CUDA device before preparing")
        pk = self.words.shape[1] * 16
        pn = self.words.shape[2]
        with torch.cuda.device(self.words.device):
            for bits in widths:
                if bits not in (2, 4, 6, 8):
                    raise ValueError("Supported weight widths are 2, 4, 6 and 8")
                if bits in self._entries:
                    continue
                cfg = LayerConfig(shape_n=pn, shape_k=pk, a_dtype=dtypes.bfloat16, c_dtype=dtypes.bfloat16,
                                  b_dtype=getattr(dtypes, f"uint{bits}"), bs_dtype=dtypes.bfloat16,
                                  weight_scale_group_size=128, weight_scale_type=WeightScaleType.GROUP,
                                  has_zero_point=True, is_fp_zero_point=True, has_bias=self.bias is not None,
                                  mobiquant_slices=True)
                launches = HummingKernel.prepare_kernels(cfg.to_str(), device=self.words.device)
                view = self.words[:bits // 2].view(pk // 16, pn * (bits // 2))
                self._entries[bits] = (launches, view)
        return self

    def bind(self, bits, *, prepared=True):
        """Prebind this width for eager inference. All bound widths share the same weight storage.

        Each call reads its input on the current CUDA stream and returns a fresh output.
        Device migration, state replacement and new launch tables invalidate the old binding.
        Use prepared=False to retain the standard Humming launcher's descriptor construction.
        """
        from humming.eager import BoundSlice

        return BoundSlice(self, bits, prepared)

    def forward(self, x, bits):
        if x.ndim < 1 or not x.is_floating_point() or x.shape[-1] != self.in_features or x.device != self.words.device:
            raise ValueError("Input dtype, feature dimension or device is incompatible with this bank")
        if bits not in self._entries:
            self.prepare((bits,))
        flat = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        if not flat.shape[0]:
            return x.new_empty((*x.shape[:-1], self.out_features))
        padded_k = self.words.shape[1] * 16
        if self.in_features != padded_k:
            flat = F.pad(flat, (0, padded_k - self.in_features))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if stream not in self._locks:
            self._locks[stream] = torch.zeros(2048, dtype=torch.int32, device=x.device)
        launches, view = self._entries[bits]
        y = torch.ops.humming.launch_kernel.default(
            launches, flat, view, self.scale, None, None, None, self.center, self.bias,
            None, None, None, None, None, self._locks[stream], 1, 0,
        )
        return y[:, :self.out_features].reshape(*x.shape[:-1], self.out_features).to(x.dtype)
