"""Bind measured SM120 schedules to exact MoBiQuant projection shapes."""
import torch

from humming import dtypes
from humming.config import LayerConfig, WeightScaleType
from humming.kernel.humming import HummingKernel


def slice_config(shape_n, shape_k, bits, has_bias, *, bulk=False, zip_digits=False):
    return LayerConfig(
        shape_n=shape_n, shape_k=shape_k, a_dtype=dtypes.bfloat16, c_dtype=dtypes.bfloat16,
        b_dtype=getattr(dtypes, f"uint{bits}"), bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128, weight_scale_type=WeightScaleType.GROUP,
        has_zero_point=True, is_fp_zero_point=True, has_bias=has_bias, mobiquant_slices=True,
        mobiquant_bulk=True if bulk else None, mobiquant_zip=True if zip_digits else None,
    )


def replace_exact_rows(default_rows, selected):
    """Split (lower, upper] intervals at exact token counts, preserving all other IDs."""
    pending=dict(selected)
    result=[]
    for lower, upper, kid, sms in default_rows:
        start=lower
        # The public launcher interprets a nonpositive upper bound as 2**30.
        limit=upper if upper>0 else 1<<30
        for tokens in sorted(t for t in pending if lower < t <= limit):
            if start < tokens-1:
                result.append([start, tokens-1, kid, sms])
            result.append([tokens-1, upper if tokens==limit else tokens, *pending.pop(tokens)])
            start=tokens
        if start < limit:
            result.append([start, upper, kid, sms])
    if pending:
        raise ValueError(f"Token counts outside the Humming dispatch range: {list(pending)}")
    return result


def apply_slice_routes(layer, routes, *, model):
    """Apply a frozen list of measured bank schedules after prepare() and before graph capture.

    Rows outside the layer's logical geometry or prepared widths are ignored. The existing
    CUDA words, bounded views, group parameters and unspecialized token counts are preserved.
    Call this after moving/loading and re-preparing a module to rebind the device's schedules.
    """
    target=(model, layer.in_features, layer.out_features, layer.bias is not None)
    per_width={}
    for route in routes:
        if (route["model"],route["K"],route["M"],route["has_bias"])!=target:
            continue
        bits=route["bits"]
        if bits not in layer._entries:
            continue
        tokens=route["T"]
        matches=per_width.setdefault(bits,{})
        if tokens in matches or not isinstance(tokens,int) or tokens<=0:
            raise ValueError("Expected a single frozen schedule for each positive token count")
        matches[tokens]=route
    updates={}
    for bits, matches in per_width.items():
        launches,view=layer._entries[bits]
        selected={}
        for tokens,route in matches.items():
            config=slice_config(layer.words.shape[2],layer.words.shape[1]*16,bits,layer.bias is not None,
                                bulk=route["bulk"],zip_digits=route["zip"])
            entry=HummingKernel.prepare_kernels(config.to_str(),tuning_config=route["tuning"],device=layer.words.device)
            _,_,kid,sms=entry.reshape(4).tolist()
            selected[tokens]=(kid,sms)
        rows=replace_exact_rows(launches.reshape(-1,4).tolist(),selected)
        updates[bits]=(torch.tensor(rows,dtype=torch.int64,device="cpu").reshape(-1),view)
    layer._entries.update(updates)
    return layer
