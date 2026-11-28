"""Bind measured SM120 schedules to MoBiQuant projection shapes."""
import torch

from humming import dtypes
from humming.config import LayerConfig, WeightScaleType
from humming.kernel.humming import HummingKernel


def slice_config(shape_n, shape_k, bits, has_bias, *, bulk=False, zip_digits=False, intrinsic_broadcast=False):
    return LayerConfig(
        shape_n=shape_n, shape_k=shape_k, a_dtype=dtypes.bfloat16, c_dtype=dtypes.bfloat16,
        b_dtype=getattr(dtypes, f"uint{bits}"), bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128, weight_scale_type=WeightScaleType.GROUP,
        has_zero_point=True, is_fp_zero_point=True, has_bias=has_bias, mobiquant_slices=True,
        mobiquant_bulk=True if bulk else None, mobiquant_zip=True if zip_digits else None,
        mobiquant_intrinsic_broadcast=True if intrinsic_broadcast else None,
    )


def replace_interval_rows(default_rows, selected):
    """Overlay inclusive measured token intervals onto the (lower, upper] launch table."""
    ranges = sorted(selected)
    if any(not 1 <= first <= last <= (1 << 30) for first, last in ranges):
        raise ValueError("Each dispatch interval must contain a positive supported token count")
    if any(right[0] <= left[1] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("Measured MoBiQuant dispatch intervals overlap")
    remaining = {interval: interval[1] - interval[0] + 1 for interval in ranges}
    result=[]
    for lower, upper, kid, sms in default_rows:
        start=lower
        # The public launcher interprets a nonpositive upper bound as 2**30.
        limit=upper if upper>0 else 1<<30
        for interval in ranges:
            first, last = max(lower + 1, interval[0]), min(limit, interval[1])
            if first > last:
                continue
            if start < first - 1:
                result.append([start, first - 1, kid, sms])
            result.append([first - 1, upper if last==limit else last, *selected[interval]])
            start=last
            remaining[interval] -= last - first + 1
        if start < limit:
            result.append([start, upper, kid, sms])
    outside=[interval for interval,count in remaining.items() if count!=0]
    if outside:
        raise ValueError(f"Token counts outside the Humming dispatch range: {outside}")
    return result


def replace_exact_rows(default_rows, selected):
    """Split launch-table intervals at exact token counts."""
    return replace_interval_rows(default_rows,{(tokens,tokens): kernel for tokens,kernel in selected.items()})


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
        first,last=route.get("T_min",tokens),route.get("T_max",tokens)
        if not all(type(t) is int for t in (tokens,first,last)) or not 1<=first<=tokens<=last:
            raise ValueError("Expected a positive target token count inside its validated interval")
        matches=per_width.setdefault(bits,{})
        interval=(first,last)
        if interval in matches:
            raise ValueError("Expected a single frozen schedule for each interval")
        matches[interval]=route
    updates={}
    for bits, matches in per_width.items():
        launches,view=layer._entries[bits]
        selected={}
        for interval,route in matches.items():
            config=slice_config(layer.words.shape[2],layer.words.shape[1]*16,bits,layer.bias is not None,
                                bulk=route["bulk"],zip_digits=route["zip"],
                                intrinsic_broadcast=route.get("intrinsic_broadcast",False))
            entry=HummingKernel.prepare_kernels(config.to_str(),tuning_config=route["tuning"],device=layer.words.device)
            _,_,kid,sms=entry.reshape(4).tolist()
            selected[interval]=(kid,sms)
        rows=replace_interval_rows(launches.reshape(-1,4).tolist(),selected)
        updates[bits]=(torch.tensor(rows,dtype=torch.int64,device="cpu").reshape(-1),view)
    layer._entries.update(updates)
    return layer
