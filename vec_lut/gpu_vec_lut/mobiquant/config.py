"""Explicit, reversible presets tuned on 512x512 and separately validated.

No input-dependent benchmark winner selection. Users can pass every field to
PreparedAMV; the original M3 baseline remains n_tile=32,m_tile=4,warps=4,builder=0.
"""
OPTIMIZED_PRESETS={
    2:dict(n_tile=8,m_tile=32,warps=8,builder=3,k_tile=8,unroll=0),
    4:dict(n_tile=8,m_tile=32,warps=8,builder=3,k_tile=1,unroll=0),
}

# Round 2: frozen after the explicit 512/2048 search; 768/1024/4096 are
# validation shapes. No online timing, mask inspection, or dense fallback.
def qgroup_preset(n,m,g):
    if n>=32 and m>=1024:
        return dict(m_tile=128 if g==2 else 256,warps=8,unroll=4)
    return dict(m_tile=32,warps=8 if g==2 else 4,unroll=32 if g==2 else 8)

def throughput_preset(n,m,k,g,qg):
    """Round 3 frozen training shapes: N32/M512 and N128/M2048 only.

    Split-K is bounded by the number of quantization groups. No mask inspection,
    online timings, or dense/direct fallback. Small N keeps the v0.6 kernel.
    """
    cfg=qgroup_preset(n,m,g)
    if n<32:return cfg
    target=8 if m>=1024 else 4
    groups=(k+qg-1)//qg
    splits=1
    while splits*2<=min(target,groups):splits*=2
    return dict(cfg,metadata_layout=int(m>=1024),code_batch=2 if m>=1024 else (8 if g==4 else 1),split_k=splits)


def full_table_preset(n,m,k,g,qg,fixed=4):
    """Round 4 frozen after 4096 tuning; no mask reads or timing in dispatch.

    Other shapes retain v0.7. Explicit user configurations still select the
    existing configurable qgroup path, or can request qgroup_full directly.
    """
    if n>=32 and m>=2048 and k>=2048 and g==4 and qg==128 and not (n<128 and fixed==1):
        return dict(m_tile=256,warps=2,lut_tile=1,channel_layout=2,
                    metadata_layout=1,split_k=8,specialize=1)
    return None
