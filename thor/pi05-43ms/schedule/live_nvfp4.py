"""Gate same-depth requantization on current Thor layer/operator measurements."""
import json


def qualify_backends(run,out,dense,frontend,banks,stages,palette=False):
    backends = {}
    proof = {}
    if tuple(stages)!=("prefix",) or not palette:
        raise ValueError("Expected the selected W2 prefix palette")
    if "prefix" in stages:
        from prefix_live_nvfp4 import qualify_prefix

        if palette:
            prefix,proof["prefix"] = qualify_prefix(run,dense,frontend,banks,palette_w2=True)
        else:
            prefix,proof["prefix"] = qualify_prefix(run,dense,frontend,banks)
        (out/"nvfp4-prefix-qualification.json").write_text(
            json.dumps(proof["prefix"],indent=2,allow_nan=False)+"\n")
        if prefix is not None:
            backends["prefix"] = prefix
    return backends,proof
