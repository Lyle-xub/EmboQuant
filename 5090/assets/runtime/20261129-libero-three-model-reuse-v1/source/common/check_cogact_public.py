"""Check the public FlashRT CogACT registry with CUDA hidden."""

import argparse
from hashlib import sha256
from inspect import signature
import json
import os
from pathlib import Path
import subprocess
import sys


PUBLIC_REV = "f0653da8ed18505d2bd2177c78f9eac6cb6626ee"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    repo = args.checkout.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if revision != PUBLIC_REV:
        raise ValueError(f"Unexpected public revision {revision}")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(repo))
    from flash_rt import api

    if Path(api.__file__).resolve() != repo / "flash_rt/api.py":
        raise RuntimeError("Different FlashRT checkout imported")
    checks = []
    for fp16 in (False, True):
        try:
            api.load_model(checkpoint="/nonexistent-cogact-probe", config="cogact", framework="torch",
                           hardware="rtx_sm120", use_fp8=False, use_fp16=fp16)
        except ValueError as err:
            if not str(err).startswith("Unknown config: cogact"):
                raise
            checks.append(dict(use_fp8=False, use_fp16=fp16, exception=type(err).__name__, error=str(err)))
        else:
            raise RuntimeError("Registry accepted CogACT")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision], cwd=repo, text=True).splitlines()
    if any("cogact" in name.lower() for name in paths):
        raise ValueError("Public source contains a CogACT path")
    sources = {}
    for name in ("flash_rt/api.py", "README.md", "USAGE.md", "docs/stable_api.md"):
        contents = (repo / name).read_bytes()
        sources[name] = dict(sha256=sha256(contents).hexdigest(), cogact_mentions=contents.lower().count(b"cogact"))
    if any(record["cogact_mentions"] for record in sources.values()):
        raise ValueError("Public docs or API contain a CogACT reference")
    print(json.dumps(dict(revision=revision, method="Actual public load_model calls in the existing Python environment, CUDA hidden",
                          api_signature=str(signature(api.load_model)), source_tree_entries=len(paths),
                          checks=checks, sources=sources, gpu_used=False), indent=2))


if __name__ == "__main__":
    main()
