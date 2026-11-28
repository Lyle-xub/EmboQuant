import os
import hashlib
import json
from pathlib import Path
import sys

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT
WORKSPACE_EARLY_ROOT = WORKSPACE_CODE_ROOT / "archive/early-experiments" if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_CODE_ROOT
WORKSPACE_CURRENT_ROOT = WORKSPACE_CODE_ROOT / "experiments/current" if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_CODE_ROOT

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/"dependencies/mobiquant-vla"
V1=WORKSPACE_EARLY_ROOT/"vla_sliceaware_20261126"
V2=WORKSPACE_EARLY_ROOT/"vla_sliceaware_v2_20261126"
V3=WORKSPACE_CURRENT_ROOT/"vla_sliceaware_v3_20261127"
DEPTHS={"groot":[8,4,4,8],"cogact":[8,6,6,4,4,2,2,4,6,8],"pi05":[8,6,4,2,2,2,4,4,6,8]}
BLOCKS={"groot":32,"cogact":12,"pi05":18}
METHODS=("native","stock4","stockmix","flash4","flashmix")


def init(model):
    sys.path[:0]=[str(ROOT/"FlashRT"),str(V2/"humming-source"),str(V3/"reuse"),
                  str(V3/"pipeline"),str(V2/"campaign"),str(V2/"eager"),str(V1/"policy")]
    import api
    from fixtures import PREV
    inventory=json.loads((PREV/"anyprecision/evidence"/model/"inventory.json").read_bytes())["layers"]
    return inventory


def read(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".writing")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def skipped(steps,policy):
    if policy=="off":return set()
    if policy=="crosswidth":return set(range(1,len(steps)-1,2))
    resolved=set()
    for step in range(1,len(steps)-1):
        if steps[step]==steps[step-1] and step-1 not in resolved:resolved.add(step)
    return resolved
