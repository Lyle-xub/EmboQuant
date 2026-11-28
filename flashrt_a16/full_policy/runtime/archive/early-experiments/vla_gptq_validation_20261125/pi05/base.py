from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import torch
D=Path(__file__).resolve().parent
WORKSPACE=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])
ASSETS=WORKSPACE/'archive/early-experiments/vla_gptq_validation_20261125/pi05'
LEGACY=WORKSPACE/'dependencies/mobiquant-vla/routing_lab'
sys.path[:0]=[str(LEGACY),str(D.parent/'shared')]
from run_pi05 import configure_paths
from lazy_checkpoint import lazy_load
from pi05_adapter import trace_layers

def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(p)

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def split(split_name):
    rows=json.loads((D/'split_manifest.json').read_text())['rows']
    cal={r['episode_id'] for r in rows if r['split']=='calibration'};test={r['episode_id'] for r in rows if r['split']=='test'}
    if cal&test:raise ValueError('episode leakage')
    return [r for r in rows if r['split']==split_name]

def obs(r):
    path=ASSETS/r['data_file']
    if sha(path)!=r['data_sha256']:
        # Alternate zip libraries may serialize the same arrays differently.
        # Accept only the frozen local per-field semantic digest, including dtype and shape.
        from lossless import h
        expected=json.loads((D/'semantic_manifest.json').read_text())[r['data_file']]
        with np.load(path,allow_pickle=False) as z: actual={k:h(z[k]) for k in expected}
        if actual!=expected:raise ValueError(('fixture checksum',path))
    with np.load(path,allow_pickle=False) as z:
        return {**{k:z[k] for k in ('front','wrist','state')},'instruction':str(z['instruction'])}

def noise(r):
    return torch.randn(1,50,32,device='cuda',generator=torch.Generator(device='cuda').manual_seed(r['seed']))

def load():
    configure_paths(LEGACY)
    from benchmarks.pi05_runtime import load_policy
    import safetensors.torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=safetensors.torch.load_file;safetensors.torch.load_file=lazy_load
    try:return load_policy(LEGACY/'jax-base-converted',precision='native',backend='original',diagnostic_after_s=900)
    finally:safetensors.torch.load_file=old
