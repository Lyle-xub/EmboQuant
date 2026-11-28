"""Causal held-out sequences, including consecutive real Fractal camera frames."""
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

import numpy as np
import torch

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT

ROOT=Path(__file__).resolve().parents[1]
OLD=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/"dependencies/mobiquant-vla"
GPT=ROOT.parent/"vla_gptq_validation_20261125"
PREV=ROOT.parent/"vla_native_kernels_20261126"
sys.path[:0]=[str(OLD/"models_native"),str(OLD/"orchestration")]
REV="708617f5716c63fc0a327391492ea2b91977ae90"
FRAMES=(15,20,25,48,53,58,120,125,130)


def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".writing")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def materialize(out=None,anchors=None):
    import av
    import pyarrow.parquet as pq
    checkout=OLD/"models_native/Isaac-GR00T"
    rel="demo_data/simplerenv_fractal_sample/"
    def source(name):
        local=checkout/rel/name
        if local.is_file():return local.read_bytes()
        return urllib.request.urlopen(f"https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/{REV}/{rel}{name}",timeout=30).read()
    tasks={r["task_index"]:r["task"] for r in [json.loads(l) for l in source("meta/tasks.jsonl").decode().splitlines()]}
    out=Path(out) if out is not None else ROOT/"fixtures/fractal"
    anchors=Path(anchors) if anchors is not None else OLD/"models_native/assets"
    info=[]
    for ep in range(3):
        sources={}
        for kind,suffix in (("data/chunk-000","parquet"),("videos/chunk-000/observation.images.image","mp4")):
            name=f"{kind}/episode_{ep:06d}.{suffix}"
            ptr=checkout/rel/name
            content=source(name)
            expected=next(l.split(":")[1].strip() for l in content.decode().splitlines() if l.startswith("oid sha256:")) if content.startswith(b"version https") else hashlib.sha256(content).hexdigest()
            copy=out/f"ep{ep}.{suffix}";out.mkdir(parents=True,exist_ok=True)
            if not copy.exists():
                data=(urllib.request.urlopen(f"https://media.githubusercontent.com/media/NVIDIA/Isaac-GR00T/{REV}/{rel}{name}",timeout=40).read()
                      if content.startswith(b"version https") else content)
                if hashlib.sha256(data).hexdigest()!=expected:raise IOError(name)
                copy.write_bytes(data)
            if sha(copy)!=expected:raise IOError(name)
            sources[suffix]=expected
        rows=pq.read_table(out/f"ep{ep}.parquet").to_pylist()
        stride=min(8,(len(rows)-1)//2)
        if stride<1:raise ValueError("Fractal sequence too short")
        desired={0,stride,2*stride}
        with av.open(str(out/f"ep{ep}.mp4")) as video:
            for i,f in enumerate(video.decode(video=0)):
                if i not in desired:continue
                row=rows[i]
                if int(row["episode_index"])!=ep or int(row["frame_index"])!=i:raise ValueError("Frame metadata mismatch")
                image=f.to_ndarray(format="rgb24")
                state=np.asarray(row["observation.state"],np.float32)
                instruction=tasks[int(row["task_index"])]
                dest=out/f"ep{ep}-f{i}.npz"
                np.savez_compressed(dest,image=image,state=state,instruction=instruction)
                if ep==2 and i in (0,8):
                    with np.load(anchors/f"fractal_episode2_frame{i}.npz") as prior:
                        if not np.array_equal(image,prior["image"]) or not np.allclose(state,prior["state"]):
                            raise ValueError("Published observation differs from decoded source")
                info.append(dict(episode=ep,frame=i,query=i//stride,stride=stride,file=dest.name,sha256=sha(dest),source=sources))
        if sum(r["episode"]==ep for r in info)!=3:raise ValueError("Missing video frame")
    save(out/"manifest.json",dict(revision=REV,dataset=rel,rows=info))


def load_model(model):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=[]
    if model=="groot":
        from factory_groot import load
        core,run=load(frames=FRAMES)
        for i,f in enumerate(FRAMES):
            file=OLD/f"models_native/assets/droid_episode1_frame{f}.npz"
            with np.load(file,allow_pickle=False) as ar:
                image=tuple(ar[k][-1].copy() for k in ("wrist_left","exterior_1_left"))
                state=ar["state"].copy();prompt=str(ar["instruction"])
            seed=17000+100*(i//3)+i%3
            rows.append((dict(sequence=f"DROID-e1-s{i//3}",episode=1,frame=f,query=i%3,stride=5,seed=seed,file_sha256=sha(file),embodiment="OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT",
                              instruction=prompt),image,state,lambda i=i,s=seed:run(s,observation_index=i)))
    elif model=="cogact":
        from PIL import Image
        from factory_cogact import load
        core,_=load()
        root=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/'archive/early-experiments/vla_sliceaware_20261126/fixtures/fractal'
        for i,r in enumerate(json.loads((root/"manifest.json").read_text())["rows"]):
            file=root/r["file"]
            if sha(file)!=r["sha256"]:raise ValueError(file)
            with np.load(file,allow_pickle=False) as ar:
                image=ar["image"].copy();state=ar["state"].copy();prompt=str(ar["instruction"])
            pil=Image.fromarray(image,"RGB")
            seed=1701+i
            def call(im=pil,p=prompt,s=seed):
                torch.manual_seed(s)
                return core.predict_action(im,p,unnorm_key="fractal20220817_data",cfg_scale=1.5,use_ddim=True,num_ddim_steps=10)[0]
            rows.append((dict(sequence=f"Fractal-e{r['episode']}",episode=r["episode"],frame=r["frame"],query=r["query"],
                              stride=r["stride"],seed=seed,instruction=prompt,file_sha256=r["sha256"]),(image,),state,call))
    elif model=="pi05":
        sys.path.insert(0,str(GPT/"pi05"))
        from base import ASSETS,load,split,obs,noise
        core,proc,_=load()
        for r in sorted(split("test"),key=lambda r:(r["task"],r["query_id"])):
            ob=obs(r);nz=noise(r)
            task,q=int(r["task"]),int(r["query_id"])
            def call(o=ob,n=nz):
                return core.predict_action_chunk(proc.preprocess(o),noise=n)[0,:10,:7].detach().float().cpu().numpy()
            img=tuple(np.asarray(ob[k]) for k in ("front","wrist"))
            rows.append((dict(sequence=f"LIBERO-t{task}-e0",episode=0,query=q,frame=q,stride=1,seed=251100+100*task+q,
                              instruction=str(ob["instruction"]),file_sha256=sha(ASSETS/r["data_file"])),
                         img,np.asarray(ob["state"]).copy(),call))
    else:raise ValueError(model)
    if len(rows)!=9:raise ValueError(("expected nine held-out queries",model,len(rows)))
    return core.eval(),rows


def flatten(v):
    if isinstance(v,dict):return np.concatenate([np.asarray(v[k],np.float32).reshape(-1) for k in sorted(v)])
    return np.asarray(v,np.float32).reshape(-1)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output");p.add_argument("--anchors")
    a=p.parse_args();materialize(a.output,a.anchors)
