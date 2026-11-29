"""Calibrate router scoring with archived images outside the timed LIBERO requests."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def calibration(model,root,evaluate,sets,dispatch):
    archive=(root.parent/"20261128-pi05-w4a4-chain/calibration/calibration.npz")
    manifest=json.loads(archive.with_suffix(".json").read_bytes())
    with archive.open("rb") as stream:
        sha=hashlib.file_digest(stream,"sha256").hexdigest()
    if sha!=manifest["sha256"] or len(manifest["records"])!=8:
        raise ValueError("Independent router calibration archive changed")
    rng=np.random.default_rng(2026112918)
    timed,audits=sets()
    scores=[[] for _ in audits]
    pinned=[]
    with np.load(root/"inputs/requests.npz",allow_pickle=False) as fixture:
        excluded={digest(a) for key in ("front","wrist","front224","wrist224") for a in fixture[key]}
    with np.load(archive,allow_pickle=False) as frames:
        for index,row in enumerate(manifest["records"]):
            front,wrist=frames[f"img_{index}"],frames[f"wrist_{index}"]
            if (digest(front)!=row["img_sha256"] or digest(wrist)!=row["wrist_sha256"] or
                    any(digest(a) in excluded for a in (front,wrist))):
                raise ValueError("Calibration observation failed holdout verification")
            dispatch(sample(model,evaluate[0],front,wrist,rng))
            for dst,graph in zip(scores,audits,strict=True):
                graph.check()
                raw=graph.features[:len(graph.labels)].cpu().numpy()
                dst.append(np.sqrt(np.maximum(raw.mean(axis=1),0)))
    cuts=[np.quantile(x,(.25,.50,.75),axis=0).T.astype(np.float32) for x in scores]
    for expected,g,a in zip(cuts,timed,audits,strict=True):
        g.calibrate(expected)
        a.calibrate(expected)
    if os.environ.get("QG128_ROUTER_LOCKED_ONLY")=="1":
        return dict(source_sha256=sha,calibration_n=8,images=manifest["records"],
                    graph_labels=[a.labels for a in audits],cuts=[a.tolist() for a in cuts],
                    locked_only=True)
    for a in audits:a.pin(False)
    try:
        for i,item in enumerate(evaluate):
            action=dispatch(item)
            if not np.isfinite(action).all() or action.shape!=(16,7):
                raise ValueError("Unpinned router returned an invalid action")
            pinned.append(dict(index=i,selected=[a.check(locked=False)["selected"] for a in audits],
                               action_sha256=digest(action),actions=action.tolist()))
    finally:
        for a in audits:a.pin(True)
    return dict(source_sha256=sha,calibration_n=8,images=manifest["records"],
                state_and_prompt="fixed model fixture condition, held-out RGB and independent noise",
                graph_labels=[a.labels for a in audits],cuts=[a.tolist() for a in cuts],
                unlocked=pinned)


def sample(model,reference,front,wrist,rng):
    if model=="groot":
        meta,obs,noise,state=reference
        videos={}
        for key,old in obs["video"].items():
            arr=front if key=="image" else wrist
            hw=old.shape[-3:-1]
            view=np.asarray(Image.fromarray(arr).resize((hw[1],hw[0]),Image.Resampling.BILINEAR))
            videos[key]=np.ascontiguousarray(view.reshape(old.shape))
        eps=torch.from_numpy(rng.standard_normal(noise.shape,dtype=np.float32)).to(dtype=noise.dtype)
        return meta,{**obs,"video":videos},eps,state
    meta,im,_,state,noise=reference
    image=Image.fromarray(front).resize(im.size,Image.Resampling.BILINEAR)
    eps=torch.from_numpy(rng.standard_normal(noise.shape,dtype=np.float32)).to(dtype=noise.dtype)
    return meta,image,np.asarray(image),state,eps
