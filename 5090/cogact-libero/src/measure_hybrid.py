"""Paired live MoBiQuant/FP8 whole-query D1 and D2 measurements on Xubo."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PIL import Image
import torch


ARMS = ("D1", "D2")
ROUTES = ("compute", "step", "chunk")
WIDTHS = {2, 4, 6, 8}
FIXTURE_SHA = "8b4e487c0b47f2bb853ef155be94abf51b7e9f61d14b9421e01af81aaa767b59"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def fixtures(path):
    manifest = read(path.with_suffix(".json"))
    if sha256(path.read_bytes()).hexdigest() != FIXTURE_SHA or manifest["archive_sha256"] != FIXTURE_SHA:
        raise ValueError("Expected the actual frozen, bitwise-verified 4×5 source sequence archive")
    groups = {}
    with np.load(path, allow_pickle=False) as data:
        if (data["front"].shape != (20,256,256,3) or data["front"].dtype != np.uint8
                or data["noise"].shape != (20,1,16,7) or data["noise"].dtype != np.float32
                or data["state"].shape != (20,8)):
            raise ValueError("Wrong physical fixture shapes")
        for case, row in enumerate(manifest["queries"]):
            image, state, noise = (data[key][case].copy() for key in ("front","state","noise"))
            if (row["case"] != case or digest(image) != row["raw_front_sha256"] or digest(state) != row["state_sha256"]
                    or digest(noise) != row["noise_sha256"]):
                raise ValueError(("Frozen observation and request SHA diverged",case))
            rotated = np.ascontiguousarray(image[::-1,::-1,:])
            if digest(rotated) != row["historical_rotated_front_sha256"]:
                raise ValueError("Original West front image convention differs")
            request = dict(index=case, sequence=row["sequence"], query=row["query_index"], frame=row["action_index"], stride=8,
                           sequence_start=row["query_index"]==0,seed=row["seed"],instruction=row["instruction"],
                           front_sha256=digest(rotated),noise_sha256=row["noise_sha256"])
            native = (request,image,state,torch.from_numpy(noise))
            groups.setdefault(row["sequence"],[]).append((row,native))
    if (len(groups)!=4 or any([r[0]["action_index"] for r in seq]!=list(range(0,40,8)) for seq in groups.values())
            or len({row["raw_front_sha256"] for row in manifest["queries"]})!=20):
        raise ValueError("Expected four real separately ordered H8 sequences with distinct observations")
    return manifest, groups


def check_receipt(arm, row, receipt, prior):
    events = receipt["events"]
    labels = receipt["router_labels"]
    wanted, got = receipt["natural_widths"], receipt["actual_widths"]
    if (len(labels)!=61 or len(wanted)!=61 or len(got)!=61 or wanted!=got or set(got)-WIDTHS
            or not all(key.startswith("vlm.vision_backbone.") for key in labels[:51])
            or list(labels[51:])!=[f"denoise.{i}" for i in range(10)]):
        raise ValueError((arm,row["case"],"Expected actual live (unforced) 51 vision plus ten action hardware choices",receipt))
    if (len(events)!=10 or receipt["output_shape"]!=[16,7] or not receipt["graph_replays"]
            or [event["bits"] for event in events]!=got[51:]):
        raise ValueError((arm,row["case"],"Incomplete ten-step original action path",receipt))
    physical=got[:51]+[e["bits"] if e["route"]=="compute" else None for e in events]
    if receipt["physical_compute_widths"]!=physical or receipt["visual_tokens"]!=256:
        raise ValueError((arm,row["case"],"Unexpected physically executed widths or token count",receipt))
    tally=Counter(event["route"] for event in events)
    if (set(tally)-set(ROUTES) or sum(tally.values())!=10 or tally["step"]!=receipt["step_hits"]
            or tally["chunk"]!=receipt["chunk_hits"] or [e["step"] for e in events if e["route"]=="compute"]!=receipt["computed_steps"]):
        raise ValueError((arm,row["case"],"Correlated routes and actual computed/reused step counts differ",receipt))
    query = row["query_index"]
    if arm=="D2" and tally!={"compute":10}:
        raise ValueError((row["case"],"D2 must do all ten model evaluations"))
    if query==0 and (tally["chunk"] or (arm=="D1" and not receipt["cache_reset"])):
        raise ValueError((arm,row["case"],"Sequence boundary did not invalidate the source cache"))
    for idx,event in enumerate(events):
        route=event["route"]
        if event["step"]!=idx or event["executed_blocks"]!=(12 if route=="compute" else 0):
            raise ValueError((arm,row["case"],"Invalid actual DiT block count",event))
        if route=="compute":
            continue
        source_query, source_step = (query,idx-1) if route=="step" else (query-1,idx)
        if source_query<0 or source_step<0 or (event["source_sequence"],event["source_query"],event["source_step"])!=(row["sequence"],source_query,source_step):
            raise ValueError((arm,row["case"],"Incorrect real same-sequence residual source",event))
        source=(events if route=="step" else prior[source_query]["events"])[source_step]
        if source["route"]!="compute" or source["bits"]!=event["source_bits"] or source["bits"]!=event["bits"]:
            raise ValueError((arm,row["case"],"Residual was not actually computed at the same precision",event,source))
    return tally


def invoke(runtime, session, native, rep, *, verify_noise=False):
    torch.cuda.synchronize()
    start=perf_counter_ns()
    request, raw, state, noise = native
    image = np.ascontiguousarray(raw[::-1,::-1,:])
    noise_witness={} if verify_noise else None
    action, receipt = runtime.query((request,Image.fromarray(image),image,state,noise),rep,session,observed_noise=noise_witness)
    action=np.asarray(action,dtype=np.float64).copy()
    if action.shape!=(16,7) or not np.isfinite(action).all() or not np.isin(action[:,6],(0.,1.)).all():
        raise ValueError(("Invalid actual native decoded action",action.shape))
    action[:,6] = 1. - 2. * action[:,6]
    torch.cuda.synchronize()
    ms=(perf_counter_ns()-start)/1.e6
    if not np.isfinite(ms) or ms<=0:
        raise ValueError(("Invalid CPU action or whole-query duration", action.shape, ms))
    if verify_noise:
        if noise_witness.get("actual_noise_sha256")!=request["noise_sha256"]:
            raise ValueError("Untimed device noise witness did not match the actual source")
        receipt["device_input_witness"]=noise_witness
    return action, receipt, ms


def sequence_run(runtime, arm, requests, *, warm=False, profile=None, rep=-1):
    session=runtime.new_session(arm)
    out, prior=[],[]
    for row,native in requests:
        if profile:
            name=f"hybrid/{arm}/{row['sequence']}/{row['query_index']}"
            with profile(name):
                action, receipt, ms=invoke(runtime,session,native,rep)
        else:
            action, receipt, ms=invoke(runtime,session,native,rep,verify_noise=warm)
        check_receipt(arm,row,receipt,prior)
        if not warm and receipt["graph_captured"]:
            raise ValueError((arm,row["case"],"First graph capture inside measured work"))
        prior.append(receipt)
        out.append((action,receipt,ms))
    return out


def action_error(first, second):
    delta=np.abs(np.asarray(first,np.float64)[:,:6]-np.asarray(second,np.float64)[:,:6])
    return dict(pose_mae=float(delta.mean()),pose_max=float(delta.max()),first8_pose_mae=float(delta[:8].mean()),
                first8_gripper_mismatches=int(np.count_nonzero(first[:8,6]!=second[:8,6])))


def qualify_prompts(runtime, groups, out):
    engine=getattr(runtime,"engine",runtime)
    core=engine.core
    tokenizer=core.vlm.llm_backbone.tokenizer
    records=[]
    for task in (0,9):
        row,native=next(q[0] for q in groups.values() if q[0][0]["task"]==task)
        image=Image.fromarray(np.ascontiguousarray(native[1][::-1,::-1,:]))
        builder=core.vlm.get_prompt_builder()
        builder.add_turn(role="human",message=f"What action should the robot take to {row['instruction'].lower()}?")
        text=builder.get_prompt()
        untruncated=tokenizer(text,truncation=False,return_tensors="pt").input_ids
        full=torch.cat((untruncated,torch.tensor([[29871,2]],dtype=untruncated.dtype)),dim=1)
        _,_,got=engine.prepare(image,row["instruction"])
        got=got.detach().cpu()
        if not torch.equal(full,got):
            raise ValueError((task,"Native prepare clipped or changed original prompt tokens",list(full.shape),list(got.shape)))
        records.append(dict(task=task,instruction=row["instruction"],tokenizer_truncation=False,
            prompt_tokens=full.shape[1],total_language_rows=256+full.shape[1],
            expected_ids_sha256=digest(full.numpy()),native_prepare_ids_sha256=digest(got.numpy()),
            assistant_cognition_suffix=[29871,2]))
    save(out/"prompt-proof.json",dict(status="PASS",rows=records))


def score(out, runtime, groups, repeats, seed):
    rng=np.random.default_rng(seed)
    names=list(groups)
    orientation=rng.integers(0,2,size=len(names))
    rows, actual, actions=[],[],{}
    for rep in range(repeats):
        for idx in rng.permutation(len(names)).tolist():
            requests=groups[names[idx]]
            order=ARMS if (orientation[idx]+rep)%2==0 else ARMS[::-1]
            results={arm:sequence_run(runtime,arm,requests,rep=rep) for arm in order}
            for number,(d1,d2) in enumerate(zip(results["D1"],results["D2"],strict=True)):
                request=requests[number][0]
                sample={k:request[k] for k in ("task","init_id","sequence","case","query_index","action_index","seed")}
                sample.update(repetition=rep,first_arm=order[0],d1_ms=d1[2],d2_ms=d2[2],speedup=d2[2]/d1[2],**action_error(d1[0],d2[0]))
                for arm,(action,receipt,_) in zip(ARMS,(d1,d2),strict=True):
                    key=arm.lower()
                    sample.update({f"{key}_compute_steps":len(receipt["computed_steps"]),
                                   f"{key}_step_hits":receipt["step_hits"],f"{key}_chunk_hits":receipt["chunk_hits"]})
                    actual.append(dict(arm=arm,repetition=rep,case=request["case"],sequence=request["sequence"],
                                       query_index=request["query_index"],receipt=receipt))
                    actions[f"r{rep}-c{request['case']}-{arm}"]=action
                left,right=(pair[1]["actual_widths"] for pair in (d1,d2))
                sample.update(different_vision_choices=sum(a!=b for a,b in zip(left[:51],right[:51],strict=True)),
                              different_action_choices=sum(a!=b for a,b in zip(left[51:],right[51:],strict=True)))
                rows.append(sample)
    if len(rows)!=20*repeats:
        raise ValueError("Paired set is incomplete")
    with (out/"timing.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/"actions.npz",**actions)
    save(out/"events.json",actual)
    result={}
    for arm in ARMS:
        key=arm.lower()
        ms=[row[f"{key}_ms"] for row in rows]
        records=[row["receipt"] for row in actual if row["arm"]==arm]
        result[arm]=dict(p50_ms=float(np.median(ms)),p90_ms=float(np.quantile(ms,.9)),
             computed_steps=sum(row[f"{key}_compute_steps"] for row in rows),step_hits=sum(row[f"{key}_step_hits"] for row in rows),
             chunk_hits=sum(row[f"{key}_chunk_hits"] for row in rows),
             actual_vision_width_histogram=dict(Counter(bit for row in records for bit in row["actual_widths"][:51])),
             actual_action_width_histogram=dict(Counter(bit for row in records for bit in row["actual_widths"][51:])))
    return dict(status="PASS",paired_samples=len(rows),arms=result,
         p50_speedup=result["D2"]["p50_ms"]/result["D1"]["p50_ms"],median_paired_speedup=float(np.median([row["speedup"] for row in rows])),
         first8_pose_mae=float(np.mean([row["first8_pose_mae"] for row in rows])),
         first8_gripper_mismatches=sum(row["first8_gripper_mismatches"] for row in rows),
         different_vision_choices=sum(row["different_vision_choices"] for row in rows),
         different_action_choices=sum(row["different_action_choices"] for row in rows))


def profile(out,runtime,groups):
    from torch.profiler import ProfilerActivity,profile as profiler,record_function

    selected=[next(q for q in groups.values() if q[0][0]["task"]==task) for task in (0,9)]
    order=[]
    with profiler(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
        for requests in selected:
            for arm in ARMS:
                actual=sequence_run(runtime,arm,requests,profile=record_function)
                for (row,_),(_,receipt,_) in zip(requests,actual,strict=True):
                    order.append(dict(arm=arm,task=row["task"],sequence=row["sequence"],query_index=row["query_index"],
                         name=f"hybrid/{arm}/{row['sequence']}/{row['query_index']}",receipt=receipt))
    path=out/"graph-trace.json.gz"
    trace.export_chrome_trace(str(path))
    save(out/"profile-events.json",order)
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        events=json.load(stream)["traceEvents"]
    kernels=[event for event in events if event.get("cat")=="kernel"]
    launches=[event for event in events if event["name"]=="cudaGraphLaunch"]
    output=[]
    for row in order:
        marker,=[item for item in events if item["name"]==row["name"] and item.get("cat")=="user_annotation"]
        lo,hi=marker["ts"],marker["ts"]+marker["dur"]
        scope=sorted((item for item in kernels if lo<=item["ts"]<=hi),key=lambda v:v["ts"])
        count=len([item for item in launches if lo<=item["ts"]<=hi])
        begin=[i for i,event in enumerate(scope) if "cogact_fixed_language_begin" in event["name"]]
        end=[i for i,event in enumerate(scope) if "cogact_fixed_language_end" in event["name"]]
        if len(begin)!=1 or len(end)!=1 or begin[0]>=end[0]:
            raise ValueError((row["name"],"Missing fixed language GPU boundaries",begin,end))
        llm=scope[begin[0]:end[0]+1]
        fp8=sum("e4m3" in item["name"].lower() and ("gemm" in item["name"].lower() or "cutlass" in item["name"].lower()) for item in llm)
        llm_scores=sum(any(s in event["name"] for s in ("route_default_or_alternate","hybrid_action_route","tiny_activation_router")) for event in llm)
        vision_scores=sum("route_default_or_alternate" in event["name"] for event in scope)
        action_scores=sum("hybrid_action_route" in event["name"] for event in scope)
        action_receipts=sum("hybrid_action_store_receipt" in event["name"] for event in scope)
        normalizers=sum("qg128_cogact_residual_layernorm" in event["name"] for event in scope)
        expected_steps=len(row["receipt"]["computed_steps"])
        if (count!=row["receipt"]["graph_replays"] or fp8!=128 or llm_scores or vision_scores!=51 or action_scores!=10 or action_receipts!=10
                or normalizers!=23*expected_steps):
            raise ValueError((row["name"],"Physical Graph/scorers/FP8 and actual DiT block norm count",
                              count,fp8,llm_scores,vision_scores,action_scores,action_receipts,normalizers,expected_steps))
        output.append(dict(**{k:row[k] for k in ("task","sequence","arm","query_index")},graph_launches=count,
              fixed_language_fp8_gemms=fp8,fixed_language_scores=llm_scores,live_vision_action_scores=vision_scores+action_scores,
              live_vision_scores=vision_scores,live_action_scores=action_scores,physical_action_receipt_markers=action_receipts,
              actual_dit_residual_norms=normalizers,expected_dit_residual_norms=23*expected_steps,total_gpu_kernels=len(scope)))
    save(out/"trace-proof.json",dict(status="PASS",trace_sha256=sha256(path.read_bytes()).hexdigest(),rows=output))


@torch.inference_mode()
def main():
    from hybrid_runtime import build_runtime

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--model",choices=("installed-base","libero"),default="installed-base")
    parser.add_argument("--repetitions",type=int,default=5)
    parser.add_argument("--order-seed",type=int,default=20261129)
    args=parser.parse_args()
    if args.repetitions<3 or torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA GeForce RTX 5090":
        raise ValueError("Expected physical Xubo RTX 5090 and at least three real paired passes")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    path=args.fixtures or args.run/"inputs/frozen-sequences.npz"
    manifest,groups=fixtures(path)
    runtime=build_runtime(args.run,args.out,model=args.model)
    try:
        qualify_prompts(runtime,groups,args.out)
        warm={}
        for _ in range(2):
            for sequence,requests in groups.items():
                for arm in ARMS:
                    warm[f"{sequence}/{arm}"]=[r[1] for r in sequence_run(runtime,arm,requests,warm=True)]
        save(args.out/"warmup.json",warm)
        runtime.port.fp8_frozen=True
        frozen_shapes=sorted(runtime.port.fp8_shapes)
        setup=read(args.out/"hybrid-installation.json")
        setup["frozen_runtime_fp8_shapes"]=frozen_shapes
        setup["language_capture_proof"]=runtime.language.proof()
        save(args.out/"method.json",dict(model_subject=args.model,input_archive_sha256=manifest["archive_sha256"],
             setup=setup,timing="CPU raw image/instruction/state/noise through verified rotation/PIL and live GPU routing/cache handling/markers to synchronized CPU signed action",
             runtime_noise="Identical frozen CPU FP32 noise bytes for paired requests; device staging included, fresh RNG generation excluded",
             excluded=["first graph capture and warmup","allocating a fresh controller once per sequence", "post-timing validation/profiling/CSV writes"],
             sequence_rule="D1 and D2 run whole independently initialized sequences in randomized balanced order"))
        result=score(args.out,runtime,groups,args.repetitions,args.order_seed)
        profile(args.out,runtime,groups)
        if sorted(runtime.port.fp8_shapes)!=frozen_shapes:
            raise ValueError("A native MoBiQuant FP8 algorithm shape changed after warmup")
        save(args.out/"status.json",dict(**result,model_subject=args.model,checkpoint=setup["checkpoint"],repetitions=args.repetitions,order_seed=args.order_seed))
        print(result,flush=True)
    finally:
        close=getattr(runtime,"close",None)
        if close is not None:
            close()


if __name__=="__main__":
    main()
