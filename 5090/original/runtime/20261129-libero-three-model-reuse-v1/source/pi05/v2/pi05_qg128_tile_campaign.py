"""Paired 55-switch CUDA Graph ablation with a device-resident frozen route."""

import json
import time

import numpy as np
import torch

from pi05_uniform_w4a4_fused import full


def run_tile_campaign(args, router, data, manifest, ids, identity):
    from pi05_qg128_tile_ffn import ARMS

    router.bank.ffn_arm=ARMS[0]
    full.sbq.save(args.out/"tuning.json",router.bank.tune_ffn(router.runtime))
    run_locked_campaign(args,router,data,manifest,ids,identity,ARMS,"ffn_arm",dict(
        activation="W2/W4 uses same NVFP4 values with BF16 MMA in inline kernel. W6/W8 uses FP8 MMA."))


def run_locked_campaign(args,router,data,manifest,ids,identity,arms,selector,experiment):
    from torch.profiler import ProfilerActivity, profile

    save=full.sbq.save
    runtime,bank,stream=router.runtime,router.bank,router.runtime.stream
    prior=args.run.parent/"20261129-pi05-qg128-stream/arms/pi05/prefetch-v2"
    old=json.loads((prior/"actual-config.json").read_text())
    if any(old[k]!=v for k,v in identity.items()):
        raise ValueError("The model, router or input differs from the frozen QG128 run")
    locked=json.loads((prior/"router-proof.json").read_text())
    widths=np.array([r["widths"] for r in locked["requests"]],dtype=np.int32)
    if widths.shape!=(8,55):
        raise ValueError("Expected an archived 55-slot route for every request")
    forced_table=torch.from_numpy(widths//2-1).cuda()
    router.forced=torch.empty(55,device="cuda",dtype=torch.int32)

    def force(index):
        router.forced.copy_(forced_table[index])

    def capture(arm,audit):
        setattr(bank,selector,arm)
        force(0)
        runtime.feed(*full.frozen_request(data,0))
        stream.synchronize()
        bank.stamps=stamp=bank.create_timing()
        try:
            graph,receipt=router.conditional_graph(audit)
        finally:
            bank.stamps=None
        return graph,stamp,receipt

    graphs,stamps,proof={}, {}, {}
    for arm in arms:
        audit,_,witness=capture(arm,True)
        graph,stamp,receipt=capture(arm,False)
        if witness!=receipt:
            raise ValueError("The timed graph does not match the audited graph")
        timings=[]
        for index in range(8):
            force(index)
            first=full.run_query(runtime,audit,data,index)
            real=router.executed.cpu().numpy().copy()
            second=full.run_query(runtime,graph,data,index)
            requested=router.desired.cpu().numpy().copy()
            if (not np.array_equal(real,widths[index]) or not np.array_equal(real,requested)
                    or not np.array_equal(first,second) or second.shape!=(10,7) or not np.isfinite(second).all()):
                raise ValueError(f"Invalid branch, replay, or actions for {arm} request {index}")
            timings.append(dict(index=index,widths=real.tolist(),marked_and_unmarked_actions_equal=True))
        graphs[arm],stamps[arm]=graph,stamp
        proof[arm]=dict(slots=locked["slots"],executed=timings,conditional_nodes=graph.nodes,branches=receipt)
        print("verified locked routes",arm,graph.nodes,flush=True)
    save(args.out/"route-proof.json",proof)

    # Verify the data at the physical pipeline buffers before timing.
    force(0)
    reads=full.qualify(runtime,data,manifest,ids,graphs[arms[0]])
    old_inputs=args.run.parent/"20261128-pi05-w4a4-residual-norm/arms/pi05/paired-v2/inputs-read.json"
    if reads!=json.loads(old_inputs.read_text())["fused-o-down"]:
        raise ValueError("Pipeline read a different input or noise")
    save(args.out/"inputs-read.json",reads)

    def invoke(arm,index):
        return full.run_query(runtime,graphs[arm],data,index)

    for index in range(8):
        force(index)
        for arm in arms:
            invoke(arm,index)
    samples=[]
    actions={arm:[] for arm in arms}
    for rep in range(manifest["repetitions"]):
        for index in range(8):
            force(index)
            shift=(rep+index)%len(arms)
            for arm in arms[shift:]+arms[:shift]:
                stream.synchronize()
                started=time.perf_counter_ns()
                value=invoke(arm,index)
                wall=(time.perf_counter_ns()-started)/1.e6
                a,b,c=bank.elapsed(stamps[arm])
                samples.append(dict(arm=arm,rep=rep,index=index,vision_ms=a,prefix_ms=b,decoder_ms=c,wall_ms=wall))
                actions[arm].append(value.copy())
    order=[dict(index=index,arm=arm) for index in (0,2,4,6) for arm in arms]
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        for row in order:
            force(row["index"])
            invoke(row["arm"],row["index"])
        stream.synchronize()
    if sum(p.count for p in prof.key_averages() if "GraphLaunch" in p.key)!=len(order):
        raise ValueError("Unexpected Graph replay count")
    prof.export_chrome_trace(str(args.out/"graph-trace.json.gz"))
    save(args.out/"profile-order.json",order)
    save(args.out/"samples.json",samples)
    np.savez_compressed(args.out/"actions.npz",**{k:np.stack(v) for k,v in actions.items()})
    save(args.out/"actual-config.json",dict(**identity,**bank.memory(),**experiment,status="PASS",reuse=False,arms=arms,
           forced_routes=widths.tolist(),
           router="all 55 GPU switches enabled with per-slot device force values",n_per_arm=24))
    print({arm:{k:float(np.median([r[k] for r in samples if r["arm"]==arm])) for k in ("prefix_ms","wall_ms")} for arm in arms},flush=True)
