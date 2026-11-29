"""Closed-loop LIBERO Panda probe with the unchanged CogACT Base Fractal head."""

import argparse
import csv
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from cogact import CHECKPOINT, UNNORM, digest, load_policy, protocol, sha, write
from cogact_sbq import PIPELINE_SHA, WEST, PairedCogACTPipeline, ReuseController, install_a16


HORIZON=520
CONSUME=8
SETTLE=10
SEED_BASE=20261129
VARIANTS=("original","floor4")
CONTROLS=("dx_world","dy_world","dz_world","rx_world","ry_world","rz_world","close_gripper")
REFERENCES={
    "cogact_action_interpretation":"https://github.com/microsoft/CogACT/blob/main/sim_cogact/cogact_policy.py",
    "source_controller":"https://github.com/simpler-env/ManiSkill2_real2sim/blob/main/mani_skill2_real2sim/agents/controllers/pd_ee_pose.py",
    "source_controller_config":"https://github.com/simpler-env/ManiSkill2_real2sim/blob/main/mani_skill2_real2sim/agents/configs/google_robot/defaults.py",
    "target_controller_config":"https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/controllers/config/osc_pose.json",
    "target_gripper":"https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/models/grippers/panda_gripper.py",
    "chunk_cadence":"https://huggingface.co/guanweifan/CogACT-LIBERO",
}


def setup_suite():
    sys.path.append(os.environ["COGACT_LIBERO_DEPENDENCIES"])
    import libero.libero
    from libero.libero import benchmark

    libero.libero._assets_path_cache=libero.libero.get_libero_path("assets")
    return benchmark.get_benchmark_dict()["libero_10"](task_order_index=0)


def make_env(suite,task_id,init_id):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task=suite.get_task(task_id)
    initial=suite.get_task_init_states(task_id)[init_id]
    seed=SEED_BASE+task_id*1000+init_id
    random.seed(seed)
    np.random.seed(seed)
    env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file),
                           camera_heights=256,camera_widths=256,horizon=HORIZON+SETTLE+1)
    try:
        env.seed(seed)
        env.reset()
        obs=env.set_init_state(initial)
        for _ in range(SETTLE):
            obs,*_=env.step([0,0,0,0,0,0,-1])
        return env,obs,task,digest(np.asarray(initial)),seed
    except BaseException:
        env.close()
        raise


def front_view(observation):
    return np.ascontiguousarray(observation["agentview_image"][::-1,::-1,:3])


def robot_state(observation):
    q=torch.as_tensor(observation["robot0_eef_quat"],dtype=torch.float32)
    w=q[3].clamp(-1,1)
    scale=torch.sqrt(torch.clamp(1-w*w,min=0))
    rotation=(q[:3]/scale)*2*torch.acos(w) if scale>1.e-10 else torch.zeros(3,dtype=torch.float32)
    return np.concatenate((observation["robot0_eef_pos"],rotation.numpy(),observation["robot0_gripper_qpos"]))


class FractalToPanda:
    def __init__(self,env):
        robot=env.env.robots[0]
        controller=robot.controller
        self.base_rotation=np.asarray(env.env.sim.data.get_body_xmat(robot.robot_model.root_body)).reshape(3,3).copy()
        self.input_low=np.asarray(controller.input_min).copy()
        self.input_high=np.asarray(controller.input_max).copy()
        self.output_low=np.asarray(controller.output_min).copy()
        self.output_high=np.asarray(controller.output_max).copy()
        if (type(controller).__name__,type(robot.gripper).__name__,controller.control_dim,controller.use_delta)!=(
                "OperationalSpaceController","PandaGripper",6,True):
            raise ValueError("Expected LIBERO's Panda delta pose and one-dimensional gripper")
        np.testing.assert_allclose(self.base_rotation.T@self.base_rotation,np.eye(3),rtol=0,atol=1.e-10)
        np.testing.assert_allclose(np.linalg.det(self.base_rotation),1,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(self.input_high,np.ones(6))
        np.testing.assert_array_equal(self.input_low,-self.input_high)
        np.testing.assert_array_equal(self.output_high,[.05,.05,.05,.5,.5,.5])
        np.testing.assert_array_equal(self.output_low,-self.output_high)
        trial=np.array([[.01,-.02,.03,.05,-.04,.03,1.],[-.12,0.,.03,0.,0.,0.,0.]])
        converted,physical,clipped=self.convert(trial)
        np.testing.assert_allclose(np.stack([controller.scale_action(row[:6]) for row in converted]),
                                   np.clip(physical,self.output_low,self.output_high),rtol=0,atol=2.e-8)
        np.testing.assert_array_equal(converted[:,6],[-1,1])
        assert not clipped[0].any() and clipped[1].any()

    def convert(self,chunk):
        if chunk.shape[-1:]!=(7,) or not np.isfinite(chunk).all() or not np.isin(chunk[:,6],(0,1)).all():
            raise ValueError("Invalid unnormalized CogACT Fractal action")
        # CogACT's documented default Euler convention is static XYZ, which
        # scipy spells with a lower-case sequence. Align robot base axes,
        # then express the same physical deltas in Panda's OSC world frame.
        rotation=Rotation.from_euler("xyz",chunk[:,3:6]).as_rotvec()
        physical=np.concatenate((chunk[:,:3]@self.base_rotation.T,rotation@self.base_rotation.T),axis=1)
        command=self.input_low+(physical-self.output_low)*(self.input_high-self.input_low)/(self.output_high-self.output_low)
        clipped=(command<self.input_low)|(command>self.input_high)
        arms=np.clip(command,self.input_low,self.input_high)
        return np.concatenate((arms,1-2*chunk[:,6:]),axis=1).astype(np.float32),physical,clipped

    def receipt(self):
        return dict(scope="CogACT Base Fractal to LIBERO Panda zero-shot diagnostic",
                    unnorm_key=UNNORM,base_basis="align Google robot base XYZ to Panda base XYZ, then rotate into OSC world",
                    panda_base_to_world=self.base_rotation.tolist(),
                    translation="Cartesian world deltas in metres",orientation="extrinsic xyz Euler to world rotation vector in radians",
                    input_bounds=[self.input_low.tolist(),self.input_high.tolist()],
                    output_bounds=[self.output_low.tolist(),self.output_high.tolist()],
                    gripper={"fractal":"open=1,close=0","panda":"open=-1,close=1"},
                    control_rate="LIBERO OSC environment default; Google Robot training/control cadence is a separate domain",
                    consumed_per_query=CONSUME,no_action_ensemble=True,sources=REFERENCES,
                    zero_shot_caveat="Robot dynamics, embodiment, visual and task distributions differ from CogACT's published Fractal evaluation.")


def request(observation,task,sequence,query,frame,seed):
    front=front_view(observation)
    noise=torch.randn((1,16,7),dtype=torch.float32,generator=torch.Generator().manual_seed(seed))
    meta=dict(index=query,sequence=sequence,query=query,frame=frame,stride=CONSUME,instruction=task.language,
              sequence_start=(query==0),seed=seed,front_sha256=digest(front),noise_sha256=digest(noise.numpy()))
    return meta,Image.fromarray(front),front,robot_state(observation),noise


def query_model(engine,item,controller):
    floor=engine.port.vlm_floor4_active
    engine.use_audit=True
    started=perf_counter_ns()
    before=engine.graph_stats["captures"]
    action,evidence=engine.query(item,0,controller)
    elapsed=(perf_counter_ns()-started)/1.e6
    if evidence["graph_replays"]!=1 or evidence["output_shape"]!=[16,7] or action.shape!=(16,7):
        raise ValueError("Unexpected CogACT action geometry or CUDA Graph replay")
    checked=engine.last_router.check()
    assert len(checked["selected"])==93 and tuple(checked["selected"][-10:])==engine.depths
    labels,original=engine.original_vlm_router
    assert checked["labels"]==labels and engine.last_router.original_widths==original
    executed=checked["selected"][:83]
    assert executed==[4 if floor and bit==2 else bit for bit in original[:83]]
    assert checked["selected"][83:]==original[83:]
    evidence["locked_gpu_widths"]=checked["selected"]
    evidence["gpu_scorer_feature_rms"]=checked["feature_rms"]
    evidence["graph_entry_id"]=engine.audit_graphs.index(engine.last_router)
    evidence["vlm_floor"]=dict(original_widths=original[:83],executed_widths=executed,
                               slot_labels=labels[:83],promotions=original[:83].count(2) if floor else 0,
                               action_denoise_widths=checked["selected"][83:])
    engine.use_audit=False
    return action,{**item[0],**evidence,"query_ms":elapsed,"new_graphs":engine.graph_stats["captures"]-before}


def prepare_engine(suite,tasks,out):
    from flash_rt.models.cogact.pipeline import CogACTPipeline
    from flash_rt.models.cogact.slice_dit import install_policy_stages
    from qg128_native_port import NativePort

    assert torch.cuda.get_device_name()=="NVIDIA GeForce RTX 5090"
    assert sha(Path(inspect.getfile(CogACTPipeline)))==PIPELINE_SHA
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    core=load_policy()
    state=SimpleNamespace(current=-1)
    port=NativePort()
    assert port.routed and port.action_chain and port.fp8_trials==20
    banks=install_a16(core,state,port)
    stages=install_policy_stages(core,"cogact")
    engine=PairedCogACTPipeline(core,state,port)
    port.vlm_floor4_active=False
    engine.shared_fp8_runner=port.run
    baseline=Path(os.environ["QG128_COGACT_BASELINE_ROUTER"])
    audit=json.loads(baseline.read_bytes())
    labels=audit["labels"]
    original=audit["requests"][0]["selected_widths"]
    assert len(labels)==len(original)==93 and all(label.startswith("vlm.") for label in labels[:83])
    assert all(row["selected_widths"]==original for row in audit["requests"])
    assert original[:83].count(2)==23 and tuple(original[83:])==engine.depths
    engine.original_vlm_router=labels,original
    manifest=json.loads((WEST/"cogact/banks.json").read_bytes())
    widths={tuple(bank["members"]):bank["depths"] for bank in manifest}
    promoted=[]
    for bank in banks:
        members=tuple(bank["members"])
        previous=widths[members]
        assert bank["bits"]==previous
        if previous==[2] and all(name.startswith("vlm.") for name in members):
            slot=next(label for label in labels[:83] if all(name.startswith(label+".") for name in members))
            assert original[labels.index(slot)]==2
            padded=bank["backend"]=="PaddedFragmentSliceLinear"
            assert padded==(members in port.shared_padded_widths)
            promoted.append(dict(members=members,backend=bank["backend"],slot=slot,old_bits=2,executed_bits=4,
                                 selection="GPU-selected padded W4 branch" if padded else "GPU-selected native W4 branch"))
    assert len(promoted)==92 and Counter(row["selection"] for row in promoted)=={
        "GPU-selected native W4 branch":78,"GPU-selected padded W4 branch":14}
    floor_proof=dict(source=str(baseline),sha256=sha(baseline),old_widths=original,
                     planned_widths=[4 if i<83 and bit==2 else bit for i,bit in enumerate(original)],
                     slot_labels=labels,vlm_slots=83,promoted_slots=23,promoted_banks=promoted,
                     unmodified_action_widths=list(engine.depths),receipt_mode="same audited CUDA Graph executables for both variants")
    starts=[]
    models=CHECKPOINT.parents[3]
    hub=json.loads((models/"weights/cogact/pinned_hub_file_metadata.json").read_bytes())
    checkpoint_file=next(row for row in hub["siblings"] if row["rfilename"]=="checkpoints/CogACT-Base.pt")
    assert CHECKPOINT.stat().st_size==checkpoint_file["size"]
    for task_id in tasks:
        env,observation,task,_,seed=make_env(suite,task_id,0)
        try:
            starts.append((task_id,observation,task,seed))
            FractalToPanda(env)
        finally:
            env.close()
    # Discover the FP8 GEMM shapes of both task prompts with D2 full compute
    # before D1 can capture any graph. The same runner stays frozen thereafter.
    warmup=[]
    for task_id,obs,task,seed in starts:
        controller=ReuseController(False,engine.depths)
        item=request(obs,task,f"warmup-{task_id}",0,0,seed*1000)
        _,row=query_model(engine,item,controller)
        warmup.append(row)
    port.fp8_frozen=True
    engine.frozen_fp8_shapes=frozenset(port.fp8_shapes)
    for task_id,obs,task,seed in starts:
        controller=ReuseController(True,engine.depths)
        for i in range(4):
            item=request(obs,task,f"warmup-{task_id}",i,i*CONSUME,seed*1000+i)
            _,row=query_model(engine,item,controller)
            warmup.append(row)
    engine.frozen_graph_entries=len(engine.entries)
    assert engine.frozen_graph_entries==len(engine.audit_graphs)==8
    assert len(port.shared_padded_widths)==14 and all(bits=={2,4} for bits in port.shared_padded_widths.values())
    write(out/"policy.json",dict(**protocol(core),checkpoint=str(CHECKPOINT),checkpoint_repo=hub["id"],
        checkpoint_revision=hub["sha"],checkpoint_archive_sha256=checkpoint_file["lfs"]["sha256"],
        fp8_cache="one native GemmRunner in this process, frozen after warming both task prompts with D2",
        fp8_tuned_shapes=sorted(port.fp8_shapes),precision="93 locked live CUDA Graph scorer slots",router_depth=list(engine.depths),
        vlm_floor=floor_proof,
        frozen_graph_entries=engine.frozen_graph_entries,
        padded_capture_widths=[dict(members=members,depths=sorted(bits)) for members,bits in port.shared_padded_widths.items()],
        pipeline_sha256=PIPELINE_SHA,native_install=banks,native_stage=stages,denoise=port.denoise_receipt(),warmup=warmup))
    return engine


def set_variant(engine,variant):
    engine.port.vlm_floor4_active=variant=="floor4"
    assert engine.port.run is engine.shared_fp8_runner
    assert engine.port.fp8_frozen and engine.port.fp8_shapes==engine.frozen_fp8_shapes
    for timed,*_ in engine.entries.values():
        timed.set_vlm_floor4(engine.port.vlm_floor4_active)
    for audited in engine.audit_graphs:
        audited.set_vlm_floor4(engine.port.vlm_floor4_active)


def run_episode(engine,suite,task_id,init_id,arm,root):
    name=f"t{task_id}-e{init_id}"
    folder=root/arm/name
    folder.mkdir(parents=True,exist_ok=False)
    controller=ReuseController(arm=="D1",engine.depths)
    env,observation,task,init_sha,seed=make_env(suite,task_id,init_id)
    try:
        adapter=FractalToPanda(env)
        initial_front=front_view(observation)
        settled=np.asarray(env.get_sim_state()).copy()
        rows,chunks,commands,physical,clipped,positions,rewards=[],[],[],[],[],[],[]
        hit_by_step=Counter()
        success=bool(env.check_success())
        termination="initial_state_succeeds" if success else "horizon"
        step=0
        started=perf_counter_ns()
        while step<HORIZON and not success:
            index=len(rows)
            item=request(observation,task,name,index,step,seed*1000+index)
            action,row=query_model(engine,item,controller)
            if row["new_graphs"]:
                raise ValueError(f"Unexpected new Graph in {root.name} {arm} {name} q{index}")
            normalized,physical_delta,limited=adapter.convert(action)
            used=0
            chunks.append(action.copy())
            for action_step in range(min(CONSUME,HORIZON-step)):
                positions.append(np.asarray(observation["robot0_eef_pos"]).copy())
                control=normalized[action_step]
                observation,reward,done,_=env.step(control)
                commands.append(control.copy())
                physical.append(physical_delta[action_step].copy())
                clipped.append(limited[action_step].copy())
                rewards.append(float(reward))
                step+=1
                used+=1
                success=bool(env.check_success())
                if success or done:
                    termination="success" if success else "environment_done_without_success"
                    break
            rows.append({**row,"executed_action_slots":list(range(used)),
                         "actuator_clips":limited[:used].sum(axis=0).tolist()})
            for event in row["events"]:
                hit_by_step[event["route"],event["step"]]+=1
            if done:
                break
        totals={name:sum(v for (route,_),v in hit_by_step.items() if route==name) for name in ("step","chunk","compute")}
        assert not rows or rows[0]["chunk_hits"]==0
        assert arm!="D2" or (totals["step"]==totals["chunk"]==0 and totals["compute"]==10*len(rows))
        assert sum(totals.values())==10*len(rows)
        if rows:
            from cogact_sbq import verify_rows
            verify_rows([dict(row,rep=0) for row in rows],arm=="D1",[(row,) for row in rows])
        terminal=np.asarray(env.get_sim_state()).copy()
        np.savez_compressed(folder/"trajectory.npz",native_fractal_actions=np.asarray(chunks),
            applied_controls=np.asarray(commands),physical_world_deltas=np.asarray(physical),clipped=np.asarray(clipped),
            eef_positions=np.asarray(positions),rewards=np.asarray(rewards),initial_front=initial_front,
            settled_sim=settled,terminal_sim=terminal,terminal_front=front_view(observation))
        write(folder/"queries.json",rows)
        summary=dict(model="CogACT Base Fractal zero-shot",variant=root.name,arm=arm,status="COMPLETE",episode=name,task_id=task_id,
            init_id=init_id,task=task.language,instruction=task.language,seed=seed,initial_state_sha256=init_sha,
            settled_state_sha256=digest(settled),initial_camera_sha256=digest(initial_front),terminal_state_sha256=digest(terminal),
            success=success,terminal_reason=termination,steps=step,sim_steps=step,simulator_steps=step,queries=len(rows),
            path=str(folder.relative_to(root)),
            query_noise_sha256=[row["noise_sha256"] for row in rows],query_seeds=[row["seed"] for row in rows],
            step_hits=totals["step"],chunk_hits=totals["chunk"],computed_steps=totals["compute"],
            graph_replays=sum(row["graph_replays"] for row in rows),new_graphs=sum(row["new_graphs"] for row in rows),
            actuator_clip_counts=np.asarray(clipped,dtype=np.int32).reshape(-1,6).sum(0).tolist(),
            promoted_vlm_slots=sum(row.get("vlm_floor",{}).get("promotions",0) for row in rows),
            actual_vlm_w2_slots=sum(row.get("vlm_floor",{}).get("executed_widths",[]).count(2) for row in rows),
            hit_counts_by_step={route:[hit_by_step[route,i] for i in range(10)] for route in totals},
            simulator="LIBERO-10 / MuJoCo / Panda OSC_POSE",consumed_per_query=CONSUME,horizon=HORIZON,
            elapsed_s=(perf_counter_ns()-started)/1.e9,adapter=adapter.receipt())
        write(folder/"episode.json",summary)
        print("EPISODE",root.name,arm,name,success,step,len(rows),totals,flush=True)
        return summary
    finally:
        env.close()


def run_smoke(suite,out):
    runs=[]
    for task_id in (0,9):
        env,obs,task,initial,seed=make_env(suite,task_id,0)
        try:
            settled=digest(np.asarray(env.get_sim_state()))
            adapter=FractalToPanda(env)
            control,_,_=adapter.convert(np.array([[0.01,0,0,0,0,0,1.]]))
            prior=np.asarray(obs["robot0_eef_pos"]).copy()
            after,*_=env.step(control[0])
            motion=(np.asarray(after["robot0_eef_pos"])-prior)@adapter.base_rotation
            runs.append(dict(task_id=task_id,task=task.language,initial_state_sha256=initial,settled_state_sha256=settled,
                seed=seed,initial_front=digest(front_view(obs)),mapped_control=control[0].tolist(),
                observed_eef_base_delta_m=motion.tolist(),controller_freq=env.env.control_freq,adapter=adapter.receipt()))
            assert motion[0]>0
        finally:
            env.close()
    write(out/"simulator-adapter-smoke.json",dict(status="PASS",tasks=runs))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    suite=setup_suite()
    torch.set_num_threads(4)
    run_smoke(suite,args.out)
    if args.smoke:
        return
    tasks=(0,9)
    engine=prepare_engine(suite,tasks,args.out)
    records={variant:[] for variant in VARIANTS}
    mask_ticks=0
    for task_index,task_id in enumerate(tasks):
        for init_id in range(5):
            arms=("D2","D1") if (task_index+init_id)%2==0 else ("D1","D2")
            variants=VARIANTS if (task_index+init_id)%2==0 else VARIANTS[::-1]
            pair=[]
            for variant_index,variant in enumerate(variants):
                set_variant(engine,variant)
                mask_ticks+=1
                order=arms if variant_index==0 else arms[::-1]
                current=[run_episode(engine,suite,task_id,init_id,arm,args.out/variant) for arm in order]
                records[variant].extend(current)
                pair.extend(current)
            for other in pair[1:]:
                for key in ("initial_state_sha256","settled_state_sha256","initial_camera_sha256","seed","instruction"):
                    assert pair[0][key]==other[key],(task_id,init_id,key,pair[0][key],other[key])
                for a,b in zip(pair[0]["query_noise_sha256"],other["query_noise_sha256"]):
                    assert a==b,(task_id,init_id,"unpaired noise")
            write(args.out/"progress.json",dict(completed=sum(map(len,records.values())),episodes=records))
    assert len(engine.entries)==engine.frozen_graph_entries and engine.port.run is engine.shared_fp8_runner
    assert engine.port.fp8_shapes==engine.frozen_fp8_shapes and engine.port.fp8_frozen
    run_git=subprocess.check_output(["git","-C",os.environ["COGACT_LIBERO_SOURCE"],"rev-parse","HEAD"],text=True).strip()
    results={variant:write_summary(args.out/variant,records[variant],tasks,run_git) for variant in VARIANTS}
    write(args.out/"summary.json",dict(status="PASS",results=results,same_native_fp8_gemm_runner=True,
          frozen_fp8_shapes=sorted(engine.frozen_fp8_shapes),shared_graph_executables=engine.frozen_graph_entries,
          live_variant_mask_sets=mask_ticks,variants=list(VARIANTS),verified_cases=10,
          shared_packed_qg128_banks=389,protocol_comparison="same process, runner and route graph executables"))


def write_summary(out,records,tasks,run_git):
    csv_keys=("arm","episode","task_id","init_id","seed","status","success","terminal_reason","sim_steps","queries",
              "step_hits","chunk_hits","computed_steps","graph_replays","new_graphs","initial_state_sha256","settled_state_sha256")
    with (out/"episodes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=csv_keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    counts={arm:dict(episodes=sum(r["arm"]==arm for r in records),
                     successes=sum(r["success"] for r in records if r["arm"]==arm),
                     queries=sum(r["queries"] for r in records if r["arm"]==arm),
                     step_hits=sum(r["step_hits"] for r in records if r["arm"]==arm),
                     chunk_hits=sum(r["chunk_hits"] for r in records if r["arm"]==arm),
                     computed_steps=sum(r["computed_steps"] for r in records if r["arm"]==arm),
                     promoted_vlm_slots=sum(r["promoted_vlm_slots"] for r in records if r["arm"]==arm),
                     actual_vlm_w2_slots=sum(r["actual_vlm_w2_slots"] for r in records if r["arm"]==arm)) for arm in ("D1","D2")}
    write(out/"summary.json",dict(status="PASS",results=counts,scope="CogACT Base Fractal zero-shot through a physical action-space adapter",
        tasks=list(tasks),horizon=HORIZON,settle_steps=SETTLE,action_chunk_consumed=CONSUME,controls=list(CONTROLS),
        seed_rule="episode=20261129+1000*task+init; query=1000*episode+index",libero_git=run_git,episodes=records))
    return counts


if __name__=="__main__":
    main()
