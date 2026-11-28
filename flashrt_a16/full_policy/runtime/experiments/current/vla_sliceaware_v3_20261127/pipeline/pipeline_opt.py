"""FlashRT-style execution state for the public π0.5 checkpoint and its W4 adapter."""
from collections import Counter, OrderedDict
from contextlib import contextmanager, ExitStack
import hashlib
import inspect
from pathlib import Path
import sys
from types import FunctionType, MethodType
from unittest.mock import patch

import torch

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT
WORKSPACE_EARLY_ROOT = WORKSPACE_CODE_ROOT / "archive/early-experiments" if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_CODE_ROOT

ROOT=Path(__file__).resolve().parents[1]
R1=WORKSPACE_EARLY_ROOT/"vla_sliceaware_20261126"
GRAPHS=R1/"frozen_reuse_v2" if R1.is_dir() else ROOT.parent/"sliceaware/reuse"


def fingerprint(value):
    raw=value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def signature(t):
    return (tuple(t.shape),t.dtype,t.device)


@contextmanager
def replace_forward(module,fn):
    """Temporarily override a fast-bound projection without rewriting its module registry."""
    if "forward" in getattr(module,"_modules",{}):
        if "forward" in vars(module):raise ValueError("Duplicate forward implementation")
        object.__setattr__(module,"forward",fn)
        try:yield
        finally:object.__delattr__(module,"forward")
    else:
        with patch.object(module,"forward",fn):yield

class StepState:
    """Store only proven input-independent results within this model's binding lifetime."""
    def __init__(self, core, step_count):
        self.model=core.model
        self.step_count=step_count
        self.step=None
        self.tensors={}
        self.current=None
        self.checked=[]
        self.suffix=self.model.suffix_embedder
        self.dense=[(n,m.dense) for n,m in self.model.named_modules()
                    if type(m).__name__=="FlashVLARMSNorm" and getattr(m,"dense",None) is not None]
        # The adaptive norms are registered under two paths on some builds.
        self.dense=list({id(m):(name,m) for name,m in self.dense}.values())
        if self.suffix.config.state_cond or len(self.dense)!=37:
            raise ValueError(("Expected π0.5 time-only conditioning",self.suffix.config.state_cond,len(self.dense)))
        self.contract={}
        self.invalidated=False

    @contextmanager
    def record(self):
        original_step=self.model.denoise_step
        original_suffix=self.suffix.forward
        count=0
        records={}
        def denoise(*args,**kwargs):
            nonlocal count
            self.step=count
            count+=1
            return original_step(*args,**kwargs)
        def suffix(state,actions,time):
            projected,pad,att,cond=original_suffix(state,actions,time)
            records[self.step,"suffix"]=(time.detach().clone(),pad.detach().clone(),att.detach().clone(),cond.detach().clone())
            return projected,pad,att,cond
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.model,"denoise_step",denoise))
            stack.enter_context(patch.object(self.suffix,"forward",suffix))
            for name,module in self.dense:
                original=module.forward
                def save(x,_name=name,_original=original):
                    y=_original(x)
                    key=(self.step,_name)
                    if key in records:raise ValueError(("Repeated modulation",key))
                    records[key]=(x.detach().clone(),y.detach().clone())
                    return y
                stack.enter_context(replace_forward(module,save))
            yield records
        self.step=None
        if count!=self.step_count or len(records)!=(1+len(self.dense))*self.step_count:
            raise ValueError(("Unexpected modulation coverage",count,len(records)))

    def qualify(self, labeled_queries):
        for label,query in labeled_queries:
            with self.record() as measured:query()
            if self.tensors:
                for key,tensors in measured.items():
                    if not all(torch.equal(x,y) for x,y in zip(tensors,self.tensors[key])):
                        parts=[(tuple(x.shape),str(x.dtype),float((x.float()-y.float()).abs().max()))
                               for x,y in zip(tensors,self.tensors[key])]
                        raise ValueError(("Time-dependent table not bitwise invariant",label,key,parts))
            else:self.tensors=measured
            self.checked.append(label)
        if len(self.checked)<2:raise ValueError("Two independent source observations required")
        self.contract={key:tuple(signature(x) for x in ts) for key,ts in self.tensors.items()}
        # The first dense input is the audited, shared condition tensor. Reading
        # it from each table row would keep a redundant copy per module.
        self.tensors={k:v if k[1]=="suffix" else (v[1],) for k,v in self.tensors.items()}

    @contextmanager
    def installed(self):
        if not self.tensors:raise RuntimeError("The timestep table has not been verified")
        with ExitStack() as stack:
            def suffix(state,actions,time):
                saved,pad,att,cond=self.tensors[self.step,"suffix"]
                if signature(time)!=signature(saved) or actions.shape[:2]!=pad.shape:
                    raise ValueError("Changed π0.5 time/mask contract")
                projected=self.suffix.action_in_proj(actions)
                return projected,pad,att,cond
            stack.enter_context(patch.object(self.suffix,"forward",suffix))
            for name,module in self.dense:
                def table(x,_name=name):
                    key=(self.step,_name)
                    if signature(x)!=self.contract[key][0]:raise ValueError(("Changed adaRMS input",key))
                    return self.tensors[key][0]
                stack.enter_context(replace_forward(module,table))
            yield

    def verify_schedule(self,times,batch):
        if self.invalidated or len(times)!=self.step_count:raise ValueError("Re-prepare the timestep table")
        for index,value in enumerate(times):
            observed=self.tensors[index,"suffix"][0]
            if not torch.equal(value.expand(batch),observed):
                raise ValueError(("The live timestep differs from the recorded schedule",index))

    def record_summary(self):
        return dict(steps=self.step_count,projections=len(self.dense),checks=self.checked,
                    modulation_calls_removed=len(self.dense)*self.step_count,
                    bytes=sum(t.nbytes for ts in self.tensors.values() for t in ts),
                    table_sha256={f"{step}:{name}":fingerprint(values[-1]) for (step,name),values in self.tensors.items()})


class LanguageState:
    """GPU storage for exact language token embeddings. Observation-dependent K/V is rebuilt."""
    def __init__(self,model,count=16):
        self.module=model.prefix_embedder._paligemma_model[0].language_model.embed_tokens
        self.limit=count
        self.values=OrderedDict()
        self.hits=0
        self.misses=0

    def get(self,tokens):
        weight=self.module.weight
        version=None if torch.is_inference(weight) else weight._version
        key=(tuple(tokens.shape),str(tokens.device),str(tokens.dtype),weight.data_ptr(),version,
             torch.is_autocast_enabled(),torch.get_autocast_dtype("cuda"),tokens.detach().cpu().numpy().tobytes())
        if key in self.values:
            self.hits+=1
            self.values.move_to_end(key)
        else:
            self.misses+=1
            self.values[key]=self.module(tokens).detach().clone()
            if len(self.values)>self.limit:self.values.popitem(last=False)
        return self.values[key]


class PiPipeline:
    def __init__(self,core,style,step_state=None):
        if style not in ("stage","single","folded","fused","fused_euler","fused_all","language","single_mask","single_folded"):raise ValueError(style)
        self.core=core
        self.model=core.model
        self.style=style
        self.step_state=step_state
        self.mode="graph"
        sys.path.insert(0,str(GRAPHS))
        from graphs import Graphs
        from flashvla.policies.pi05.utils import build_attention_mask_and_position_ids
        self.pool=Graphs()
        self.mask=build_attention_mask_and_position_ids
        self.cache=[layer.self_attn.attn for layer in self.model.layers]
        self.blocks=self.model.layers
        self.lang=LanguageState(self.model)
        self.decisions=Counter()
        source=inspect.getsource(self.model.sample_actions)
        if not all(token in source for token in ("x_t = x_t + dt * v_t","time = time + dt","reset_cache()")):
            raise ValueError("Checkpoint sampler has a different integration contract")
        self.original_step=self.model.denoise_step
        self.constants={}
        self.stack_proof=[]
        self.audit_blocks=False
        self.block_audits=[]
        self.invalidated=False

    def prefilling(self,args):
        images,img_masks,tokens,masks,embedding=args
        if embedding is None:x,pad,att=self.model.prefix_embedder(images,img_masks,tokens,masks)
        else:
            with patch.object(self.lang.module,"forward",lambda ids:embedding):
                x,pad,att=self.model.prefix_embedder(images,img_masks,tokens,masks)
        for module in self.cache:module.reset_cache()
        attention,positions=self.mask(pad,att,x.dtype)
        hidden=[x,None]
        for layer in self.model.layers:
            hidden=layer(hidden,attention,positions,[None,None],use_cache=True)
        return pad,att,[(module.k_cache,module.v_cache) for module in self.cache]

    def graph(self,label,fn,args):
        return self.pool.call(label,fn,args) if self.mode=="graph" else fn(args)

    def denoising(self,step,pad,att,state,x,timestep):
        if self.step_state is not None:self.step_state.step=step
        return self.original_step(pad,att,state,x,timestep)

    def record_residual(self,fn,values):
        tensors={}
        def before(_,args):tensors["input"]=args[0][1]
        def after(_,args,y):tensors["output"]=y[1]
        with ExitStack() as stack:
            stack.callback(self.blocks[0].register_forward_pre_hook(before).remove)
            stack.callback(self.blocks[-1].register_forward_hook(after).remove)
            result=fn(*values)
        return result,tensors["output"]-tensors["input"]

    def skip_blocks(self,fn,values,residual):
        class AddResidual(torch.nn.Module):
            def forward(self,states,*_,**__):
                return [None,states[1]+residual]
        class SkippedLayers(torch.nn.ModuleList):
            def __init__(self,original):
                super().__init__(list(original))
                object.__setattr__(self,"replacement",AddResidual())

            def __iter__(self):
                # The model reads layers[0] to determine its dtype. Retain
                # that real module, but replace the execution traversal.
                return iter((self.replacement,))
        with patch.object(self.model,"layers",SkippedLayers(self.blocks)):
            return fn(*values)

    def sample(self,images,img_masks,tokens,masks,state,noise=None,num_steps=None,profile=False):
        if profile:raise ValueError("Use independent profiling")
        if self.invalidated:raise RuntimeError("Prepare and capture the pipeline again after reloading weights")
        steps=self.model.config.num_inference_steps if num_steps is None else num_steps
        if self.step_state is not None and steps!=self.step_state.step_count:raise ValueError("Step count changed")
        if noise is None:
            noise=self.model.sample_noise((tokens.shape[0],self.model.config.chunk_size,self.model.config.max_action_dim),tokens.device)
        key=(steps,tokens.device,tokens.shape[0])
        if key not in self.constants:
            dt=torch.tensor(-1./steps,dtype=torch.float32,device=tokens.device)
            ts=[torch.tensor(1.,dtype=torch.float32,device=tokens.device)]
            for _ in range(steps-1):ts.append(ts[-1]+dt)
            if self.step_state is not None:self.step_state.verify_schedule(ts,tokens.shape[0])
            self.constants[key]=(dt,ts)
        dt,ts=self.constants[key]
        embedding=self.lang.get(tokens) if self.style in ("fused","fused_euler","fused_all","language") else None
        pad,att,kv=self.graph("observation",self.prefilling,(images,img_masks,tokens,masks,embedding))
        for module,(k,v) in zip(self.cache,kv):module.k_cache,module.v_cache=k,v
        self.decisions["observation_rebuild"]+=1
        self.decisions["complete_denoise_steps"]+=steps
        addresses=tuple((k.data_ptr(),v.data_ptr()) for k,v in kv)
        if self.style in ("single","single_mask","single_folded","fused","fused_euler","fused_all"):
            update=lambda x,v,dt: x+dt*v
            if self.style in ("fused_euler","fused_all"):
                from euler import advance
                update=advance
            def chain(values):
                pad,att,state,x=values
                denoise=self.original_step
                if self.style in ("single_mask","fused","fused_euler","fused_all"):
                    original=inspect.unwrap(self.original_step.__func__)
                    build=original.__globals__.get("build_attention_mask_and_position_ids")
                    if not callable(build) or "full_attention_mask" not in inspect.getsource(original):
                        raise ValueError("Changed mask function in the checkpoint denoiser")
                    previous=[]
                    def once(padding,attention,dtype):
                        if not previous:previous.append(build(padding,attention,dtype))
                        return previous[0]
                    namespace=dict(original.__globals__,build_attention_mask_and_position_ids=once)
                    copied=FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
                    denoise=MethodType(copied,self.model)
                prior=None
                skipped={s for s in range(1,len(ts)-1,2)} if self.style=="fused_all" else set()
                audited={}
                for step,time in enumerate(ts):
                    if self.step_state is not None:self.step_state.step=step
                    values=(pad,att,state,x,time.expand(tokens.shape[0]))
                    with ExitStack() as stack:
                        if self.audit_blocks:
                            observed=[]
                            for idx,block in enumerate(self.blocks):
                                stack.callback(block.register_forward_hook(lambda m,a,y,i=idx:observed.append(i)).remove)
                        if step in skipped:
                            if prior is None:raise RuntimeError("Expected the previous computed stack residual")
                            velocity=self.skip_blocks(denoise,values,prior)
                            prior=None
                        elif step+1 in skipped:velocity,prior=self.record_residual(denoise,values)
                        else:velocity=denoise(*values)
                        if self.audit_blocks:
                            expected=[] if step in skipped else list(range(len(self.blocks)))
                            if observed!=expected:raise ValueError(("Physical block mismatch",step,observed))
                            audited[step]=observed
                    x=update(x,velocity,dt)
                if self.audit_blocks:self.block_audits.append(dict(captured=torch.cuda.is_current_stream_capturing(),blocks=audited))
                if skipped and len(self.stack_proof)<32:
                    self.stack_proof.append(dict(skipped_steps=sorted(skipped),block_count=len(self.blocks),
                          sources={s:s-1 for s in skipped},computed_steps=[s for s in range(len(ts)) if s not in skipped]))
                return x
            result=self.graph(("decision",steps,addresses),chain,(pad,att,state,noise))
        else:
            result=noise
            for step,time in enumerate(ts):
                def one(vals):return self.denoising(step,*vals)
                velocity=self.graph(("step",step if self.step_state else None,addresses),one,
                                    (pad,att,state,result,time.expand(tokens.shape[0])))
                result=result+dt*velocity
        return result,None

    @contextmanager
    def installed(self,execution="graph"):
        from gpu_vec_lut.mobiquant.n50_graph import GraphLiteralCache,install_graph_safe_suffix
        self.mode=execution
        with ExitStack() as stack:
            orig=install_graph_safe_suffix(self.model.suffix_embedder)
            stack.callback(setattr,self.model.suffix_embedder,"forward",orig)
            if self.step_state is not None:stack.enter_context(self.step_state.installed())
            if not hasattr(self,"literals"):self.literals=GraphLiteralCache()
            if execution=="graph":stack.enter_context(self.literals)
            def changed(*_):
                self.invalidated=True
                self.lang.values.clear()
                if self.step_state is not None:self.step_state.invalidated=True
            for module in (self.core,self.model,self.lang.module):
                stack.callback(module.register_load_state_dict_post_hook(changed).remove)
            stack.enter_context(patch.object(self.model,"sample_actions",self.sample))
            yield self


@contextmanager
def inference(core,model,mode="fused",runtime=None):
    """Context for closed-loop evaluation. Pass a qualified table for folded execution."""
    if model!="pi05":raise ValueError(model)
    if mode in ("folded","single_folded","fused","fused_euler","fused_all") and not isinstance(runtime,StepState):
        raise ValueError("Time hoisting requires a qualified StepState from this checkpoint")
    if runtime is not None and runtime.model is not core.model:raise ValueError("Wrong table owner")
    with PiPipeline(core,mode,runtime).installed() as engine:yield engine
