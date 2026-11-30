"""CogACT with the RTX reference activation scorer and a single canonical weight bank."""
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from bindings.cogact_api import library as native_library
from bindings.qmq_bindings import router as router_native
from native_inputs import load_queries
from cogact_model import load_cogact
from layout import projection_plan, route_labels
from router_weights import load_router_weights
from planes import Planes
from west_cog_pipeline import CogACTPipeline
from west_cog_slice_dit import install_policy_stages


SRC = Path(__file__).resolve().parent
CONFIG = json.loads((SRC.parent/"config.json").read_text(encoding="utf8"))
WIDTHS = (2, 4, 6, 8)
STEPS = (8, 6, 6, 4, 4, 2, 2, 4, 6, 8)


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def check(code):
    if code:
        raise RuntimeError(f"CUDA returned {code}")


class Routes:
    def __init__(self, out, mode, build, flashrt):
        self.labels = route_labels(CONFIG)
        if len(self.labels) != 93 or self.labels[-10:] != [f"denoise.{i}" for i in range(10)]:
            raise ValueError("Unexpected CogACT 5090 route slots")
        self.ids = {name: i for i, name in enumerate(self.labels)}
        cuts = np.asarray(CONFIG["router_thresholds"], dtype=np.float32)
        gain = 1. / np.maximum(np.square(cuts[:,1]), np.float32(1.e-8))
        shift = np.concatenate((np.zeros((93,1),np.float32), -np.cumsum(cuts**2 * gain[:,None],axis=1)), axis=1)
        self.gain = torch.from_numpy(gain).cuda()
        self.shift = torch.from_numpy(shift).cuda()
        network=load_router_weights()
        self.network = torch.from_numpy(np.concatenate([network[k].astype(np.float32).ravel()
                                                           for k in ("w1","b1","w2")])).cuda()
        self.forced = torch.full((93,), -1, device="cuda", dtype=torch.int32)
        self.selected = torch.full_like(self.forced, -1)
        self.receipts = torch.full((93,64), -1, device="cuda", dtype=torch.int32)
        self.native_marks=(torch.full((4,93,64),-1,device="cuda",dtype=torch.int32) if "-mark" in mode else None)
        self.expected = {name: set() for name in self.labels}
        self.constants = {bits: torch.tensor(bits, device="cuda", dtype=torch.int32) for bits in WIDTHS}
        self.features = torch.empty((93,8), device="cuda")
        self.score_kernel = router_native(build / "router.so").ir_score_depth
        self.decode = native_library(build / "slices.so", "slices").cogact_decode
        self.workspace = torch.empty(1, device="cuda", dtype=torch.bfloat16)
        self.current = -1
        self.mode = mode
        self.strict="-stricttiers" in mode
        self.in_request=False
        self.boundary_names=[]
        self.static_expected={}
        self.setup_boundaries=[]
        self.static_marks=None
        self.strict_qualification={}
        if self.strict:
            from strict_padding import TailKernel
            self.tail_kernel=TailKernel(build/"strict-padding.so")
            self.static_marks=torch.full((4,16,11),-1,device="cuda",dtype=torch.int32)
            if self.native_marks is None:
                raise ValueError("Strict tiers require direct physical backend receipts")
        self.fast = None
        self.gate=None
        self.norm=None
        self.high_fusion=None
        self.action_family=None
        self.bound_proof={}
        self.output_target=None
        self.padding={}
        self.action_native={}
        self.action_group=None
        self.lt=None
        self.skinny=[]
        self.gain_tile_checks={}
        self.direct = None
        self.fp4 = None
        self.residual = None
        self.builder = self.preferred_width = None
        from cogact_ffn.rtx_low import NativeRtxLow
        from cogact_ffn.native import NativeE4M3
        from cogact_lt.install import OutputGemm
        from strict_skinny import install as install_skinny
        self.strict_oracle=build/"liblow.so"
        self.fp4=NativeRtxLow(build/"liblive_nvfp4.so",flashrt/"flash_rt",build)
        self.fp4.set_tiles(build/"libfp4_tiles.so",CONFIG["fp4_tiles"])
        self.fast=NativeE4M3(build/"liblive_qg128.so",build/"libcogact_opt.so",build/"libcogact_qkvo_gemm.so")
        self.fast.set_activation_shapes(build/"libactivation_vec.so",CONFIG["vector_quantization_shapes"])
        self.lt=OutputGemm(self.fast,build/"lt.so",CONFIG["fp8_output_heuristic"])
        self.skinny=install_skinny(self.fast,build/"lt.so",CONFIG["fp8_action_heuristics"])

    def score(self, label, x):
        index = self.ids[label]
        x = x.bfloat16().contiguous()
        check(self.score_kernel(x.data_ptr(),x.numel(),self.network.data_ptr(),self.gain.data_ptr(),
                                self.shift.data_ptr(),index,self.selected.data_ptr(),self.features.data_ptr(),
                                self.forced[index].data_ptr(),torch.cuda.current_stream().cuda_stream))

    def install_scorers(self, core):
        for name in self.labels[:-10]:
            def score(module, args, kwargs, label=name):
                self.score(label, args[0] if args else kwargs["hidden_states"])
            core.get_submodule(name).register_forward_pre_hook(score, with_kwargs=True)

        def denoise(module, args):
            self.score(f"denoise.{self.current}", args[0])
        core.action_model.net.blocks[0].register_forward_pre_hook(denoise)

    def audit(self):
        selected = self.selected.cpu().tolist()
        cpu=self.receipts.cpu()
        if self.native_marks is not None:
            sources=torch.cat((cpu[None],self.native_marks.cpu()))
            if bool(((sources>=0).sum(dim=0)>1).any()):
                raise ValueError("Multiple physical backends marked the same routed projection")
            cpu=sources.amax(dim=0)
            if self.strict:
                low_mask=sources[3:].ge(0).sum(dim=(0,2))
                high_mask=sources[1:3].ge(0).sum(dim=(0,2))
                self.last_tiers=dict(nvfp4_per_slot=low_mask.tolist(),e4m3_per_slot=high_mask.tolist())
                for i,width in enumerate(selected):
                    wrong=sources[0:3,i] if width<=4 else torch.cat((sources[:1,i],sources[3:,i]))
                    if bool((wrong>=0).any()):
                        raise ValueError(f"Wrong physical arithmetic in live selected slot {self.labels[i]}")
                static=self.static_marks.cpu()
                for (index,step),width in self.static_expected.items():
                    values=static[:,index,step]
                    wanted=2 if width<=4 else 0
                    if int((values>=0).sum())!=1 or int(values[wanted])!=width:
                        raise ValueError(f"Wrong fixed boundary dtype or width {self.boundary_names[index]} {step} {values}")
        receipts=cpu.tolist()
        reuse = [0]*10 if self.residual is None else self.residual.kinds.cpu().tolist()
        sources = [0]*10 if self.residual is None else self.residual.sources.cpu().tolist()
        for i,name in enumerate(self.labels):
            physical = self.expected[name]
            if not physical or selected[i] not in WIDTHS:
                raise ValueError(f"Missing routed checkpoint call or physical width at {name}")
            if i>=83 and reuse[i-83]:
                if sources[i-83]!=selected[i] or receipts[i]!=[-1]*len(receipts[i]):
                    raise ValueError(f"Reuse did not have matching actual source width at {name}")
                continue
            if any(bit != (selected[i] if j in physical else -1) for j,bit in enumerate(receipts[i])):
                raise ValueError(f"Consumer width receipt disagrees at {name}")
        if not bool(torch.isfinite(self.features).all()):
            raise ValueError("Nonfinite saved activation features")
        return selected

    def reset_marks(self):
        if self.native_marks is not None:
            self.receipts.fill_(-1)
            self.native_marks.fill_(-1)
        if self.static_marks is not None:
            self.static_marks.fill_(-1)


class Bank:
    def __init__(self, packed, bias, route, spec, descriptor, local_index):
        self.words = packed.words.permute(0,2,1).contiguous()
        self.scale = packed.scale.T.bfloat16().contiguous()
        self.center = ((2-packed.zero)*packed.scale).T.bfloat16().contiguous()
        self.n, self.k = packed.n, packed.k
        self.bias = None if bias is None else bias.bfloat16().contiguous()
        self.route, self.spec, self.descriptor, self.local_index = route, spec, descriptor, local_index
        self.physical=None
        self.boundary_index=None
        if route.strict and descriptor is None:
            self.boundary_index=len(route.boundary_names)
            route.boundary_names.append(spec["members"][0])
        self.cached = self.weight = self.plan = self.direct = self.low = None
        self.primary_hi = self.primary_lo = self.primary_weight = self.primary_tag = None
        self.rows = set()
        name = spec["members"][0]
        cache = route.mode.startswith("cache") and not name.endswith(".lm_head")
        padded = ("-pad" in route.mode and ".siglip_featurizer." in name and
                  (self.n,self.k) in ((4304,1152),(1152,4304)))
        low_eligible = (route.fp4 is not None and self.n%128==0 and self.k%128==0
                        and label_is_visual_or_language(descriptor)) or padded
        action4=descriptor=="action" and "-action4" in route.mode
        low_eligible=low_eligible or action4
        if route.strict:
            from strict_padding import AlignedQG128
            self.physical=AlignedQG128.prepare(self.words,self.scale,self.center,self.k,self.bias,route.tail_kernel)
            tiers=set(WIDTHS) if descriptor is not None else set(spec["depths"])
            if tiers.intersection((6,8)):
                self.plan=self.physical.bind(route.fast,cache=cache)
                if "-highanchor" in route.mode and descriptor is not None:
                    self.primary_hi=replace(self.plan,cached=torch.empty_like(self.plan.cached),
                                            previous=torch.full_like(self.plan.previous,-1),
                                            executed_bits=torch.full_like(self.plan.executed_bits,-1))
            if tiers.intersection((2,4)):
                self.low=self.physical.bind(route.fp4,cache=cache)
            if "-tiles" in route.mode and self.low is not None and ".llm.model.layers." in name:
                key=f"287x{self.n}x{self.k}"
                if key not in route.gain_tile_checks:
                    route.gain_tile_checks[key]=route.fp4.qualify_gain_tile(self.low,287)
            return
        only_low = low_eligible and "all-nvfp4" in route.mode
        if self.descriptor == "action" and route.direct is not None:
            self.direct = route.direct.prepare(packed.words,packed.scale,packed.zero,packed.k,bias)
        elif not only_low and route.fast is not None and self.k % 128 == 0 and self.n % 16 == 0 and name.startswith("vlm.") and not name.endswith(".lm_head"):
            self.plan = route.fast.prepare(self.words,self.scale,self.center,cache=cache)
        elif cache and not only_low:
            self.weight = torch.empty((self.n,self.k),device="cuda",dtype=torch.bfloat16)
            self.cached = torch.tensor(-1,device="cuda",dtype=torch.int32)
        if route.workspace.numel() < self.n*self.k:
            route.workspace = torch.empty(self.n*self.k, device="cuda", dtype=torch.bfloat16)
        if low_eligible:
            if padded:
                from cogact_ffn.pad_qualification import qualify_padded
                self.low=route.fp4.prepare_padded(self.words,self.scale,self.center,logical_k=self.k,cache=cache)
                key=f"{self.n}x{self.k}"
                if key not in route.padding:
                    route.padding[key]=qualify_padded(route.fp4,self.low)
            else:
                self.low=route.fp4.prepare(self.words,self.scale,self.center,cache=cache)
            if action4:
                from cogact_ffn.pad_qualification import qualify_padded
                key=f"34x{self.n}x{self.k}"
                if key not in route.action_native:
                    route.action_native[key]=qualify_padded(route.fp4,self.low,rows=34)
            if "-rtx" in route.mode and "-tiles" in route.mode and ".llm.model.layers." in name:
                key=f"287x{self.n}x{self.k}"
                if key not in route.gain_tile_checks:
                    route.gain_tile_checks[key]=route.fp4.qualify_gain_tile(self.low,287)
        if "anchor" in route.mode and descriptor is not None:
            if self.plan is not None:
                self.primary_hi=replace(self.plan,cached=torch.empty_like(self.plan.cached),
                                        previous=torch.full_like(self.plan.previous,-1),
                                        executed_bits=torch.full_like(self.plan.executed_bits,-1))
            if self.low is not None and only_low:
                self.primary_lo=replace(self.low,payload=torch.empty_like(self.low.payload),sfb=torch.empty_like(self.low.sfb),
                                     previous=torch.full_like(self.low.previous,-1),
                                     executed_bits=torch.full_like(self.low.executed_bits,-1),changed=torch.empty_like(self.low.changed))
            if self.weight is not None:
                self.primary_weight=torch.empty_like(self.weight)
                self.primary_tag=torch.full_like(self.cached,-1)

    @property
    def cache_tag(self):
        return self.plan.previous if self.plan is not None else self.cached

    def native_project(self,engine,x,plan,selected,receipt,slot,kind,producer=None):
        original=plan.executed_bits
        direct=(receipt is not None and self.route.native_marks is not None)
        if direct:
            plan.executed_bits=(self.route.native_marks[kind,slot,self.local_index] if slot is not None else receipt).view(1)
        try:
            if self.physical is not None:
                backend="nvfp4" if kind>=2 else "e4m3"
                y=self.physical.project(engine,plan,x,selected,backend,producer)
            elif producer is None:
                y=engine.project(x,plan,selected,bias=self.bias)
            else:
                y=engine.project(x,plan,selected,bias=self.bias,activation_producer=producer)
            if receipt is not None and not direct:
                receipt.copy_(plan.executed_bits.view(()))
            return y
        finally:
            plan.executed_bits=original

    def __call__(self, x,merged=None,normalizer=None):
        route = self.route
        self.rows.add(x.numel()//self.k)
        label = self.descriptor
        if label == "action":
            label = f"denoise.{route.current}"
        receipt = None
        slot=None
        if label:
            slot = route.ids[label]
            selected = route.selected[slot]
            receipt = route.receipts[slot,self.local_index]
            route.expected[label].add(self.local_index)
        else:
            widths = self.spec["depths"]
            bits = widths[0] if len(widths)==1 else STEPS[max(route.current,0)]
            selected = route.constants[bits]
        requested = (route.builder.port.active_width or route.preferred_width) if route.builder is not None else None
        if route.strict:
            if label is None:
                requested=bits
                if route.in_request:
                    timestep=route.current+1
                    route.static_expected[self.boundary_index,timestep]=bits
                    receipt=route.static_marks[2 if bits<=4 else 0,self.boundary_index,timestep]
            elif requested is None and route.action_family is None:
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("Missing physical CUDA width specialization during strict capture")
                # The production graph has a native body per width. Real eager
                # qualification precedes capture and uses the actual device score.
                requested=int(selected.item())
            if requested is not None and ((requested<=4 and self.low is None) or (requested>=6 and self.plan is None)):
                raise ValueError(f"Strict physical tier missing at {self.spec['members']}")
        high=self.primary_hi if requested==8 and self.primary_hi is not None else self.plan
        low=self.primary_lo if requested==8 and self.primary_lo is not None else self.low
        if route.high_fusion is not None and route.builder is None and not torch.cuda.is_current_stream_capturing():
            if normalizer is not None:
                route.high_fusion.warm_norm(x,normalizer)
            if merged is not None:
                route.high_fusion.warm_gate(merged,self.descriptor)
        if self.low is not None and ("all-nvfp4" in route.mode or requested in (2,4) or route.action_family=="nvfp4"):
            kind=3 if low is self.primary_lo else 2
            if route.strict and normalizer is not None:
                y=self.native_project(route.fp4,normalizer(x).bfloat16().contiguous(),low,selected,receipt,slot,kind)
            elif route.strict and merged is not None:
                gate,up=merged.chunk(2,dim=-1)
                activated=(F.silu(gate)*up).bfloat16().contiguous()
                y=self.native_project(route.fp4,activated,low,selected,receipt,slot,kind)
            elif normalizer is not None:
                original=x
                producer=lambda a,s,stream:route.norm.produce(original,normalizer,a,s,stream)
                y=self.native_project(route.fp4,x.contiguous(),low,selected,receipt,slot,kind,producer)
            elif merged is None:
                y=self.native_project(route.fp4,x.bfloat16().contiguous(),low,selected,receipt,slot,kind)
            else:
                producer=lambda a,s,stream:route.gate.produce(merged,a,s,stream)
                y=self.native_project(route.fp4,x,low,selected,receipt,slot,kind,producer)
        elif self.direct is not None:
            y = route.direct.project(x,self.direct,selected,receipt)
        elif high is not None:
            kind=1 if high is self.primary_hi else 0
            producer=None
            source=x.bfloat16().contiguous()
            if normalizer is not None:
                producer=lambda a,p,g,stream:route.high_fusion.norm(x,normalizer,a,p,g,stream)
                source=x.contiguous()
            elif merged is not None:
                producer=lambda a,p,g,stream:route.high_fusion.gate(merged,self.descriptor,a,p,g,stream)
            y=self.native_project(route.fast,source,high,selected,receipt,slot,kind,producer)
        else:
            anchored = requested==8 and self.primary_weight is not None
            weight = self.primary_weight if anchored else self.weight
            tag = self.primary_tag if anchored else self.cached
            if weight is None:
                weight = route.workspace[:self.n*self.k].view(self.n,self.k)
            check(route.decode(self.words.data_ptr(),self.scale.data_ptr(),self.center.data_ptr(),weight.data_ptr(),
                               selected.data_ptr(),tag.data_ptr() if tag is not None else None,
                               receipt.data_ptr() if receipt is not None else None,self.n,self.k,
                               torch.cuda.current_stream().cuda_stream))
            if tag is not None:
                tag.copy_(selected)
            y = F.linear(x.bfloat16(), weight, self.bias)
        if route.strict and label is None and not route.in_request:
            plan=low if requested<=4 else high
            if int(plan.executed_bits.item())!=requested:
                raise ValueError("Startup time boundary executed a different depth")
            route.setup_boundaries.append(dict(name=self.spec["members"][0],step=route.current,
                selected=requested,executed=requested,arithmetic="NVFP4" if requested<=4 else "E4M3"))
        return y.to(torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype)


def label_is_visual_or_language(label):
    return label is not None and label.startswith("vlm.")


class Projection(nn.Module):
    def __init__(self, base, bank, widths, index, shared):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.activation_dtype_anchor = nn.Parameter(base.weight.new_empty(0),requires_grad=False)
        self.bank, self.widths, self.index, self.shared = bank, widths, index, shared

    def forward(self, x):
        if len(self.widths) == 1:
            return self.bank(x)
        if not self.shared or self.shared["x"] is not x or self.index in self.shared["used"]:
            self.shared.update(x=x,y=self.bank(x).split(self.widths,dim=-1),used=set())
        result = self.shared["y"][self.index]
        self.shared["used"].add(self.index)
        if len(self.shared["used"]) == len(self.widths):
            self.shared.clear()
        return result


def install(core, route, template, out):
    inventory, banks = [], []
    slots = {}
    checked = {}
    for i,spec in enumerate(template["declared_banks"]):
        names = spec["members"]
        originals = [core.get_submodule(n) for n in names]
        widths = [m.out_features for m in originals]
        weights = originals[0].weight if len(names)==1 else torch.cat([m.weight for m in originals])
        biases = [m.bias for m in originals]
        bias = None if all(v is None for v in biases) else torch.cat(biases)
        packed = Planes.encode(weights)
        label = next((key for key in route.labels[:-10] if names[0].startswith(key+".")), None)
        if names[0].startswith("action_model.net.blocks."):
            label = "action"
        index = slots.get(label,0)
        slots[label] = index+1
        bank = Bank(packed,bias,route,spec,label,index)
        geometry = (bank.n,bank.k)
        if geometry not in checked:
            checked[geometry] = verify_decode(bank, route)
        if route.strict:
            if geometry not in route.strict_qualification and (bank.descriptor=="action" or (bank.physical.n,bank.physical.k)!=(bank.physical.pn,bank.physical.pk)):
                from strict_qualify import qualify
                route.strict_qualification[geometry]=qualify(bank)
            # Each native representation now points to the same single canonical
            # bank, including padded matrices. Release the old layout.
            bank.words=bank.scale=bank.center=None
        if bank.direct is not None:
            bank.words = bank.scale = bank.center = bank.bias = None
        banks.append(bank)
        shared = {}
        for head,name in enumerate(names):
            parent, _, key = name.rpartition(".")
            setattr(core.get_submodule(parent), key, Projection(originals[head],bank,widths,head,shared))
        inventory.append(dict(names=names,slot=label,consumer=index,K=bank.k,N=bank.n,
                              cache_bytes=0 if bank.weight is None else bank.weight.nbytes))
        if i%50 == 0:
            print("installed",i,"/",len(template["declared_banks"]),flush=True)
    if len(inventory) != 389 or sum(len(row["names"]) for row in inventory)!=485:
        raise ValueError("Incomplete physical/logical CogACT coverage")
    save(out/"banks.json",inventory)
    save(out/"affine-check.json",{f"{n}x{k}":proof for (n,k),proof in checked.items()})
    return banks


def verify_decode(bank, route):
    # Check whole rows including group and partial-word tails at every real K.
    n = min(3,bank.n)
    words = bank.words[:,:n].contiguous()
    dst = torch.empty((n,bank.k),dtype=torch.bfloat16,device="cuda")
    shift = 2*torch.arange(16, device="cuda")
    scale = bank.scale[:n].float().repeat_interleave(128,dim=1)[:,:bank.k]
    center = bank.center[:n].float().repeat_interleave(128,dim=1)[:,:bank.k]
    ordinal = 0
    checks = {}
    for i,bits in enumerate(WIDTHS):
        digit = ((words[i].long()[...,None]>>shift)&3).view(n,-1)[:,:bank.k]
        ordinal = 4*ordinal+digit
        unit = 4.**(-i)
        expected = torch.addcmul(center,ordinal.float()*unit-(2.-.5*unit),scale).bfloat16()
        check(route.decode(words.data_ptr(),bank.scale.data_ptr(),bank.center.data_ptr(),dst.data_ptr(),
                           route.constants[bits].data_ptr(),None,None,n,bank.k,torch.cuda.current_stream().cuda_stream))
        if not torch.equal(expected.view(torch.int16),dst.view(torch.int16)):
            raise ValueError(f"Canonical QG128 BF16 mismatch for {bank.n}x{bank.k} at width {bits}")
        checks[bits] = dst.numel()
    return checks


def native_receipts(routes,banks,queries,query,out):
    primary=[b for b in banks if b.descriptor is not None and b.descriptor.startswith("vlm.")]
    frames=[]
    for q in queries:
        for bank in primary:
            for plan in (bank.plan,bank.primary_hi,bank.low,bank.primary_lo):
                if plan is not None:
                    plan.executed_bits.fill_(0)
        query(q)
        widths=routes.audit()
        marked=routes.native_marks.cpu() if routes.native_marks is not None else None
        used=[]
        for bank in primary:
            candidates=[]
            for kind,(name,plan) in enumerate((("e4m3",bank.plan),("e4m3-W8",bank.primary_hi),
                                               ("nvfp4",bank.low),("nvfp4-W8",bank.primary_lo))):
                if plan is None:
                    continue
                bit=(int(marked[kind,routes.ids[bank.descriptor],bank.local_index].item()) if marked is not None
                     else int(plan.executed_bits.item()))
                if bit>0:
                    candidates.append((name,bit))
            width=widths[routes.ids[bank.descriptor]]
            fp4=bank.low is not None and ("all-nvfp4" in routes.mode or width<=4)
            e4=(bank.plan is not None and not fp4)
            if fp4 or e4:
                kind="nvfp4" if fp4 else "e4m3"
                if len(candidates)!=1 or not candidates[0][0].startswith(kind) or candidates[0][1]!=width:
                    raise ValueError(f"Unexpected physical native execution at {bank.spec['members']}, {candidates}")
            elif candidates:
                raise ValueError("Unexpected packet for a BF16 bank")
            used.append(dict(name=bank.spec["members"][0],kernel=candidates[0][0] if candidates else "bf16",
                             executed_width=width))
        frames.append(dict(query=q.id,actual=used))
    save(out/"native-consumer-receipts.json",frames)


@torch.inference_mode()
def run(paths, out, build, *, on_ready=None, arm="D2"):
    mode = CONFIG["mode"]
    if torch.cuda.get_device_capability()!=(11,0):
        raise ValueError("Requires Jetson AGX Thor")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    manifest,queries = load_queries(Path(paths["request_manifest"]),"cogact")
    fixture = manifest["archive_sha256"]
    print("Loading CogACT checkpoint",flush=True)
    core=load_cogact(*(Path(paths[k]) for k in ("checkpoint","tokenizer","cogact_source","openvla_source")))
    template=projection_plan(CONFIG)
    routes=Routes(out,mode,build,Path(paths["flashrt"]))
    if arm == "D1":
        from residual import Residuals
        from thor_residual import RESIDUAL_ENV

        routes.residual = Residuals(Path(os.environ[RESIDUAL_ENV]))
    banks = install(core,routes,template,out)
    save(out/"strict-padding-qualification.json",{str(k):v for k,v in routes.strict_qualification.items()})
    stage_proof = install_policy_stages(core,"cogact")
    if "-highfusion" in mode:
        from cogact_fp8_fusion.native import FP8Fusion
        routes.high_fusion=FP8Fusion(build,routes.fast,core.vlm.llm_backbone.llm.model.layers,stock_library=build/"libcogact_opt.so",source=SRC.parents[2]/"Kernal/kernels/qg128_port_consumers.cu")
    if "fastblocks" in mode:
        from full_tokens import install as install_full_tokens
        save(out/"language-qualification.json",install_full_tokens(core,build))
    conditional = "preferred" in mode or mode.endswith("-d1") or "mixed" in mode
    if conditional:
        import preferred
        preferred.install(routes,core,template)
        pipe = preferred.PreferredPipeline(core,STEPS,routes)
    else:
        routes.install_scorers(core)
        pipe = CogACTPipeline(core,STEPS,routes)
    if "front" in mode:
        from front import Front
        front=Front(pipe,build/"slices.so")
        save(out/"frontend-qualification.json",front.qualify(queries))
        if "-pixel" in mode:
            from cogact_pixels.frontend import GPUFront
            front=GPUFront(front,build/"libpix.so")
            save(out/"pixel-resize-qualification.json",front.qualify(queries))
        pipe.prepare=front
    if "-rtx" in mode or "-chain" in mode:
        from action_chain import install as install_chain
        chain_checks=install_chain(pipe,build)
    save(out/"stages.json",stage_proof)
    routes.in_request=True
    def prepare(q):
        image=q.front if "-pixel" in mode else Image.fromarray(q.front)
        names,pixels,tokens = pipe.prepare(image,q.instruction)
        return names, (*pixels,tokens,torch.from_numpy(q.noise).to("cuda"))
    names,first = prepare(queries[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        static = tuple(v.clone() for v in first)
        run_query = lambda:pipe.compute(names,static[:-2],static[-2],static[-1],frozenset())
        run_query()
        run_query()
        stream.synchronize()
        if conditional:
            import preferred
            graph,result=preferred.capture(routes,stream,run_query)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                result = run_query()
        routes.reset_marks()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    routes.audit()
    stats = core.get_action_stats("fractal20220817_data")
    low,high = np.asarray(stats["q01"]),np.asarray(stats["q99"])
    def query(q):
        routes.reset_marks()
        if routes.residual is not None:
            routes.residual.observe(q)
        if routes.action_group is not None:
            routes.action_group.decisions.fill_(-1)
        tags,inputs = prepare(q)
        if names!=tags or [v.shape for v in inputs]!=[v.shape for v in static]:
            raise ValueError("Frozen image or prompt shape changed")
        for dst,src in zip(static,inputs,strict=True):
            dst.copy_(src)
        graph.replay()
        normal = result[0].float().cpu().numpy().clip(-1,1)
        normal[:,6] = np.where(normal[:,6]<.5,0,1)
        action = np.where(stats.get("mask",np.ones_like(low,dtype=bool)),.5*(normal+1)*(high-low)+low,normal)
        if action.shape!=(16,7) or not np.isfinite(action).all():
            raise ValueError("Invalid CogACT action")
        return action.copy()
    if on_ready is not None:
        return on_ready(query, routes, queries[0])
    forced = []
    for n,bits in enumerate(WIDTHS):
        routes.forced.fill_(n)
        forced.append(query(queries[0]))
        selected = routes.audit()
        executed = graph.executed[:93].cpu().tolist() if conditional else selected
        if selected != [bits]*93 or executed != [bits]*93:
            differences = [(slot, choose, ran) for slot, choose, ran in zip(routes.labels, selected, executed, strict=True)
                           if choose != bits or ran != bits]
            raise ValueError(f"Forced W{bits} CogACT width diagnostic failed: {differences}")
        if routes.residual is not None and any(routes.residual.kinds.cpu().tolist()):
            raise ValueError("Forced CogACT width probe reused a residual")
    np.save(out/"forced-actions.npy",forced)
    routes.forced.fill_(-1)
    for q in queries:
        query(q)
    actions,rows,receipts = [],[],[]
    reuse_receipts=[]
    pack_branches=[]
    tier_receipts=[]
    for rep in range(3):
        for i,q in enumerate(queries):
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            action = query(q)
            elapsed = (time.perf_counter_ns()-begin)/1e6
            values = routes.audit()
            if routes.strict:
                tier_receipts.append(dict(rep=rep,index=i,**routes.last_tiers))
            if routes.residual is not None:
                reuse_receipts.append(dict(rep=rep,index=i,kind=routes.residual.kinds.cpu().tolist(),
                                           sources=routes.residual.sources.cpu().tolist(),
                                           previous_request_eligible=int(routes.residual.cross.item())))
            if routes.action_group is not None:
                decisions=routes.action_group.decisions.cpu().tolist()
                reused=[0]*10 if routes.residual is None else reuse_receipts[-1]["kind"]
                if any((d!=-1 if r else d not in (0,1)) for d,r in zip(decisions,reused,strict=True)):
                    raise ValueError("Grouped weight refresh executed in an invalid DiT branch")
                pack_branches.append(dict(rep=rep,index=i,decisions=decisions))
            if conditional and graph.executed[:93].cpu().tolist()!=values:
                raise ValueError("GPU child graph body differs from the transcode receipt")
            rows.append(dict(rep=rep,index=i,seed=q.seed,query=q.id,wall_ms=elapsed))
            receipts.append(values)
            actions.append(action)
    with (out/"samples.csv").open("w",newline="") as stream_file:
        writer=csv.DictWriter(stream_file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out/"samples.json",rows)
    save(out/"routes.json",dict(labels=routes.labels,selected_and_executed=receipts,
                                consumer_indices={k:sorted(v) for k,v in routes.expected.items()},forced=list(WIDTHS)))
    np.save(out/"actions.npy",actions)
    if routes.fp4 is not None or routes.fast is not None:
        native_receipts(routes,banks,queries,query,out)
    if routes.residual is not None:
        save(out/"residual-receipts.json",reuse_receipts)
        proof=[]
        failures=[]
        previous=None
        for i,q in enumerate(queries):
            query(q)
            current=routes.residual.byte_receipt()
            current["index"]=i
            current["query"]=q.id
            for step,kind in enumerate(current["kinds"]):
                if kind==0:
                    expected=current["computed_at_publication"][step]
                    if expected!=current["live_cache_after_query"][step]:
                        failures.append((i,step,"fresh output changed before query end"))
                elif kind==1:
                    if current["consumed_in_hit_branch"][step]!=current["computed_at_publication"][step-1]:
                        failures.append((i,step,"adjacent step did not consume published bytes"))
                elif kind==2:
                    expected=previous["computed_at_publication"][step] if previous is not None else None
                    if expected!=current["consumed_in_hit_branch"][step]:
                        failures.append((i,step,"cross-query hit did not consume published bytes"))
                    if current["after_next_prefix"] is not None and expected!=current["after_next_prefix"][step]:
                        failures.append((i,step,"cross-query source changed during prefix"))
            if previous is not None and current["after_next_prefix"] is not None:
                if previous["live_cache_after_query"]!=current["after_next_prefix"]:
                    failures.append((i,-1,"resident cache changed before the action graph"))
            proof.append(current)
            previous=current
        save(out/"residual-byte-provenance.json",dict(status="FAIL" if failures else "PASS",failures=failures,
            storage="eager persistent contiguous slab",
            published_and_consumed_in_actual_timed_graph=True,sha_readback="separate same-graph live replay",rows=proof))
        if failures:
            raise ValueError(f"CogACT residual byte provenance failed: {failures}")
        if failures:
            raise ValueError(f"Residual-byte source check rejected {len(failures)} event(s)")
    if routes.action_group is not None:
        save(out/"group-refresh-samples.json",pack_branches)
    if routes.strict:
        save(out/"strict-backend-samples.json",dict(slot_order=routes.labels,samples=tier_receipts))
        save(out/"strict-physical.json",dict(status="PASS",slots=93,all_selected_planes_verified=True,
             width_to_arithmetic={2:"NVFP4",4:"NVFP4",6:"E4M3",8:"E4M3"},all_slot_receipts_correct=True,
             boundary_marks=[dict(name=routes.boundary_names[i],step_column=step,width=width,
                                  arithmetic="NVFP4" if width<=4 else "E4M3")
                             for (i,step),width in routes.static_expected.items()],
             unused_head="vlm.llm_backbone.llm.lm_head",denoising_steps=10,rows=287))
        counts={w:0 for w in WIDTHS}
        groups={k:{w:0 for w in WIDTHS} for k in ("vision","language","action")}
        for sample,picks in enumerate(receipts):
            for i,(name,width) in enumerate(zip(routes.labels,picks,strict=True)):
                if i>=83 and reuse_receipts and reuse_receipts[sample]["kind"][i-83]:
                    continue
                nr=len(routes.expected[name])
                counts[width]+=nr
                groups["vision" if i<51 else "language" if i<83 else "action"][width]+=nr
        save(out/"strict-precision.json",dict(status="PASS",check="per-projection native converter writes directly to backend-tagged device receipts",
             logical_prepared=485,physical_prepared=389,dormant_vocabulary_head="vlm.llm_backbone.llm.lm_head",
             per_query_router_slots=len(routes.labels),timed_queries=len(receipts),total_unforced_slots=len(routes.labels)*len(receipts),
             native_routed_calls_by_selected_width=counts,native_routed_calls_by_stage=groups,wrong_tier_receipts=0,
             forced_probes=[dict(width=w,arithmetic="NVFP4" if w<=4 else "E4M3",verified_slots=93,
                                 native_projection_receipts=sum(map(len,routes.expected.values()))) for w in WIDTHS],
             setup_time_projection_receipts=routes.setup_boundaries,
             fixed_query_boundary_widths=[dict(name=routes.boundary_names[i],step_column=s,width=b,
                                               arithmetic="NVFP4" if b<=4 else "E4M3")
                                           for (i,s),b in sorted(routes.static_expected.items())],
             width_to_arithmetic={2:"NVFP4",4:"NVFP4",6:"E4M3 FP8",8:"E4M3 FP8"},backend_fallbacks=0))
    language={v for b in banks if b.descriptor and "llm_backbone" in b.descriptor for v in b.rows}
    if language!={287}:
        raise ValueError(f"Full original Llama input was not preserved on every projection: {language}")
    visual={v for b in banks if b.spec["members"]==["vlm.projector.projector.0"] for v in b.rows}
    if visual!={256}:
        raise ValueError(f"Both towers must supply all 256 fused visual positions: {visual}")
    save(out/"real-rows.json",[dict(members=b.spec["members"],token_rows=sorted(b.rows)) for b in banks])
    cache_banks = [bank for bank in banks if bank.cache_tag is not None]
    if cache_banks or any(b.low is not None for b in banks):
        cold = []
        for i,q in enumerate(queries):
            for bank in cache_banks:
                bank.cache_tag.fill_(-1)
            for bank in banks:
                if bank.low is not None and bank.low.previous is not None:
                    bank.low.previous.fill_(-1)
                for tag in (bank.primary_tag,
                            bank.primary_hi.previous if bank.primary_hi is not None else None,
                            bank.primary_lo.previous if bank.primary_lo is not None else None):
                    if tag is not None:
                        tag.fill_(-1)
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            cold_action=query(q)
            elapsed=(time.perf_counter_ns()-start)/1e6
            cold.append(dict(index=i,query=q.id,wall_ms=elapsed,routes=routes.audit(),
                             timed_after_clearing_weight_cache=True,action=cold_action.tolist()))
        count=sum(b.cache_tag is not None or (b.low is not None and b.low.previous is not None) for b in banks)
        save(out/"cold-weight-cache.json",dict(banks=count,samples=cold,
             p50_ms=float(np.median([r["wall_ms"] for r in cold])),
             p90_ms=float(np.percentile([r["wall_ms"] for r in cold],90)),
             note="Every cached bank was invalidated before each independent CPU-to-CPU query. Timed graph was already warmed."))
    ms=[r["wall_ms"] for r in rows]
    report=dict(status="PASS",mode=mode,full_device_graph=True,logical_banks=485,physical_banks=len(banks),slots=93,
                device=torch.cuda.get_device_name(),compute_capability=list(torch.cuda.get_device_capability()),
                cuda=torch.version.cuda,torch=torch.__version__,qg128_verified_banks=len(banks),forced_widths=WIDTHS,
                steps=10,cfg=1.5,repetitions=3,queries=len(queries),fixture=fixture,
                scope="decoded CPU observation to denormalized 16x7 CPU action; includes physical width writes",
                width_histogram={b:int((np.array(receipts)==b).sum()) for b in WIDTHS},
                peak_allocated=torch.cuda.max_memory_allocated(),warmed_allocated=torch.cuda.memory_allocated(),
                latency_ms={f"p{p}":float(np.percentile(ms,p)) for p in (10,50,90,100)})
    if routes.fast is not None:
        report["fp8_workspace_and_cache"]=routes.fast.memory()
    if routes.fp4 is not None:
        report["nvfp4_workspace_and_cache"]=routes.fp4.memory()
    if routes.norm is not None:
        save(out/"checkpoint-residual-norm-qualification.json",routes.norm.evidence())
    if routes.high_fusion is not None:
        save(out/"strict-fp8-fusions.json",routes.high_fusion.evidence())
    if "-bound" in mode:
        save(out/"bound-output-qualification.json",routes.bound_proof)
    if "-rtx" in mode or "-chain" in mode:
        save(out/"action-chain-checks.json",list(chain_checks.values()))
    report["additional_W8_cache_bytes"] = sum(
        (b.primary_weight.nbytes if b.primary_weight is not None else 0)
        + (b.primary_hi.cached.nbytes if b.primary_hi is not None else 0)
        + (b.primary_lo.payload.nbytes+b.primary_lo.sfb.nbytes if b.primary_lo is not None else 0)
        for b in banks)
    if conditional:
        save(out/"conditional-graph.json",dict(dispatch=graph.dispatch,nodes=graph.nodes,branches=graph.branches))
    # A separate graph includes timing nodes so the headline samples keep their
    # original submission pattern. Placement follows actual module entry/exit.
    events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(3)]
    vision=core.vlm.vision_backbone
    hooks=[vision.register_forward_pre_hook(lambda *_:events[0].record()),
           vision.register_forward_hook(lambda *_:events[1].record())]
    def begin_action(module,inputs):
        if routes.current==0:
            events[2].record()
    hooks.append(core.action_model.net.x_embedder.register_forward_pre_hook(begin_action))
    end_event=torch.cuda.Event(enable_timing=True,external=True)
    try:
        def diagnostic_query():
            result=run_query()
            end_event.record()
            return result
        if conditional:
            diagnostic,_=preferred.capture(routes,stream,diagnostic_query)
        else:
            diagnostic=torch.cuda.CUDAGraph()
            with torch.cuda.graph(diagnostic,stream=stream):
                diagnostic_query()
    finally:
        for hook in hooks:
            hook.remove()
    per_stage=[]
    for q in queries:
        _,inputs=prepare(q)
        routes.reset_marks()
        if routes.residual is not None:
            routes.residual.observe(q)
        if routes.action_group is not None:
            routes.action_group.decisions.fill_(-1)
        for dst,src in zip(static,inputs,strict=True):
            dst.copy_(src)
        diagnostic.replay()
        torch.cuda.synchronize()
        per_stage.append(dict(query=q.id,vision_ms=events[0].elapsed_time(events[1]),
                              language_and_conditioning_ms=events[1].elapsed_time(events[2]),
                              denoise_ms=events[2].elapsed_time(end_event)))
    save(out/"diagnostic-stages.json",per_stage)
    if routes.residual is not None:
        report.update(arm=arm, residual_hits=sum(kind != 0 for row in reuse_receipts for kind in row["kind"]))
    save(out/"status.json",report)
    print(json.dumps(report),flush=True)
    if routes.lt is not None:
        routes.lt.close()
    for plan in routes.skinny:
        plan.close()


class CogACTSession:
    def __init__(self, query, routes, sample):
        self.query, self.routes, self.sample = query, routes, sample
        self.prompt = sample.instruction

    def set_prompt(self, prompt):
        self.prompt = prompt

    @torch.inference_mode()
    def infer(self, observation, instruction=None, *, initial_noise=None):
        image = observation["front"] if isinstance(observation, dict) else observation
        pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.dtype != np.uint8 or pixels.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB camera data for CogACT")
        noise = (np.random.standard_normal(self.sample.noise.shape).astype(np.float32) if initial_noise is None
                 else np.asarray(initial_noise, dtype=np.float32).reshape(self.sample.noise.shape))
        sample = replace(self.sample, front=pixels, instruction=instruction or self.prompt,
                         noise=noise, sequence_start=True)
        return {"actions": self.query(sample)}

    predict = infer

    def close(self):
        if self.routes.lt is not None:
            self.routes.lt.close()
        for plan in self.routes.skinny:
            plan.close()


def asset_paths(assets):
    return {key: assets.path(key) for key in ("checkpoint", "tokenizer", "cogact_source", "openvla_source",
                                             "request_manifest", "flashrt")}


def load_session(spec):
    from workspace import Assets

    paths = asset_paths(Assets.load(spec["assets"]))
    paths["checkpoint"] = Path(spec["checkpoint"])
    return run(paths, Path(spec["run"]), Path(os.environ["QMQ_COGACT_NATIVE"]),
               on_ready=CogACTSession, arm=spec.get("arm", "D2"))


if __name__=="__main__":
    from workspace import Assets
    assets=Assets.load(sys.argv[1])
    run(asset_paths(assets), Path(sys.argv[2]), Path(sys.argv[3]), arm=sys.argv[4] if len(sys.argv) > 4 else "D2")
