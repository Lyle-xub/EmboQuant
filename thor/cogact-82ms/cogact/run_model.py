"""CogACT with the RTX reference activation scorer and a single canonical weight bank."""
import csv
import ctypes as ct
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from native_inputs import load_queries
from native_models import load_cogact
from planes import Planes
from west_cog_pipeline import CogACTPipeline
from west_cog_slice_dit import install_policy_stages


SRC = Path(os.environ.get("COGACT_CAMPAIGN_SOURCE",Path(__file__).resolve().parent))
WIDTHS = (2, 4, 6, 8)
STEPS = (8, 6, 6, 4, 4, 2, 2, 4, 6, 8)
P, I = ct.c_void_p, ct.c_int


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def bind(path, name, args):
    entry = getattr(ct.CDLL(str(path)), name)
    entry.argtypes, entry.restype = args, I
    return entry


def check(code):
    if code:
        raise RuntimeError(f"CUDA returned {code}")


def tensor_hash(tensor):
    return hashlib.sha256(memoryview(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B")).hexdigest()


class Routes:
    def __init__(self, out, mode, compare):
        calibration = SRC / "router-calibration-exact-v8.json"
        if hashlib.sha256(calibration.read_bytes()).hexdigest() != "cf59f99b62c0ab47d91b2178901565cfe7d344f869ddf64e799951d617830afe":
            raise ValueError("CogACT 5090 calibration SHA changed")
        document = json.loads(calibration.read_bytes())
        self.labels = document["graph_labels"][0]
        if len(self.labels) != 93 or self.labels[-10:] != [f"denoise.{i}" for i in range(10)]:
            raise ValueError("Unexpected CogACT 5090 route slots")
        self.ids = {name: i for i, name in enumerate(self.labels)}
        cuts = np.asarray(document["cuts"][0], dtype=np.float32)
        gain = 1. / np.maximum(np.square(cuts[:,1]), np.float32(1.e-8))
        shift = np.concatenate((np.zeros((93,1),np.float32), -np.cumsum(cuts**2 * gain[:,None],axis=1)), axis=1)
        self.gain = torch.from_numpy(gain).cuda()
        self.shift = torch.from_numpy(shift).cuda()
        with np.load(SRC / "mlp-weights.npz") as network:
            self.network = torch.from_numpy(np.concatenate([network[k].astype(np.float32).ravel()
                                                           for k in ("w1","b1","w2")])).cuda()
        self.forced = torch.full((93,), -1, device="cuda", dtype=torch.int32)
        self.selected = torch.full_like(self.forced, -1)
        self.receipts = torch.full((93,64), -1, device="cuda", dtype=torch.int32)
        self.native_marks=(torch.full((4,93,64),-1,device="cuda",dtype=torch.int32) if "-mark" in mode else None)
        self.expected = {name: set() for name in self.labels}
        self.constants = {bits: torch.tensor(bits, device="cuda", dtype=torch.int32) for bits in WIDTHS}
        self.features = torch.empty((93,8), device="cuda")
        self.score_kernel = bind(SRC / "build/router.so", "ir_score_depth", [P,I,P,P,P,I,P,P,P,P])
        self.decode = bind(out / "slices.so","cogact_decode",[P]*7+[I,I,P])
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
            self.tail_kernel=TailKernel(out/"strict-padding.so")
            self.static_marks=torch.full((4,16,11),-1,device="cuda",dtype=torch.int32)
            if self.native_marks is None:
                raise ValueError("Strict tiers require direct physical backend receipts")
        used_libraries = {}
        def snapshot(lib):
            lib=Path(lib).resolve(strict=True)
            destination=out/"loaded-libraries"/lib.name
            destination.parent.mkdir(exist_ok=True)
            with lib.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source,target)
            used_libraries[str(lib)]=hashlib.sha256(destination.read_bytes()).hexdigest()
            return destination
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
        if mode.endswith("-d1"):
            from residual import Residuals
            self.residual=Residuals(out/"reuse.so",legacy="-legacyprobe" in mode)
        if "mixed" in mode or "all-nvfp4" in mode:
            package=compare/"20261128-v1/source/FlashRT-upstream/flash_rt"
            lib=snapshot(SRC.parent/"cogact_ffn/liblive_nvfp4.so")
            if "-rtx" in mode:
                from cogact_ffn.rtx_low import NativeRtxLow
                bdir=SRC.parent/"cogact_ffn/rtx-low-02"
                low_lib=snapshot(bdir/"liblow.so")
                snapshot(bdir/"libbias.so")
                self.fp4=NativeRtxLow(lib,package,low_lib.parent)
                self.strict_oracle=low_lib
            else:
                from cogact_ffn.nvfp4 import NativeNVFP4
                self.fp4=NativeNVFP4(lib,package)
            if "-pad" in mode:
                if "all-nvfp4" not in mode:
                    raise ValueError("SigLIP padding is qualified separately for Thor all-depth NVFP4")
                self.fp4.enable_padding(snapshot(SRC.parent/"cogact_ffn/liblive_padfp4.so"))
            if "-tiles" in mode:
                tile_report=SRC.parent/"cogact_ffn/fp4-tiles-01.json"
                chosen=self.fp4.register_tiles(snapshot(SRC.parent/"cogact_ffn/libfp4_tiles.so"),
                                               json.loads(tile_report.read_bytes()))
                save(out/"shape-tiles.json",dict(source_sha=hashlib.sha256(tile_report.read_bytes()).hexdigest(),
                     selected={str(k):v for k,v in chosen.items()}))
            if "-transposed" in mode:
                from cogact_tail.install import install_down
                save(out/"transposed-down.json",install_down(self.fp4))
            if "fusedgate" in mode:
                from gate import GatedQuant
                self.gate=GatedQuant(out,self.fp4)
                save(out/"swiglu-native-byte-qualification.json",self.gate.qualify())
        if "direct" in mode:
            from cogact_action.direct import DirectAction
            self.direct = DirectAction()
        if "fp8" in mode:
            from cogact_ffn.native import NativeE4M3
            build = compare / "20261129-thor-gr-cog-single-v7/cogact/build"
            self.fast = NativeE4M3(snapshot(SRC.parent/"cogact_ffn/liblive_qg128.so"),
                                   snapshot(build/"libcogact_opt.so"), snapshot(build/"libcogact_qkvo_gemm.so"))
            if "-avector" in mode:
                record=SRC.parent/"cogact_ffn/activation-01.json"
                self.fast.register_activation(snapshot(SRC.parent/"cogact_ffn/libactivation_vec.so"),json.loads(record.read_bytes()))
            if "-lt" in mode:
                from cogact_lt.install import OutputGemm
                self.lt=OutputGemm(self.fast)
            if "-skinny" in mode:
                from strict_skinny import install as install_skinny
                self.skinny=install_skinny(self.fast,SRC.parent/"cogact_lt/lt.so",SRC/"skinny-01/results.json")
                save(out/"selected-action-fp8-algorithms.json",[dict(shape=p.shape,algo=p.algo) for p in self.skinny])
        save(out/"loaded-libraries.json",used_libraries)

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
        hashes = {key:tensor_hash(getattr(packed,key)) for key in ("words","scale","zero")}
        if hashes != spec["canonical_planes_sha256"]:
            raise ValueError(f"Checkpoint-derived MoBiQuant bank differs at {names}")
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
        inventory.append(dict(names=names,slot=label,consumer=index,hashes=hashes,K=bank.k,N=bank.n,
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
def run(xubo, out, mode):
    if "-stricttiers" not in mode or "all-nvfp4" in mode or "-action4" in mode:
        raise ValueError("This campaign requires W2/W4 NVFP4 and W6/W8 native FP8 for all participating projections")
    base_mode=mode
    for suffix in ("-front","-fusedgate","-pad","-tiles","-lt","-avector","-chain","-action4","-norm","-actgroup","-inplace","-mark","-transposed","-bound","-pixel","-legacyprobe","-stricttiers","-highfusion","-skinny","-highanchor"):
        base_mode=base_mode.replace(suffix,"")
    if base_mode not in ("stream","cache","fp8","cache-fp8","cache-fp8-direct","cache-fp8-preferred",
                    "cache-fp8-d1","cache-fp8-mixed","cache-fp8-mixed-d1","cache-fp8-all-nvfp4",
                    "cache-fp8-fastblocks","cache-fp8-all-nvfp4-fastblocks","cache-fp8-all-nvfp4-fastblocks-d1",
                    "cache-fp8-preferred-anchor","cache-fp8-all-nvfp4-preferred-anchor",
                    "cache-fp8-all-nvfp4-fastblocks-preferred-anchor","cache-fp8-all-nvfp4-fastblocks-preferred-anchor-d1",
                    "cache-fp8-mixed-anchor",
                    "cache-fp8-mixed-rtx","cache-fp8-mixed-rtx-fastblocks","cache-fp8-mixed-rtx-fastblocks-d1",
                    "cache-fp8-mixed-rtx-direct"):
        raise ValueError(mode)
    if torch.cuda.get_device_capability()!=(11,0):
        raise ValueError("Requires Jetson AGX Thor")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    base = xubo/"vla-full-query-20261128"
    compare = base/"Results/comparison-thor"
    manifest,queries = load_queries(compare/"20261128-v1/inputs/manifest.json","cogact")
    fixture = manifest["archive_sha256"]
    if fixture != "cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f":
        raise ValueError("Frozen queries changed")
    print("loading real CogACT checkpoint",flush=True)
    policy = load_cogact(xubo,base/"checkpoints/cogact",queries,"native")
    template = json.loads((base/"a16-gr-cog-optin-20261128/capsule/cogact-installation-xubo.json").read_bytes())
    routes = Routes(out,mode,compare)
    banks = install(policy.core,routes,template,out)
    if routes.padding:
        save(out/"siglip-padding-qualification.json",routes.padding)
    if routes.gain_tile_checks:
        save(out/"rtx-gain-tile-qualification.json",routes.gain_tile_checks)
    if routes.strict:
        save(out/"strict-padding-qualification.json",{str(k):v for k,v in routes.strict_qualification.items()})
    if routes.action_native:
        if sum(b.descriptor=="action" and b.low is not None for b in banks)!=48:
            raise ValueError("Incomplete 12×4 DiT native bank coverage")
        save(out/"real-34-row-action-qualification.json",routes.action_native)
    if "-actgroup" in mode:
        from action_group import ActionGroup
        routes.action_group=ActionGroup(out,banks)
    stage_proof = install_policy_stages(policy.core,"cogact")
    if "-highfusion" in mode:
        from cogact_fp8_fusion.native import FP8Fusion
        routes.high_fusion=FP8Fusion(SRC.parent/"cogact_fp8_fusion/build-01",routes.fast,policy.core.vlm.llm_backbone.llm.model.layers)
    if "-norm" in mode:
        from cogact_norm.native import NativeNorm
        file=SRC.parent/"cogact_norm/libcogact_norm.so"
        library=out/"loaded-libraries"/file.name
        shutil.copyfile(file,library)
        routes.norm=NativeNorm(library,routes.fp4,policy.core.vlm.llm_backbone.llm.model.layers)
    if "fastblocks" in mode:
        from full_tokens import install as install_full_tokens
        save(out/"language-qualification.json",install_full_tokens(policy.core,out,compare))
    conditional = "preferred" in mode or mode.endswith("-d1") or "mixed" in mode
    if conditional:
        import preferred
        preferred.install(routes,policy.core,template)
        pipe = preferred.PreferredPipeline(policy.core,STEPS,routes)
    else:
        routes.install_scorers(policy.core)
        pipe = CogACTPipeline(policy.core,STEPS,routes)
    if "front" in mode:
        from front import Front
        front=Front(pipe,out/"slices.so")
        save(out/"frontend-qualification.json",front.qualify(queries))
        if "-pixel" in mode:
            from cogact_pixels.frontend import GPUFront
            front=GPUFront(front,SRC.parent/"cogact_pixels/libpix.so")
            save(out/"pixel-resize-qualification.json",front.qualify(queries))
        pipe.prepare=front
    if "-rtx" in mode or "-chain" in mode:
        from action_chain import install as install_chain
        chain_checks=install_chain(pipe,out)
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
    stats = policy.core.get_action_stats("fractal20220817_data")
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
    forced = []
    for n,bits in enumerate(WIDTHS):
        routes.forced.fill_(n)
        forced.append(query(queries[0]))
        if routes.audit()!=[bits]*93 or (conditional and graph.executed[:93].cpu().tolist()!=[bits]*93):
            raise ValueError("Four-width diagnostic failed")
    np.save(out/"forced-actions.npy",forced)
    routes.forced.fill_(-1)
    for q in queries:
        query(q)
    actions,rows,receipts = [],[],[]
    reuse_receipts=[]
    pack_branches=[]
    tier_receipts=[]
    gpu_clock=Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")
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
            if gpu_clock.is_file():
                rows[-1]["sample_end_gpu_hz"]=int(gpu_clock.read_text())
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
            storage="historical graph-pool diagnostic" if routes.residual.legacy else "eager persistent contiguous slab",
            published_and_consumed_in_actual_timed_graph=True,sha_readback="separate same-graph live replay",rows=proof))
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
                steps=10,cfg=1.5,repetitions=3,queries=8,fixture=fixture,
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
    reference = compare/"20261129-thor-gr-cog-single-v7/cogact/B-BF16-r2"
    native_samples = json.loads((reference/"samples.json").read_bytes())
    ref_actions = np.load(reference/"actions.npy")
    if len(native_samples) != len(rows) or ref_actions.shape != np.array(actions).shape:
        raise ValueError("Unmatched native BF16 actions")
    if any((int(r['rep']),int(r['index']),r['query']) !=
           (int(s['rep']),int(s['index']),s['query']) for r,s in zip(rows,native_samples)):
        raise ValueError("Native BF16 query order differs")
    delta = np.array(actions,dtype=np.float64)-ref_actions
    save(out/"action-error.json",dict(reference=str(reference),native_vs_routed_mae=float(np.abs(delta).mean()),
                                      rms=float(np.mean(delta**2)**.5),max_abs=float(np.abs(delta).max()),
                                      scope="paired frozen open-loop full actions"))
    # A separate graph includes timing nodes so the headline samples keep their
    # original submission pattern. Placement follows actual module entry/exit.
    events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(3)]
    vision=policy.core.vlm.vision_backbone
    hooks=[vision.register_forward_pre_hook(lambda *_:events[0].record()),
           vision.register_forward_hook(lambda *_:events[1].record())]
    def begin_action(module,inputs):
        if routes.current==0:
            events[2].record()
    hooks.append(policy.core.action_model.net.x_embedder.register_forward_pre_hook(begin_action))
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
    if os.environ.get("COGACT_PROFILE")=="1":
        import torch.profiler as profiler
        with profiler.profile(activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.CUDA]) as prof:
            for q in queries[::2]:
                with profiler.record_function("CogACT full query "+q.id):
                    query(q)
        trace_path=out/"full-graph-trace.json"
        prof.export_chrome_trace(str(trace_path))
        with trace_path.open("rb") as source,gzip.open(out/"full-graph-trace.json.gz","wb",compresslevel=3) as target:
            shutil.copyfileobj(source,target)
        trace_path.unlink()
        from profile_trace import reduce as reduce_trace
        save(out/"profile-reduced.json",reduce_trace(out/"full-graph-trace.json.gz"))
    save(out/"status.json",report)
    print(json.dumps(report),flush=True)
    if routes.lt is not None:
        routes.lt.close()
    for plan in routes.skinny:
        plan.close()


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
