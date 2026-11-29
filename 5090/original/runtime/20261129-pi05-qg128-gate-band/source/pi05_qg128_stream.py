"""One QG128 bank for all widths and transient native GEMM workspaces."""

from collections import defaultdict
import ctypes as ct
from typing import NamedTuple

import torch

from pi05_dynamic_consumer_bank import DynamicBank, WIDTHS, stage_for
from pi05_mobiquant_w4a4 import dense_prefix
from pi05_w4a4_skinny import linear_scales
from pi05_uniform_w4a4_fused import full


class Source(NamedTuple):
    words: torch.Tensor
    scale: torch.Tensor
    center: torch.Tensor
    k: int
    n: int
    gains: dict


CUTLASS, SKINNY, FP8 = 0, 1, 2


class QG128Bank(DynamicBank):
    def __init__(self, pipe, fvk, bridge, raw_pack, events, skinny, transcode, prefetch):
        super().__init__(pipe,fvk,bridge,raw_pack,events,skinny)
        self.native = ct.CDLL(str(transcode))
        self.convert = self.native.pi05_qg128_transcode
        self.convert.argtypes = [ct.c_void_p]*6 + [ct.c_int]*6 + [ct.c_void_p]
        self.sources = {}
        self.prefetch = prefetch
        self.main, self.worker = torch.cuda.current_stream(), torch.cuda.Stream() if prefetch else None
        self.ready = [torch.cuda.Event() for _ in range(2)] if prefetch else []
        self.free = [torch.cuda.Event() for _ in range(2)] if prefetch else []
        self.plan, self.position, self.current_slot = None, 0, 0
        self.workspace = []

    def pack_planes(self, planes, name, layer, k, n):
        # Weight gains are scalars. Release each decoded tensor immediately.
        widths = WIDTHS if layer is not None and not name.startswith(("decoder_pre_", "decoder_time_")) else (4,)
        gains = {}
        for bits in widths:
            peak = dense_prefix(planes,bits,k,n).abs().max().float().reshape(1)
            divisor = 2688. if bits <= 4 else 448.
            gains[bits] = torch.where(peak > 0,peak/divisor,1.) if bits <= 4 else peak.clamp_min(1.e-9)/divisor
        self.sources[name,layer] = Source(planes.words,planes.scale.bfloat16(),
                                         ((2-planes.zero)*planes.scale).bfloat16(),planes.k,planes.n,gains)
        if n not in self.zeros:
            self.zeros[n] = torch.zeros(n,device="cuda",dtype=torch.bfloat16)
        return name,layer,(k,n,(k+127)//128*128),None,None,gains[4]

    def prepare_native(self, samples, stream):
        self.parts = torch.empty(10*8192*4,device="cuda",dtype=torch.float32)

    def make_workspace(self):
        weights = max((k*n if len(self.sources[name,layer].gains)>1 else pk*n//2)
                      for name,layer,(k,n,pk),*rest in self.sites.values())
        scales = max(self.fvk.nvfp4_sf_swizzled_bytes(n,pk) for _,_,(_,n,pk),*_ in self.sites.values())
        self.workspace = [(torch.empty(weights,device="cuda",dtype=torch.uint8),
                           torch.zeros(scales,device="cuda",dtype=torch.uint8)) for _ in range(2 if self.prefetch else 1)]

    def prepare_alternates(self, stream):
        self.make_workspace()

    def install_groups(self, records):
        groups = defaultdict(list)
        for name,layer,step,width,rows in records:
            if layer is None:
                continue
            stage = stage_for(name)
            groups[stage,step if stage == "action" else layer].append((name,layer,rows))
        self.groups = groups

    def _transcode(self, source, gain, code, meta, k, n, bits, layout, stream):
        self.call(self.convert,source.words.data_ptr(),source.scale.data_ptr(),source.center.data_ptr(),
                  gain.data_ptr(),code.data_ptr(),meta.data_ptr(),source.k,source.n,k,n,bits,layout,stream)

    def _encode_site(self, name, layer, rows, bits, slot, stream):
        site = self.sites[name,layer]
        k,n,pk = site[2]
        source = self.sources[name,layer]
        layout = FP8 if bits > 4 else SKINNY if rows == 10 and name.startswith("decoder_") else CUTLASS
        code,meta = self.workspace[slot]
        self._transcode(source,source.gains[bits],code,meta,k if layout==FP8 else pk,n,bits,layout,stream)

    def _enqueue(self, position):
        if position == len(self.plan):
            return
        slot = position % 2
        name,layer,rows,bits = self.plan[position]
        if self.is_inline(name,bits):
            return
        if position >= 2:
            self.worker.wait_event(self.free[slot])
        self._encode_site(name,layer,rows,bits,slot,self.worker.cuda_stream)
        self.ready[slot].record(self.worker)

    def enter_group(self, stage, index):
        if not self.prefetch:
            return
        if self.plan is not None:
            raise ValueError("Weight workspace already has an active group")
        self.plan = [(name,layer,rows,self.width(name,layer)) for name,layer,rows in self.groups[stage,index]]
        self.position = 0
        self.worker.wait_stream(self.main)
        self._enqueue(0)

    def leave_group(self):
        if not self.prefetch:
            return
        if self.position != len(self.plan):
            raise ValueError("Queried projections differed from the transcode plan")
        self.main.wait_stream(self.worker)
        self.plan = None

    def launch(self, site, activation, output, rows, stream):
        name,layer = site[:2]
        bits = self.width(name,layer)
        if self.is_inline(name,bits):
            if self.plan is not None and self.plan[self.position] != (name,layer,rows,bits):
                raise ValueError("Inline read does not correspond to the prefetched projection sequence")
            self.current_slot = self.position % 2
            if self.route_log is not None:
                self.route_log.append((name,layer,bits))
            self.launch_inline(site,activation,output,rows,bits,stream)
        else:
            super().launch(site,activation,output,rows,stream)
        self.advance_group()

    def advance_group(self):
        if self.plan is not None:
            self.free[self.current_slot].record(self.main)
            self.position += 1
            self._enqueue(self.position)

    def is_inline(self, name, bits):
        return False

    def weight_packet(self, site, bits, rows, stream):
        name,layer,(k,n,pk),*_ = site
        if self.plan is None:
            self.current_slot = 0
            self._encode_site(name,layer,rows,bits,0,stream)
        else:
            if self.plan[self.position] != (name,layer,rows,bits):
                raise ValueError("Weight transcode and projection order differ")
            self.current_slot = self.position % 2
            self.main.wait_event(self.ready[self.current_slot])
        code, meta = self.workspace[self.current_slot]
        gain = self.sources[name,layer].gains[bits]
        return (code,gain) if bits > 4 else (name,layer,(k,n,pk),code,meta,gain)

    def fragment(self, name, layer):
        return self.workspace[self.current_slot]

    def memory(self):
        return dict(resident_planes_bytes=sum(s.words.nbytes for s in self.sources.values()),
                    resident_affine_bytes=sum(s.scale.nbytes+s.center.nbytes for s in self.sources.values()),
                    resident_gains_bytes=sum(t.nbytes for s in self.sources.values() for t in s.gains.values()),
                    resident_native_weight_bytes=0,
                    weight_workspace_bytes=sum(t.nbytes for pair in self.workspace for t in pair),
                    banks=len(self.sources), prefetched=self.prefetch)

    def check_transcodes(self):
        from planes import Planes
        generator = torch.Generator(device="cuda").manual_seed(4428)
        stream = self.main.cuda_stream
        results = []
        for src_k,src_n,k,n in ((1024,128,1024,128),(145,97,256,128)):
            raw = torch.randn((src_n,src_k),device="cuda",dtype=torch.bfloat16,generator=generator)
            planes = Planes.encode(raw.float())
            source = Source(planes.words,planes.scale.bfloat16(),((2-planes.zero)*planes.scale).bfloat16(),src_k,src_n,{})
            for bits in WIDTHS:
                dense = dense_prefix(planes,bits,k,n)
                if bits <= 4:
                    _,_,_,reference,meta,gain = full.NVFP4.pack(self,dense,"transcode-witness")
                    formats = (CUTLASS,SKINNY)
                else:
                    gain = dense.abs().max().float().clamp_min(1.e-9).reshape(1)/448.
                    reference = (dense.T.float().contiguous()/gain).to(torch.float8_e4m3fn).view(torch.uint8)
                    meta, formats = None,(FP8,)
                for layout in formats:
                    code = torch.empty_like(reference).contiguous()
                    sf = torch.zeros_like(meta) if layout==CUTLASS else torch.zeros(n*k//16,device="cuda",dtype=torch.uint8)
                    self._transcode(source,gain,code,sf,k,n,bits,layout,stream)
                    if layout==SKINNY:
                        flat = torch.empty_like(sf).reshape(n,k//16)
                        linear_scales(meta,flat,n,k)
                        encoded,encoded_sf = torch.empty_like(code),torch.empty_like(sf)
                        self.call(self.pack_layout,reference.data_ptr(),flat.data_ptr(),encoded.data_ptr(),
                                  encoded_sf.data_ptr(),n,k,stream)
                    else:
                        encoded,encoded_sf = reference,meta
                    exact = torch.equal(code.flatten(),encoded.flatten()) and (encoded_sf is None or torch.equal(sf.flatten(),encoded_sf.flatten()))
                    # Allocate exactly the selected prefix to make the memory contract explicit.
                    sliced = source._replace(words=source.words[:bits//2].clone())
                    out,scales = torch.empty_like(code),torch.zeros_like(sf)
                    self._transcode(sliced,gain,out,scales,k,n,bits,layout,stream)
                    prefix_exact = torch.equal(code,out) and torch.equal(sf,scales)
                    if not exact or not prefix_exact:
                        different = (code.flatten()!=encoded.flatten()).nonzero().flatten()
                        raise ValueError((src_k,src_n,bits,layout,"transcode witness failed",exact,prefix_exact,
                                          different.numel(),int((sf.flatten()!=encoded_sf.flatten()).sum()) if encoded_sf is not None else 0,
                                          [(i, int(code.flatten()[i]), int(encoded.flatten()[i])) for i in different[:6].cpu().tolist()]))
                    results.append(dict(k=src_k,n=src_n,bits=bits,layout=layout,planes=bits//2,
                                        previous_encoding_exact=exact,truncated_allocation_exact=prefix_exact))
        return results
