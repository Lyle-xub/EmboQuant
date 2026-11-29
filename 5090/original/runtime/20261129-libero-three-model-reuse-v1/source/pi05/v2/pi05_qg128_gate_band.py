"""Two-slot FP8 Gate/Up bands in the QG128 router, with a full-shape Down GEMM."""

import ctypes as ct

import torch

from pi05_qg128_gate_epilogue import A4,GATE,HIDDEN,INPUT,ROWS,EpilogueBank


BASE,TWO,FOUR="baseline","gate-two-bands","gate-four-bands"
ARMS=(BASE,TWO,FOUR)
BANDS={BASE:1,TWO:2,FOUR:4}


class BandBank(EpilogueBank):
    def __init__(self,*args,band_lib,**kwargs):
        super().__init__(*args,**kwargs)
        self.band_native=ct.CDLL(str(band_lib))
        p,i=ct.c_void_p,ct.c_int
        self.band_native.pi05_gate_band_geglu_a8.argtypes=[p]*3+[i]*4+[p]
        self.native.pi05_qg128_gate_band_transcode.argtypes=[p]*5+[i]*5+[p]
        self.band_arm=BASE
        self.band_bf16=torch.empty((ROWS,HIDDEN),dtype=torch.bfloat16,device="cuda")

    def _encode_band(self,layer,bits,count,band,slot,stream):
        src=self.sources[GATE,layer]
        h=HIDDEN//count
        data=self.workspace[slot][0]
        self.call(self.native.pi05_qg128_gate_band_transcode,src.words.data_ptr(),src.scale.data_ptr(),
                  src.center.data_ptr(),src.gains[bits].data_ptr(),data.data_ptr(),INPUT,2*HIDDEN,
                  2*h,bits,band*h,stream)

    def _encode_site(self,name,layer,rows,bits,slot,stream):
        count=BANDS[self.band_arm]
        if name==GATE and bits>4 and count>1:
            self._encode_band(layer,bits,count,0,slot,stream)
        else:
            super()._encode_site(name,layer,rows,bits,slot,stream)

    def _queue_band(self,layer,bits,count,band):
        slot=band%2
        self.worker.wait_event(self.free[slot])
        self._encode_band(layer,bits,count,band,slot,self.worker.cuda_stream)
        self.ready[slot].record(self.worker)

    def launch(self,site,activation,output,rows,stream):
        name,layer,shape,*_=site
        bits=self.width(name,layer)
        count=BANDS[self.band_arm]
        if name!=GATE or bits<=4 or count==1:
            return super().launch(site,activation,output,rows,stream)
        if ((rows,shape)!=(ROWS,(INPUT,2*HIDDEN,INPUT)) or self.plan is None or self.position!=2
                or self.plan[self.position]!=(name,layer,rows,bits)
                or self.pending_gate is not None or self.pending_down is not None):
            raise ValueError("Unexpected Gate stripe or double-buffer state")

        h=HIDDEN//count
        # Keep activation gain and both weight gains identical to the full GEMM.
        self.fvk.quantize_fp8_device(activation,self.prefill8.data_ptr(),self.a_scale.data_ptr(),rows*INPUT,stream=stream)
        a=self.prefill8.data_ptr()
        wg=self.sources[name,layer].gains[bits].data_ptr()
        dg=self.prefix_scales.data_ptr()+4*(17*(bits//2-3)+layer)
        result=self.fp8_output.data_ptr()
        dst=self.band_bf16.data_ptr()

        self._queue_band(layer,bits,count,1)
        for band in range(count):
            slot=band%2
            self.main.wait_event(self.ready[slot])
            self.prefill_gemm.fp8_nt_dev(a,self.workspace[slot][0].data_ptr(),dst,rows,2*h,INPUT,
                                         self.a_scale.data_ptr(),wg,stream=stream)
            self.free[slot].record(self.main)
            if band+2<count:
                self._queue_band(layer,bits,count,band+2)
            if band+1==count:
                self.position+=1
                self._enqueue(self.position)  # full Down weights, while the last GeGLU writes its stripe
            self.call(self.band_native.pi05_gate_band_geglu_a8,dst,result,dg,rows,h,HIDDEN,band*h,stream)

        if self.route_log is not None:
            self.route_log.append((name,layer,bits))
        self.pending_gate=(layer,output,bits,self.fp8_output,None,dg)

    def check_bands(self):
        """Real weight bands and synthetic activation packets must match the whole operands."""
        stream=self.main.cuda_stream
        src=self.sources[GATE,0]
        whole,meta=self.workspace[0]
        stripe=self.workspace[1][0]
        rows=5
        merged=torch.randn((rows,2*HIDDEN),dtype=torch.bfloat16,device="cuda",
                           generator=torch.Generator(device="cuda").manual_seed(4492))
        gain=torch.tensor([0.02],device="cuda")
        reference=torch.empty((rows,HIDDEN),dtype=torch.uint8,device="cuda")
        test=torch.empty_like(reference)
        self.call(self.prefix_native.pi05_prefix_geglu_pack,merged.data_ptr(),reference.data_ptr(),0,gain.data_ptr(),
                  rows,HIDDEN,1,stream)
        checks=[]
        for count in (2,4):
            h=HIDDEN//count
            gg,uu=merged.chunk(2,dim=1)
            for i in range(count):
                packet=torch.cat((gg[:,i*h:(i+1)*h],uu[:,i*h:(i+1)*h]),dim=1).contiguous()
                self.call(self.band_native.pi05_gate_band_geglu_a8,packet.data_ptr(),test.data_ptr(),gain.data_ptr(),
                          rows,h,HIDDEN,i*h,stream)
            act_exact=torch.equal(reference,test)
            for bits in (6,8):
                self._transcode(src,src.gains[bits],whole,meta,INPUT,2*HIDDEN,bits,2,stream)
                gate,up=whole[:2*HIDDEN*INPUT].view(2*HIDDEN,INPUT).chunk(2,dim=0)
                exact=True
                for i in range(count):
                    self._encode_band(0,bits,count,i,1,stream)
                    got=stripe[:2*h*INPUT].view(2*h,INPUT)
                    exact=exact and torch.equal(got[:h],gate[i*h:(i+1)*h]) and torch.equal(got[h:],up[i*h:(i+1)*h])
                if not exact or not act_exact:
                    raise ValueError(("Gate/Up band check",count,bits,exact,act_exact))
                checks.append(dict(bands=count,bits=bits,raw_fp8_weight_exact=exact,a8_geglu_output_exact=act_exact))
        return checks

    def warm_bands(self,router,data,index):
        from pi05_uniform_w4a4_fused import full

        self.epi_arm=A4
        for arm in ARMS[1:]:
            self.band_arm=arm
            for bits in (6,8):
                router.runtime.feed(*full.frozen_request(data,index))
                router.body(router.identical([bits]*55))
                router.runtime.read()
        self.band_arm=BASE
