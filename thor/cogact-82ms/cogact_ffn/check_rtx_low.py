"""Validate native low-width operands against the verbatim RTX converter, and check pre-bias gain."""

import argparse
import json
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from cogact_ffn.native import _load,_call,I,P
from cogact_ffn.rtx_low import NativeRtxLow


def expand(data, scales, rows, k):
    rr = torch.arange(rows,device="cuda")[:,None]
    gg = torch.arange(k//16,device="cuda")[None,:]
    indices = (rr//128*(k//64)+gg//4)*512 + (rr%32)*16 + ((rr//32)%4)*4 + gg%4
    sf = scales[indices].to(torch.int32)
    mant = (sf & 7).float()
    exp = (sf>>3) & 15
    factors = torch.where(exp==0,mant/512.,torch.ldexp(1.+mant/8.,exp-7))
    byte = data[:rows*k//2].reshape(rows,-1).to(torch.int32)
    q = torch.stack((byte & 15,byte >> 4),dim=-1).reshape(rows,k//16,16)
    lut = torch.tensor([0,.5,1,1.5,2,3,4,6],device="cuda")
    return ((1-2*(q>>3))*lut[q&7]*factors[:,:,None]).reshape(rows,k)


@torch.inference_mode()
def run(args):
    torch.manual_seed(111)
    engine = NativeRtxLow(args.stock,args.package,args.build)
    oracle = _load(args.build/"liblow.so","pi05_qg128_transcode",[P]*6+[I]*6+[P])
    m,n,k = 287,256,512
    words = torch.randint(-2**31,2**31-1,(4,n,k//16),device="cuda",dtype=torch.int32)
    scales = torch.rand(n,k//128,device="cuda").bfloat16()
    centers = (torch.rand(n,k//128,device="cuda")-.5).bfloat16()
    scales[0].zero_()
    centers[0].zero_()
    bank = engine.prepare(words,scales,centers,True)
    historic = [t.contiguous() for t in (words.permute(0,2,1),scales.T,centers.T)]
    x = torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
    bias = torch.randn(n,device="cuda",dtype=torch.bfloat16)
    width = torch.full((),2,device="cuda",dtype=torch.int32)
    expected_payload = torch.empty_like(bank.payload)
    expected_sfb = torch.empty_like(bank.sfb)
    shifts = torch.arange(16,device="cuda")*2
    s = torch.cuda.current_stream()
    engine.project(x,bank,width,bias)
    bank.previous.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=s):
        output = engine.project(x,bank,width,bias)
    data = []
    for bits in (2,4,4,2,2,4):
        width.fill_(bits)
        graph.replay()
        q = torch.zeros((n,k//16,16),dtype=torch.int32,device="cuda")
        for plane in words[:bits//2]:
            q = q*4 + ((plane[:,:,None] >> shifts)&3)
        unit = 4.**(1-bits//2)
        signed = q.reshape(n,k//128,128).float()*unit-(2.-.5*unit)
        bf = torch.addcmul(centers.float()[:,:,None],signed,scales.float()[:,:,None]).bfloat16()
        peak = bf.abs().max().float()
        gain = torch.where(peak>0,peak/2688.,1.)
        torch.testing.assert_close(bank.rtx_gains[bits//2-1],gain,rtol=0,atol=0)
        _call(oracle,*(t.data_ptr() for t in historic),gain.data_ptr(),expected_payload.data_ptr(),
              expected_sfb.data_ptr(),k,n,k,n,bits,0,s.cuda_stream)
        torch.testing.assert_close(bank.payload,expected_payload,rtol=0,atol=0)
        torch.testing.assert_close(bank.sfb,expected_sfb,rtol=0,atol=0)
        a = expand(engine.activation,engine.sfa,m,k)
        b = expand(expected_payload,expected_sfb,n,k)
        reference = torch.addmm(bias.float(),a,b.T,alpha=float(gain)).bfloat16()
        torch.testing.assert_close(output,reference,rtol=.02,atol=.03)
        assert bank.executed_bits.item()==bits
        data.append({"bits":bits,"weight_payload_errors":0,"sfb_errors":0,"actual_gain":float(gain),
                     "max_abs_vs_dense_unpack":float((reference.float()-output.float()).abs().max())})
    return {"status":"PASS","gpu":torch.cuda.get_device_name(),"shape_mnk":[m,n,k],"checks":data,
            "scope":"synthetic QG128 weights; reference is original 5090 transcode source compiled for SM110a"}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("package","build","stock","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    stream=torch.cuda.Stream()
    with args.output.open("x",encoding="utf8") as out:
        try:
            with torch.cuda.stream(stream):
                result=run(args)
            json.dump(result,out,indent=2)
            print(result["status"],len(result["checks"]))
        except Exception:
            json.dump({"status":"FAIL","traceback":traceback.format_exc()},out,indent=2)
            raise
