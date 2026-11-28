import pytest
import torch
from gpu_vec_lut.mobiquant import pack_mobislices,dequantize
from gpu_vec_lut.mobiquant.chunk_binary import PreparedChunkBinaryLUT
from gpu_vec_lut.mobiquant.n50_backend import binary8_pack
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights

GPU=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')

def affine(n,m,k,seed=103):
    g=torch.Generator().manual_seed(seed)
    q=torch.randint(4,(4,m,k),generator=g,dtype=torch.uint8)
    s=torch.rand(4,m,(k+127)//128,generator=g)*.1+.01
    a=torch.randn(s.shape,generator=g)*.03
    bias=torch.randn(m,generator=g)*.01
    return torch.randn(n,k,generator=g),q,s,a,bias

def test_binary8_exhaustive_bitplanes_cpu():
    idx=torch.arange(256)
    lo=((idx[:,None]>>torch.arange(8))&1).to(torch.uint8)
    hi=lo.flip(0)
    q=(lo+2*hi)[None].repeat(4,1,1)
    p=pack_mobislices(q,torch.ones(4,256,1),torch.zeros(4,256,1))
    word=binary8_pack(p).long()[:,0,:]
    assert torch.equal(word[0]&255,idx)
    assert torch.equal(word[0]>>8,idx.flip(0))
    x=torch.tensor([.25,-.5,1.,2.,-4.,8.,16.,-32.],dtype=torch.float64)
    lut=lo.double()@x
    torch.testing.assert_close(lut[word[0]&255]+2*lut[word[0]>>8],q[0].double()@x,rtol=0,atol=0)

def test_centered_complement_cpu():
    g=torch.Generator().manual_seed(700)
    x=torch.randn(8,generator=g,dtype=torch.float64)
    idx=torch.arange(256);bits=((idx[:,None]>>torch.arange(8))&1).double()
    lut=(2*bits[:128]-1)@x
    ix=torch.where(idx&128!=0,(~idx)&127,idx)
    sign=torch.where(idx&128!=0,-1.,1.)
    signed=lut[ix]*sign
    torch.testing.assert_close(signed,(2*bits-1)@x,rtol=1e-14,atol=1e-14)
    torch.testing.assert_close(.5*signed+signed.flip(0)+1.5*x.sum(),(bits+2*bits.flip(0))@x,rtol=1e-14,atol=1e-14)

@GPU
@pytest.mark.parametrize('centered',[False,True])
@pytest.mark.parametrize('builder,kt,nt,w',[(0,1,32,4),(1,1,32,4),(1,2,32,8),(1,1,64,4)])
@pytest.mark.parametrize('n,m,k',[(1,1,1),(50,19,7),(50,33,127),(50,35,129),(50,17,257),(64,9,1024)])
def test_affine_tails_all_depths(centered,builder,kt,nt,w,n,m,k):
    x,q,s,a,b=affine(n,m,k);p=pack_mobislices(q,s,a,bias=b).to('cuda');x=x.cuda()
    f=PreparedChunkBinaryLUT(x,p,builder=builder,k_tile=kt,token_tile=nt,warps=w,split_k=16,centered=centered)
    assert f.splits==min(16,p.B)
    for depth in (1,2,3,4):
        y=f(x,torch.tensor([depth],device='cuda',dtype=torch.int32))
        torch.testing.assert_close(y.cpu().double(),chunk_fp64_oracle(x,q,s,a,depth,b),atol=1e-4,rtol=1e-4)

@GPU
@pytest.mark.parametrize('centered',[False,True])
@pytest.mark.parametrize('fold',[False,True])
@pytest.mark.parametrize('builder',[0,1])
def test_official_graph_updates(centered,fold,builder):
    ex=export_official_layer(synthetic_official_layer(k=256,m=35,bias=False,seed=672))
    assert (ex.official_z0!=ex.official_z0.round()).any()
    sw=OfficialStructuredWeights.from_export(ex,'cuda')
    x=torch.randn(50,256,device='cuda');base=x.clone();d=torch.tensor([4],device='cuda',dtype=torch.int32)
    f=PreparedChunkBinaryLUT(x,sw,fold_affine=fold,builder=builder,split_k=16,centered=centered)
    st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):f(x,d)
    torch.cuda.current_stream().wait_stream(st);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=st):y=f(x,d)
    for depth,scale in [(4,1),(2,-1),(3,1e-7),(1,0),(4,1e4)]:
        d.fill_(depth);x.copy_(base*scale);g.replay();torch.cuda.synchronize()
        oracle=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth)
        torch.testing.assert_close(y.cpu().double(),oracle,atol=1e-4*max(abs(scale),1e-7),rtol=1e-4)
    with pytest.raises(ValueError,match='Official'):PreparedChunkBinaryLUT(x,sw.packed,fold_affine=True)

@GPU
@pytest.mark.parametrize('centered',[False,True])
@pytest.mark.parametrize('m,k',[(4096,1024),(1024,4096)])
@pytest.mark.parametrize('seed',[681,682,683])
def test_n50_shapes(centered,m,k,seed):
    torch.backends.cuda.matmul.allow_tf32=False
    ex=export_official_layer(synthetic_official_layer(k=k,m=m,bias=True,seed=seed))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(50,k,device='cuda')
    weights=dequantize(sw.packed)
    for fold in (False,True):
        f=PreparedChunkBinaryLUT(x,sw,fold_affine=fold,warps=8,outputs_per_warp=8,k_tile=2,split_k=16,centered=centered)
        for depth in (1,2,3,4):
            y=f(x,torch.tensor([depth],device='cuda',dtype=torch.int32))
            ref=x@weights[:depth].sum(0).T+sw.packed.bias
            torch.testing.assert_close(y,ref,atol=1e-3,rtol=1e-4)
