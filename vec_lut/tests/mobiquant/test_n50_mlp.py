import pytest,torch
from gpu_vec_lut.mobiquant.n50_mlp import interleave_gate_up,gate_up_epilogue,PreparedGateUpLUT,PreparedV2MLP
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant import unpack_mobislices

def weights(m,k,seed,device):
    ex=export_official_layer(synthetic_official_layer(k=k,m=m,bias=True,seed=seed))
    return ex,OfficialStructuredWeights.from_export(ex,device)

def test_joint_pack_cpu():
    a,g=weights(33,128,51,'cpu');b,u=weights(33,128,52,'cpu');joint=interleave_gate_up(g,u)
    q=unpack_mobislices(joint.packed)
    assert torch.equal(q[:,0::2],a.q) and torch.equal(q[:,1::2],b.q)
    assert torch.equal(joint.z0[:,0::2],g.z0) and torch.equal(joint.z0[:,1::2],u.z0)

CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
@CUDA
@pytest.mark.parametrize('bf16',[False,True])
@pytest.mark.parametrize('strict',[False,True])
def test_real_gelu_formula(bf16,strict):
    p=torch.linspace(-12,12,10000,device='cuda').reshape(50,200)
    a,b=p[:,0::2],p[:,1::2]
    if bf16:a=a.bfloat16();b=b.bfloat16()
    ref=(torch.nn.functional.gelu(a,approximate='tanh')*b).float()
    torch.testing.assert_close(gate_up_epilogue(p,bf16,strict),ref,atol=2e-5 if not bf16 else 2e-3,rtol=1e-5 if not bf16 else .008)

@CUDA
@pytest.mark.parametrize('n',[1,48,50,56,64])
@pytest.mark.parametrize('rt',[0,2,4])
def test_joint_graph(n,rt):
    a,g=weights(33,128,51,'cuda');b,u=weights(33,128,52,'cuda');x=torch.randn(n,128,device='cuda')
    f=PreparedGateUpLUT(x,g,u,token_reuse=rt or 2,m_tile=512 if rt==2 else 256,interleaved=bool(rt),strict_tanh=bool(rt));d=torch.tensor([4],device='cuda',dtype=torch.int32)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):y=f(x,d)
    for dep in (4,1,3,2):
        x.mul_(-.5);d.fill_(dep);graph.replay();torch.cuda.synchronize()
        gate=chunk_fp64_oracle(x,a.q,a.scales,a.offsets,dep,a.bias);up=chunk_fp64_oracle(x,b.q,b.scales,b.offsets,dep,b.bias)
        ref=torch.nn.functional.gelu(gate,approximate='tanh')*up
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)

@CUDA
def test_full_mlp_fp64():
    a,g=weights(256,128,51,'cuda');b,u=weights(256,128,52,'cuda');c,w=weights(128,256,53,'cuda')
    x=torch.randn(50,128,device='cuda');f=PreparedV2MLP(x,g,u,w)
    for dep in (1,2,3,4):
        gate=chunk_fp64_oracle(x,a.q,a.scales,a.offsets,dep,a.bias);up=chunk_fp64_oracle(x,b.q,b.scales,b.offsets,dep,b.bias)
        h=torch.nn.functional.gelu(gate,approximate='tanh')*up;ref=chunk_fp64_oracle(h,c.q,c.scales,c.offsets,dep,c.bias)
        out=f(x,torch.tensor([dep],device='cuda',dtype=torch.int32))
        torch.testing.assert_close(out.cpu().double(),ref,atol=1e-4,rtol=1e-4)
