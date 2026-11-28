"""Opt-in, single-thread research adapter for immutable model CUDA literals.

Does not cache observations, noise, activations, LUTs or weights. The original
model creates attention-mask / dt / time constants with CPU-to-device tensor
construction; pre-materializing those literals makes them capture-safe.
"""
import numbers
import torch

def install_graph_safe_suffix(suffix):
    """Opt-in equivalent PI05 suffix forward; only scalar mask assignment changes.

    Preserve the original module, weights, activations and dtype decisions.
    Return its original bound method so the caller can restore it. Full-model
    Graph correctness is checked against eager references collected BEFORE this
    adapter is installed. Unsupported upstream structure fails explicitly.
    """
    import inspect,sys,types
    import torch.nn.functional as F
    original=suffix.forward
    if 'att_row[0] = 1' not in inspect.getsource(original):
        raise ValueError('Unsupported PI05 suffix source; re-audit before adapting')
    time_embedding=sys.modules[type(suffix).__module__].create_sinusoidal_pos_embedding
    def forward(self,state,noisy_actions,time):
        time_emb=time_embedding(time,self.config.action_expert_config.hidden_size,
            min_period=self.config.min_period,max_period=self.config.max_period,device=time.device)
        time_emb=time_emb.to(dtype=time.dtype)
        time_emb=self.time_mlp_in(time_emb);time_emb=F.silu(time_emb)
        time_emb=self.time_mlp_out(time_emb);time_emb=F.silu(time_emb)
        action_emb=self.action_in_proj(noisy_actions);adarms_cond=time_emb
        if self.config.state_cond:
            if self.state_proj.weight.dtype==torch.float32:state=state.to(torch.float32)
            state_emb=self.state_proj(state);state_emb=self.state_mlp_in(state_emb)
            state_emb=F.silu(state_emb);state_emb=self.state_mlp_out(state_emb)
            state_emb=F.silu(state_emb);adarms_cond=adarms_cond+state_emb
        bsz,steps=action_emb.shape[:2]
        pad=torch.ones(bsz,steps,dtype=torch.bool,device=time.device)
        att=torch.zeros(steps,dtype=action_emb.dtype,device=action_emb.device)
        # Tensor.fill_ uses a device fill operation, avoiding scalar H2D copy.
        if steps>0:att[:1].fill_(1)
        return action_emb,pad,att.unsqueeze(0).expand(bsz,-1),adarms_cond
    suffix.forward=types.MethodType(forward,suffix)
    return original

def _literal(value):
    if isinstance(value, numbers.Number):return (type(value).__name__,value)
    if isinstance(value,(list,tuple)):return tuple(_literal(v) for v in value)
    raise TypeError('Not an immutable numeric literal')

class GraphLiteralCache:
    """Temporary torch.tensor adapter, restored on every context exit.

    Restricted to explicit CUDA numeric literals, requires_grad=False. Use only
    around an audited, single-thread model forward with read-only constants.
    Cache lifetime must outlive captured graphs. freeze() rejects new literals.
    """
    def __init__(self):self.cache={};self.frozen=False;self.original=None
    def freeze(self):self.frozen=True
    def __enter__(self):
        if self.original is not None:raise RuntimeError('Already active')
        self.original=torch.tensor;torch.tensor=self.tensor;return self
    def __exit__(self,*args):
        torch.tensor=self.original;self.original=None
    def tensor(self,data,*args,**kwargs):
        device=kwargs.get('device')
        if args or device is None or torch.device(device).type!='cuda' or kwargs.get('requires_grad',False):
            return self.original(data,*args,**kwargs)
        try:value=_literal(data)
        except TypeError:return self.original(data,*args,**kwargs)
        if set(kwargs)-{'dtype','device','requires_grad'}:
            return self.original(data,*args,**kwargs)
        key=(value,kwargs.get('dtype'),str(torch.device(device)))
        if key not in self.cache:
            if self.frozen:raise ValueError('Unseen CUDA literal in frozen graph adapter')
            self.cache[key]=self.original(data,**kwargs)
        return self.cache[key]
