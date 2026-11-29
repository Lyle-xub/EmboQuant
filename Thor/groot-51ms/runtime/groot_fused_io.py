"""Reuse BF16 projection scratch and fuse exact West FP16 output operations."""
import ast
from collections import Counter
import ctypes as ct
import inspect
import textwrap

import torch


P, I = ct.c_void_p, ct.c_int


def operation(node, module, *names):
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    call = node.value
    fn = call.func
    if (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and
            fn.value.id == module and fn.attr in names and not call.keywords):
        return call
    return None


def same(a, b):
    return ast.dump(a) == ast.dump(b)


def has_area(expr, rows, cols):
    return (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult) and
            (same(expr.left, rows) and same(expr.right, cols) or
             same(expr.left, cols) and same(expr.right, rows)))


class Rewrite(ast.NodeTransformer):
    def __init__(self):
        self.sites = Counter()

    def fuse(self, statements):
        rewrites = []
        i = 0
        while i < len(statements):
            node = statements[i]
            mm = operation(node, "gemm", "fp16_nn")
            bias = operation(statements[i+1], "fvk", "add_bias_fp16") if i+1 < len(statements) else None
            if mm and bias and len(mm.args) == 7 and len(bias.args) == 5 and all(
                    same(mm.args[a], bias.args[b]) for a,b in ((2,0),(3,2),(4,3),(6,4))):
                residual = ast.Constant(None)
                tail = 0
                self.sites["bias"] += 1
                if i+2 < len(statements):
                    gelu = operation(statements[i+2], "fvk", "gelu_inplace_fp16")
                    res = operation(statements[i+2], "fvk", "residual_add_fp16")
                    if (gelu and len(gelu.args)==3 and same(gelu.args[0], mm.args[2]) and
                            has_area(gelu.args[1],mm.args[3],mm.args[4]) and same(gelu.args[2],mm.args[6])):
                        tail = 1
                        self.sites["gelu"] += 1
                    elif (res and len(res.args)==4 and same(res.args[1],mm.args[2]) and
                            has_area(res.args[2],mm.args[3],mm.args[4]) and same(res.args[3],mm.args[6])):
                        tail, residual = 2, res.args[0]
                        self.sites["residual"] += 1
                mm.func.attr = "groot_fused_projection"
                mm.args.extend((bias.args[1], residual, ast.Constant(tail), ast.Name(id="fvk",ctx=ast.Load())))
                i += 2 + int(tail!=0)
            else:
                i += 1
            rewrites.append(node)
        return rewrites

    @staticmethod
    def signature(node):
        fn = operation(node, "gemm", "fp16_nn", "groot_fused_projection")
        if fn is None or same(fn.args[0],fn.args[2]) or (len(fn.args)>7 and fn.args[9].value!=0):
            return None
        return tuple(ast.dump(fn.args[i]) for i in (0,3,5,6))

    @staticmethod
    def helper(name, args):
        return ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="gemm",ctx=ast.Load()),
                        attr=name,ctx=ast.Load()),args=args,keywords=[]))

    def share_inputs(self, statements):
        rewrites = []
        start = 0
        while start < len(statements):
            signature = self.signature(statements[start])
            stop = start+1
            while signature and stop<len(statements) and self.signature(statements[stop])==signature:
                stop += 1
            if stop-start>1:
                call = statements[start].value
                rewrites.append(self.helper("groot_begin_inputs", [call.args[i] for i in (0,3,5,6)]))
                rewrites.extend(statements[start:stop])
                rewrites.append(self.helper("groot_end_inputs", []))
                self.sites["shared_input"] += 1
            else:
                rewrites.append(statements[start])
            start = stop
        return rewrites

    def generic_visit(self, node):
        super().generic_visit(node)
        for name, children in ast.iter_fields(node):
            if isinstance(children,list) and children and all(isinstance(x,ast.stmt) for x in children):
                setattr(node,name,self.share_inputs(self.fuse(children)))
        return node


def prepare_stage(stage):
    path = inspect.getsourcefile(stage)
    parsed = ast.parse(textwrap.dedent(inspect.getsource(stage)),filename=path)
    rewrite = Rewrite()
    namespace = dict(stage.__globals__)
    exec(compile(ast.fix_missing_locations(rewrite.visit(parsed)),path,"exec"), namespace)
    return namespace[stage.__name__],dict(rewrite.sites)


class ProjectionIO:
    def __init__(self, library, runtime):
        from flash_rt.models.groot_n17.slice_pipeline import _view

        self.runtime,self.view = runtime,_view
        self.base = runtime.launch_exact
        self.lib = ct.CDLL(str(library))
        self.ingress = self.lib.groot_projection_ingress
        self.ingress.argtypes,self.ingress.restype = [P,P,I,P],I
        self.egress = self.lib.groot_projection_egress
        self.egress.argtypes,self.egress.restype = [P,P,P,P,I,I,I,P],I
        rows = max(runtime.Sv,runtime.S,41)
        largest = max(max(shape) for _,_,shape in runtime.banks.values())
        self.input = torch.empty(rows*largest,device="cuda",dtype=torch.bfloat16)
        self.output = torch.empty_like(self.input)
        self.cache = None
        self.audit = Counter()

    @staticmethod
    def check(rc, label):
        if rc:
            raise RuntimeError(f"GR00T {label} CUDA error {rc}")

    def begin(self, data, rows, k, stream):
        if self.cache is not None or rows*k>self.input.numel():
            raise ValueError("Unexpected GR00T shared projection input")
        self.check(self.ingress(data,self.input.data_ptr(),rows*k,stream),"shared BF16 ingress")
        self.cache = (data,rows,k,stream)
        self.audit["shared_inputs"] += 1

    def end(self):
        if self.cache is None:
            raise ValueError("Missing GR00T shared projection input")
        self.cache = None

    def dispatch(self,key,a,out,bits,bias=None,residual=None,tail=0,fvk=None):
        _,(_,bank),(n,k) = self.runtime.banks[key]
        rows = a.numel()//k
        stream = torch.cuda.current_stream().cuda_stream
        x = a.data_ptr()
        y = out.data_ptr()
        if bank is None or n%2 or rows*k%2 or not a.is_contiguous() or not out.is_contiguous():
            self.base(key,a,out,bits)
            if bias is not None:
                fvk.add_bias_fp16(y,bias,rows,n,stream)
                if tail==1:
                    fvk.gelu_inplace_fp16(y,rows*n,stream)
                elif tail==2:
                    fvk.residual_add_fp16(residual,y,rows*n,stream)
            return
        if a.dtype!=torch.float16 or out.dtype!=torch.float16 or max(rows*k,rows*n)>self.output.numel():
            raise ValueError("Unexpected GR00T BF16 ingress or FP16 output geometry")
        if self.cache is None:
            self.check(self.ingress(x,self.input.data_ptr(),rows*k,stream),"BF16 ingress")
        else:
            if self.cache!=(x,rows,k,stream) or x in (y,residual):
                raise ValueError("GR00T shared input is modified by a sibling")
            self.audit["shared_consumers"] += 1
        bank.launch_into(self.input.data_ptr(),self.output.data_ptr(),rows,bits,stream)
        self.check(self.egress(self.output.data_ptr(),bias,y,residual,rows,n,tail,stream),"projection egress")
        self.audit[{0:"bias_or_cast",1:"fused_gelu",2:"fused_residual"}[tail]] += 1

    def pointer_projection(self, x, w, y, rows, n, k, stream, bias=None, residual=None, tail=0, fvk=None):
        runtime = self.runtime
        key = runtime.ptrs[w]
        name,_,shape = runtime.banks[key]
        if shape!=(n,k) or stream!=torch.cuda.current_stream().cuda_stream:
            raise ValueError("GR00T pointer projection geometry changed")
        bits = runtime.bits(name)
        self.dispatch(key,self.view(x,rows,k),self.view(y,rows,n),bits,bias,residual,tail,fvk)
        if runtime.trace is not None:
            runtime.trace.append(dict(key=key,name=name,rows=rows,n=n,k=k,bits=bits,backend="a16_fused_io"))

    def install(self):
        runtime = self.runtime
        sites = {}
        for name,(stage,args) in runtime.ops.items():
            replacement,sites[name] = prepare_stage(stage)
            runtime.ops[name] = replacement,args
        if not sites["dit_forward"].get("residual") or not sites["dit_forward"].get("gelu"):
            raise ValueError("West DiT changed the fused output stages")
        runtime.launch_exact = self.dispatch
        runtime.fp16_nn = self.pointer_projection
        runtime.groot_fused_projection = self.pointer_projection
        runtime.groot_begin_inputs = self.begin
        runtime.groot_end_inputs = self.end
        return dict(rewrite_sites=sites,scratch_bytes=self.input.nbytes+self.output.nbytes)
