"""A two-slot, graph-captured weight producer for the frozen projection route."""

from contextlib import contextmanager

import torch


class ProjectionPrefetch:
    def __init__(self,port,plan):
        self.port = port
        self.plan = tuple(item for item in plan if item[1] > 4 or not hasattr(item[0], "qmq_fragment"))
        self.main=torch.cuda.current_stream()
        if port.weight_worker is None:
            port.weight_worker=torch.cuda.Stream()
        self.worker=port.weight_worker
        self.slots=port.workspace(self.main.cuda_stream)
        self.ready=[torch.cuda.Event() for _ in self.slots]
        self.free=[torch.cuda.Event() for _ in self.slots]
        # Warm event creation before any stream capture.
        for event in (*self.ready,*self.free):
            event.record(self.main)
        self.position=0
        self.pending=False
        self.started=False

    def start(self):
        if not self.started and self.plan:
            self.worker.wait_stream(self.main)
            self.stage(0)
            self.started=True

    def stage(self,i):
        bank,bits,layout,bands,_=self.plan[i]
        slot=i%len(self.slots)
        with torch.cuda.stream(self.worker):
            if i>=len(self.slots):
                self.worker.wait_event(self.free[slot])
            weights,scales=self.slots[slot]
            bank.encode_packet(bits,layout,bands,weights.data_ptr(),scales.data_ptr(),
                               self.worker.cuda_stream)
            self.ready[slot].record(self.worker)

    @contextmanager
    def active(self):
        if self.port.weight_pipeline is not None:
            raise ValueError("Overlapping weight prefetch graphs are unsupported")
        self.port.weight_pipeline=self
        self.position=0
        self.pending=False
        self.started=False
        try:
            if self.port.prefetch_scope=="all":
                self.start()
            yield
            if self.position!=len(self.plan) or self.pending:
                raise ValueError(("Incomplete projection replay plan",self.position,len(self.plan)))
        finally:
            if self.started:
                self.main.wait_stream(self.worker)
            self.port.weight_pipeline=None

    def take(self,request):
        i=self.position
        if self.pending or i>=len(self.plan) or request!=self.plan[i]:
            raise ValueError(f"Projection order changed at weight slot {i}")
        self.start()
        if i+1<len(self.plan):
            self.stage(i+1)
        slot=i%len(self.slots)
        self.main.wait_event(self.ready[slot])
        self.pending=True
        return tuple(t.data_ptr() for t in self.slots[slot])

    def done(self):
        if not self.pending:
            raise ValueError("Weight slot completed before a consumer borrowed it")
        self.free[self.position%len(self.slots)].record(self.main)
        self.position+=1
        self.pending=False


class RoutedWeightPlan:
    """Discover the locked route, then derive packet geometry for the other branches."""

    def __init__(self,port):
        self.port=port
        self.parents=[]
        self.bodies=[]
        self.labels=[]

    def record(self,fn):
        self.port.weight_discovery=[]
        try:
            fn()
            self.parents.append(tuple(self.port.weight_discovery))
        finally:
            self.port.weight_discovery=None

    def split(self,name,x,default_bit,fn):
        self.labels.append(name)
        self.parents.append(tuple(self.port.weight_discovery))
        self.port.weight_discovery=[]
        result=fn()
        self.bodies.append((default_bit,tuple(self.port.weight_discovery)))
        self.port.weight_discovery=[]
        return result

    def branch(self,slot,bits):
        default,plan=self.bodies[slot]
        if bits==default:
            return plan
        selected=[]
        for bank,_,_,_,rows in plan:
            low=bits<=4
            skinny=bank.use_skinny and rows<=48 and self.port.config(4 if low else 8,bank.out_features,bank.k)
            selected.append((bank,bits,int(bool(skinny)) if low else 2,bool(bank.bands and not low and not skinny),rows))
        return tuple(selected)
