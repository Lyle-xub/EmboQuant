"""Capture the GR00T backbone and four action steps in one live-routed graph."""
from unittest.mock import patch

import torch

import groot_graph


class QueryCapture(groot_graph.Capture):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.first_action = torch.cuda.Event(enable_timing=True,external=True)
        self.action_marked = False

    def mark_action(self):
        if self.action_marked:
            raise ValueError("GR00T action graph timing marker repeated")
        self.first_action.record(self.stream)
        self.action_marked = True


class QueryStages(groot_graph.Stages):
    def __init__(self,run,pipeline,calibration):
        super().__init__(run,pipeline,calibration)

    def call(self,label,func):
        with patch.object(groot_graph,"Capture",QueryCapture):
            super().call(label,func)

    def verify_scope(self):
        expected = [label for state in self.graphs.values() for label in state.labels]
        if len(self.graphs)!=1 or expected!=self.data.labels:
            raise ValueError("The coalesced Graph did not preserve the original 48 routes")
