from pathlib import Path
import os
import torch
from native_models import groot_actions, groot_observation
from groot_fullgraph import QueryStages
from groot_graph import WIDTHS
from cross_cache import CrossCache

def make_factory(widths_audit):
    from flash_rt.core.fragment_slice import FragmentSliceLinear, catalog
    from planes import Planes

    catalog_map = catalog(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"]))[0]

    def make(name, weight, _widths):
        rep = Planes.encode(weight)
        n, k = weight.shape
        key = ("groot", k, n)
        bias = torch.zeros(n, device=weight.device, dtype=torch.bfloat16) if (
            key+(False,) not in catalog_map and key+(True,) in catalog_map) else None
        bank = FragmentSliceLinear.from_packed_planes(rep.words, rep.scale, rep.zero, k, bias, model="groot")
        bank.prepare(WIDTHS)
        widths_audit.append(dict(name=name, n=n,k=k, widths=WIDTHS, backend=type(bank).__name__))
        return bank

    return make

def runtime_type(base):
    class RoutedGR00T(base):
        active_width = None
        route_capture = None
        palette = None
        residual = None

        def bits(self, name):
            return self.active_width if self.active_width is not None else super().bits(name)

        def launch_exact(self, key, a, out, width):
            _, (weight, bank), (n,k) = self.banks[key]
            rows = a.numel()//k
            stream = torch.cuda.current_stream().cuda_stream
            if bank is None:
                self.native.fp16_nn(a.data_ptr(), weight.data_ptr(), out.data_ptr(), rows,n,k,stream)
            else:
                x = a.bfloat16().contiguous()
                y = torch.empty((rows,n), device=a.device, dtype=torch.bfloat16)
                bank.launch_into(x.data_ptr(), y.data_ptr(), rows, width, stream)
                out.copy_(y)

        def launch(self, key, a, out):
            name, _, (n,k) = self.banks[key]
            width = self.bits(name)
            self.launch_exact(key,a,out,width)
            if self.trace is not None:
                self.trace.append(dict(key=key,name=name,rows=a.numel()//k,n=n,k=k,bits=width,backend="fragment"))

        def run_op(self, name):
            capture = self.route_capture
            if name == "dit_forward":
                def full_dit():
                    self.cross()
                    compute = lambda: super(RoutedGR00T,self).run_op(name)
                    if capture is None or self.residual is None:
                        return compute()
                    return self.residual.capture(torch.cuda.current_stream().cuda_stream, self.step,
                                                 self.active_width, self.dit.data_ptr(), compute)
                if capture is None:
                    return full_dit()
                return capture.split(f"denoise.{self.step}", self.dit, full_dit)
            if capture is None:
                return super().run_op(name)
            prefixes = {"qwen3vl_vit_forward": (24, self.vit), "qwen3vl_llm_forward": (16, self.llm),
                        "vl_self_attn_forward": (4, self.feat)}
            if name not in prefixes:
                return super().run_op(name)
            count, x = prefixes[name]
            op, args = self.ops[name]
            stream = torch.cuda.current_stream().cuda_stream
            if name == "qwen3vl_llm_forward":
                capture.mark_language()
            for layer in range(count):
                capture.split(f"{name}.{layer}", x, lambda: op(**args,layers_subset=[layer],stream=stream))

    return RoutedGR00T


class Pipeline:
    def __init__(self, run, runtime, inputs, policy, aux, calibration):
        self.runtime, self.inputs, self.policy, self.aux = runtime, inputs, policy, aux
        self.stages = QueryStages(run,runtime,calibration)
        self.reuse_enabled = True

    def action(self):
        m = self.runtime
        if m.route_capture is not None:
            m.route_capture.mark_action()
        for step in range(4):
            m.denoise(step)

    def whole(self):
        self.runtime.prefix()
        self.action()

    def __call__(self, q):
        observation = groot_observation(q, self.policy.language_key)
        return self._predict(observation, q.noise, q)

    @torch.inference_mode()
    def predict(self, observation, *, initial_noise=None):
        return self._predict(observation, initial_noise, None)

    @torch.inference_mode()
    def _predict(self, observation, initial_noise, query):
        data = self.inputs(self.policy, observation)
        result = self._infer(data["state"], data, initial_noise, query)
        return groot_actions(self.policy.processor.decode_action(result, self.policy.embodiment_tag, observation["state"]))

    @torch.inference_mode()
    def infer(self, state, *, aux, initial_noise=None):
        return self._infer(state, aux, initial_noise, None)

    def _infer(self, state, aux, initial_noise, query):
        m = self.runtime
        grid = aux.get("image_grid_thw", aux.get("grid_thw"))
        for actual, expected in ((aux["input_ids"], self.aux["input_ids"]), (grid, self.aux["grid_thw"])):
            if not torch.equal(torch.as_tensor(actual, device=expected.device), expected):
                raise ValueError("Input must match the GR00T session prompt and camera grid")
        m.raw_pixel.copy_(torch.as_tensor(aux["pixel_values"], device=m.raw_pixel.device))
        m.state.copy_(torch.as_tensor(state, device=m.state.device).reshape_as(m.state))
        noise = (torch.randn_like(m.raw_noise) if initial_noise is None
                 else torch.as_tensor(initial_noise, device=m.raw_noise.device).reshape_as(m.raw_noise))
        m.raw_noise.copy_(noise)
        if m.residual is not None:
            m.residual.begin(query, enabled=self.reuse_enabled)
        self.stages.call("query",self.whole)
        return m.live_actions.float().cpu().numpy().reshape(1,40,132)

    def close(self):
        self.stages.close()

def cache_type(parent, build):
    class CachedGR00T(runtime_type(parent)):
        def prepare_dynamic(self):
            super().prepare_dynamic()
            self.cross_cache = CrossCache(build)

        def prefix(self):
            self.cross_cache.reset()
            return super().prefix()

        def cross(self):
            if self.route_capture is None:
                return super().cross()
            return self.cross_cache.conditional(self.active_width,self.step,super().cross)

    return CachedGR00T
