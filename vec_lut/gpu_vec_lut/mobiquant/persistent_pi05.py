"""Experimental single-launch PI0.5 action expert on precomputed prefix KV."""
from enum import IntEnum
import struct

import torch

from gpu_vec_lut import _nvrtc


SOURCE = 'mobiquant/persistent_pi05.cu'
DESCRIPTOR = struct.Struct('<8Q8i')
SHARED_BYTES = 512 * 4
THREADS = 128


class Op(IntEnum):
    COPY = 0
    ROUTER_RMS = 1
    ROUTER_MASK = 2
    DIRECT = 3
    SILU = 4
    NORM = 5
    ROPE = 6
    SCORE = 7
    SOFTMAX = 8
    AV = 9
    RESIDUAL = 10
    GELU = 11
    EULER = 12
    NAIVE_DIRECT = 13
    TRANSPOSE = 14
    CACHE_ENTER = 15
    CACHE_STORE = 16


def float_bits(value):
    return struct.unpack('<i', struct.pack('<f', value))[0]


class Schedule:
    """One in-flight query, fixed buffer addresses, batch size 1."""

    def __init__(self, device, blocks_per_sm, *, definitions=()):
        self.device = torch.device(device)
        self.tasks = []
        self.keepalive = []
        self.block_target = blocks_per_sm
        self.definitions = definitions

    def task(self, op, pointers, *args):
        if len(pointers) > 8 or len(args) > 7 or not isinstance(op, Op):
            raise ValueError('Invalid persistent task descriptor')
        for tensor in pointers:
            if tensor is not None:
                if tensor.device != self.device or not tensor.is_contiguous():
                    raise ValueError('Persistent task inputs must be contiguous and colocated')
                self.keepalive.append(tensor)
        ptr = [t.data_ptr() if t is not None else 0 for t in pointers]
        return self.tasks.append((op, DESCRIPTOR.pack(*ptr, *([0] * (8 - len(ptr))), op, *args,
                                                     *([0] * (7 - len(args))))))

    def freeze(self):
        if not self.tasks or not 1 <= self.block_target <= 8:
            raise ValueError('Empty schedule or invalid CTA target')
        self.buffer = torch.frombuffer(bytearray(b''.join(d for _, d in self.tasks)), dtype=torch.uint8).to(self.device)
        self.state = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.stamps = torch.empty((len(self.tasks), 3), dtype=torch.int64, device=self.device)
        self.resources = _nvrtc.resources(SOURCE, 'pi05_persistent_ae', self.device, self.definitions,
                                          shared=SHARED_BYTES, threads=THREADS)
        sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.blocks = sm_count * min(self.block_target, self.resources['active_blocks_per_sm'])
        _nvrtc.get_kernel(SOURCE, 'pi05_staged_task', self.device, self.definitions)
        if self.blocks < 1:
            raise RuntimeError('No resident CTA fits the persistent kernel')

    def staged(self, count=None):
        count = self._count(count)
        for i in range(count):
            self.launch_task(i)

    def launch_task(self, index):
        _nvrtc.launch(SOURCE, 'pi05_staged_task', [self.buffer], [index], (self.blocks, 1, 1),
                      device=self.device, threads=THREADS, shared=SHARED_BYTES, definitions=self.definitions)

    def persistent(self, count=None, *, start=0, instrument=False):
        stop = self._count(count)
        if not 0 <= start < stop:
            raise ValueError('Invalid persistent schedule range')
        tasks = self.buffer[start * DESCRIPTOR.size:] if start else self.buffer
        stamps = self.stamps[start:] if instrument else None
        _nvrtc.launch(SOURCE, 'pi05_persistent_ae', [tasks, self.state, stamps],
                      [stop - start], (self.blocks, 1, 1), device=self.device, threads=THREADS,
                      shared=SHARED_BYTES, definitions=self.definitions, cooperative=True)

    def _count(self, count):
        if count is None:
            return len(self.tasks)
        if not 1 <= count <= len(self.tasks):
            raise ValueError('Schedule prefix outside task range')
        return count


def pi05_prefix_buffers(model, prefix_pad):
    """Materialize the current observation's valid prefix and suffix rotary positions."""
    if prefix_pad.ndim != 2 or prefix_pad.shape[0] != 1 or prefix_pad.dtype != torch.bool:
        raise ValueError('Expected a batch-1 boolean prefix mask')
    p_count = int(prefix_pad.sum().item())
    if p_count < 1:
        raise ValueError('Expected at least one valid prefix token')
    positions = torch.arange(p_count, p_count + 50, dtype=torch.long, device=prefix_pad.device)
    prefix = []
    for layer in model.layers:
        a = layer.self_attn
        k, v = a.attn.k_cache, a.attn.v_cache
        if k is None or v is None or k.shape != v.shape or tuple(k.shape) != (1, 1, prefix_pad.shape[1], 256):
            raise ValueError('Expected prefilled PI0.5 KV cache with one KV head')
        flat = lambda z: z[0].transpose(0, 1)[prefix_pad[0]].reshape(p_count, 256).float().contiguous()
        prefix.append((flat(k), flat(v), a.rotary_emb.cos_sin_cache[positions].float().contiguous(),
                       float_bits(a.attn.scale)))
    return prefix


def build_pi05_schedule(model, manifest, structures, noise, times, prefix_pad, *, blocks_per_sm=4,
                        fixed8_naive=False, layer_schedule=None):
    """Lower the fixed PI0.5 AE topology and verified packed projections.

    Prefix K/V and rotary/time constants are prepared before this scope.
    Time MLPs and adaptive modulation are evaluated within each denoise step.
    """
    from flashvla.policies.pi05.utils import create_sinusoidal_pos_embedding

    if (noise.shape != (1, 50, 32) or noise.dtype != torch.float32 or model.config.state_cond
            or len(model.layers) != 18 or len(manifest) != 167 or len(manifest) != len(structures)
            or model.backbone_dtype() != torch.bfloat16 or not 1 <= len(times) <= 10):
        raise ValueError('Expected batch-1 PI0.5 LIBERO AE, native BF16 boundary and 1–10 steps')
    device = noise.device
    if device.type != 'cuda':
        raise RuntimeError('Persistent PI0.5 requires a cooperative CUDA device')
    definitions = (('PI05_FIXED8_NAIVE', 1),) if fixed8_naive else ()
    if fixed8_naive and layer_schedule is not None:
        raise ValueError('Layerwise precision requires tiled Direct')
    schedule = layer_schedule if layer_schedule is not None else Schedule(device, blocks_per_sm, definitions=definitions)
    packed = {}
    for row, structure in zip(manifest, structures):
        p = structure.packed
        if p.g != 4 or p.QG != 128 or p.E != 4 or row['M'] != p.M or row['K'] != p.K:
            raise ValueError('Expected the four-slice QG128 byte format')
        s, a = p.scales, p.offsets
        if not fixed8_naive:
            s, a = s.transpose(1, 2).contiguous(), a.transpose(1, 2).contiguous()
        packed[row['name']] = (row, p, s, a)

    n, d, h, kvh, hd, ffn = 50, 1024, 8, 1, 256, 4096
    prefix = pi05_prefix_buffers(model, prefix_pad)
    p_count = prefix[0][0].shape[0]
    if layer_schedule is not None:
        schedule.prefix = prefix

    def buffer(*shape):
        return torch.empty(shape, device=device, dtype=torch.float32)

    x = buffer(n, 32)
    velocity = buffer(n, 32)
    time_h, cond = buffer(1, d), buffer(1, d)
    hidden, normed, update = buffer(n, d), buffer(n, d), buffer(n, d)
    mod = buffer(1, 3*d)
    q, k, v = buffer(n, h*hd), buffer(n, kvh*hd), buffer(n, kvh*hd)
    context = buffer(n, h*hd)
    prob = buffer(n, h, p_count + n)
    gate, up = buffer(n, ffn), buffer(n, ffn)
    if fixed8_naive:
        transposed = buffer(ffn * n)
    elif layer_schedule is None:
        scores = buffer(n)
        mask = torch.empty((n, 4), dtype=torch.uint8, device=device)
    task = schedule.task

    def route(value):
        task(Op.ROUTER_RMS, (value, scores), *value.shape)
        task(Op.ROUTER_MASK, (scores, mask), value.shape[0])

    def project(name, inp, out, *, same_route=False, bf16=None):
        row, p, s, a = packed[name]
        if inp.shape != (row['N'], p.K) or out.shape != (row['N'], p.M):
            raise ValueError(f'Manifest shape mismatch for {name}')
        if bf16 is None:
            bf16 = row['output_dtype'] == 'torch.bfloat16'
        if fixed8_naive:
            xt = inp
            if row['N'] > 1:
                xt = transposed
                task(Op.TRANSPOSE, (inp, xt), row['N'], p.K)
            task(Op.NAIVE_DIRECT, (xt, p.codes, s, a, p.bias, None, out), row['N'], p.K, p.M, p.E, int(bf16))
        elif layer_schedule is not None:
            task(Op.DIRECT, (inp, p.codes, s, a, p.bias, None, out, schedule.depths[depth_slot]),
                 row['N'], p.K, p.M, p.E, int(bf16))
        else:
            if row['N'] > 1 and not same_route:
                route(inp)
            task(Op.DIRECT, (inp, p.codes, s, a, p.bias, mask if row['N'] > 1 else None, out),
                 row['N'], p.K, p.M, p.E, int(bf16))

    def norm(name, eps):
        project(name, cond, mod)
        task(Op.NORM, (hidden, mod, normed), n, d, 1, float_bits(eps))

    task(Op.COPY, (noise.reshape(n, 32), x), x.numel(), 0)
    step_ends = []
    for step_index, time in enumerate(times):
        depth_slot = len(prefix)
        time_emb = create_sinusoidal_pos_embedding(time, d, model.config.min_period,
                                                   model.config.max_period, device).float().contiguous()
        project('model.suffix_embedder.time_mlp_in', time_emb, time_h)
        task(Op.SILU, (time_h, time_h), d, 0)
        project('model.suffix_embedder.time_mlp_out', time_h, cond)
        task(Op.SILU, (cond, cond), d, 0)
        project('model.suffix_embedder.action_in_proj', x, hidden, bf16=True)
        for i, (pk, pv, rope, scale) in enumerate(prefix):
            depth_slot = i
            if layer_schedule is not None:
                schedule.enter_block(step_index, i, hidden)
            root = f'model.layers.{i}'
            layer = model.layers[i]
            norm(root + '.input_layernorm.1.dense', layer.input_layernorm[1].eps)
            attn = root + '.self_attn.action_expert_attention.'
            project(attn + 'q_proj', normed, q)
            project(attn + 'k_proj', normed, k, same_route=True)
            project(attn + 'v_proj', normed, v, same_route=True)
            task(Op.ROPE, (q, rope, q), n, h, hd, 1)
            task(Op.ROPE, (k, rope, k), n, kvh, hd, 1)
            task(Op.SCORE, (q, k, pk, prob, None), n, h, kvh, hd, p_count, scale)
            task(Op.SOFTMAX, (prob, prob), n*h, p_count+n, 1)
            task(Op.AV, (prob, v, pv, context), n, h, kvh, hd, p_count, 1)
            project(attn + 'o_proj', context, update)
            task(Op.RESIDUAL, (hidden, update, mod, hidden), n, d, 1)
            norm(root + '.post_attention_layernorm.1.dense', layer.post_attention_layernorm[1].eps)
            mlp = root + '.mlp.action_expert_mlp.'
            project(mlp + 'gate_proj', normed, gate)
            project(mlp + 'up_proj', normed, up, same_route=True)
            task(Op.GELU, (gate, up, gate), gate.numel(), 1)
            project(mlp + 'down_proj', gate, update)
            task(Op.RESIDUAL, (hidden, update, mod, hidden), n, d, 1)
            if layer_schedule is not None:
                schedule.end_block(step_index, i, hidden)
        depth_slot = len(prefix)
        norm('model.action_expert.model.norm.dense', model.action_expert.model.norm.eps)
        project('model.action_out_proj', normed, velocity)
        task(Op.EULER, (x, velocity, x), x.numel(), float_bits(-0.1))
        step_ends.append(len(schedule.tasks))
    schedule.freeze()
    return schedule, x, step_ends
