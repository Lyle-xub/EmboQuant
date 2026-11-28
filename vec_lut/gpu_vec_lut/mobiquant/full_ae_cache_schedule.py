"""Opt-in complete PI0.5 AE schedule with per-block MoBiQuant and residual reuse."""
import torch

from .persistent_pi05 import DESCRIPTOR, Op, Schedule, build_pi05_schedule, pi05_prefix_buffers


class LayerwiseSchedule(Schedule):
    """One query at a time. A supplied hit mask must describe valid cache entries.

    The caller owns episode resets, source chunk and precision eligibility. Update
    the plan and input buffers on the execution stream before a captured replay.
    Graphs specialize the hit pattern; depths remain device inputs to every graph.
    """

    def __init__(self, device, blocks_per_sm, steps, cache):
        super().__init__(device, blocks_per_sm, definitions=(('PI05_LAYER_CACHE', 1),))
        shape = (steps, 18, 50, 1024)
        if cache is None:
            cache = torch.zeros(shape, dtype=torch.float32, device=self.device)
        if (cache.shape != shape or cache.dtype != torch.float32 or cache.device != self.device
                or not cache.is_contiguous()):
            raise ValueError('Cache must be contiguous CUDA FP32 [steps,18,50,1024] on the noise device')
        self.cache = cache
        self.depths = torch.full((19,), 4, device=self.device, dtype=torch.int32)
        self.modes = torch.full((steps, 18), -1, device=self.device, dtype=torch.int32)
        self.before = torch.empty_like(cache[0, 0])
        self.ranges = []
        self.active_indices = None
        self.prefix = None

    def enter_block(self, step, layer, hidden):
        self.ranges.append([len(self.tasks), None])
        self.task(Op.CACHE_ENTER, (hidden, self.before, self.cache[step, layer], self.modes[step, layer]),
                  hidden.numel(), 0)

    def end_block(self, step, layer, hidden):
        start, _ = self.ranges[-1]
        stop = len(self.tasks)
        self.task(Op.CACHE_STORE, (hidden, self.before, self.cache[step, layer], self.modes[step, layer]),
                  hidden.numel())
        self.ranges[-1][1] = stop
        # On reuse, jump over all block math and the closing store after the add's barrier.
        op, packed = self.tasks[start]
        fields = list(DESCRIPTOR.unpack(packed))
        fields[10] = stop - start
        self.tasks[start] = (op, DESCRIPTOR.pack(*fields))

    def set_plan(self, bits, hits=None, *, boundary_bits=8):
        """Set 18 layer bit widths and an optional effective boolean [step,layer] hit table.

        No hit table disables cache entirely. An all-false table populates every cell.
        The 5 linear projections outside the blocks use the separate boundary bit width.
        """
        bit_tensor = torch.as_tensor(bits, device='cpu')
        if bit_tensor.shape != (18,) or not torch.isin(bit_tensor, torch.tensor([4, 8])).all():
            raise ValueError('Expected 18 layer bit widths, each 4 or 8')
        if boundary_bits not in (4, 8):
            raise ValueError('Boundary bit width must be 4 or 8')
        slices = bit_tensor.tolist() + [boundary_bits]
        if hits is None:
            modes = torch.full(self.modes.shape, -1, dtype=torch.int32)
        else:
            hits = torch.as_tensor(hits, device='cpu')
            if hits.shape != self.modes.shape or hits.dtype != torch.bool:
                raise ValueError('Effective cache hits must be a bool [steps,18] table')
            modes = hits.int()
        self.depths.copy_(torch.tensor(slices, dtype=torch.int32) // 2)
        self.modes.copy_(modes)
        indices = []
        cursor = 0
        for (enter, store), mode in zip(self.ranges, modes.flatten().tolist(), strict=True):
            indices.extend(range(cursor, enter))
            if mode == 1:
                indices.append(enter)
            elif mode == 0:
                indices.extend(range(enter, store + 1))
            else:
                indices.extend(range(enter + 1, store))
            cursor = store + 1
        indices.extend(range(cursor, len(self.tasks)))
        self.active_indices = indices

    @property
    def active_task_count(self):
        return len(self.active_indices)

    def staged(self, count=None):
        stop = self._count(count)
        for index in self.active_indices:
            if index >= stop:
                break
            self.launch_task(index)

    def refresh_prefix(self, model, prefix_pad):
        """Copy newly prefilled observation KV/rotary into captured tensor addresses."""
        current = pi05_prefix_buffers(model, prefix_pad)
        if len(current) != len(self.prefix) or any(
            old[3] != new[3] or any(a.shape != b.shape or a.device != b.device
                                    for a, b in zip(old[:3], new[:3]))
            for old, new in zip(self.prefix, current)
        ):
            raise ValueError('Prefix geometry or scale changed. Build a schedule for this shape.')
        for old, new in zip(self.prefix, current):
            for target, source in zip(old[:3], new[:3]):
                target.copy_(source)


def build_layerwise_schedule(model, manifest, structures, noise, times, prefix_pad, *, cache=None,
                             blocks_per_sm=4):
    schedule = LayerwiseSchedule(noise.device, blocks_per_sm, len(times), cache)
    schedule, out, steps = build_pi05_schedule(model, manifest, structures, noise, times, prefix_pad,
                                              blocks_per_sm=blocks_per_sm, layer_schedule=schedule)
    schedule.set_plan([8] * 18)
    return schedule, out, steps
