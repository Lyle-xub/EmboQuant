import ctypes as ct


class ConditionalBackend:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        p, i = ct.c_void_p, ct.c_int
        signatures = {
            "ir_new": [ct.POINTER(p), p],
            "ir_start": [p], "ir_stop": [p],
            "ir_switch": [p, p, i, p, i, p, p, p, ct.POINTER(p)],
            "ir_branch_start": [p, p], "ir_branch_stop": [p],
            "ir_record": [p, i, i, p], "ir_probe": [p, i, p, i, p],
            "ir_instantiate": [p, ct.POINTER(ct.c_size_t)], "ir_replay": [p],
        }
        for name, types in signatures.items():
            method = getattr(self.lib, name)
            method.argtypes = types
            method.restype = i
        self.lib.ir_error.argtypes = [i]
        self.lib.ir_error.restype = ct.c_char_p

    def __call__(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: CUDA error {rc}: {self.lib.ir_error(rc).decode()}")


class ConditionalGraph:
    def __init__(self, api, stream, observations, thresholds, desired, actual, forced):
        self.api, self.stream = api, stream
        self.handle = ct.c_void_p()
        self.api("ir_new", ct.byref(self.handle), stream)
        self.observations, self.thresholds = observations, thresholds
        self.desired, self.actual, self.forced = desired, actual, forced
        self.nodes = 0

    def start(self):
        self.api("ir_start", self.handle)

    def stop(self):
        self.api("ir_stop", self.handle)

    def split(self, ptr, n, slot):
        self.stop()
        bodies = (ct.c_void_p * 4)()
        self.api("ir_switch", self.handle, ptr, n, self.observations.data_ptr(), slot,
                 self.thresholds.data_ptr(), self.desired.data_ptr(), self.forced.data_ptr(), bodies)
        return bodies

    def start_branch(self, graph):
        self.api("ir_branch_start", self.stream, graph)

    def stop_branch(self, slot, bits):
        self.api("ir_record", self.actual.data_ptr(), slot, bits, self.stream)
        self.api("ir_branch_stop", self.stream)

    def instantiate(self):
        self.stop()
        count = ct.c_size_t()
        self.api("ir_instantiate", self.handle, ct.byref(count))
        self.nodes = count.value

    def replay(self, provided_stream):
        if provided_stream.value != self.stream:
            raise ValueError("Graph replay must use the stream captured by this experiment")
        self.api("ir_replay", self.handle)
