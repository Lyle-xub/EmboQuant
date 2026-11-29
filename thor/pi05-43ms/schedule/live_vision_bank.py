"""Use a four-depth E4M3-primary layout on every aligned SigLIP projection."""
from contextlib import contextmanager


class VisionPrimaryBank:
    def __init__(self, dense):
        self.dense = dense
        self.layers = set(range(27))
        self.weights = []
        original_prepare = dense.prepare_weight
        original_group = dense.group
        original_prefetch = dense.prefetch
        original_compact = dense.compact_sidecar
        original_prepare_extended = dense.prepare_extended

        def prepare(x, stage, layer, projection, widths, scope):
            w = original_prepare(x, stage, layer, projection, widths, scope)
            # The Down projection's K=4304 requires a separate tail-aware encoding.
            if stage == "vision" and layer in self.layers and w.k % 128 == 0:
                if w.special is not None or 8 not in widths:
                    raise ValueError("Expected a mixed vision projection")
                w.words = w.words.transpose(1,2).contiguous()
                w.scale = w.scale.T.contiguous()
                w.center = w.center.T.contiguous()
                dense.replace_bank(w, tuple(map(int,widths)))
                w.vision_primary = True
                self.weights.append(w)
            return w

        @contextmanager
        def group(weights, bits, stream):
            if weights[0].stage != "vision" or bits != 8:
                with original_group(weights,bits,stream):
                    yield
                return
            selected = [w for w in weights if getattr(w, "vision_primary", False)]
            for w in selected:
                w.special = w.words
            try:
                with original_group(weights,bits,stream):
                    yield
            finally:
                for w in selected:
                    w.special = None

        def prefetch(index):
            weights,bits,_,_,_ = dense.frame
            w = weights[index]
            if w.stage != "vision" or w.layer not in self.layers:
                return original_prefetch(index)
            if w.special is not None:
                return
            slot = index % 2
            if index > 1 and weights[index-2].special is None:
                dense.side.wait_event(dense.free[slot])
            dest = (dense.weight_scratch,dense.second)[slot]
            stream = dense.side.cuda_stream
            if getattr(w, "vision_primary", False):
                dense.decode_window(w,bits,dest,0,w.n,stream,0)
            else:
                launch_args = [v.data_ptr() for v in (w.words,w.scale,w.center,w.gains[bits][0],dest)]
                config = dense.qualified_tiles.get((w.k,w.n,bits))
                code = (dense.pack(*launch_args,w.k,w.n,bits,stream) if config is None
                        else dense.tiled(*launch_args,w.k,w.n,bits,config,stream))
                dense.check(code,"SigLIP Down transcode")
            dense.ready[slot].record(dense.side)

        def compact_sidecar():
            dense.bank_projections.extend(self.weights)
            try:
                return original_compact()
            finally:
                for _ in self.weights:
                    dense.bank_projections.pop()

        def prepare_extended(banks):
            compatible = {key: w for key, w in banks.items() if not getattr(w, "vision_primary", False)}
            return original_prepare_extended(compatible)

        dense.prepare_weight = prepare
        dense.group = group
        dense.prefetch = prefetch
        dense.compact_sidecar = compact_sidecar
        dense.prepare_extended = prepare_extended

    def bytes(self):
        return sum(self.dense.side_bytes(w) for w in self.weights)

    def proof(self):
        if len(self.weights) != 3 * len(self.layers):
            raise ValueError("Vision primary bank did not cover each QKV, O and Up")
        return dict(layers=sorted(self.layers), residual_bytes=self.bytes(),
                    projections=[dict(layer=w.layer, projection=w.projection, k=w.k, n=w.n)
                                 for w in self.weights])
