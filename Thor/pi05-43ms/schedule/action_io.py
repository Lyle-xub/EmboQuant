"""Opt-in cut of action activation conversion nodes from the native graph."""

from bindings.qmq_bindings import pi05 as pi05_native


ACTION_IO_MODES = ("output", "input-output")


def bind_action_io(run):
    return pi05_native(run).thor_action_register_fused


def install_action_io(dense, run, mode):
    """Replace only the ten-row packed projection calls on a HybridDense instance."""
    if mode not in ACTION_IO_MODES:
        raise ValueError(f"Unknown action I/O experiment {mode!r}")
    launch = bind_action_io(run)
    original = dense.project
    input_fp8 = mode == "input-output"

    def project(w, bits, a, y, m, n, k, scale, stream, bias=None, epilogue=None):
        if w.stage != "action":
            return original(w, bits, a, y, m, n, k, scale, stream, bias, epilogue)
        if m != 10 or k != w.k or n != w.n or bias is not None or epilogue is not None:
            raise ValueError("Unexpected ten-row packed action projection")
        tile, split = dense.action_cfg[w.projection, bits]
        if input_fp8:
            activation = a
        else:
            activation = dense.a16.data_ptr()
            dense.check(dense.from_a8(a, activation, scale, m * k, stream), "Unpack native FP8 action input")
        affine = w.scale.data_ptr()
        dense.check(
            launch(activation, w.words.data_ptr(), affine, affine, y, dense.scratch.data_ptr(),
                   dense.counters.data_ptr(), n, k, bits, tile, split, input_fp8, scale, stream),
            "Packed ten-row action GEMM with fused activation conversion",
        )

    dense.project = project
    dense.action_io_mode = mode
    dense.y16 = None
    if input_fp8:
        dense.a16 = None
