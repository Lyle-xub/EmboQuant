"""Use lane-local exact residuals in the existing single-primary prefix bank."""

from bindings.qmq_bindings import pi05 as pi05_native


def install_fast_bank(dense, run):
    native = pi05_native(run)
    repack = native.thor_bank_repack_corrections
    fast_decode = native.thor_bank_fast_decode
    legacy_encode = dense.encode
    dense.bank_fast_layout = "QG128 eight-weight lane fragments, unchanged residual allocation"

    def encode(planes, primary, scale, center, gain8, groups, bits, widths, minima, offsets, residual, stream):
        code = legacy_encode(planes, primary, scale, center, gain8, groups, bits, widths, minima,
                             offsets, residual, stream)
        if code or offsets is None:
            return code
        return repack(residual, offsets, groups, stream)

    dense.encode = encode
    dense.decode = fast_decode
