"""Use lane-local exact residuals in the existing single-primary prefix bank."""

import ctypes as ct


def install_fast_bank(dense, run):
    lib = ct.CDLL(str(run / "build/libbank_fast.so"))
    repack = lib.thor_bank_repack_corrections
    repack.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    repack.restype = ct.c_int
    fast_decode = lib.thor_bank_fast_decode
    fast_decode.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 5 + [ct.c_void_p]
    fast_decode.restype = ct.c_int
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
