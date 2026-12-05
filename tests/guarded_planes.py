"""Place the first inaccessible CUDA VMM page exactly after the active planes."""

import ctypes as C
from contextlib import ExitStack, contextmanager

import torch


class Location(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class AllocationProp(C.Structure):
    _fields_ = [
        ("type", C.c_int),
        ("handle_types", C.c_int),
        ("location", Location),
        ("win_metadata", C.c_void_p),
        ("alloc_flags", C.c_uint8 * 8),
    ]


class Access(C.Structure):
    _fields_ = [("location", Location), ("flags", C.c_int)]


@contextmanager
def guarded_prefix(planes, count, *, explicit_no_access=False):
    driver = C.CDLL("libcuda.so.1")
    address = C.c_uint64
    size = C.c_size_t
    address_p, size_p = C.POINTER(address), C.POINTER(size)
    calls = {
        "cuMemGetAllocationGranularity": [size_p, C.POINTER(AllocationProp), C.c_int],
        "cuMemAddressReserve": [address_p, size, size, address, address],
        "cuMemAddressFree": [address, size],
        "cuMemCreate": [address_p, size, C.POINTER(AllocationProp), address],
        "cuMemRelease": [address],
        "cuMemMap": [address, size, size, address, address],
        "cuMemUnmap": [address, size],
        "cuMemSetAccess": [address, size, C.POINTER(Access), size],
        "cuMemcpyDtoDAsync_v2": [address, address, size, C.c_void_p],
    }
    for name, signature in calls.items():
        getattr(driver, name).argtypes = signature

    def call(name, *args):
        err = getattr(driver, name)(*args)
        if err:
            raise RuntimeError(f"{name} returned CUDA driver error {err}")

    with torch.cuda.device(planes.device), ExitStack() as cleanup:
        location = Location(1, planes.device.index)  # CU_MEM_LOCATION_TYPE_DEVICE
        prop = AllocationProp(type=1, location=location)  # PINNED physical memory
        granule = size()
        call("cuMemGetAllocationGranularity", C.byref(granule), C.byref(prop), 0)

        active = count * planes[0].nbytes
        inactive = planes.nbytes - active

        def rounded(n):
            return ((n + granule.value - 1) // granule.value) * granule.value

        mapped = rounded(active)
        reserved = mapped + rounded(inactive)
        va, handle = address(), address()
        call("cuMemAddressReserve", C.byref(va), reserved, 0, 0, 0)
        cleanup.callback(call, "cuMemAddressFree", va, reserved)
        call("cuMemCreate", C.byref(handle), mapped, C.byref(prop), 0)
        cleanup.callback(call, "cuMemRelease", handle)
        call("cuMemMap", va, mapped, 0, handle, 0)
        cleanup.callback(call, "cuMemUnmap", va, mapped)
        access = Access(location, 3)  # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        call("cuMemSetAccess", va, mapped, C.byref(access), 1)
        if explicit_no_access and inactive:
            denied_addr = va.value + mapped
            denied_size = rounded(inactive)
            denied = address()
            call("cuMemCreate", C.byref(denied), denied_size, C.byref(prop), 0)
            cleanup.callback(call, "cuMemRelease", denied)
            call("cuMemMap", denied_addr, denied_size, 0, denied, 0)
            cleanup.callback(call, "cuMemUnmap", denied_addr, denied_size)
            forbidden = Access(location, 0)  # CU_MEM_ACCESS_FLAGS_PROT_NONE
            call("cuMemSetAccess", denied_addr, denied_size, C.byref(forbidden), 1)
        # Right-align so even a one-byte over-read faults at the guard page.
        start = va.value + mapped - active
        stream = torch.cuda.current_stream()
        call("cuMemcpyDtoDAsync_v2", start, planes.data_ptr(), active, stream.cuda_stream)
        try:
            yield start
        finally:
            stream.synchronize()
