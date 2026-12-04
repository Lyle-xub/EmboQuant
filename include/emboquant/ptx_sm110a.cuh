#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace emboquant::umma {

__device__ __forceinline__ uint32_t smem(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template<int Group> __device__ __forceinline__ void synchronize() {
    if constexpr (Group == 2) {
        asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
    } else {
        __syncthreads();
    }
}

template<int Group> __device__ __forceinline__ void allocate(uint32_t *p) {
    if constexpr (Group == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem(p)) : "memory");
    } else {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;"
                     "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;"
                     :: "r"(smem(p)) : "memory");
    }
}
template<int Group> __device__ __forceinline__ void release(uint32_t base) {
    if constexpr (Group == 1)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(base) : "memory");
    else
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(base) : "memory");
}

__device__ __forceinline__ void wait(uint64_t *barrier, int parity) {
    asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;"
                 "@!p bra.uni WAIT; }" :: "r"(smem(barrier)), "r"(parity) : "memory");
}

template<int Group> __device__ __forceinline__ void commit(uint64_t *barrier) {
    if constexpr (Group == 1)
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(smem(barrier)) : "memory");
    else
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.multicast::cluster.b64 [%0],%1;"
                     :: "r"(smem(barrier)), "h"(uint16_t(3)) : "memory");
}

// K-major with a 64B row, 16B atoms and a 512B-aligned swizzle origin.
__device__ __forceinline__ uint64_t operand(const void *p) {
    return (smem(p) >> 4) | (1ull << 16) | (32ull << 32) | (1ull << 46) | (4ull << 61);
}

template<int Group> __device__ __forceinline__ void copy_sf(uint32_t dst, const void *p) {
    uint64_t desc = (smem(p) >> 4) | (8ull << 32) | (1ull << 46);
    if constexpr (Group == 1)
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0],%1;"
                     :: "r"(dst), "l"(desc) : "memory");
    else
        asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0],%1;"
                     :: "r"(dst), "l"(desc) : "memory");
}

template<int Group> __device__ __forceinline__ void mma(uint32_t dst, uint64_t a, uint64_t b,
                                                        uint32_t sfa, uint32_t sfb, bool accumulate) {
    // M=128*Group, N=128, K=64; E2M1 operands, UE4M3 scales, K major.
    constexpr uint32_t desc = (1u << 7) | (1u << 10) | (16u << 17) | (Group << 27);
    if constexpr (Group == 1)
        asm volatile("{.reg .pred p; setp.ne.u32 p,%6,0;"
                     "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                     "[%0],%1,%2,%3,[%4],[%5],p;}"
                     :: "r"(dst),"l"(a),"l"(b),"r"(desc),"r"(sfa),"r"(sfb),"r"(int(accumulate)) : "memory");
    else
        asm volatile("{.reg .pred p; setp.ne.u32 p,%6,0;"
                     "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 "
                     "[%0],%1,%2,%3,[%4],[%5],p;}"
                     :: "r"(dst),"l"(a),"l"(b),"r"(desc),"r"(sfa),"r"(sfb),"r"(int(accumulate)) : "memory");
}

__device__ __forceinline__ void read8(uint32_t address, float (&v)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7])
                 : "r"(address) : "memory");
}

}  // namespace emboquant::umma
