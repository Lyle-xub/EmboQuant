// Static task schedule inspired by persistent GPU task runtimes (Mirage MPK).
// Both launch modes call the same task functions and use the same arithmetic.
struct Task {
    unsigned long long ptr[8];
    int arg[8];
};
static_assert(sizeof(Task) == 96, "Python descriptor ABI");

#include "persistent_pi05_direct.cuh"
#include "persistent_pi05_ops.cuh"

#if PI05_LAYER_CACHE
// Each cache cell belongs to exactly one (denoise step, AE block).
// Mode is immutable for this launch: -1 disabled, 0 refresh, 1 reuse.
__device__ __forceinline__ int p05_cache_mode(const Task& task) {
    return *reinterpret_cast<const int*>(task.ptr[3]);
}

__device__ __forceinline__ void p05_cache_enter(const Task& task) {
    float* hidden = p05_output(task, 0);
    float* before = p05_output(task, 1);
    const float* residual = p05_input(task, 2);
    const int mode = p05_cache_mode(task);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride()) {
        if (mode == 1)
            hidden[i] = p05_quantize(hidden[i] + residual[i], true);
        else if (mode == 0)
            before[i] = hidden[i];
    }
}

__device__ __forceinline__ void p05_cache_store(const Task& task) {
    const float* hidden = p05_input(task, 0);
    const float* before = p05_input(task, 1);
    float* residual = p05_output(task, 2);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride())
        residual[i] = hidden[i] - before[i];
}
#endif

__device__ __forceinline__ void pi05_task(const Task& task, float* shared) {
    switch (task.arg[0]) {
    case 0: p05_copy(task, shared); break;
    #if PI05_FIXED8_NAIVE
    case 13: p05_naive_direct(task); break;
    case 14: p05_transpose(task); break;
    #else
    case 1: p05_rms(task, shared); break;
    case 2: p05_mask(task, shared); break;
    case 3: p05_direct(task, shared); break;
    #endif
    case 4: p05_silu(task, shared); break;
    case 5: p05_norm(task, shared); break;
    case 6: p05_rope(task, shared); break;
    case 7: p05_score(task, shared); break;
    case 8: p05_softmax(task, shared); break;
    case 9: p05_av(task, shared); break;
    case 10: p05_residual(task, shared); break;
    case 11: p05_gelu(task, shared); break;
    case 12: p05_euler(task, shared); break;
    #if PI05_LAYER_CACHE
    case 15: p05_cache_enter(task); break;
    case 16: p05_cache_store(task); break;
    #endif
    }
}

__device__ __forceinline__ unsigned pi05_acquire(const unsigned* address) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ unsigned long long pi05_timer() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

// All blocks must be resident (host uses a bounded cooperative launch).
// The acq_rel arrivals carry each CTA's completed stores to the last CTA.
// Its release of the next epoch makes those stores visible to all followers.
__device__ __forceinline__ void pi05_grid_sync(unsigned* state, unsigned next) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned arrived;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(arrived) : "l"(state) : "memory");
        if (arrived + 1 == gridDim.x) {
            atomicExch(state, 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(state + 1), "r"(next) : "memory");
        } else {
            while (pi05_acquire(state + 1) != next) __nanosleep(32);
        }
    }
    __syncthreads();
}

extern "C" __global__ void pi05_staged_task(const Task* tasks, int index) {
    extern __shared__ float shared[];
    pi05_task(tasks[index], shared);
}

extern "C" __global__ void pi05_persistent_ae(const Task* tasks, unsigned* state,
                                              unsigned long long* stamps, int count) {
    extern __shared__ float shared[];
    __shared__ unsigned first_epoch;
    if (threadIdx.x == 0) first_epoch = pi05_acquire(state + 1);
    __syncthreads();
    const bool timer_thread = stamps && blockIdx.x == 0 && threadIdx.x == 0;
    for (int task = 0; task < count; ++task) {
        #if PI05_LAYER_CACHE
        int skip = 0;
        const int op = tasks[task].arg[0];
        if (op == 15 || op == 16) {
            const int mode = p05_cache_mode(tasks[task]);
            if (mode < 0) continue;
            if (op == 15 && mode == 1) skip = tasks[task].arg[2];
        }
        #endif
        if (timer_thread) stamps[3 * task] = pi05_timer();
        pi05_task(tasks[task], shared);
        if (timer_thread) stamps[3 * task + 1] = pi05_timer();
        pi05_grid_sync(state, first_epoch + unsigned(task + 1));
        if (timer_thread) stamps[3 * task + 2] = pi05_timer();
        #if PI05_LAYER_CACHE
        task += skip;
        #endif
    }
}
