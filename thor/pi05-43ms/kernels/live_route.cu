#include <cuda_runtime.h>
#include <utility>

namespace {
constexpr int slot_count = 55;

template<int Slot, int Width>
__global__ void record_route(int* executed) {
    executed[Slot] = Width;
}

template<int Slot, int Width>
cudaError_t record(int* executed, cudaStream_t stream) {
    record_route<Slot,Width><<<1,1,0,stream>>>(executed);
    return cudaPeekAtLastError();
}

using Record = cudaError_t (*)(int*, cudaStream_t);
struct RecordSlot {
    Record depth[4];
};

template<int... Slots>
constexpr auto make_recorders(std::integer_sequence<int,Slots...>) {
    struct Table { RecordSlot slots[slot_count]; };
    return Table{{{{record<Slots,2>,record<Slots,4>,record<Slots,6>,record<Slots,8>}}...}};
}

constexpr auto records = make_recorders(std::make_integer_sequence<int,slot_count>());
}

extern "C" int thor_record_live_route(int* executed, int slot, int width, cudaStream_t stream) {
    if (!executed || slot < 0 || slot >= slot_count || width < 2 || width > 8 || width % 2)
        return int(cudaErrorInvalidValue);
    return int(records.slots[slot].depth[width/2-1](executed,stream));
}
