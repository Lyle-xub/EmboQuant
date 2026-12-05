// Included in the persistent-flip TU after the TMEM helpers and barrier types.
struct PersistentGateTile {
    alignas(16) uint2 bytes[128][4];
    float sum[4][128], first_sum[2 * 128 + 16];
    alignas(16) __nv_bfloat16 tail[32][64];
    uint64_t exchange[2];
    float2 stats[256];
};

__device__ __forceinline__ uint2 quantize_gate_block(float (&value)[16], int row, int block, int width,
                                                     const emboquant::gate_up::Output &out, float &sum,
                                                     float2 &stats, bool valid) {
    if (out.hadamard_block == 16)
        emboquant::hadamard::fwht16_thread(value);
    float maximum = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        maximum = fmaxf(maximum, fabsf(value[j]));
        if (valid) stats.x = fmaf(value[j], value[j], stats.x);
    }
    const __nv_fp8_e4m3 sf(maximum ? fmaxf(maximum / 6.f, 0x1p-9f) : 0.f);
    const float scale = float(sf), inv = maximum ? __frcp_rn(scale) : 0.f;
    if (valid) {
        stats.y = fmaxf(stats.y, maximum);
        out.sfa[emboquant::sfa_offset(row, block, width)] = sf.__x;
        if (out.values) {
            auto *values = out.values + size_t(row) * width + block * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) values[j] = __float2bfloat16_rn(value[j]);
        }
    }
    uint2 bytes;
    sum = 0.f;
#pragma unroll
    for (int word = 0; word < 2; ++word) {
        uint32_t packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = word * 8 + j * 2;
            packed |= emboquant::fp4_pair(value[i] * inv, value[i + 1] * inv) << (j * 8);
        }
        sum += (flash_rt::fp4::twice_sum4(packed) + flash_rt::fp4::twice_sum4(packed >> 16)) * (.5f * scale);
        if (!word) bytes.x = packed;
        else bytes.y = packed;
    }
    return bytes;
}

template <int Threads> __device__ __forceinline__ void gate_epilogue_barrier() {
    asm volatile("bar.sync 1,%0;" :: "n"(Threads) : "memory");
}

template <int Threads>
__device__ __forceinline__ void publish_gate_half(const MsGemm &g, const emboquant::gate_up::Output &out,
                                                  PersistentGateTile &tile, int n0, int base_row,
                                                  int rows, int panel_offset, int worker) {
    const int width = g.n / 2, base = n0 / 2;
    gate_epilogue_barrier<Threads>();
    for (int i = worker; i < rows * 4; i += Threads) {
        const int row = base_row + i / 4;
        if (row < g.m)
            reinterpret_cast<uint2 *>(out.fp4)[size_t(row) * (width / 16) + base / 16 + i % 4] =
                tile.bytes[i / 4][i % 4];
    }
    if (worker < rows && base_row + worker < g.m) {
        float sum = tile.sum[0][worker] + tile.sum[1][worker] + tile.sum[2][worker] + tile.sum[3][worker];
        if (n0 & 128)
            out.group_sums[size_t(base_row + worker) * (width / 128) + n0 / 256] =
                sum + tile.first_sum[panel_offset + worker];
        else
            tile.first_sum[panel_offset + worker] = sum;
    }
    gate_epilogue_barrier<Threads>();
}

template <int Panels, class SM>
__device__ __forceinline__ void drain_gate(const MsGemm &g, const emboquant::gate_up::Output &out, SM &sh,
                                        int n0, int rank, int seq) {
    constexpr int threads = SM::ep_warps * 32, blocks_per_worker = 512 / threads;
    static_assert(threads == 128 || threads == 256);
    const int worker = threadIdx.x - 128, ep = worker & 127, width = g.n / 2;
    auto &tile = *reinterpret_cast<PersistentGateTile *>(sh.out);
    static_assert(sizeof(tile) <= sizeof(sh.out));
    const auto *bias = static_cast<const __nv_bfloat16 *>(g.bias);
    float2 stats = seq ? tile.stats[worker] : make_float2(0.f, 0.f);
    float2 upper_stats{};
    if constexpr (threads == 128) {
        upper_stats = seq ? tile.stats[worker + 128] : make_float2(0.f, 0.f);
    }
#pragma unroll 1
    for (int p = 0; p < Panels; ++p) {
        const int ticket = seq * Panels + p, slot = ticket % SM::slots;
        Bar::wait(&sh.acc_ready[slot], (ticket / SM::slots) & 1);
        tcgen05_fence_after_thread_sync();
        const int base_row = (p * 2 + rank) * 128, row = base_row + ep;
#pragma unroll 1
        for (int h = 0; h < blocks_per_worker; ++h) {
            const int block = (worker / 128) * blocks_per_worker + h;
            const uint32_t base = sh.tmem + slot * 128 + block * 16 + ((ep & 96) << 16);
            uint32_t a[16], b[16];
            tcgen05_ld_32x32b_x8(base, a); tcgen05_ld_32x32b_x8(base + 8, a + 8);
            tcgen05_ld_32x32b_x8(base + 64, b); tcgen05_ld_32x32b_x8(base + 72, b + 8);
            tcgen05_wait_ld();
            if (h == blocks_per_worker - 1) {
                tcgen05_fence_before_thread_sync();
                arrive_warp<2>(&sh.acc_free[slot]);
            }
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float gate = __uint_as_float(a[i]), up = __uint_as_float(b[i]);
                if (bias) {
                    const int col = n0 / 2 + block * 16 + i;
                    gate += float(bias[col]); up += float(bias[col + width]);
                }
                v[i] = emboquant::gate_up::activate(float(__float2bfloat16_rn(gate)), float(__float2bfloat16_rn(up)), out.mode);
            }
            float sum;
            float2 block_stats = threads == 128 && h >= 2 ? upper_stats : stats;
            tile.bytes[ep][block] = quantize_gate_block(v, row, n0 / 32 + block, width, out,
                                                       sum, block_stats, row < g.m);
            if (threads == 128 && h >= 2) upper_stats = block_stats;
            else stats = block_stats;
            tile.sum[block][ep] = sum;
        }
        publish_gate_half<threads>(g, out, tile, n0, base_row, 128, p * 128, worker);
    }
    if constexpr (SM::tail) {
        // The narrow tail MMA puts channels on M. Rank 0 owns its gate and
        // rank 1 its up values. Publish the whole 32x64 half-tile once to
        // the partner before each rank quantizes its disjoint 16 token rows.
        if (worker < 128) {
            const int slot = seq & 1;
            Bar::wait(&sh.acc_ready[SM::slots + slot], (seq / 2) & 1);
            tcgen05_fence_after_thread_sync();
#pragma unroll 1
            for (int j = 0; j < 32; j += 8) {
                uint32_t v[8];
                tcgen05_ld_32x32b_x8(sh.tmem + SM::primary_cols + slot * 32 + j + ((ep & 96) << 16), v);
                tcgen05_wait_ld();
                if (j == 24) {
                    tcgen05_fence_before_thread_sync();
                    arrive_warp<2>(&sh.acc_free[SM::slots + slot]);
                }
                if (ep < 64) {
                    const float offset = bias ? float(bias[n0 / 2 + ep + rank * width]) : 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tile.tail[j + i][ep] = __float2bfloat16_rn(__uint_as_float(v[i]) + offset);
                }
            }
        }
        gate_epilogue_barrier<threads>();
        if (!worker) Bar::arrive(&tile.exchange[0], unsigned(rank ^ 1), 1u);
        Bar::wait(&tile.exchange[0], seq & 1);
        if (worker < 64) {
            const int local = worker / 4, block = worker % 4, r = rank * 16 + local;
            const auto *mine = &tile.tail[r][block * 16];
            const auto *peer = static_cast<const __nv_bfloat16 *>(__cluster_map_shared_rank(mine, rank ^ 1));
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float a = float(mine[j]), b = float(peer[j]);
                v[j] = emboquant::gate_up::activate(rank ? b : a, rank ? a : b, out.mode);
            }
            const int row = SM::tail_start + r;
            float sum;
            tile.bytes[local][block] = quantize_gate_block(v, row, n0 / 32 + block, width, out, sum, stats, row < g.m);
            tile.sum[block][local] = sum;
        }
        publish_gate_half<threads>(g, out, tile, n0, SM::tail_start + rank * 16, 16, Panels * 128, worker);
        if (!worker) Bar::arrive(&tile.exchange[1], unsigned(rank ^ 1), 1u);
        Bar::wait(&tile.exchange[1], seq & 1);
    }
    tile.stats[worker] = stats;
    if constexpr (threads == 128) tile.stats[worker + 128] = upper_stats;
}
