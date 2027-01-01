// Qwen4 NVFP4 prompt experts on the 890M. Included in moe_fp4.cu's HIP implementation.
__global__ void __launch_bounds__(128) kr_fp4_input_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ gs) {
#if defined(BASALT_HIP_GFX11)
    const size_t group = (size_t) blockIdx.x * 128 + threadIdx.x;
    float v[16];
    const float gmax = krater::read_half(x + group * 16, v);
    const float amax = krater::row_max<128>(gmax);
    const float scale = amax / (6.0f * 448.0f);
    const float inv = scale > 0.0f ? 1.0f / (6.0f * scale) : 0.0f;
    if (!threadIdx.x) gs[blockIdx.x] = scale;
    const uint8_t code = f32_to_ue4m3(gmax * inv);
    scales[group] = code;
    const float value = ue4m3_to_f32(code);
    const float sc = value * scale, mul = sc > 0.0f ? 1.0f / sc : 0.0f;
    uint8_t packed[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        packed[j] = f32_to_e2m1(v[2 * j] * mul) | (f32_to_e2m1(v[2 * j + 1] * mul) << 4);
    reinterpret_cast<uint2*>(codes)[group] = __builtin_bit_cast(uint2, packed);
#endif
}
#if defined(BASALT_HIP_GFX11)
// Round to nearest-even BF16 and quiet NaNs without branching on each output.
__device__ __forceinline__ uint16_t kr_f4_round(float v) {
    const unsigned u = __float_as_uint(v);
    const unsigned rnd = u + 0x7fffu + ((u >> 16) & 1);
    const unsigned val = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : rnd;
    return val >> 16;
}

// Four E2M1 codes (one per byte) as the high bytes of four halves. The low bytes are all zero.
__device__ __forceinline__ uint32_t kr_fp4_high(uint32_t x) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, x & 0x07070707u) | ((x & 0x08080808u) << 4);
}

// Each 16-value group has one scale. The pack's weights have their first eight values in the low
// nibbles, then eight high; the activation planes have consecutive values in each byte.
template<bool Weight>
__device__ __forceinline__ v16f16 kr_fp4_unpack(uint2 q, uint32_t scale) {
    uint32_t bits[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t word = i ? q.y : q.x;
        const uint32_t lo = kr_fp4_high(word), hi = kr_fp4_high(word >> 4);
        if constexpr (Weight) {
            bits[2 * i]     = __builtin_amdgcn_perm(0u, lo, 0x010c000cu);
            bits[2 * i + 1] = __builtin_amdgcn_perm(0u, lo, 0x030c020cu);
            bits[2 * i + 4] = __builtin_amdgcn_perm(0u, hi, 0x010c000cu);
            bits[2 * i + 5] = __builtin_amdgcn_perm(0u, hi, 0x030c020cu);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                bits[4 * i + j] = __builtin_amdgcn_perm(hi, lo, 0x040c000cu + j * 0x01000100u);
        }
    }
    const _Float16 sc = __builtin_bit_cast(_Float16, (uint16_t) ((scale & 127u) << 7)) * (_Float16) 256;
    return __builtin_bit_cast(v16f16, bits) * sc;
}
#endif

// A workgroup shares 128 weight rows across one 64-token tile. Each wave
// computes 32 x 64 values. For gate/up the first two 16-row fragments are
// gate, the next two up. Only valid rows of a partial tile reach the output.
template<bool Gate>
__global__ void __launch_bounds__(128) kr_fp4_batch_kernel(Batch b) {
#if defined(BASALT_HIP_GFX11)
    constexpr int K = Gate ? 2048 : 512, N = Gate ? 512 : 2048;
    constexpr int M = 64, W = 128, NW = 4;
    constexpr int Bytes = K / 64 * 36;
    const int tile = b.tile_off[0] + (int) blockIdx.y;
    if (tile >= b.tile_off[b.n]) return;
    const int e = find_expert_for_tile(b.tile_off, b.n, tile);
    const int first = b.bounds[e] + M * (tile - b.tile_off[e]);
    const int rows = min(M, b.bounds[e + 1] - first);
    const int col = (int) blockIdx.x * (Gate ? 64 : 128);
    const int tid = threadIdx.x, r = tid / 4, s = tid & 3;
    const int wave = tid / 32, m = wave / 2 * 32, n = wave % 2 * (Gate ? 32 : 64);
    const int lane = tid & 15, odd = (tid >> 4) & 1;
    const int row0 = __builtin_amdgcn_readfirstlane(m);
    const int col0 = __builtin_amdgcn_readfirstlane(n);
    using Global = const __attribute__((address_space(1))) uint8_t*;
    using Pair = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    using GlobalPair = const __attribute__((address_space(1))) Pair*;
    const Global blob = (Global) (uintptr_t) b.blob[e];
    const Global w = blob + (Gate ? 0 : b.down_off) + (col + r) * Bytes;
    const auto* a = (const uint8_t*) (Gate ? b.a4x : b.a4h);
    const uint8_t *codes[2], *scales[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int lr = min(r + i * W / 4, rows - 1);
        if constexpr (Gate) {
            const int tok = b.ids[first + lr];
            codes[i] = a + (size_t) tok * (K / 2) + s * 8;
            scales[i] = a + tok_scale_off(b.tokens, K) + (size_t) tok * (K / 16) + s;
        } else {
            const auto* base = a + tile * tile_stride_bytes(K);
            codes[i] = base + lr * (K / 2) + s * 8;
            scales[i] = base + 64 * (K / 2) + lr * (K / 16) + s;
        }
    }
    uint2 aq[2], wq[NW];
    uint32_t as[2], ws[NW];
    auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int wr = i * (W / 4);
            const Global p = w + (Gate && wr >= 64 ? N - 64 + wr : wr) * Bytes + k * 36;
            const Pair q = *reinterpret_cast<GlobalPair>(p + 4 + s * 8);
            wq[i] = make_uint2(q[0], q[1]);
            ws[i] = p[s];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            aq[i] = *reinterpret_cast<const uint2*>(codes[i] + k * 32);
            as[i] = scales[i][k * 4];
        }
    };
    // Swizzle 16-byte LDS accesses by row. The second half of an operand
    // follows the first on even rows, precedes it on odd rows.
    __shared__ uint4 sa[M * 8], sw[128 * 8];
    auto place = [](uint4* a, int r, int s, const v16f16& v) {
        uint4* p = a + (r * 8 + ((s * 2) ^ (r & 7)));
        uint4 u[2];
        __builtin_memcpy(u, &v, 32);
        p[0] = u[0];
        p[1 - 2 * (r & 1)] = u[1];
    };
    auto get = [](const uint4* a, int r, int s) {
        const uint4* p = a + (r * 8 + ((s * 2) ^ (r & 7)));
        const uint4 u[2] = {p[0], p[1 - 2 * (r & 1)]};
        return __builtin_bit_cast(v16f16, u);
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) place(sa, r + i * W / 4, s, kr_fp4_unpack<false>(aq[i], as[i]));
#pragma unroll
        for (int i = 0; i < NW; ++i) place(sw, r + i * W / 4, s, kr_fp4_unpack<true>(wq[i], ws[i]));
    };
    const int sfrow = min(row0 + tid % 32, rows - 1);
    const float sf = Gate ? b.gsx[b.ids[first + sfrow]] : b.gsh[tile * 64 + sfrow];
    const float* tail = reinterpret_cast<const float*>(b.blob[e] + b.tail_off);
    const float params[3] = {tail[0], tail[1], tail[2]};
    v8f32 acc[2][4] = {};
    load(0);
    store();
    moe_lds_barrier_gfx11();
#pragma unroll 1
    for (int k = 0; k < K / 64; ++k) {
        if (k + 1 < K / 64) load(k + 1);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            // Inactive waves still participate in the cooperative loads and barriers.
            if (row0 >= rows) continue;
            const v16f16 x0 = get(sa, row0 + lane, l), x1 = get(sa, row0 + 16 + lane, l);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const v16f16 y = get(sw, col0 + lane + j * 16 + (Gate && j >= 2 ? 32 : 0), l);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, y, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, y, acc[1][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (k + 1 < K / 64) {
            moe_lds_barrier_gfx11();
            store();
            moe_lds_barrier_gfx11();
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = row0 + mi * 16 + 2 * i + odd;
            const float scale = __shfl_sync(0xffffffffu, sf, lr - row0);
            if (lr >= rows) continue;
            const int row = first + lr;
#pragma unroll
            for (int j = 0; j < (Gate ? 2 : 4); ++j) {
                float v = acc[mi][j][i] * scale;
                if constexpr (Gate) v = eval_act(v, acc[mi][j + 2][i] * scale, false, 0.0f, 0.0f, 0.0f, params);
                (Gate ? b.h_bf16 : b.dm16)[(size_t) row * N + col + col0 + lane + j * 16] = kr_f4_round(v);
            }
        }
    }
#endif
}

bool kr_fp4_batch(const Batch& b, cudaStream_t stream) {
    static const bool enabled = [] {
        const char* v = std::getenv("BASALT_KRATER_FP4");
        return !v || std::atoi(v) != 0;
    }();
    if (!enabled || b.n_embd != 2048 || b.ff != 512 || !b.dm16 || !gpu::is_gfx1150()) return false;
    const unsigned tiles = (unsigned) ((b.total_rows + 63) / 64 + b.n);
    kr_fp4_batch_kernel<true><<<dim3(8, tiles), 128, 0, stream>>>(b);
    quantize_tiled_batch_bf16_kernel<<<dim3(16, tiles), 128, 0, stream>>>(
        b.h_bf16, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, 512);
    kr_fp4_batch_kernel<false><<<dim3(16, tiles), 128, 0, stream>>>(b);
    return true;
}
