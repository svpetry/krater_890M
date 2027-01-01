// Qwen4-35B prompt recurrence on gfx1150. One group per value head, eight
// waves of 16 columns. Hold the full FP32 state in registers; load one
// copy of the Q/K and solve packets per head, with no producer wave.
__global__ void __launch_bounds__(256) kr_gdn_kernel(
    float* __restrict__ state, const float* __restrict__ hist, const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ conv_w, const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
    __nv_bfloat16* __restrict__ y, int T) {
#if defined(BASALT_HIP_GFX11)
    using B = __nv_bfloat16;
    using H = __bf16 __attribute__((ext_vector_type(16)));
    using F = float __attribute__((ext_vector_type(8)));
    constexpr int HV = 32, V = HV * S, C = conv_channels<HV>();
    __shared__ Stage<B, S> sg;
    __shared__ uint32_t ktile[CK / 2][S];
    const int tid = threadIdx.x, lane = tid % 16, odd = (tid / 16) % 2, col = tid / 32 * 16 + lane;
    const int head = blockIdx.x, c0 = head * S, ch = 2 * HK * S + c0 + col;
    const int chunks = (T + CK - 1) / CK;
    qk += (head % HK) * chunks;
    ctl += head * chunks;
    using Global = __attribute__((address_space(1))) float*;
    const unsigned start = c0 + col + odd * V;
    const float4 wc = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float w[4] = {wc.x, wc.y, wc.z, wc.w};
    float h0 = hist[3 * ch], h1 = hist[3 * ch + 1], h2 = hist[3 * ch + 2];
    F st[S / 16];
    // Keep at most eight strided state addresses live between scheduler
    // barriers. Letting clang hoist all 64 addresses causes scratch spills.
#pragma unroll
    for (int i = 0; i < S / 16; ++i) {
        unsigned off = start;
        asm volatile("" : "+v"(off));
#pragma unroll
        for (int j = 0; j < 8; ++j) st[i][j] = ((Global) (uintptr_t) state)[off + (16 * i + 2 * j) * V];
        __builtin_amdgcn_sched_barrier(0);
    }
    // Round state pairs to BF16 (ties to even), then interleave even
    // and odd rows to give both half-waves the same WMMA operand.
    const auto expand = [&](F z) {
        uint32_t row[8], pair[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto upper = [](float f) {
                uint32_t u = __float_as_uint(f);
                const uint32_t rounded = u + (u >> 16 & 1u) + 0x7fffu;
                return (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : rounded;
            };
            pair[i] = __builtin_amdgcn_perm(upper(z[2 * i + 1]), upper(z[2 * i]), 0x07060302u);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = pair[i], o = __shfl_xor_sync(0xffffffffu, v, 16);
            row[2 * i]     = __builtin_amdgcn_perm(o, v, odd ? 0x01000504u : 0x05040100u);
            row[2 * i + 1] = __builtin_amdgcn_perm(o, v, odd ? 0x03020706u : 0x07060302u);
        }
        return __builtin_bit_cast(H, row);
    };
    const auto vector = [](const B* p, int i, int l) {
        const uint4 a = *reinterpret_cast<const uint4*>(p + vector_index(l, i * 16));
        const uint4 b = *reinterpret_cast<const uint4*>(p + vector_index(l, i * 16 + 8));
        uint4 row[2] = {a, b};
        return __builtin_bit_cast(H, row);
    };
    const auto triangular = [&](const float* mat, F x, F sum) {
        // The two lanes with a given column own even and odd time steps.
        // Keep the original c-major FMA order in each of the eight rows.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            asm volatile("" ::: "memory");
            const float a = x[j], b = __shfl_xor_sync(0xffffffffu, a, 16);
            const float x0 = odd ? b : a, x1 = odd ? a : b;
#pragma unroll
            for (int i = j; i < 8; ++i) {
                const int off = (2 * i + odd) * CK + 2 * j;
                sum[i] = fmaf(mat[off], x0, sum[i]);
                const float f = fmaf(mat[off + 1], x1, sum[i]);
                sum[i] = (i != j || odd) ? f : sum[i];
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        return sum;
    };
    constexpr int P = sizeof(ControlTile) / sizeof(uint4);
    static_assert(sizeof(QkTile) == 512 * sizeof(uint4) && P <= 256);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const uint4 q = reinterpret_cast<const uint4*>(qk[chunk].q)[tid];
        const uint4 k = reinterpret_cast<const uint4*>(qk[chunk].k)[tid];
        const uint4 p = reinterpret_cast<const uint4*>(ctl + chunk)[min(tid, P - 1)];
        const int t = chunk * CK + tid / 16, d = lane * 8;
        const uint4 v = t < T ? *reinterpret_cast<const uint4*>(qkv + (size_t) t * C + 2 * HK * S + c0 + d) : uint4{};
        gpu::lds_barrier();
        reinterpret_cast<uint4*>(sg.qk.q)[tid] = q;
        reinterpret_cast<uint4*>(sg.qk.k)[tid] = k;
        if (tid < P) reinterpret_cast<uint4*>(&sg.control)[tid] = p;
        *reinterpret_cast<uint4*>(sg.value + value_index<S>(tid / 16, d)) = v;
        // The partner in the other half-wave has the same eight channels
        // of the adjacent K row (vector_index xors their low bit).
        const int c = (tid / 16 ^ lane) * 8;
        const uint32_t data[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t va = data[j], vb = __shfl_xor_sync(0xffffffffu, va, 17);
            ktile[tid / 32][c + 2 * j + odd] = __builtin_amdgcn_perm(vb, va, odd ? 0x03020706u : 0x05040100u);
        }
        gpu::lds_barrier();
        const auto& ctrl = sg.control;
        F pred{}, acc{};
#pragma unroll
        for (int i = 0; i < S / 16; ++i) {
            F z = st[i];
            int l = lane;
            // Delay the next conversion and LDS loads until these two
            // accumulators are ready. Each state block stays in its registers.
            asm volatile("" : "+v"(z), "+v"(l) : "v"(pred), "v"(acc) : "memory");
            const H s = expand(z);
            pred = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vector(sg.qk.k, i, l), s, pred);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vector(sg.qk.q, i, l), s, acc);
            __builtin_amdgcn_sched_barrier(0);
        }
        const auto get = [&](int row) {
            if (row < 0) return row == -3 ? h0 : row == -2 ? h1 : h2;
            return ld1(sg.value + value_index<S>(row, col));
        };
        F r;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + odd;
            const float v = conv_silu<B>(get(row - 3), get(row - 2), get(row - 1), get(row), w);
            const float x = chunk * 16 + row < T ? v : 0;
            r[i] = x - ctrl.prefix[row] * pred[i];
            acc[i] *= ctrl.prefix[row];
        }
        h0 = get(13); h1 = get(14); h2 = get(15);
        F delta = triangular(ctrl.solve, r, F{});
        acc = triangular(ctrl.mqk, delta, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = odd + 2 * i, tok = chunk * 16 + row;
            if (tok < T) y[(size_t) tok * V + c0 + col] = __float2bfloat16_rn(acc[i] * rsqrtf((float) S));
            delta[i] *= ctrl.suffix[row];
        }
        const H db = expand(delta);
        const float decay = ctrl.prefix[15];
#pragma unroll
        for (int i = 0; i < S / 16; ++i) {
            asm volatile("" ::: "memory");
            uint32_t kt[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) kt[j] = ktile[j][i * 16 + lane];
            st[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(H, kt), db, st[i] * decay);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int i = 0; i < S / 16; ++i) {
        unsigned off = start;
        asm volatile("" : "+v"(off));
#pragma unroll
        for (int j = 0; j < 8; ++j) ((Global) (uintptr_t) state)[off + (16 * i + 2 * j) * V] = st[i][j];
        __builtin_amdgcn_sched_barrier(0);
    }
#endif
}
