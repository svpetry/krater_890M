// The two FP8 hyper-connection projections during Qwen4 prompt reads on gfx1150.
#pragma once
#include "basalt/gpu/gfx11_wmma.hpp"
#include <cstdlib>

namespace basalt::prefill::krater {
inline bool fp8_enabled() {
    static const bool enabled = [] { const char* e = std::getenv("BASALT_KRATER_FP8"); return !e || std::atoi(e) != 0; }();
    return enabled && basalt::gpu::is_gfx1150();
}

// hc_read normally uses the HIP pair converter. The scalar shortcut in
// runtime.hpp differs from that converter for very small inputs and infinities.
__device__ __forceinline__ uint32_t hc_code(float x) {
    uint32_t raw = __float_as_uint(x);
    const uint32_t a = raw & 0x7fffffffu;
    // The SDK's software pair converter shifts the 64-bit mantissa by the
    // exponent gap to 2^-6. On gfx1150 counts >=64 wrap modulo 64: exponent
    // fields 53..57 can still give nonzero codes. Infinities give signed NaNs.
    if (a < (58u << 23)) raw += 64u << 23;
    if (a >= 0x7f800000u) raw |= 1u;
    return __nv_cvt_float_to_fp8(__uint_as_float(raw), __NV_SATFINITE, __NV_E4M3);
}

#if defined(BASALT_HIP_GFX11)
using Fp8Half = _Float16 __attribute__((ext_vector_type(16)));
using Fp8Acc = float __attribute__((ext_vector_type(8)));

// Move the sign to bit 15, the exponent and fraction to bits 7..13. Multiplying
// by 2^8 corrects the exponent bias for both normal and subnormal values.
template<bool WithNan = true>
__device__ __forceinline__ Fp8Half fp8_unpack(uint4 bytes) {
    using Short2 = short __attribute__((ext_vector_type(2)));
    uint32_t halves[8];
    const uint32_t w[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
    uint32_t special = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) special |= (w[i] & 0x7f7f7f7fu) + 0x01010101u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t hi = __builtin_amdgcn_perm(0u, w[i / 2], i & 1 ? 0x030c020cu : 0x010c000cu);
        const auto v = __builtin_bit_cast(Short2, hi) >> (short) 1;
        halves[i] = __builtin_bit_cast(uint32_t, v) & 0xbfffbfffu;
    }
    // A carry into the sign bit marks either of E4M3's NaNs. Replace
    // 0x3f80 with 0x7e00 in that half, leaving the sign unchanged.
    if (WithNan && __builtin_expect((special & 0x80808080u) != 0, false)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t mask = ((halves[i] & 0x3fff3fffu) + 0x00800080u) & 0x40004000u;
            halves[i] ^= (mask >> 7) * 131u;
        }
    }
    return __builtin_bit_cast(Fp8Half, halves) * (_Float16) 256;
}

// Preserve the short-prompt GEMM's eight separate sums of 1024 inputs each.
// Each wave computes 32x32 results, loading adjacent 16-byte chunks in its
// two halves and exchanging them to supply the duplicate WMMA operands.
__device__ __forceinline__ void fp8_split(const uint8_t* x, const uint8_t* w, int tokens,
                                          const float* sx, const uint16_t* sw, float* y) {
    constexpr int K = 8192, Steps = 8;
    const int tid = threadIdx.x, l = tid % 16, half = tid / 16 % 2, wave = tid / 32;
    const int t0 = (int) blockIdx.y * 32, r0 = (int) blockIdx.x * 32;
    const int off = wave * 1024 + half * 16;
    const uint4* rows[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        rows[i] = reinterpret_cast<const uint4*>(x + min(t0 + 16 * i + l, tokens - 1) * K + off);
        rows[2 + i] = reinterpret_cast<const uint4*>(w + (r0 + 16 * i + l) * K + off);
    }
    Fp8Acc acc[2][2] = {};
    uint4 data[4][4];
    auto load = [&](int pos) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i) data[q][i] = rows[i][pos * 8 + q * 2];
    };
    load(0);
#pragma unroll 1
    for (int pos = 0; pos < Steps; ++pos) {
        uint4 cur[4][4];
        __builtin_memcpy(cur, data, sizeof(cur));
        if (pos + 1 < Steps) load(pos + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 twin[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto u = cur[q][i];
                twin[i] = make_uint4(__shfl_xor_sync(0xffffffffu, u.x, 16), __shfl_xor_sync(0xffffffffu, u.y, 16),
                                     __shfl_xor_sync(0xffffffffu, u.z, 16), __shfl_xor_sync(0xffffffffu, u.w, 16));
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                Fp8Half v[4];
                // Match e4m3x16 in krater_gemm.cuh, including its finite-only conversion.
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = fp8_unpack<false>(s != half ? twin[i] : cur[q][i]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v[i], v[2 + j], acc[i][j]);
            }
        }
    }
    __shared__ float part[8][4][8][32];
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
        for (int i = 0; i < 8; ++i) part[wave][ij][i][tid % 32] = acc[ij / 2][ij % 2][i];
    __syncthreads();
#pragma unroll
    for (int ij = 0; ij < 4; ++ij) {
        const int row = r0 + (ij % 2) * 16 + l;
        const int t = t0 + (ij / 2) * 16 + 2 * wave + half;
        if (t >= tokens) continue;
        float sum = part[0][ij][wave][tid % 32];
#pragma unroll
        for (int i = 1; i < 8; ++i) sum += part[i][ij][wave][tid % 32];
        y[t * 256 + row] = sum * sx[t] * __uint_as_float((uint32_t) sw[row] << 16);
    }
}

// M tokens by N/32 sets of 32 columns. Adjacent sets are separated by Stride
// weight rows: contiguous for the down product, one set per stream for up.
template<int K, int Stride, int M, int N, int D>
__device__ __forceinline__ void fp8_tile(const uint8_t* x, const uint8_t* w, int tokens,
                                          Fp8Acc (&acc)[2][N / 32]) {
    constexpr int NT = M * 2;
    static_assert(K % (D * 16) == 0 && M * D % NT == 0 && N * D % NT == 0);
    constexpr int A = M * D / NT, B = N * D / NT, X = NT / D;
    __shared__ Fp8Half a[M * D], b[N * D];
    auto place = [](Fp8Half* p, int r, int s, const Fp8Half& v) {
        p[r * D + (s ^ ((r >> 1) & (D - 1)))] = v;
    };
    auto get = [](const Fp8Half* p, int r, int s) {
        return p[r * D + (s ^ ((r >> 1) & (D - 1)))];
    };
    const int tid = threadIdx.x, r = tid / D, h = tid % D, lane = tid & 15;
    const int m = (tid / 32 % (M / 32)) * 32 + lane, n = tid / M * 16 + lane;
    uint4 vx[A], vw[B];
    auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < A; ++i) {
            const int row = min((int) blockIdx.y * M + r + X * i, tokens - 1);
            vx[i] = *reinterpret_cast<const uint4*>(x + (size_t) row * K + h * 16 + k);
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const int row = r + X * i;
            const int col = row / 32 * Stride + (int) blockIdx.x * (Stride == 32 ? N : 32) + row % 32;
            vw[i] = *reinterpret_cast<const uint4*>(w + (size_t) col * K + h * 16 + k);
        }
    };
    load(0);
#pragma unroll 1
    for (int k = 0; k < K; k += D * 16) {
#pragma unroll
        for (int i = 0; i < A; ++i) place(a, r + X * i, h, fp8_unpack(vx[i]));
#pragma unroll
        for (int i = 0; i < B; ++i) place(b, r + X * i, h, fp8_unpack(vw[i]));
        gpu::lds_barrier();
        if (k + D * 16 < K) load(k + D * 16);
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const Fp8Half x0 = get(a, m, i), x1 = get(a, m + 16, i);
#pragma unroll
            for (int j = 0; j < N / 32; ++j) {
                const Fp8Half v = get(b, n + j * 32, i);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, v, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, v, acc[1][j]);
            }
        }
        gpu::lds_barrier();
    }
}
#endif
}  // namespace basalt::prefill::krater
