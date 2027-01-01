// Input rows of the Qwen4 projections. Both packers see the same FP16
// residual and take a maximum over the whole token.
#pragma once
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include <cstdlib>

namespace basalt::prefill::krater {
inline bool rows_enabled() {
    static const bool on = [] { const char* e = std::getenv("BASALT_KRATER_AQ"); return !e || std::atoi(e) != 0; }();
    return on && gpu::is_gfx1150();
}

#if defined(BASALT_HIP_GFX11)
template<int V>
__device__ __forceinline__ float read_half(const uint16_t* x, float (&values)[V]) {
    using F8 = _Float16 __attribute__((ext_vector_type(8)));
    static_assert(V % 8 == 0);
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < V / 8; ++i) {
        const auto f = __builtin_bit_cast(F8, *reinterpret_cast<const uint4*>(x + i * 8));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[i * 8 + j] = (float) f[j];
            m = fmaxf(m, fabsf(values[i * 8 + j]));
        }
    }
    return m;
}

template<int Threads>
__device__ __forceinline__ float row_max(float m) {
    const int t = threadIdx.x;
    m = i8::warp_amax(m);
    if constexpr (Threads == 32) return m;
    __shared__ float part[Threads / 32];
    if (t % 32 == 0) part[t / 32] = m;
    gpu::lds_barrier();
    m = part[0];
#pragma unroll
    for (int i = 1; i < Threads / 32; ++i) m = fmaxf(m, part[i]);
    return m;
}
#endif
} // namespace basalt::prefill::krater
