#pragma once
// include/basalt/gpu/gfx11_wmma.hpp - Krater: whether this device runs the kernels written for gfx11's matrix units.
#if defined(__HIPCC__) || defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"

#include <cstring>

namespace basalt::gpu {
#if defined(__HIPCC__)
// For workgroups communicating only through LDS. A full thread barrier also
// waits for global loads and invalidates caches on gfx11.
__device__ __forceinline__ void lds_barrier() {
#if defined(BASALT_HIP_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}
#endif

inline bool is_gfx1150(const hipDeviceProp_t& p) {
    return std::strncmp(p.gcnArchName, "gfx1150", 7) == 0;
}

// A process may have both a discrete card and an APU. Cache the architecture
// of the calling thread's current device, including during graph capture.
inline bool is_gfx1150() {
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return false;
    static thread_local int last = -1;
    static thread_local bool yes = false;
    if (d != last) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, d) != hipSuccess) return false;
        yes = is_gfx1150(p);
        last = d;
    }
    return yes;
}

inline bool has_gfx11_wmma() {
    static const bool yes = [] {
        int d = 0;
        hipDeviceProp_t p;
        return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return yes;
}
}  // namespace basalt::gpu
#endif
