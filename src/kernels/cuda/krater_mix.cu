// src/kernels/cuda/krater_mix.cu - Krater (gfx11): see krater_mix.hpp.
#include "basalt/kernels/krater_mix.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::krmix {
namespace {

constexpr int kT = 512, kPer = kIn / kT;   // a lane holds columns lane + j * 512, as norm_pack's
constexpr int kChunk = 32;                 // the projection's rows a lane holds at once (64 spill)

// [wave][row][lane] of the lane's four FP16 values: a wave's rows 256 bytes apart, within an address' offset
__global__ void __launch_bounds__(256) weights_kernel(const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
                                                      uint16_t* __restrict__ dst) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    const int r = i / kIn, c = i % kIn;
    if (r >= kRows) return;
    const float v = scales == nullptr
                        ? __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(w)[i] << 16)
                        : (float) reinterpret_cast<const int8_t*>(w)[i] * __half2float(__ushort_as_half(scales[(size_t) r * (kIn / 32) + c / 32]));
    dst[(size_t) (((c % kT) / 32 * kRows + r) * 32 + c % 32) * kPer + c / kT] = __half_as_ushort(__float2half_rn(v));
}

#if defined(BASALT_HIP_GFX11)
using v2h = _Float16 __attribute__((ext_vector_type(2)));
using v2u = unsigned __attribute__((ext_vector_type(2)));
using gv2u = __attribute__((address_space(1))) v2u;
using gf = __attribute__((address_space(1))) float;

__device__ __forceinline__ const gf* glob(const float* p) { return (const gf*) (uintptr_t) p; }
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
#endif

// A row's work in P blocks (the projection's 2 MB pass one workgroup processor's caches too slowly).  Each block works the
// norm out for itself.  The first P / 2 hold the opening convolution's rows for their groups and close with those groups'
// columns, the others the closing convolution's rows: no block waits for another, and the sums keep their order.
template <bool ADD, int P>
__global__ void __launch_bounds__(kT) mix_kernel(const Args a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int kNg = kGroups / (P / 2), kMine = 2 * kNg, kCols = kNg * (kIn / kGroups) / kT;   // groups, rows, columns a lane
    static_assert(kNg % kChunk == 0 && kCols >= 1);
    __shared__ float red[2][kT / 32];
    __shared__ float part[kT / 32][kMine];
    __shared__ float dynl[kMine];
    const int half = (int) blockIdx.y / (P / 2), sub = (int) blockIdx.y % (P / 2);
    const int g0 = sub * kNg, r0 = half * 2 * kGroups + g0;   // rows r0 .. and r0 + kGroups ..
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int prev = t > 0 ? 1 : 0;
    const gv2u* const w = (const gv2u*) (uintptr_t) a.w + (warp * kRows + r0) * 32 + lane;
    v2u m[kChunk];   // the first rows, on their way while the norm is worked out
#pragma unroll
    for (int r = 0; r < kChunk; ++r) m[r] = w[r * 32];

    // rows t and t - 1 of the residual, the sublayer before closed
    float xv[2][kPer], nw[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kT, g = c / (kIn / kGroups);
        nw[j] = glob(a.norm)[c];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int r = t - (k & prev);
            float v = glob(a.x)[(size_t) r * kIn + c];
            if constexpr (ADD) {
                const gf* const d = glob(a.y_dyn) + (size_t) r * kRows + 2 * kGroups;
                float acc = (glob(a.y_base)[c] + d[g]) * glob(a.y)[(size_t) r * kIn + c];
                const float before = r > 0 ? glob(a.y)[(size_t) (r - 1) * kIn + c] : 0.0f;
                const float with = acc + (glob(a.y_base)[kIn + c] + d[kGroups + g]) * before;
                if (r > 0) acc = with;
                v += acc;
            }
            xv[k][j] = v;
        }
    }
    float ss[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) ss[k] = fmaf(xv[k][j], xv[k][j], ss[k]);
        ss[k] = wave_sum(ss[k]);
        if (lane == 0) red[k][warp] = ss[k];
    }
    __syncthreads();
    float nv[2][kPer];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kT / 32; ++i) s += red[k][i];
        const float inv = rsqrtf(s / (float) kIn + a.eps);
#pragma unroll
        for (int j = 0; j < kPer; ++j) nv[k][j] = xv[k][j] * inv * nw[j];
    }
    const v2h q0 = {(_Float16) nv[0][0], (_Float16) nv[0][1]}, q1 = {(_Float16) nv[0][2], (_Float16) nv[0][3]};

    // the projection of row t: kChunk rows of it at a time, each lane left with a row's sum over its wave
#pragma unroll 1
    for (int b = 0; b < kMine; b += kChunk) {
        float s[kChunk];
#pragma unroll
        for (int r = 0; r < kChunk; ++r) {
            const unsigned lo = m[r].x, hi = m[r].y;   // (__builtin_bit_cast of a vector's element reads its first one)
            s[r] = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, hi), q1,
                                          __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, lo), q0, 0.0f, false), false);
        }
        if (b + kChunk < kMine) {
            const int at = b + kChunk + (b + kChunk >= kNg ? kGroups - kNg : 0);
#pragma unroll
            for (int r = 0; r < kChunk; ++r) m[r] = w[(at + r) * 32];
        }
#pragma unroll
        for (int o = 0; o < 5; ++o) {
            const bool up = ((lane >> o) & 1) != 0;
#pragma unroll
            for (int i = 0; i < (kChunk >> (o + 1)); ++i) {
                const float own = up ? s[2 * i + 1] : s[2 * i], other = up ? s[2 * i] : s[2 * i + 1];
                s[i] = own + __shfl_xor_sync(0xffffffffu, other, 1 << o);
            }
        }
#pragma unroll
        for (int i = 0; i < kChunk / 32; ++i) part[warp][b + 32 * i + lane] = s[i];
    }
    __syncthreads();
    if (tid < kMine) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kT / 32; ++i) s += part[i][tid];
        dynl[tid] = s;
        if (half != 0) a.dyn[(size_t) t * kRows + r0 + tid + (tid >= kNg ? kGroups - kNg : 0)] = s;
    }
    if (half != 0) return;
    __syncthreads();
    uint16_t* const act = (uint16_t*) a.act + (size_t) t * kIn;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        if (j / kCols != sub) continue;
        const int c = tid + j * kT, g = c / (kIn / kGroups) - g0;
        float acc = (glob(a.base)[c] + dynl[g]) * nv[0][j];
        const float with = acc + (glob(a.base)[kIn + c] + dynl[kNg + g]) * nv[1][j];
        if (t > 0) acc = with;
        act[c] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
        if constexpr (ADD) a.x_out[(size_t) t * kIn + c] = xv[0][j];
    }
#endif
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "krater mix, %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool takes(int64_t n_embd, int conv_group, int T) {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    static const bool on = [] {
        const char* e = std::getenv("BASALT_KRATER_MIX");
        int dev = 0;
        hipDeviceProp_t prop{};
        return (e == nullptr || std::atoi(e) != 0) && hipGetDevice(&dev) == hipSuccess &&
               hipGetDeviceProperties(&prop, dev) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return on && n_embd == kIn && conv_group == kIn / kGroups && T >= 1 && T <= 64;
#else
    (void) n_embd; (void) conv_group; (void) T;
    return false;
#endif
}

void weights(const void* w, const void* scales, void* dst, void* stream) {
    weights_kernel<<<(unsigned) (kRows * kIn / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) w, (const uint16_t*) scales,
                                                                                    (uint16_t*) dst);
    check("weights");
}

template <int P>
static void launch(const Args& a, int T, void* stream) {
    const dim3 grid((unsigned) T, P);
    if (a.y != nullptr) mix_kernel<true, P><<<grid, kT, 0, (cudaStream_t) stream>>>(a);
    else mix_kernel<false, P><<<grid, kT, 0, (cudaStream_t) stream>>>(a);
}

// BASALT_KRATER_MIXP: a row's blocks, 2, 4 or 8
void run(const Args& a, int T, void* stream) {
    static const int override_p = [] { const char* e = std::getenv("BASALT_KRATER_MIXP"); return e ? std::atoi(e) : 0; }();
    int p = override_p;
#if defined(BASALT_BACKEND_HIP)
    // At the drafter's full eight rows, two blocks per row already keep
    // the 890M occupied and avoid six redundant residual normalizations.
    if (!p && T == 8 && gpu::is_gfx1150()) p = 2;
#endif
    if (p == 2) launch<2>(a, T, stream);
    else if (p == 4) launch<4>(a, T, stream);
    else launch<8>(a, T, stream);
    check("run");
}

}  // namespace basalt::kernels::krmix
