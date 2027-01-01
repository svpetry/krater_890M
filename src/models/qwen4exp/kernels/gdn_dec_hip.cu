// src/models/qwen4exp/kernels/gdn_dec_hip.cu - single-CTA-per-value-head fused GDN decode recurrence for HIP.
#include "basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp"

#if defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "../../../kernels/cuda/krater_prefetch.cuh"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#endif

namespace basalt::kernels {

#if !defined(BASALT_BACKEND_HIP)

bool dec_gdn_rec_hip_supported(const DecRecArgs&, int) { return false; }
void dec_gdn_rec_hip(const DecRecArgs&, int, void*) {}

#else

namespace {

static constexpr int kStateDim = 128;

// Per-key-head arrival counter used only when single_in_place && T == 1 and vr = h_v / h_k > 1.
// Zero-initialized at module load; the last arriving CTA for each key head resets its entry to 0 before returning.
__device__ unsigned g_gdn_key_done[64];

__device__ __forceinline__ float sigmoid_of(float x) {   // Krater: an ulp's reciprocal, not the division's eleven instructions
#if defined(BASALT_HIP_GFX11)
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}
template <int MAXT>
__device__ __forceinline__ float conv_silu_seq(const float (&h)[3], const float (&w)[4], const float (&x)[MAXT], int t) {
    const float v0 = t < 3 ? h[t] : x[t - 3];
    const float v1 = t + 1 < 3 ? h[t + 1] : x[t - 2];
    const float v2 = t + 2 < 3 ? h[t + 2] : x[t - 1];
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x[t] * w[3];
    return sum * sigmoid_of(sum);
}

template <int MAXT>
struct HipGdnSm {
    float qn[MAXT][kStateDim];
    float kn[MAXT][kStateDim];
    float v[MAXT][kStateDim];
    float g[MAXT];
    float b[MAXT];
    float part[2][MAXT][4];
    float red_kv[4][kStateDim];
    float red_o[4][kStateDim];
    float wsum[4];
    int is_last;
};

template <int MAXT, int NJ>
__global__ __launch_bounds__(512, 1) void rec_fused_hip_kernel(DecRecArgs a, int T) {
    __shared__ HipGdnSm<MAXT> sm;

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int rank = tid >> 7;        // 0..3 (4 x 32 columns = 128)
    const int rg = (tid >> 5) & 3;    // 0..3 (4 x 32 state rows = 128)
    const int lane = tid & 31;        // 0..31
    const int col = (rank << 5) + lane;
    const int qh = head % a.h_k;
    const int vr = a.h_v / a.h_k;
    const int qk = kStateDim * a.h_k;
    const int C = a.C;
    const int value_dim = kStateDim * a.h_v;
    const bool own_qk = head < a.h_k;
    const bool in_place = a.single_in_place && (T == 1);

    float* const state_rw = const_cast<float*>(a.state);
    float* const hist = state_rw + (size_t) kStateDim * a.h_v * kStateDim;

    // 1. Coalesced load of the 32 state rows owned by this thread.
    const size_t row_stride = (size_t) a.h_v * kStateDim;
    float* const base = state_rw + ((size_t) (rg * 32) * a.h_v + head) * kStateDim + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = base[r * row_stride];

    // 2. Alpha / beta projections (1 warp per token, exact ab_pair<NJ> order).
    const int warp_id = tid >> 5;
    if (warp_id < T) {
        const int t = warp_id;
        const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
        const uint4* wa = reinterpret_cast<const uint4*>(a.w_alpha + (size_t) head * a.n_embd);
        const uint4* wb = reinterpret_cast<const uint4*>(a.w_beta + (size_t) head * a.n_embd);
        float u = 0.0f, v = 0.0f;
#pragma unroll 1
        for (int q = 0; q < NJ; ++q) {
            const int j = lane + 32 * q;
            const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
            const uint4 w = wa[j], z = wb[j];
            u = fmaf(__uint_as_float(w.x << 16), xa.x, u);
            u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
            u = fmaf(__uint_as_float(w.y << 16), xa.z, u);
            u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
            u = fmaf(__uint_as_float(w.z << 16), xb.x, u);
            u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
            u = fmaf(__uint_as_float(w.w << 16), xb.z, u);
            u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
            v = fmaf(__uint_as_float(z.x << 16), xa.x, v);
            v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
            v = fmaf(__uint_as_float(z.y << 16), xa.z, v);
            v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
            v = fmaf(__uint_as_float(z.z << 16), xb.x, v);
            v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
            v = fmaf(__uint_as_float(z.w << 16), xb.z, v);
            v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u += __shfl_xor_sync(0xffffffffu, u, off);
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const float be = sigmoid_of(v);
            const float g = u + a.dt[head];
            const float sp = g > 20.0f ? g : log1pf(__expf(g));
            const float al = sp * a.ssm_a[head];
            sm.g[t] = al;
            sm.b[t] = be;
            if (!in_place) {
                if (a.gate != nullptr) a.gate[(size_t) t * a.h_v + head] = al;
                if (a.beta != nullptr) a.beta[(size_t) t * a.h_v + head] = be;
            }
        }
    }

    // 3. Causal conv1d + SiLU computed once per CTA: rank 0 handles q and k, rank 1 handles v.
    float hq[3], hk[3], xq[MAXT], xk[MAXT];
    int cq = 0, ck = 0;
    if (rank == 0) {
        const int d = tid;  // 0..127
        cq = qh * kStateDim + d;
        ck = qk + qh * kStateDim + d;
        float wq[4], wk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wq[j] = a.conv_w[cq * 4 + j];
            wk[j] = a.conv_w[ck * 4 + j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            hq[j] = hist[cq * 3 + j];
            hk[j] = hist[ck * 3 + j];
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yqt = conv_silu_seq<MAXT>(hq, wq, xq, t);
            const float ykt = conv_silu_seq<MAXT>(hk, wk, xk, t);
            sm.qn[t][d] = yqt;
            sm.kn[t][d] = ykt;
            float sq = yqt * yqt, sk = ykt * ykt;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
                sk += __shfl_xor_sync(0xffffffffu, sk, off);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
        }
    } else if (rank == 1) {
        const int d = tid - kStateDim;  // 0..127
        const int cv = 2 * qk + head * kStateDim + d;
        float wv[4], hv[3], xv[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) xv[t] = t < T ? a.qkv[(size_t) t * C + cv] : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yvt = conv_silu_seq<MAXT>(hv, wv, xv, t);
            sm.v[t][d] = yvt;
            if (!in_place && a.h != nullptr) a.h[(size_t) t * C + cv] = yvt;
        }
        if (in_place) {
            hist[cv * 3 + 0] = hv[1];
            hist[cv * 3 + 1] = hv[2];
            hist[cv * 3 + 2] = xv[0];
        }
    }

    __syncthreads();

    // 4. L2 normalize q and k; coordinate in-place key-head conv history update across vr CTAs.
    if (in_place && tid == 0) {
        int last = 1;
        if (vr > 1) {
            last = (atomicAdd(&g_gdn_key_done[qh], 1u) == (unsigned) (vr - 1)) ? 1 : 0;
            if (last) g_gdn_key_done[qh] = 0u;
        }
        sm.is_last = last;
    }
    if (rank == 0) {
        const int d = tid;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            const float yqn = sm.qn[t][d] * rsqrtf(ssq + a.eps);
            const float ykn = sm.kn[t][d] * rsqrtf(ssk + a.eps);
            sm.qn[t][d] = yqn;
            sm.kn[t][d] = ykn;
            if (!in_place && own_qk && a.h != nullptr) {
                a.h[(size_t) t * C + cq] = yqn;
                a.h[(size_t) t * C + ck] = ykn;
            }
        }
    }

    __syncthreads();

    if (in_place && sm.is_last && rank == 0) {
        hist[cq * 3 + 0] = hq[1];
        hist[cq * 3 + 1] = hq[2];
        hist[cq * 3 + 2] = xq[0];
        hist[ck * 3 + 0] = hk[1];
        hist[ck * 3 + 1] = hk[2];
        hist[ck * 3 + 2] = xk[0];
    }

    // 5. GDN recurrence + gated RMS norm + Q8_1 store for each token.
    const float inv_sqrt_d = rsqrtf((float) kStateDim);
    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        const float be = sm.b[t];

        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv = fmaf(s[r], sm.kn[t][rg * 32 + r], kv);
        sm.red_kv[rg][col] = kv;
        __syncthreads();

        const float kv_all = sm.red_kv[0][col] + sm.red_kv[1][col] + sm.red_kv[2][col] + sm.red_kv[3][col];
        const float delta = (sm.v[t][col] - g * kv_all) * be;

        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * 32 + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * 32 + r], o);
        }
        sm.red_o[rg][col] = o;
        __syncthreads();

        float oc = 0.0f;
        if (rg == 0) {
            oc = (sm.red_o[0][col] + sm.red_o[1][col] + sm.red_o[2][col] + sm.red_o[3][col]) * inv_sqrt_d;
            float sq = oc * oc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0) sm.wsum[rank] = sq;
        }
        __syncthreads();

        if (rg == 0) {
            const float ss = sm.wsum[0] + sm.wsum[1] + sm.wsum[2] + sm.wsum[3];
            const float scale = rsqrtf(ss / (float) kStateDim + a.eps);
            const float zv = a.z[(size_t) t * value_dim + head * kStateDim + col];
            const float act = (a.gate_act == GdnGate::Silu ? zv : 1.0f) * sigmoid_of(zv);
            const float yv = oc * scale * a.gamma[col] * act;
            q8_1_store_fm(yv, reinterpret_cast<Q81Fm*>(a.yq), (size_t) t * (value_dim / 32) + head * 4 + rank, lane);
        }
        if (t + 1 < T) __syncthreads();
    }

    // 6. Coalesced in-place state writeback for T == 1.
    if (in_place) {
#pragma unroll
        for (int r = 0; r < 32; ++r) base[r * row_stride] = s[r];
    }
}

__device__ __forceinline__ float krater_lane(float v, int lane) {
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), lane));
}

// KRATER: rec_fused_hip_kernel with one barrier a token in place of four and the alpha / beta rows read at once instead of one
// round trip after another; the arithmetic keeps its order, so every output is bitwise the same.
template <int MAXT>
struct KraterGdnSm {
    float qn[MAXT][kStateDim];
    float kn[MAXT][kStateDim];
    float v[MAXT][kStateDim];
    float g[MAXT];
    float b[MAXT];
    float part[2][MAXT][4];
    // At token t, the barrier for its K product also retires the previous
    // token's K product. Its storage is now free for the current output.
    float red[MAXT + 1][4][kStateDim];
    float wsum[MAXT][4];
    int is_last;
};

template <int MAXT, int NJ, bool Apu = false>
__global__ __launch_bounds__(512, 1) void krater_gdn_rec_kernel(DecRecArgs a, int T, KraterPrefetch ahead) {
    if ((int) blockIdx.x >= a.h_v) { krater_prefetch_body<512>(ahead, (int) blockIdx.x - a.h_v); return; }
    __shared__ KraterGdnSm<MAXT> sm;

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int rank = tid >> 7;        // 0..3 (4 x 32 columns = 128)
    const int rg = (tid >> 5) & 3;    // 0..3 (4 x 32 state rows = 128)
    const int lane = tid & 31;        // 0..31
    const int col = (rank << 5) + lane;
    const int HK = Apu ? 16 : a.h_k, HV = Apu ? 32 : a.h_v;
    const int qh = head % HK;
    const int vr = HV / HK;
    const int qk = kStateDim * HK;
    const int C = Apu ? 8192 : a.C;
    const int value_dim = kStateDim * HV;
    const bool own_qk = head < HK;
    const bool in_place = MAXT == 1 && a.single_in_place;   // known here, so a wide kernel keeps no row addresses

    float* const state_rw = const_cast<float*>(a.state);
    float* const hist = state_rw + (size_t) kStateDim * HV * kStateDim;

    // 1. Coalesced load of the 32 state rows owned by this thread.
    const size_t row_stride = (size_t) HV * kStateDim;
    float* const base = state_rw + ((size_t) (rg * 32) * HV + head) * kStateDim + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        // The entire state is 2 MiB. Only the registers need it again
        // before this layer ends; keep L2 available for the projections.
        using G = __attribute__((address_space(1))) float*;
        G src = (G) (uintptr_t) (base + r * row_stride);
        s[r] = Apu ? __builtin_nontemporal_load(src) : *src;
    }

    // 2. Alpha / beta projections (1 warp per token, exact ab_pair<NJ> order).
    // On the 890M the upper eight waves do this while the lower eight convolve.
    const int warp_id = (tid >> 5) - (Apu ? 8 : 0);
    if ((unsigned) warp_id < (unsigned) T) {
        const int t = warp_id;
        const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * (NJ * 256));
        const uint4* wa = reinterpret_cast<const uint4*>(a.w_alpha + (size_t) head * (NJ * 256));
        const uint4* wb = reinterpret_cast<const uint4*>(a.w_beta + (size_t) head * (NJ * 256));
        float u = 0.0f, v = 0.0f;
#pragma unroll
        for (int q = 0; q < NJ; ++q) {
            int j = lane + 32 * q;
            // Limit the number of loads in flight without inserting a barrier.
            if constexpr (Apu)
                if (q >= 4) asm("" : "+v"(j) : "v"(u), "v"(v));
            const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
            const uint4 w = wa[j], z = wb[j];
            u = fmaf(__uint_as_float(w.x << 16), xa.x, u);
            u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
            u = fmaf(__uint_as_float(w.y << 16), xa.z, u);
            u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
            u = fmaf(__uint_as_float(w.z << 16), xb.x, u);
            u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
            u = fmaf(__uint_as_float(w.w << 16), xb.z, u);
            u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
            v = fmaf(__uint_as_float(z.x << 16), xa.x, v);
            v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
            v = fmaf(__uint_as_float(z.y << 16), xa.z, v);
            v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
            v = fmaf(__uint_as_float(z.z << 16), xb.x, v);
            v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
            v = fmaf(__uint_as_float(z.w << 16), xb.z, v);
            v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u += __shfl_xor_sync(0xffffffffu, u, off);
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const float be = sigmoid_of(v);
            const float g = u + a.dt[head];
            const float sp = g > 20.0f ? g : log1pf(__expf(g));
            const float al = sp * a.ssm_a[head];
            sm.g[t] = al;
            sm.b[t] = be;
            if (!in_place) {
                if (a.gate != nullptr) a.gate[(size_t) t * a.h_v + head] = al;
                if (a.beta != nullptr) a.beta[(size_t) t * a.h_v + head] = be;
            }
        }
    }

    // 3. Causal conv1d + SiLU computed once per CTA: rank 0 handles q and k, rank 1 handles v.
    float hq[3], hk[3], xq[MAXT], xk[MAXT];
    int cq = 0, ck = 0;
    if (rank == 0) {
        const int d = tid;  // 0..127
        cq = qh * kStateDim + d;
        ck = qk + qh * kStateDim + d;
        float wq[4], wk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wq[j] = a.conv_w[cq * 4 + j];
            wk[j] = a.conv_w[ck * 4 + j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            hq[j] = hist[cq * 3 + j];
            hk[j] = hist[ck * 3 + j];
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yqt = conv_silu_seq<MAXT>(hq, wq, xq, t);
            const float ykt = conv_silu_seq<MAXT>(hk, wk, xk, t);
            sm.qn[t][d] = yqt;
            sm.kn[t][d] = ykt;
            float sq = yqt * yqt, sk = ykt * ykt;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
                sk += __shfl_xor_sync(0xffffffffu, sk, off);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
        }
    } else if (rank == 1) {
        const int d = tid - kStateDim;  // 0..127
        const int cv = 2 * qk + head * kStateDim + d;
        float wv[4], hv[3], xv[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) xv[t] = t < T ? a.qkv[(size_t) t * C + cv] : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yvt = conv_silu_seq<MAXT>(hv, wv, xv, t);
            sm.v[t][d] = yvt;
            if (!in_place && a.h != nullptr) a.h[(size_t) t * C + cv] = yvt;
        }
        if (in_place) {
            hist[cv * 3 + 0] = hv[1];
            hist[cv * 3 + 1] = hv[2];
            hist[cv * 3 + 2] = xv[0];
        }
    }

    __syncthreads();

    // 4. L2 normalize q and k; coordinate in-place key-head conv history update across vr CTAs.
    if (in_place && tid == 0) {
        int last = 1;
        if (vr > 1) {
            last = (atomicAdd(&g_gdn_key_done[qh], 1u) == (unsigned) (vr - 1)) ? 1 : 0;
            if (last) g_gdn_key_done[qh] = 0u;
        }
        sm.is_last = last;
    }
    if (rank == 0) {
        const int d = tid;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            const float yqn = sm.qn[t][d] * rsqrtf(ssq + a.eps);
            const float ykn = sm.kn[t][d] * rsqrtf(ssk + a.eps);
            sm.qn[t][d] = yqn;
            sm.kn[t][d] = ykn;
            if (!in_place && own_qk && a.h != nullptr) {
                a.h[(size_t) t * C + cq] = yqn;
                a.h[(size_t) t * C + ck] = ykn;
            }
        }
    }

    __syncthreads();

    if (in_place && sm.is_last && rank == 0) {
        hist[cq * 3 + 0] = hq[1];
        hist[cq * 3 + 1] = hq[2];
        hist[cq * 3 + 2] = xq[0];
        hist[ck * 3 + 0] = hk[1];
        hist[ck * 3 + 1] = hk[2];
        hist[ck * 3 + 2] = xk[0];
    }

    // 5. the recurrence of every token, one barrier each (the four row groups' k . S sums); norm and store follow at the end
    const float inv_sqrt_d = rsqrtf((float) kStateDim);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        const float be = sm.b[t];
        // k and q of the wave's 32 rows: one load, a lane a row, then a scalar a row (every lane needs the same value)
        const float kl = sm.kn[t][rg * 32 + lane], ql = sm.qn[t][rg * 32 + lane];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv = fmaf(s[r], krater_lane(kl, r), kv);
        sm.red[t + 1][rg][col] = kv;
        __syncthreads();
        const float kv_all = sm.red[t + 1][0][col] + sm.red[t + 1][1][col] + sm.red[t + 1][2][col] + sm.red[t + 1][3][col];
        const float delta = (sm.v[t][col] - g * kv_all) * be;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = fmaf(g, s[r], krater_lane(kl, r) * delta);
            o = fmaf(s[r], krater_lane(ql, r), o);
        }
        sm.red[t][rg][col] = o;
    }
    __syncthreads();
    // gated RMS norm + Q8_1 store: row group rg takes tokens rg and rg + 4
    float oc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < (MAXT + 3) / 4; ++i) {
        const int t = rg + 4 * i;
        if (t >= T) break;
        oc[i] = (sm.red[t][0][col] + sm.red[t][1][col] + sm.red[t][2][col] + sm.red[t][3][col]) * inv_sqrt_d;
        float sq = oc[i] * oc[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) sm.wsum[t][rank] = sq;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < (MAXT + 3) / 4; ++i) {
        const int t = rg + 4 * i;
        if (t >= T) break;
        const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
        const float scale = rsqrtf(ss / (float) kStateDim + a.eps);
        const float zv = a.z[(size_t) t * value_dim + head * kStateDim + col];
        const float act = (a.gate_act == GdnGate::Silu ? zv : 1.0f) * sigmoid_of(zv);
        const float yv = oc[i] * scale * a.gamma[col] * act;
        q8_1_store_fm(yv, reinterpret_cast<Q81Fm*>(a.yq), (size_t) t * (value_dim / 32) + head * 4 + rank, lane);
    }

    // 6. Coalesced in-place state writeback for T == 1.
    if (in_place) {
#pragma unroll
        for (int r = 0; r < 32; ++r) base[r * row_stride] = s[r];
    }
}

bool krater_gdn_on() {
    const char* e = std::getenv("BASALT_KRATER_GDNR");
    return e == nullptr || std::atoi(e) != 0;
}

template <int MAXT>
void launch_nj(const DecRecArgs& a, int T, hipStream_t st) {
    const dim3 grid((unsigned) a.h_v);
    const dim3 block(512);
    if (krater_gdn_on() && (a.n_embd == 2048 || a.n_embd == 2560)) {
        KraterPrefetch ahead;
        ahead.p[0] = (const uint8_t*) a.next_w; ahead.bytes[0] = (uint32_t) a.next_bytes;
        const dim3 wide((unsigned) (a.h_v + krater_prefetch_blocks(ahead)));
        if (a.n_embd == 2048 && a.h_v == 32 && a.h_k == 16 && gpu::is_gfx1150())
            krater_gdn_rec_kernel<MAXT, 8, true><<<wide, block, 0, st>>>(a, T, ahead);
        else if (a.n_embd == 2048) krater_gdn_rec_kernel<MAXT, 8><<<wide, block, 0, st>>>(a, T, ahead);
        else krater_gdn_rec_kernel<MAXT, 10><<<wide, block, 0, st>>>(a, T, ahead);
        return;
    }
    switch (a.n_embd) {
        case 2048: rec_fused_hip_kernel<MAXT, 8><<<grid, block, 0, st>>>(a, T); break;
        case 2560: rec_fused_hip_kernel<MAXT, 10><<<grid, block, 0, st>>>(a, T); break;
        case 3584: rec_fused_hip_kernel<MAXT, 14><<<grid, block, 0, st>>>(a, T); break;
        case 4096: rec_fused_hip_kernel<MAXT, 16><<<grid, block, 0, st>>>(a, T); break;
        default: break;
    }
}

}  // namespace

bool dec_gdn_rec_hip_supported(const DecRecArgs& a, int n_tok) {
    if (n_tok < 1 || n_tok > 8) return false;
    if (a.n_embd != 2048 && a.n_embd != 2560 && a.n_embd != 3584 && a.n_embd != 4096) return false;
    if (a.h_k <= 0 || a.h_k > 64 || a.h_v <= 0 || (a.h_v % a.h_k) != 0) return false;
    if (a.C != (2 * a.h_k + a.h_v) * kStateDim) return false;
    if (a.nk != 0 || a.tree_parent != nullptr || a.state_out != nullptr || a.qkv_out != nullptr) return false;
    if (a.yq == nullptr) return false;
    return true;
}

void dec_gdn_rec_hip(const DecRecArgs& a, int n_tok, void* stream) {
    auto st = static_cast<hipStream_t>(stream);
    if (n_tok == 1) launch_nj<1>(a, 1, st);
    else if (n_tok <= 4) launch_nj<4>(a, n_tok, st);
    else launch_nj<8>(a, n_tok, st);
}

#endif

}  // namespace basalt::kernels
