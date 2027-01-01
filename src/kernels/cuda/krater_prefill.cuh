// Krater (RX 7900 XTX): the NVFP4 experts of a short prompt read (some 64 to 1,000 tokens), every expert of the layer in one
// launch a stage.  An expert has a few to some tens of rows there: too few for the 64-row tiles of moe_fp4.cu, and
// native_expert_grouped reads and decodes its weights again for every six.  Here a wave decodes its two rows once and takes
// all of the expert's tokens past them, two at a time.
//   kr_pre_gu_kernel    a wave has gate row r and up row r and writes h = silu(gate) * up
//   (quantize_q8_1_rows)
//   kr_pre_down_kernel  a wave has 4 x 2 down rows, eight lanes each
// The products are kr_row's (krater_moe.cuh): the integer dot of a 16-value run times both scales, summed over a row in FP32.
// Included by iq_kernels.cu after krater_moe.cuh.
#if defined(BASALT_BACKEND_HIP)
namespace {
struct KrRowW { int v[4][4]; float d[4]; };   // a lane's four 16-value runs of one row, in the activations' order, and their scales

template<int STEP>
__device__ __forceinline__ void kr_pre_load(const uint8_t* row, int t, KrRowW& w) {
#if defined(BASALT_HIP_GFX11)
    using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    const int iqs = t & 3;
    const block_nvfp4* base = (const block_nvfp4*) row + (t >> 2);
    v2u32_a4 q[4];
    uint32_t d[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __builtin_nontemporal_load(reinterpret_cast<const v2u32_a4*>(base[STEP * i].qs + 8 * iqs));
        d[i] = iqs == 0 ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(base[STEP * i].d)) : 0u;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int2 v0 = get_int_from_table_16((int) q[i][0], kvalues_fp4), v1 = get_int_from_table_16((int) q[i][1], kvalues_fp4);
        w.v[i][0] = v0.x; w.v[i][2] = v0.y; w.v[i][1] = v1.x; w.v[i][3] = v1.y;
        w.d[i] = nvfp4_scale_dev((kr_quad0(d[i]) >> (8 * iqs)) & 0xFFu);
    }
#endif
}
// s[c][r] = the lane's part of activation x[c] . row w[r]
template<int STEP, int N>
__device__ __forceinline__ void kr_pre_dot(const KrRowW (&w)[2], const uint8_t* const (&x)[N], int t, float (&s)[N][2]) {
#if defined(BASALT_HIP_GFX11)
    using v4u32_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const uint32_t o0 = (uint32_t) ((t >> 2) * 2 + ((t & 3) >> 1)) * 36u, half = 4u + 16u * (t & 1);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        v4u32_a4 u[4];
        float f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t o = o0 + (uint32_t) (STEP * i * 2 * 36);
            u[i] = *reinterpret_cast<const v4u32_a4*>(x[c] + (o + half));
            f[i] = __low2float(*reinterpret_cast<const half2*>(x[c] + o));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float n = (float) DP4A(w[r].v[i][3], (int) u[i][3], DP4A(w[r].v[i][2], (int) u[i][2],
                                        DP4A(w[r].v[i][1], (int) u[i][1], DP4A(w[r].v[i][0], (int) u[i][0], 0))));
                a = i == 0 ? (f[i] * w[r].d[i]) * n : fmaf(f[i] * w[r].d[i], n, a);
            }
            s[c][r] = a;
        }
    }
#endif
}
// The sums of W lanes: lane 0 (of each W) gets s[0][0], 1 s[0][1], 2 s[1][0], 3 s[1][1] - the xor tree of every one of them,
// the steps shared once two of them fit in neighbouring lanes.
template<int W, int N>
__device__ __forceinline__ float kr_pre_sum(float (&s)[N][2], int lane) {
    float v[N];
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const float a = s[c][0] + __shfl_xor_sync(0xffffffffu, s[c][0], 1), b = s[c][1] + __shfl_xor_sync(0xffffffffu, s[c][1], 1);
        v[c] = (lane & 1) ? b : a;
        v[c] += __shfl_xor_sync(0xffffffffu, v[c], 2);
    }
    float z = v[0];
    if constexpr (N == 2) z = (lane & 2) ? v[1] : v[0];
#pragma unroll
    for (int o = 4; o < W; o <<= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    return z;
}

__global__ void __launch_bounds__(256) kr_pre_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ h) {
    const int g = blockIdx.y, lane = threadIdx.x & 31, r = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int e0 = grp_start[g], e1 = grp_start[g + 1], xb = (int) (L.n_embd / 32);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    KrRowW w[2];
    kr_pre_load<8>(blob + (size_t) r * L.gu_row, lane, w[0]);
    kr_pre_load<8>(blob + L.up_off + (size_t) r * L.gu_row, lane, w[1]);
    const float sg = expert_out_scale<40>(grp_ptr[g], L, 0), su = expert_out_scale<40>(grp_ptr[g], L, 1);
    const auto run = [&]<int N>(int e) {
        const uint8_t* x[N];
#pragma unroll
        for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (xq + kr_uniform(ent_tok[e + c]) * xb);
        float s[N][2];
        kr_pre_dot<8, N>(w, x, lane, s);
        const float z = kr_pre_sum<32, N>(s, lane) * ((lane & 1) ? su : sg);
        const float up = __shfl_xor_sync(0xffffffffu, z, 1);
        if (lane == 0 || (N == 2 && lane == 2)) h[(size_t) (e + (lane >> 1)) * L.n_ff + r] = (z / (1.0f + __expf(-z))) * up;
    };
    int e = e0;
    for (; e + 1 < e1; e += 2) run.template operator()<2>(e);
    if (e < e1) run.template operator()<1>(e);
}

__global__ void __launch_bounds__(256) kr_pre_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y, lane = threadIdx.x & 31, t = lane & 7;
    const int r = ((int) blockIdx.x * 32 + (threadIdx.x >> 3)) * 2;   // rows r, r + 1
    const int e0 = grp_start[g], e1 = grp_start[g + 1], hb = (int) (L.n_ff / 32);
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    KrRowW w[2];
    kr_pre_load<2>(wr, t, w[0]);
    kr_pre_load<2>(wr + L.d_row, t, w[1]);
    const float sc = expert_out_scale<40>(grp_ptr[g], L, 2);
    const auto run = [&]<int N>(int e) {
        const uint8_t* x[N];
#pragma unroll
        for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (hq + (size_t) (kr_uniform(e) + c) * hb);
        float s[N][2];
        kr_pre_dot<2, N>(w, x, t, s);
        const float z = kr_pre_sum<8, N>(s, t) * sc;
        if (t < 2 * N) out[(size_t) (e + (t >> 1)) * L.n_embd + r + (t & 1)] = z;
    };
    int e = e0;
    for (; e + 1 < e1; e += 2) run.template operator()<2>(e);
    if (e < e1) run.template operator()<1>(e);
}

#if defined(BASALT_HIP_GFX11)
// Four 4-bit lookups in parallel. The last permute selects the signed
// or unsigned table result for each byte from the nibble's sign bit.
__device__ __forceinline__ uint32_t kr_signed_codes(uint32_t n) {
    const uint32_t idx = n & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, idx);
    const uint32_t neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, idx);
    return __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((n >> 1) & 0x04040404u));
}

template<int Step>
__device__ __forceinline__ KrRowW kr_load_q4(const uint8_t* row, int t) {
    KrRowW w{};
    using U2 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    using G2 = const __attribute__((address_space(1))) U2*;
    using G1 = const __attribute__((address_space(1))) uint32_t*;
    const int iq = t % 4;
    U2 q[4];
    uint32_t d[4]{};
    const uintptr_t p = (uintptr_t) row + t / 4 * 36;
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = __builtin_nontemporal_load((G2) (p + i * Step * 36 + 4 + iq * 8));
    if (iq == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = __builtin_nontemporal_load((G1) (p + i * Step * 36));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w.v[i][0] = kr_signed_codes(q[i][0]);
        w.v[i][1] = kr_signed_codes(q[i][1]);
        w.v[i][2] = kr_signed_codes(q[i][0] >> 4);
        w.v[i][3] = kr_signed_codes(q[i][1] >> 4);
        w.d[i] = kr_fp4_scale(kr_quad0(d[i]) >> (8 * iq));
    }
    return w;
}
#endif

// 890M: four weight rows per wave (two gate/up pairs, or four down
// rows per eight lanes). Keep them in registers across the entire expert.
// Each pair of activations is fetched once for all four weight rows.
template<bool Gate>
__global__ void __launch_bounds__(256) kr_pre_tile_kernel(const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok,
        const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ out) {
#if defined(BASALT_HIP_GFX11)
    using U4 = int __attribute__((ext_vector_type(4), aligned(4)));
    constexpr int R = 4, U = 2, NT = 256;
    constexpr int W = Gate ? 32 : 8, K = W * 64, N = Gate ? 512 : 2048;
    constexpr int RR = Gate ? R / 2 : R;
    const int g = blockIdx.y, tid = threadIdx.x, t = tid % W;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int r0 = ((int) blockIdx.x * (NT / W) + tid / W) * RR;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    KrRowW w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int wr = Gate ? (r0 + r / 2) * 1152 + (r % 2) * (int) L.up_off : (int) L.down_off + (r0 + r) * 288;
        w[r] = kr_load_q4<W / 4>(blob + wr, t);
    }
    const float sc = Gate ? kr_out_scale(grp_ptr[g], L, t & 1) : kr_out_scale(grp_ptr[g], L, 2);
    for (int e = e0; e < e1; e += U) {
        const block_q8_1* x[U];
#pragma unroll
        for (int c = 0; c < U; ++c) {
            const int a = min(e + c, e1 - 1);
            x[c] = xq + (Gate ? kr_uniform(ent_tok[a]) : kr_uniform(a)) * (K / 32);
        }
        float s[U][R];
#pragma unroll
        for (int c = 0; c < U; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ix = i * W + t;
                const block_q8_1* p = x[c] + ix / 2;
                const U4 u = *reinterpret_cast<const U4*>(p->qs + t % 2 * 16);
                const float f = __low2float(p->ds);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int* v = w[r].v[i];
                    const float n = (float) DP4A(v[3], u[3], DP4A(v[2], u[2], DP4A(v[1], u[1], DP4A(v[0], u[0], 0))));
                    const float a = f * w[r].d[i];
                    s[c][r] = i == 0 ? a * n : fmaf(a, n, s[c][r]);
                }
            }
        }
        // After each butterfly step, adjacent lanes own different rows.
        // Preserve the original low-to-high shuffle order of kr_pre_sum.
        float a[U * R];
#pragma unroll
        for (int i = 0; i < U * R; ++i) a[i] = s[i / R][i % R];
#pragma unroll
        for (int b = 1; b < W; b *= 2) {
            constexpr int Q = U * R;
#pragma unroll
            for (int i = 0; i < Q; ++i)
                if (i * b < Q) a[i] += __shfl_xor_sync(0xffffffffu, a[i], b);
            if (b < Q) {
#pragma unroll
                for (int i = 0; i < Q / 2; ++i)
                    if (i * b * 2 < Q) a[i] = (t & b) ? a[2 * i + 1] : a[2 * i];
            }
        }
        const float z = a[0] * sc;
        const int row = e + t / R;
        if constexpr (Gate) {
            const float up = __shfl_xor_sync(0xffffffffu, z, 1);
            if (t % 2 == 0 && t < U * R && row < e1)
                out[row * N + r0 + (t % R) / 2] = (z / (1.0f + __expf(-z))) * up;
        } else if (t < U * R && row < e1) out[row * N + r0 + t % R] = z;
    }
#endif
}
}  // namespace
#endif

bool krater_prefill_ok([[maybe_unused]] const NativeExpertLayout& L) {
#if defined(BASALT_BACKEND_HIP)
    return kr_gfx11() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40 && L.n_embd == 2048 && L.n_ff == 512 &&
           L.relu2_cap <= 0.0f && !L.gelu && L.gate_softcap <= 0.0f && L.up_softcap <= 0.0f && L.swiglu_limit <= 0.0f;
#else
    return false;
#endif
}

void krater_prefill_experts([[maybe_unused]] const NativeExpertLayout& L, [[maybe_unused]] const unsigned long long* grp_ptr,
                            [[maybe_unused]] const int32_t* grp_start, [[maybe_unused]] int n_groups, [[maybe_unused]] const int32_t* ent_tok,
                            [[maybe_unused]] int64_t row0, [[maybe_unused]] int64_t rows, [[maybe_unused]] int64_t cap_entries,
                            [[maybe_unused]] const void* x_q8_1, [[maybe_unused]] void* scratch, [[maybe_unused]] float* out,
                            [[maybe_unused]] void* stream) {
#if defined(BASALT_BACKEND_HIP)
    if (n_groups <= 0 || rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    float* h = (float*) scratch;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + (((size_t) cap_entries * L.n_ff * 4 + 255) & ~(size_t) 255));
    static const bool enabled = [] { const char* e = std::getenv("BASALT_KRATER_QEX"); return !e || std::atoi(e) != 0; }();
    // Below eight routed entries per expert the smaller kernels keep
    // more waves in flight than the four-row tile.
    const bool tile = enabled && rows >= 8LL * n_groups && L.gu_row == 1152 && L.d_row == 288 && gpu::is_gfx1150();
    if (tile)
        kr_pre_tile_kernel<true><<<dim3(32, (unsigned) n_groups), 256, 0, s>>>(grp_ptr, grp_start, ent_tok, (const block_q8_1*) x_q8_1, L, h);
    else
        kr_pre_gu_kernel<<<dim3((unsigned) (L.n_ff / 8), (unsigned) n_groups), 256, 0, s>>>(grp_ptr, grp_start, ent_tok, (const block_q8_1*) x_q8_1, L, h);
    check("krater_prefill/gu");
    quantize_q8_1_rows(h + row0 * L.n_ff, rows, L.n_ff, hq + row0 * (L.n_ff / 32), stream);
    if (tile)
        kr_pre_tile_kernel<false><<<dim3(16, (unsigned) n_groups), 256, 0, s>>>(grp_ptr, grp_start, ent_tok, hq, L, out);
    else
        kr_pre_down_kernel<<<dim3((unsigned) (L.n_embd / 64), (unsigned) n_groups), 256, 0, s>>>(grp_ptr, grp_start, hq, L, out);
    check("krater_prefill/down");
#endif
}
