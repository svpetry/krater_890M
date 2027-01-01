// Q8 sparse prompt attention on gfx1150. One workgroup handles eight queries
// for one KV head. Waves 0..3 retain the queries; waves 4..7 retain the
// accumulators and consume the preceding stage's probabilities.
__global__ void __launch_bounds__(256) kr_union_kernel(
    const uint16_t* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles,
    int n_q, int n_kv, const uint16_t* __restrict__ qfull, uint16_t* __restrict__ o16, RowQ rq) {
#if defined(BASALT_HIP_GFX11)
    using F2 = _Float16 __attribute__((ext_vector_type(2)));
    using F16 = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    constexpr int N = 32, D = 256;
    constexpr float scale = 1.4426950408889634f / 16.0f;
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, wave = t / 32 % 4;
    const bool key = t < 128;
    const int l = lane % 16, odd = lane / 16;
    const int local = wave * 2 + l / 8, qi = group * 8 + local;
    const int h = head * 8 + l % 8;
    const int stride = n_kv * 8 * D;
    const size_t addr = (size_t) (qi < n_q ? qi : 0) * stride + h * D;
    const int stages = (count + 7) / 8;
    __shared__ __align__(32) uint16_t kv[2 * N * D];
    auto* K = kv;
    auto* V = kv + N * D;
    __shared__ uint32_t mask[8];
    struct Prob {
        F16 x[2][4][16];
        float alpha[4][16];
    };
    __shared__ Prob s[2];
    __shared__ float den[4][16];
    Acc v[16] = {};
    if (key) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            F16 a;
#pragma unroll
            for (int j = 0; j < 16; ++j) a[j] = (_Float16) bf_lo(q[addr + k * 16 + j]);
            v[k] = __builtin_bit_cast(Acc, a);
        }
    }

    uint32_t codes[16];
    uint32_t scales[8];
    unsigned membership[2];
    auto load = [&](int stage) {
#pragma unroll
        for (int pg = 0; pg < 2; ++pg) {
            const UnionBlock b = tile.blocks[stage * 8 + wave * 2 + pg];
            const int page = b.id;
            const int base = (max(0, page) * n_kv + head) * 4;
            membership[pg] = b.membership;
            const uint16_t* sp = (key ? p.k_scale : p.v_scale) + base * 4;
            // Mask both codes and scales. A zero scale with a nonzero signed
            // code can still change a WMMA accumulator's last bit.
            if (key) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int row = 2 * j + odd, i = 2 * pg + j;
                    const bool ok = page >= 0 && ((b.membership >> (8 * row)) & 255);
                    uint4 a = *reinterpret_cast<const uint4*>(p.k_q + (size_t) (base + row) * D + l * 16);
                    if (!ok) a = make_uint4(0, 0, 0, 0);
                    codes[4 * i] = a.x; codes[4 * i + 1] = a.y; codes[4 * i + 2] = a.z; codes[4 * i + 3] = a.w;
                    const uint16_t z = sp[row * 4 + l / 4];
                    scales[i * 2 + 1] = ok ? z : 0;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = pg * 4 + j;
                    const bool ok = page >= 0 && ((b.membership >> (8 * j)) & 255);
                    uint2 a = *reinterpret_cast<const uint2*>(p.v_q + (size_t) (base + j) * D + lane * 8);
                    if (!ok) a = make_uint2(0, 0);
                    codes[2 * i] = a.x; codes[2 * i + 1] = a.y;
                    const uint16_t z = sp[j * 4 + lane / 8];
                    scales[i] = ok ? z : 0;
                }
            }
        }
    };
    auto sc = [](uint16_t raw) {
        return __builtin_bit_cast(_Float16, (uint16_t) ((raw & 0x7c00) == 0x7c00 ? 0 : raw));
    };
    auto expand = [&]() {
        if (key) {
            if (!lane) {
                mask[wave * 2] = membership[0];
                mask[wave * 2 + 1] = membership[1];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = wave * 8 + i * 2 + odd;
                const auto f = sc(scales[i * 2 + 1]);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t u[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t w = codes[i * 4 + j * 2 + k / 2];
                        const uint32_t bits = __builtin_amdgcn_perm(0u, w, k & 1 ? 0x0c030c02u : 0x0c010c00u) ^ 0x64806480u;
                        const F2 x = __builtin_bit_cast(F2, bits) - (_Float16) 1152;
                        u[k] = __builtin_bit_cast(uint32_t, x * f);
                    }
                    *reinterpret_cast<uint4*>(K + r * D + swz(r, l * 16 + j * 8)) = __builtin_bit_cast(uint4, u);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t u[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a = codes[4 * i + j], b = codes[4 * i + 2 + j];
                    const F2 f = {sc(scales[2 * i]), sc(scales[2 * i + 1])};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t bits = __builtin_amdgcn_perm(b, a, 0x0c040c00u + k * 0x00010001u) ^ 0x64806480u;
                        u[k][i] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(F2, bits) - (_Float16) 1152) * f);
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    *reinterpret_cast<uint4*>(V + kr_v_offset(lane * 8 + j * 4 + k, wave * 8)) = __builtin_bit_cast(uint4, u[k]);
            }
        }
    };
    float mx = -INFINITY, sum = 0.0f;
    // Alternate probability buffers so the key waves can produce stage i
    // while the value waves consume stage i - 1. Drain the last stage too.
#pragma unroll 1
    for (int i = 0; i <= stages; ++i) {
        const int it = key ? i : i - 1;
        const bool active = it >= 0 && it < stages;
        if (active) {
            load(it);
            expand();
        }
        gpu::lds_barrier();
        if (active && key) {
            Prob& out = s[i % 2];
            const bool mine = __any_sync(0xffffffffu, lane < 8 && (mask[lane & 7] & (0x03030303u << (wave * 2))));
            float alpha = -1.0f;
            if (mine) {
                Acc score[2] = {};
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const F16 x = __builtin_bit_cast(F16, v[k]);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int r = 16 * n + l;
                        const uint4 a = *reinterpret_cast<const uint4*>(K + r * D + swz(r, k * 16));
                        const uint4 b = *reinterpret_cast<const uint4*>(K + r * D + swz(r, k * 16 + 8));
                        const uint4 pair[2] = {a, b};
                        score[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(F16, pair), x, score[n]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                float m = -INFINITY;
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int r = n * 16 + j * 2 + odd;
                        if (!(mask[r / 4] & (1u << (8 * (r % 4) + local)))) score[n][j] = -INFINITY;
                        m = fmaxf(m, score[n][j]);
                    }
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
                const float prev = mx;
                mx = fmaxf(mx, m);
                const float smx = mx == -INFINITY ? 0.0f : mx * scale;
                alpha = ex2(__fmaf_rn(prev, scale, -smx));
                float ts = 0.0f;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint16_t ph[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float pr = ex2(__fmaf_rn(score[n][j], scale, -smx));
                        ts += pr;
                        ph[j] = __half_as_ushort(__float2half_rn(pr));
                    }
                    uint32_t pp[4], a[8];
                    __builtin_memcpy(pp, ph, 16);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t z = __shfl_xor_sync(0xffffffffu, pp[j], 16);
                        a[2 * j] = __builtin_amdgcn_perm(z, pp[j], 0x05040100u);
                        a[2 * j + 1] = __builtin_amdgcn_perm(z, pp[j], 0x07060302u);
                    }
                    if (!odd) out.x[n][wave][l] = __builtin_bit_cast(F16, a);
                }
                sum = __fmaf_rn(sum, alpha, ts);
            }
            if (!odd) out.alpha[wave][l] = alpha;
        }
        if (active && !key) {
            const Prob& in = s[(i - 1) & 1];
            const float alpha = in.alpha[wave][l];
            if (alpha >= 0.0f) {
                F16 a[2] = {in.x[0][wave][l], in.x[1][wave][l]};
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    v[n] *= alpha;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int d = n * 16 + l;
                        const uint4 x0 = *reinterpret_cast<const uint4*>(V + kr_v_offset(d, k * 16));
                        const uint4 x1 = *reinterpret_cast<const uint4*>(V + kr_v_offset(d, k * 16 + 8));
                        const uint4 pair[2] = {x0, x1};
                        v[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(F16, pair), a[k], v[n]);
                    }
                }
            }
        }
        gpu::lds_barrier();
    }
    if (key) {
        const float total = sum + __shfl_xor_sync(0xffffffffu, sum, 16);
        if (!odd) den[wave][l] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    // Transpose the output fragments to give both halves of the workgroup
    // contiguous vectors of gates and stores. Reuse the now-dead K and V.
    const int z = t / 32, at_q = group * 8 + z;
    const int rh = z * 8 + lane / 4;
    const bool work = at_q < n_q && ((tile.live >> z) & 1);
    auto index = [](int r, int n) { return r * 8 + (n ^ ((r & 1) * 4 + ((r / 2) & 3))); };
    auto* frag = reinterpret_cast<uint4*>(kv);
    float pmax = 0;
    const size_t base = (size_t) at_q * stride + (head * 8 + lane / 4) * D;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) gpu::lds_barrier();
        if (!key) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint4 a[2];
                __builtin_memcpy(a, &v[pass * 8 + n], 32);
                const int ix = index(16 * wave + l, n) + odd * 512;
                frag[ix] = a[0];
                frag[ix + 1024] = a[1];
            }
        }
        gpu::lds_barrier();
        if (work) {
            const float inv = den[z / 2][rh % 16];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col = n * 4 + lane % 4;
                const int d0 = pass * 128 + col * 16;
                const int r = index(rh, col);
                const uint4 a[] = {frag[r], frag[r + 512], frag[r + 1024], frag[r + 1536]};
                float vals[16];
                __builtin_memcpy(vals, a, 64);
                uint16_t out[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float gate = bf_lo(qfull[2 * base + D + d0 + i]);
                    const float x = vals[(i / 8) * 8 + i % 2 * 4 + i / 2 % 4] * inv;
                    const __half y = __float2half_rn(x * (1.0f / (1.0f + expf(-gate))));
                    pmax = fmaxf(pmax, fabsf(__half2float(y)));
                    out[i] = __half_as_ushort(y);
                }
                uint4 u[2];
                __builtin_memcpy(u, out, 32);
                auto* dst = reinterpret_cast<uint4*>(o16 + base + d0);
                dst[0] = u[0]; dst[1] = u[1];
            }
        }
    }
    if (rq.codes) {
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (!lane && at_q < n_q) rq.pamax[(size_t) at_q * n_kv + head] = pmax;
    }
    if (!rq.codes || !rowq_last(rq, group * UQ, n_kv)) return;
    const int at = group * UQ + t / 32;
    if (at < n_q) rowq_emit(rq, o16, at, n_kv, lane, 32);
#endif
}
