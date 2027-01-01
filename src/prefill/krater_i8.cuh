// Qwen4 prompt projections on the 890M. Included in i8_gemm.cu.
template<int K, int V>
__global__ void __launch_bounds__(K / V) kr_i8_input_kernel(
    const uint16_t* __restrict__ x, int8_t* __restrict__ codes, float* __restrict__ scales) {
#if defined(BASALT_HIP_GFX11)
    const int t = threadIdx.x;
    const size_t at = (size_t) blockIdx.x * K + t * V;
    float v[V];
    const float amax = krater::row_max<K / V>(krater::read_half(x + at, v));
    const float inv = row_inv(amax);
    if (!t) scales[blockIdx.x] = row_scale(amax);
#pragma unroll
    for (int i = 0; i < V; i += 4) codes4(codes + at + i, v[i], v[i + 1], v[i + 2], v[i + 3], inv);
#endif
}

// The inputs are whole 128-byte strips. A partial M tile duplicates the last
// input row and predicates only the output, keeping bounds tests out of K.
template<int M, bool BF16>
__global__ void __launch_bounds__(M * 2) krater_i8_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ ws,
    const int8_t* __restrict__ x, const float* __restrict__ xs,
    int K, int T, void* __restrict__ dst, int ld, int group) {
#if defined(BASALT_HIP_GFX11)
    constexpr int N = 128, R = 2, D = 8;   // a wave computes 32 tokens x 64 rows
    constexpr int W = M * N / (R * 32), X = W / D, A = M / X, B = N / X;
    static_assert(A > 0 && B > 0 && X * A == M && X * B == N);
    __shared__ v4i32 a[M][D], b[N][D];
    const int tid = threadIdx.x, r = tid / D, c = tid % D;
    const int lane = tid % 16, odd = (tid / 16) % 2, wave = tid / 32;
    const int m = wave / (N / 64) * (R * 16), n = wave % (N / 64) * 64;
    // Keep a small rectangle of activation and weight rows in L2.
    const int count = gridDim.x, other = gridDim.y;
    const int linear = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int first = linear / (group * count) * group;
    const int in_group = min(group, other - first);
    const int block = linear - first * count;
    const int t0 = (first + block % in_group) * M, r0 = block / in_group * N;
    const int8_t* ax[A];
#pragma unroll
    for (int i = 0; i < A; ++i) ax[i] = x + min(t0 + r + i * X, T - 1) * K + c * 16;
    w += (r0 + r) * K + c * 16;
    v4i32 av[A], bv[B];
    const auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < A; ++i) av[i] = *reinterpret_cast<const v4i32*>(ax[i] + k);
#pragma unroll
        for (int i = 0; i < B; ++i) bv[i] = *reinterpret_cast<const v4i32*>(w + i * X * K + k);
    };
    const auto stage = [&] {
        const int col = c ^ (r % D);
#pragma unroll
        for (int i = 0; i < A; ++i) a[r + i * X][col] = av[i];
#pragma unroll
        for (int i = 0; i < B; ++i) b[r + i * X][col] = bv[i];
    };
    v8i32 acc[R][4] = {};
    load(0);
#pragma unroll 1
    for (int k = 0; k < K; k += D * 16) {
        stage();
        lds_barrier_gfx11();
        if (k + D * 16 < K) load(k + D * 16);
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const int col = i ^ (lane % D);
            v4i32 a0[R];
#pragma unroll
            for (int p = 0; p < R; ++p) a0[p] = a[m + p * 16 + lane][col];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const v4i32 v = b[n + lane + j * 16][col];
#pragma unroll
                for (int p = 0; p < R; ++p)
                    acc[p][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[p], true, v, acc[p][j], false);
            }
        }
        lds_barrier_gfx11();
    }
    float sw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sw[j] = ws[r0 + n + lane + j * 16];
#pragma unroll
    for (int i = 0; i < R * 8; ++i) {
        const int t = t0 + m + 2 * i + odd;
        if (t >= T) continue;
        const float sx = xs[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = t * ld + r0 + n + lane + j * 16;
            const float v = (float) acc[i / 8][j][i % 8] * sx * sw[j];
            if constexpr (BF16) static_cast<uint16_t*>(dst)[at] = basalt::kernels::bf16_from_f32(v);
            else static_cast<float*>(dst)[at] = v;
        }
    }
#endif
}

bool krater_i8(const Segment& seg, const float* ws, const int8_t* a, const float* as, int64_t K, int64_t T,
               Epilogue epi, void* stream) {
    static const bool on = [] { const char* e = std::getenv("BASALT_KRATER_I8"); return !e || std::atoi(e) != 0; }();
    if (!on || epi == Epilogue::Add || seg.rows % 128 || K % 128 || K <= 0 ||
        K > 8192 || T > 65536 || seg.rows > 16384 || seg.ld_dst > 16384 ||
        (((uintptr_t) a | (uintptr_t) seg.w) & 15u) || !gpu::is_gfx1150()) return false;
    // Keep split-K for the small reads. With wider output projections the
    // 64-token tile lets more groups run concurrently on the eight WGPs.
    const bool wide = K == 2048 && seg.rows >= 4096;
    if (T <= (K == 4096 && seg.rows == 2048 ? 64 : wide && seg.rows >= 8192 ? 80 : 128)) return false;
    const auto go = [&]<int M, bool BF16>() {
        const dim3 grid((unsigned) (seg.rows / 128), (unsigned) ((T + M - 1) / M));
        krater_i8_kernel<M, BF16><<<grid, M * 2, 0, (cudaStream_t) stream>>>(
            (const int8_t*) seg.w, ws, a, as, (int) K, (int) T,
            seg.dst, (int) seg.ld_dst, K >= 4096 ? 2 : 4);
    };
    if (epi == Epilogue::StoreBF16) {
        if (wide && T > 512) go.template operator()<64, true>();
        else go.template operator()<128, true>();
    } else go.template operator()<128, false>();
    return true;
}
