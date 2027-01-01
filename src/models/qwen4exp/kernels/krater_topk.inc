// Qwen4 index selection on the Radeon 890M. One wave reads `per` consecutive
// groups of 32 scores, with each lane holding one key from each group.
struct KrTop {
    // At longer contexts, replicate bins across all 32 banks. Adjacent
    // lanes updating the same digit then access different banks.
    int bins[32][257];
    int folded[256];
    int digit, above;
    int scan[33];
};
template<int PER>
__device__ __forceinline__ void kr_pick(const float* sc, int nkv, int width, int* out, KrTop& s) {
    constexpr int Copies = PER == 4 ? 8 : 32;
    static_assert(TK_T == 1024 && TK_PER == 33 && R == 4);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nb = (nkv + R - 1) / R, per = (nb + TK_T - 1) / TK_T;
    const int b0 = warp * per * 32 + lane;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = b0 + 32 * j;
        key[j] = order_key(sc[min(b, nb - 1)]);
    }
    uint32_t prefix = 0, mask = 0;
    int above = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < Copies * 256; i += TK_T) s.bins[i >> 8][i & 255] = 0;
        gpu::lds_barrier();
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int b = b0 + j * 32;
            if (j < per && b < nb && (key[j] & mask) == prefix) {
                const int w = min(R, nkv - R * b);
                atomicAdd(&s.bins[lane % Copies][(key[j] >> shift) & 255], w);
            }
        }
        gpu::lds_barrier();
        if (t < 256) {
            int v = 0;
#pragma unroll
            for (int i = 0; i < Copies; ++i) v += s.bins[i][t];
            s.folded[t] = v;
        }
        gpu::lds_barrier();
        if (warp == 0) choose_topk_digit(s.folded, width, above, s.digit, s.above);
        gpu::lds_barrier();
        above = s.above;
        mask |= 255u << shift;
        prefix |= (uint32_t) s.digit << shift;
    }
    // Transpose the comparisons. Each lane now has a bit per consecutive
    // block, with lane 31 taking the extra group for a 33-group wave.
    constexpr int L = PER == 33 ? 32 : PER, G = 32 / L;
    uint32_t gt = 0, eq = 0, gt2 = 0, eq2 = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool ok = j < per && b0 + 32 * j < nb;
        const uint32_t g = __ballot_sync(0xffffffffu, ok && key[j] > prefix);
        const uint32_t e = __ballot_sync(0xffffffffu, ok && key[j] == prefix);
        if (lane / G == j) { gt = g; eq = e; }
        if (j == 32 && lane == 31) { gt2 = g; eq2 = e; }
    }
    if constexpr (L < 32) {
        gt = (gt >> ((lane % G) * L)) & ((1u << L) - 1);
        eq = (eq >> ((lane % G) * L)) & ((1u << L) - 1);
    }
    // Earlier blocks all have four cells, even when the last is partial.
    // Scan both counts together: <= 513 blocks above the threshold, and
    // at most 33 * 1024 ties. Give ties to the lowest indices first.
    int total;
    const int count = ((__popc(gt) + __popc(gt2)) << 16) | (__popc(eq) + __popc(eq2));
    const int prev = block_excl_scan(count, s.scan, total);
    const int budget = width - above;
    const int tied = min(R * (prev & 65535), budget);
    int at = R * (prev >> 16) + tied, left = budget - tied;
    unsigned long long mgt = ((unsigned long long) gt2 << 32) | gt;
    unsigned long long meq = ((unsigned long long) eq2 << 32) | eq;
    const int first = warp * per * 32 + lane * L;
    while (mgt || (left && meq)) {
        const int bit = __ffsll(mgt | (left ? meq : 0)) - 1;
        const int c = (first + bit) * R;
        int n = min(R, nkv - c);
        if ((meq >> bit) & 1) {
            n = min(n, left);
            left -= n;
            meq &= meq - 1;
        } else mgt &= mgt - 1;
#pragma unroll
        for (int i = 0; i < R; ++i) if (i < n) out[at + i] = c + i;
        at += n;
    }
}

__global__ void __launch_bounds__(TK_T) kr_top_kernel(const float* scores, const int32_t* steps, int64_t max_blocks,
                                                       int64_t cap, int32_t* ids) {
    __shared__ KrTop s;
    const int32_t* st = steps + blockIdx.x * kStepCount;
    const int nkv = st[kStepNKv], width = st[kStepWidth];
    int* out = ids + blockIdx.x * cap;
    if (nkv <= width) {
        for (int i = threadIdx.x; i < nkv; i += TK_T) out[i] = i;
        return;
    }
    const float* sc = scores + blockIdx.x * max_blocks;
    if (nkv <= 4 * TK_T * R) kr_pick<4>(sc, nkv, width, out, s);
    else if (nkv <= 8 * TK_T * R) kr_pick<8>(sc, nkv, width, out, s);
    else if (nkv <= 16 * TK_T * R) kr_pick<16>(sc, nkv, width, out, s);
    else kr_pick<33>(sc, nkv, width, out, s);
}
