// Check the prompt HC packer against the device conversion used by the plain
// kernel. CPU conversion differs for some extremely small values on gfx1150.
#include "prefill/krater_fp8.cuh"

#include <cstdio>
#include <cstring>

namespace {
__global__ void compare(unsigned base, unsigned shift, unsigned count, unsigned* error) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const unsigned bits = base + (i << shift);
        const float2 pair = make_float2(__uint_as_float(bits), __uint_as_float(bits + 1));
        const unsigned expected = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        const unsigned got = basalt::prefill::krater::hc_code(pair.x) |
                             (basalt::prefill::krater::hc_code(pair.y) << 8);
        if (got != expected && atomicCAS(error, 0u, 1u) == 0) {
            error[1] = bits;
            error[2] = expected;
            error[3] = got;
        }
    }
}

void check(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "krater_fp8_parity: %s\n", hipGetErrorString(e));
    std::exit(2);
}
}  // namespace

int main(int argc, char** argv) {
    if (!basalt::gpu::is_gfx1150()) return 77;
    const bool exhaustive = argc == 2 && std::strcmp(argv[1], "--exhaustive") == 0;
    unsigned* device = nullptr;
    unsigned error[4] = {};
    check(hipMalloc(&device, sizeof(error)));
    check(hipMemset(device, 0, sizeof(error)));
    if (exhaustive) {
        // Walk all FP32 bit patterns in launches short enough for WDDM.
        for (unsigned i = 0; i < 64; ++i) {
            compare<<<2048, 256>>>(i << 26, 1, 1u << 25, device);
            check(hipDeviceSynchronize());
        }
    } else {
        // Every sign/exponent, including infinities and the tiny values that
        // shift the mantissa by >= 64, and both sides of rounding boundaries.
        compare<<<1024, 256>>>(0, 12, 1u << 20, device);
        compare<<<1024, 256>>>(~0u, 12, 1u << 20, device);
    }
    check(hipMemcpy(error, device, sizeof(error), hipMemcpyDeviceToHost));
    check(hipFree(device));
    if (error[0]) {
        std::fprintf(stderr, "FP8 pair at 0x%08x: HIP 0x%04x, HC 0x%04x\n", error[1], error[2], error[3]);
        return 1;
    }
    std::puts("HC packer matches the HIP E4M3 pair converter");
    return 0;
}
