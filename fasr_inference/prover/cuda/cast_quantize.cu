#include <cuda_runtime.h>
#include <cstdint>

#include "quantize_core.cuh"

// One thread per element. Packs (sign, exp_field, mant_field) into the format's
// bit layout: bits = (sign << sign_shift) | (exp << exp_shift) | mant, with the
// mantissa at bit 0. On +ZERO the sign is dropped (bits = 0), matching the CPU
// `T::ZERO` (whose to_bits is 0).
static __global__ void cast_quantize_kernel(const unsigned char* __restrict__ sign,
                                            const unsigned long long* __restrict__ magnitude,
                                            const int* __restrict__ exp2,
                                            unsigned int* __restrict__ out_bits, int n, QParams p,
                                            unsigned sign_shift, unsigned exp_shift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned exp_f = 0, mant_f = 0;
    bool is_zero = quantize_fields(magnitude[i], exp2[i], p, exp_f, mant_f);
    unsigned int bits;
    if (is_zero) {
        bits = 0u;
    } else {
        bits = ((unsigned int)(sign[i] & 1u) << sign_shift) | (exp_f << exp_shift) | mant_f;
    }
    out_bits[i] = bits;
}

extern "C" int zkml_cast_quantize_host(const unsigned char* sign, const unsigned long long* magnitude,
                                       const int* exp2, unsigned int* out_bits, int n, int format) {
    if (n <= 0) return 0;

    QParams p;
    unsigned sign_shift, exp_shift;
    switch (format) {
        case 0: // FP8 (E4M3-like): bias 7, 3 mantissa bits, subnormals, no FTZ.
            p = QParams{7, 3, 15, 7, 15ULL, 5, 1, 0, 0, 0};
            sign_shift = 7;
            exp_shift = 3;
            break;
        case 1: // BF16: bias 127, 7 mantissa bits, no subnormals, FTZ at 2^-14.
            p = QParams{127, 7, 254, 127, 255ULL, 120, 0, 1, -14, 0};
            sign_shift = 15;
            exp_shift = 7;
            break;
        case 2: // FP16 (E5M10): bias 15, 10 mantissa bits, subnormals, no FTZ.
            p = QParams{15, 10, 30, 1023, 2047ULL, 5, 1, 0, 0, 0};
            sign_shift = 15;
            exp_shift = 10;
            break;
        case 3: // FP8 OCP E4M3 (v3): max 448 = 14 x 2^5, ties to even.
            p = QParams{7, 3, 15, 6, 14ULL, 5, 1, 0, 0, 1};
            sign_shift = 7;
            exp_shift = 3;
            break;
        default:
            return -2;
    }

    unsigned char* dSign = nullptr;
    unsigned long long* dMag = nullptr;
    int* dExp = nullptr;
    unsigned int* dOut = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dSign) cudaFree(dSign);
        if (dMag) cudaFree(dMag);
        if (dExp) cudaFree(dExp);
        if (dOut) cudaFree(dOut);
        return (int)rc;
    };

    if ((e = cudaMalloc(&dSign, (size_t)n * sizeof(unsigned char))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dMag, (size_t)n * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dExp, (size_t)n * sizeof(int))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dOut, (size_t)n * sizeof(unsigned int))) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(dSign, sign, (size_t)n * sizeof(unsigned char), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(dMag, magnitude, (size_t)n * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(dExp, exp2, (size_t)n * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);

    int block = 256;
    int grid = (n + block - 1) / block;
    cast_quantize_kernel<<<grid, block>>>(dSign, dMag, dExp, dOut, n, p, sign_shift, exp_shift);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(out_bits, dOut, (size_t)n * sizeof(unsigned int), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}
