#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

// 2^-1 mod p = (p+1)/2 = 2^63 - 2^31 + 1. The base for negative exponents so
// gl_pow2 matches crate::wide::pow2's inverse-of-two table entry exactly.
#define GL_INV2 0x7FFFFFFF80000001ULL

// 2^e in Goldilocks (canonical residue), e signed. Exp-by-squaring over the base
// (2 for e>=0, 2^-1 for e<0). Bit-identical to crate::wide::pow2::<Goldilocks>(e):
// both compute the canonical 2^e mod p by exact modular arithmetic.
__device__ __forceinline__ uint64_t gl_pow2(long long e) {
    uint64_t base = (e >= 0) ? 2ULL : GL_INV2;
    unsigned long long ex = (e >= 0) ? (unsigned long long)e : (unsigned long long)(-e);
    uint64_t r = 1ULL, b = base;
    while (ex) {
        if (ex & 1ULL) r = gl_mul(r, b);
        b = gl_mul(b, b);
        ex >>= 1;
    }
    return r;
}

// Combined per-pair field multiplier: mult[p] = 2^(shifts[p] + unscale_exp), i.e.
// 2^(8(i+j)) * 2^-(s_a+s_b) folded into one scalar (field distributivity keeps the
// recombine bit-identical to the CPU "accumulate then unscale"). The caller passes
// unscale_exp = -(s_a+s_b) (NEGATIVE, per the wrapper doc), so the desired exponent
// 8(i+j) - (s_a+s_b) = shifts[p] + unscale_exp: ADD, do not subtract.
static __global__ void ozaki_mult_kernel(uint64_t* __restrict__ mult, const int* __restrict__ shifts,
                                         int n_pairs, int unscale_exp) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    mult[p] = gl_pow2((long long)shifts[p] + (long long)unscale_exp);
}

static __global__ void ozaki_recombine_kernel(const int32_t* __restrict__ planes,
                                              const uint64_t* __restrict__ mult, uint64_t* __restrict__ out,
                                              int n_pairs, uint32_t m, uint32_t n, size_t plane_stride,
                                              uint32_t row_stride, int accumulate) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * n;
    if (e >= total) return;
    uint32_t i = (uint32_t)(e / n);
    uint32_t j = (uint32_t)(e - (size_t)i * n);
    size_t src = (size_t)i * row_stride + j;
    uint64_t acc = accumulate ? out[e] : 0ULL;
    for (int p = 0; p < n_pairs; ++p) {
        int32_t v = planes[(size_t)p * plane_stride + src];
        uint64_t lift = (v >= 0) ? (uint64_t)v : (GL_P - (uint64_t)(-(long long)v));
        acc = gl_add(acc, gl_mul(lift, mult[p]));
    }
    out[e] = acc;
}

// Build the per-pair field multiplier table on device. Tiny (n_pairs <= 81), so
// it is computed ONCE for all pairs even when the recombine runs in chunks --
// a chunk starting at pair `base` just reads `d_mult + base`. On return
// *d_shifts_io / *d_mult_io hold the two small scratch allocations (freed by the
// caller after the sync). Does NOT sync. Returns a CUDA error code (0 = ok).
static int build_mult(int n_pairs, const int* h_shifts, int unscale_exp, int** d_shifts_io,
                      uint64_t** d_mult_io) {
    cudaError_t e;
    int* d_shifts = nullptr;
    uint64_t* d_mult = nullptr;
    if ((e = cudaMalloc(&d_shifts, (size_t)n_pairs * sizeof(int))) != cudaSuccess) return (int)e;
    *d_shifts_io = d_shifts;
    if ((e = cudaMalloc(&d_mult, (size_t)n_pairs * sizeof(uint64_t))) != cudaSuccess) return (int)e;
    *d_mult_io = d_mult;
    if ((e = cudaMemcpy(d_shifts, h_shifts, (size_t)n_pairs * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess)
        return (int)e;
    int tpb = 128;
    ozaki_mult_kernel<<<(n_pairs + tpb - 1) / tpb, tpb>>>(d_mult, d_shifts, n_pairs, unscale_exp);
    return (int)cudaGetLastError();
}

// One recombine launch over `n_pairs` planes into `d_out`. `accumulate` = add to
// what is already there (chunked callers) vs overwrite (whole-block callers).
static int recombine_kernel_launch(const int32_t* d_planes, const uint64_t* d_mult, int n_pairs, int m,
                                   int n, size_t plane_stride, int row_stride, uint64_t* d_out,
                                   int accumulate) {
    int tpb2 = 256;
    size_t total = (size_t)m * n;
    size_t blocks = (total + tpb2 - 1) / tpb2;
    ozaki_recombine_kernel<<<(unsigned int)blocks, tpb2>>>(d_planes, d_mult, d_out, n_pairs, (uint32_t)m,
                                                           (uint32_t)n, plane_stride, (uint32_t)row_stride,
                                                           accumulate);
    return (int)cudaGetLastError();
}

// Compute the mult table + run the recombine into a preallocated device u64 buffer
// (canonical Goldilocks, m*n). d_planes is the RESIDENT int32 planes; d_out must be
// a preallocated m*n u64 device buffer. Does NOT sync. Returns a CUDA error code.
static int recombine_launch(const int32_t* d_planes, int n_pairs, int m, int n, size_t plane_stride,
                            int row_stride, const int* h_shifts, int unscale_exp, uint64_t* d_out,
                            int** d_shifts_io, uint64_t** d_mult_io) {
    int rc = build_mult(n_pairs, h_shifts, unscale_exp, d_shifts_io, d_mult_io);
    if (rc != 0) return rc;
    return recombine_kernel_launch(d_planes, *d_mult_io, n_pairs, m, n, plane_stride, row_stride, d_out, 0);
}

// Standalone (deliverable #1): recombine DEVICE-RESIDENT int32 planes into a fresh
// RESIDENT device u64 buffer (canonical Goldilocks, m*n), returning its device
// pointer (caller frees via zkml_gl2_free). n_pairs = l_a*l_b planes; plane p
// element (i,j) at d_planes[p*plane_stride + i*row_stride + j]. Compact planes:
// plane_stride=m*n, row_stride=n. nullptr on any CUDA error (sets *rc).
extern "C" uint64_t* zkml_ozaki_recombine_dev(const int32_t* d_planes, int n_pairs, int m, int n,
                                              size_t plane_stride, int row_stride, const int* h_shifts,
                                              int unscale_exp, int* rc) {
    if (rc) *rc = 0;
    int* d_shifts = nullptr;
    uint64_t *d_mult = nullptr, *d_out = nullptr;
    cudaError_t e;
    auto fail = [&](int code) -> uint64_t* {
        if (d_shifts) cudaFree(d_shifts);
        if (d_mult) cudaFree(d_mult);
        if (d_out) cudaFree(d_out);
        if (rc) *rc = code;
        return nullptr;
    };
    if ((e = cudaMalloc(&d_out, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    int lrc = recombine_launch(d_planes, n_pairs, m, n, plane_stride, row_stride, h_shifts, unscale_exp,
                               d_out, &d_shifts, &d_mult);
    if (lrc != 0) return fail(lrc);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail((int)e);
    cudaFree(d_shifts);
    cudaFree(d_mult);
    return d_out; // resident; caller frees via zkml_gl2_free
}

// -----------------------------------------------------------------------------
// Fused resident fast-path (deliverable #3): produce the int32 limb planes AND
// recombine them WITHOUT the host memcpy. Same layout/discipline as
// zkml_ozaki_int8_gemm_batched, EXCEPT dC stays resident and is recombined in place
// into a fresh device u64 buffer -- the int32 planes never cross the bus.
//
// The limb-pair GEMM is `zkml_ozaki_i8_gemm` (cuda/ozaki_int8_gemm.cu): cuBLAS
// int8 -> int32 with the naive WMMA kernel as fallback. This file used to carry a
// private copy of that naive kernel, which is how it stayed 4000x off peak in
// three places at once.
// -----------------------------------------------------------------------------

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// b_col_major = 0: the host-supplied B planes arrive row-major (K x N).
extern "C" int zkml_ozaki_i8_gemm(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                  int N, int K, int b_col_major);

extern "C" void zkml_ozaki_scrub_free(void* p, size_t bytes);
extern "C" int zkml_ozaki_entry_check(int Kp);

static inline int round_up_r(int x, int m) { return (x + m - 1) / m * m; }

#define ZKML_OZAKI_CHUNK_BUDGET ((size_t)2 << 30)

extern "C" uint64_t* zkml_ozaki_gemm_recombine_dev(const signed char* a, int la, const signed char* b,
                                                   int lb, int m, int k, int n, const int* h_shifts,
                                                   int unscale_exp, int chunk, int* rc) {
    if (rc) *rc = 0;
    int Mp = round_up_r(m, WMMA_M), Kp = round_up_r(k, WMMA_K), Np = round_up_r(n, WMMA_N);
    if (int crc = zkml_ozaki_entry_check(Kp)) {
        if (rc) *rc = crc;
        return nullptr;
    }
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    int* d_shifts = nullptr;
    uint64_t *d_mult = nullptr, *d_out = nullptr;
    size_t nA = 0, nB = 0, nC = 0;
    cudaError_t e;
    auto fail = [&](int code) -> uint64_t* {
        zkml_ozaki_scrub_free(dA, nA);
        zkml_ozaki_scrub_free(dB, nB);
        zkml_ozaki_scrub_free(dC, nC);
        if (d_shifts) cudaFree(d_shifts);
        if (d_mult) cudaFree(d_mult);
        zkml_ozaki_scrub_free(d_out, (size_t)m * n * sizeof(uint64_t));
        if (rc) *rc = code;
        return nullptr;
    };
    size_t aPlane = (size_t)Mp * Kp, bPlane = (size_t)Kp * Np, cPlane = (size_t)Mp * Np;
    int n_pairs = la * lb;
    size_t plane_bytes = cPlane * sizeof(int32_t);
    if (chunk <= 0) {
        size_t fit = plane_bytes ? (ZKML_OZAKI_CHUNK_BUDGET / plane_bytes) : (size_t)n_pairs;
        chunk = (int)(fit < 1 ? 1 : (fit > (size_t)n_pairs ? (size_t)n_pairs : fit));
    } else if (chunk > n_pairs) {
        chunk = n_pairs;
    }

    nA = aPlane * la, nB = bPlane * lb, nC = plane_bytes * (size_t)chunk;
    if ((e = cudaMalloc(&dA, nA)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&dB, nB)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&dC, nC)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMemset(dA, 0, aPlane * la)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMemset(dB, 0, bPlane * lb)) != cudaSuccess) return fail((int)e);
    for (int i = 0; i < la; i++) {
        if ((e = cudaMemcpy2D(dA + (size_t)i * aPlane, Kp, a + (size_t)i * m * k, k, k, m,
                              cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail((int)e);
    }
    for (int j = 0; j < lb; j++) {
        if ((e = cudaMemcpy2D(dB + (size_t)j * bPlane, Np, b + (size_t)j * k * n, n, n, k,
                              cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail((int)e);
    }
    // d_out is the accumulator across chunks, so it must start at the field zero.
    if ((e = cudaMalloc(&d_out, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    if ((e = cudaMemset(d_out, 0, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    // One mult table for ALL pairs; chunk `base` reads d_mult + base.
    int mrc = build_mult(n_pairs, h_shifts, unscale_exp, &d_shifts, &d_mult);
    if (mrc != 0) return fail(mrc);

    for (int base = 0; base < n_pairs; base += chunk) {
        int cnt = (n_pairs - base < chunk) ? (n_pairs - base) : chunk;
        for (int t = 0; t < cnt; t++) {
            int p = base + t;
            int grc = zkml_ozaki_i8_gemm(dA + (size_t)(p / lb) * aPlane,
                                         dB + (size_t)(p % lb) * bPlane, dC + (size_t)t * cPlane, Mp,
                                         Np, Kp, 0);
            if (grc != 0) return fail(grc);
        }
        if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
        // Same stream, so the recombine is ordered after this chunk's GEMMs and
        // before the next chunk overwrites dC. Accumulate into d_out.
        int lrc = recombine_kernel_launch(dC, d_mult + base, cnt, m, n, cPlane, Np, d_out, 1);
        if (lrc != 0) return fail(lrc);
    }
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail((int)e);
    zkml_ozaki_scrub_free(dA, nA);
    zkml_ozaki_scrub_free(dB, nB);
    zkml_ozaki_scrub_free(dC, nC);
    cudaFree(d_shifts);
    cudaFree(d_mult);
    return d_out; // resident; caller frees via zkml_gl2_free
}
