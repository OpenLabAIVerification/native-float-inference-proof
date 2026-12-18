#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdint>

// ── transpose: out[c*rows + r] = in[r*cols + c] ──────────────────────────────
static __global__ void transpose_kernel(const uint64_t* __restrict__ in, uint64_t* __restrict__ out,
                                         size_t rows, size_t cols) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    if (e >= total) return;
    size_t r = e / cols;
    size_t c = e % cols;
    out[c * rows + r] = in[e];
}

// Transpose a DEVICE-RESIDENT base matrix (rows×cols row-major, canonical
// Goldilocks u64) to (cols×rows). Returns a fresh resident buffer (rows·cols);
// caller frees via zkml_gl2_free. nullptr on any CUDA error (sets *rc). Bit-exact
// vs the CPU `out[c*rows+r] = m[r*cols+c]` (a pure index permutation: no field
// arithmetic, hence exact regardless of value).
extern "C" uint64_t* zkml_resident_transpose(const uint64_t* d_in, size_t rows, size_t cols, int* rc) {
    if (rc) *rc = 0;
    size_t total = rows * cols;
    if (total == 0) return nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, total * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int tpb = 256;
    transpose_kernel<<<(unsigned int)((total + tpb - 1) / tpb), tpb>>>(d_in, d_out, rows, cols);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out; // resident
}

static __global__ void sgd_kernel(const uint64_t* __restrict__ w, const uint64_t* __restrict__ g,
                                  uint64_t lr, uint64_t* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gl_sub(w[i], gl_mul(lr, g[i]));
}

extern "C" uint64_t* zkml_resident_sgd(const uint64_t* d_w, const uint64_t* d_g, uint64_t lr, size_t n,
                                       int* rc) {
    if (rc) *rc = 0;
    if (n == 0) return nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int tpb = 256;
    sgd_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_w, d_g, lr, d_out, n);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out; // resident
}

static __global__ void add_kernel(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                  uint64_t* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gl_add(a[i], b[i]);
}

extern "C" uint64_t* zkml_resident_add(const uint64_t* d_a, const uint64_t* d_b, size_t n, int* rc) {
    if (rc) *rc = 0;
    if (n == 0) return nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int tpb = 256;
    add_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_a, d_b, d_out, n);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out; // resident
}
