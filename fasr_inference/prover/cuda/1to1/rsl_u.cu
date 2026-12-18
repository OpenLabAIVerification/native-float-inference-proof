#include <cstdint>
#include <cuda_runtime.h>
#include "ext_field.cuh"

#define RSLU_THREADS 256

static __global__ void rsl_u_build_k(const uint64_t* __restrict__ eq_w, const uint64_t* __restrict__ scale_w,
                                     uint64_t n, uint64_t* __restrict__ out) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const extf e = ext_ld(eq_w, i);
    ext_st(out, i, ext_scale_base(e, scale_w[i]));
  }
}

// rc: 0 ok, -11 params (n is 0 or 2^32 or more), -12 null pointer, else the CUDA error of the launch.
// `st` is a stream handle (null = the legacy default stream, the stream of the 1:1 port).
extern "C" int zkml_1to1_rsl_u_build(const uint64_t* eq_w, const uint64_t* scale_w, uint64_t n, uint64_t* out,
                                     void* st) {
  (void)cudaGetLastError();
  if (n == 0 || n >= (1ull << 32)) return -11;
  if (!eq_w || !scale_w || !out) return -12;
  const uint32_t grid = (uint32_t)((n + RSLU_THREADS - 1) / RSLU_THREADS);
  rsl_u_build_k<<<grid, RSLU_THREADS, 0, (cudaStream_t)st>>>(eq_w, scale_w, n, out);
  return (int)cudaGetLastError();
}
