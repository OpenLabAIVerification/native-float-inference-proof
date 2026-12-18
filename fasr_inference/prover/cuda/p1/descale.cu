#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif

#include <cuda_runtime.h>
#include <stdint.h>
#include "fasr_gen/ext3.cuh"

namespace p1_descale {

constexpr uint64_t GL_P = fasr::GL_P;                // 2^64 - 2^32 + 1
constexpr uint64_t GL_HALF = (GL_P - 1ULL) / 2ULL;   // 0x7FFFFFFF80000000
constexpr uint32_t K_MIN = 7u;
constexpr uint32_t K_MAX = 18u;
constexpr uint64_t MAX_N = 1ULL << 30;
constexpr uint32_t TPB = 256u;
constexpr uint32_t MAX_BLOCKS = 4096u;

// Orthogonal refusal bits written into the public uint32_t refusal word.
constexpr uint32_t ERR_NONCANON = 1u << 0;
constexpr uint32_t ERR_Q_BOUND = 1u << 1;   // R-CLIP: |centred(q)| > B(k)
constexpr uint32_t ERR_REM_RANGE = 1u << 2; // rem >= 2^k
constexpr uint32_t ERR_RELATION = 1u << 3;  // (2^k * q + rem) mod p != z

// Exact R-CLIP bound B(k) = floor((p - 2^k) / 2^(k+1)) = ((p - 1) >> (k + 1)) - 1.
__host__ __device__ __forceinline__ uint64_t q_bound_for_k(uint32_t k) {
  return ((GL_P - 1ULL) >> (k + 1u)) - 1ULL;
}

// Constant-flow unsigned comparison: returns 1 iff a < b, else 0. Pure ALU, no ISETP/SEL.
__device__ __forceinline__ uint64_t ct_lt_u64(uint64_t a, uint64_t b) {
  const uint64_t diff = a - b;
  return (((~a & b) | (~(a ^ b) & diff)) >> 63) & 1ULL;
}

// Constant-flow nonzero bit: returns 1 iff x != 0, else 0. Pure ALU.
__device__ __forceinline__ uint64_t ct_nz_u64(uint64_t x) {
  return ((x | (0ULL - x)) >> 63) & 1ULL;
}

__device__ __forceinline__ uint64_t ct_select_u64(uint64_t mask, uint64_t when_one,
                                                  uint64_t when_zero) {
  return (when_one & mask) | (when_zero & ~mask);
}

// Canonical-in, canonical-out Goldilocks add/sub on sm_90 PTX carry chains.
__device__ __forceinline__ uint64_t dev_gl_add(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_add(a, b);
#else
  return fasr::gl_add(a, b);
#endif
}

__device__ __forceinline__ uint64_t dev_gl_sub(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_sub(a, b);
#else
  return fasr::gl_sub(a, b);
#endif
}

// Exact canonical (q * 2^k) mod p for canonical q < p and public k in [7, 18].
// Since k <= 18, hi = q >> (64 - k) < 2^18 < 2^32, so hi_hi == 0 and u128_red is exact.
__device__ __forceinline__ uint64_t dev_gl_mul_pow2_k(uint64_t q, uint32_t k) {
  const uint64_t lo = q << k;
  const uint64_t hi = q >> (64u - k);
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::u128_red(static_cast<uint32_t>(lo),
                                static_cast<uint32_t>(lo >> 32),
                                static_cast<uint32_t>(hi),
                                0u);
#else
  return fasr::gl_reduce(hi, lo);
#endif
}

// Warp-wide OR into the public refusal word. Unconditional atomicOr on lane 0 (R-SC1, DEC-62).
__device__ __forceinline__ void warp_or_err(uint32_t bad, uint32_t* err) {
  uint32_t w = bad;
  w |= __shfl_xor_sync(0xFFFFFFFFu, w, 16);
  w |= __shfl_xor_sync(0xFFFFFFFFu, w, 8);
  w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
  w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
  w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
  if ((threadIdx.x & 31u) == 0u) {
    atomicOr(err, w);
  }
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int lane_mask) {
  uint32_t lo = static_cast<uint32_t>(v);
  uint32_t hi = static_cast<uint32_t>(v >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask);
  hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ fasr::ext3 warp_sum_e3(fasr::ext3 v) {
  for (int off = 16; off > 0; off >>= 1) {
    fasr::ext3 other{
        shfl_xor_u64(v.c0, off),
        shfl_xor_u64(v.c1, off),
        shfl_xor_u64(v.c2, off),
    };
    v = fasr::e3_add(v, other);
  }
  return v;
}

// Public exponentiation base^exp for public 20-bit exp (idx0 < MAX_BLOCKS * TPB = 2^20).
// Rolled loop keeps SASS compact and zero-spill. Both inputs are public.
__device__ __forceinline__ fasr::ext3 e3_pow_pub20(fasr::ext3 base, uint32_t exp) {
  fasr::ext3 acc = fasr::e3_one();
  fasr::ext3 cur = base;
#pragma unroll 1
  for (uint32_t bit = 0u; bit < 20u; ++bit) {
    if ((exp >> bit) & 1u) {
      acc = fasr::e3_mul(acc, cur);
    }
    cur = fasr::e3_mul(cur, cur);
  }
  return acc;
}

// Host exponentiation for computing public gamma^stride before launching k_descale_lc_chunk.
static inline fasr::ext3 e3_pow_host(fasr::ext3 base, uint64_t exp) {
  fasr::ext3 acc = fasr::e3_one();
  fasr::ext3 cur = base;
  while (exp != 0ULL) {
    if (exp & 1ULL) {
      acc = fasr::e3_mul(acc, cur);
    }
    cur = fasr::e3_mul(cur, cur);
    exp >>= 1;
  }
  return acc;
}

// Kernel 1: Constant-flow P1 descale witness decomposition z -> (q, rem) + R-CLIP check.
// Independent unsigned-magnitude Euclidean floor derivation:
//   For canonical zc in [0, p):
//     zc <= HALF: q = zc >> k, rem = zc & (2^k - 1), |q| = q
//     zc >  HALF: abs_m1 = (p - zc) - 1 >= 0,
//                 q_abs = (abs_m1 >> k) + 1, rem = (2^k - 1) - (abs_m1 & (2^k - 1)),
//                 q = p - q_abs, |q| = q_abs.
// Flags ERR_NONCANON if raw_z >= p, ERR_Q_BOUND if |q| > B(k), ERR_REM_RANGE if rem >= 2^k.
__global__ void k_descale_decompose(const uint64_t* __restrict__ z_in,
                                    uint64_t n,
                                    uint32_t k,
                                    uint64_t* __restrict__ q_out,
                                    uint64_t* __restrict__ rem_out,
                                    uint32_t* __restrict__ err) {
  const uint64_t bound = q_bound_for_k(k);
  const uint64_t rem_mask = (1ULL << k) - 1ULL;
  uint32_t bad = 0u;
  const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
  for (uint64_t idx = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
       idx < n;
       idx += stride) {
    const uint64_t raw_z = z_in[idx];
    const uint64_t is_canon = ct_lt_u64(raw_z, GL_P);
    const uint64_t canon_mask = 0ULL - is_canon;
    const uint64_t zc = raw_z & canon_mask;

    const uint64_t is_neg = ct_lt_u64(GL_HALF, zc);
    const uint64_t neg_mask = 0ULL - is_neg;

    const uint64_t q_pos = zc >> k;
    const uint64_t rem_pos = zc & rem_mask;

    const uint64_t abs_m1 = (GL_P - zc) - 1ULL;
    const uint64_t q_abs_neg = (abs_m1 >> k) + 1ULL;
    const uint64_t rem_neg = rem_mask - (abs_m1 & rem_mask);
    const uint64_t q_neg = GL_P - q_abs_neg;

    const uint64_t q_val = ct_select_u64(neg_mask, q_neg, q_pos);
    const uint64_t rem_val = ct_select_u64(neg_mask, rem_neg, rem_pos);
    const uint64_t q_mag = ct_select_u64(neg_mask, q_abs_neg, q_pos);

    const uint64_t noncanon = 1ULL ^ is_canon;
    const uint64_t over_q = ct_lt_u64(bound, q_mag);
    const uint64_t over_rem = ct_lt_u64(rem_mask, rem_val);

    bad |= (static_cast<uint32_t>(noncanon) * ERR_NONCANON)
         | (static_cast<uint32_t>(over_q) * ERR_Q_BOUND)
         | (static_cast<uint32_t>(over_rem) * ERR_REM_RANGE);

    const uint64_t ok_mask = (noncanon | over_q | over_rem) - 1ULL;
    q_out[idx] = q_val & ok_mask;
    rem_out[idx] = rem_val & ok_mask;
  }
  warp_or_err(bad, err);
}

// Kernel 2: Constant-flow 4-bit orthogonal verifier/self-check on device (z, q, rem).
// Sets ERR_NONCANON (bit 0), ERR_Q_BOUND / R-CLIP (bit 1), ERR_REM_RANGE (bit 2),
// and ERR_RELATION (bit 3: (2^k * q + rem) mod p != z).
// A Goldilocks wrap pair (q + (p-1)/2^k, rem + 1) sets ONLY ERR_Q_BOUND (bit 1).
__global__ void k_descale_check(const uint64_t* __restrict__ z_in,
                                const uint64_t* __restrict__ q_in,
                                const uint64_t* __restrict__ rem_in,
                                uint64_t n,
                                uint32_t k,
                                uint32_t* __restrict__ err) {
  const uint64_t bound = q_bound_for_k(k);
  const uint64_t rem_mask = (1ULL << k) - 1ULL;
  uint32_t bad = 0u;
  const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
  for (uint64_t idx = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
       idx < n;
       idx += stride) {
    const uint64_t rz = z_in[idx];
    const uint64_t rq = q_in[idx];
    const uint64_t rr = rem_in[idx];

    const uint64_t cz = ct_lt_u64(rz, GL_P);
    const uint64_t cq = ct_lt_u64(rq, GL_P);
    const uint64_t cr = ct_lt_u64(rr, GL_P);
    const uint64_t all_canon = cz & cq & cr;
    const uint64_t cm = 0ULL - all_canon;

    const uint64_t zc = rz & cm;
    const uint64_t qc = rq & cm;
    const uint64_t rc = rr & cm;

    const uint64_t bad_rem = ct_lt_u64(rem_mask, rc);

    const uint64_t q_neg = ct_lt_u64(GL_HALF, qc);
    const uint64_t q_mag = ct_select_u64(0ULL - q_neg, GL_P - qc, qc);
    const uint64_t bad_q = ct_lt_u64(bound, q_mag);

    const uint64_t scaled_q = dev_gl_mul_pow2_k(qc, k);
    const uint64_t lhs = dev_gl_add(scaled_q, rc);
    const uint64_t bad_rel = ct_nz_u64(lhs ^ zc);

    bad |= (static_cast<uint32_t>(1ULL ^ all_canon) * ERR_NONCANON)
         | (static_cast<uint32_t>(bad_q) * ERR_Q_BOUND)
         | (static_cast<uint32_t>(bad_rem) * ERR_REM_RANGE)
         | (static_cast<uint32_t>(bad_rel) * ERR_RELATION);
  }
  warp_or_err(bad, err);
}

// Kernel 3: Constant-flow GF(p^3) linear-combination residual block partials:
//   partials_out[b] = sum_{idx = b*TPB + tid; idx < n; idx += gridDim.x*TPB}
//                     gamma^idx * (z_in[idx] - 2^k * q_in[idx] - rem_in[idx]) (mod p).
// Scrubs shared memory after barrier before exit.
__global__ void k_descale_lc_chunk(const uint64_t* __restrict__ z_in,
                                   const uint64_t* __restrict__ q_in,
                                   const uint64_t* __restrict__ rem_in,
                                   uint64_t n,
                                   uint32_t k,
                                   uint64_t g0,
                                   uint64_t g1,
                                   uint64_t g2,
                                   uint64_t gs0,
                                   uint64_t gs1,
                                   uint64_t gs2,
                                   uint64_t* __restrict__ partials_out,
                                   uint32_t* __restrict__ err) {
  __shared__ uint64_t s_c0[8];
  __shared__ uint64_t s_c1[8];
  __shared__ uint64_t s_c2[8];

  const fasr::ext3 gamma{g0, g1, g2};
  const fasr::ext3 g_step{gs0, gs1, gs2};
  const uint64_t idx0 = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
  const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);

  fasr::ext3 acc = fasr::e3_zero();
  uint32_t bad = 0u;

  if (idx0 < n) {
    fasr::ext3 g_pow = e3_pow_pub20(gamma, static_cast<uint32_t>(idx0));
    for (uint64_t idx = idx0; idx < n; idx += stride) {
      const uint64_t rz = z_in[idx];
      const uint64_t rq = q_in[idx];
      const uint64_t rr = rem_in[idx];

      const uint64_t all_canon = ct_lt_u64(rz, GL_P) & ct_lt_u64(rq, GL_P) & ct_lt_u64(rr, GL_P);
      const uint64_t cm = 0ULL - all_canon;
      const uint64_t zc = rz & cm;
      const uint64_t qc = rq & cm;
      const uint64_t rc = rr & cm;

      bad |= static_cast<uint32_t>(1ULL ^ all_canon) * ERR_NONCANON;

      const uint64_t t = dev_gl_add(dev_gl_mul_pow2_k(qc, k), rc);
      const uint64_t e_i = dev_gl_sub(zc, t);
      acc = fasr::e3_add(acc, fasr::e3_scale(g_pow, e_i));
      g_pow = fasr::e3_mul(g_pow, g_step);
    }
  }

  const fasr::ext3 ws = warp_sum_e3(acc);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  if (lane == 0u) {
    s_c0[warp] = ws.c0;
    s_c1[warp] = ws.c1;
    s_c2[warp] = ws.c2;
  }
  __syncthreads();

  if (warp == 0u) {
    fasr::ext3 bsum = fasr::e3_zero();
    if (lane < 8u) {
      bsum = fasr::ext3{s_c0[lane], s_c1[lane], s_c2[lane]};
    }
    for (int off = 4; off > 0; off >>= 1) {
      fasr::ext3 other{
          shfl_xor_u64(bsum.c0, off),
          shfl_xor_u64(bsum.c1, off),
          shfl_xor_u64(bsum.c2, off),
      };
      bsum = fasr::e3_add(bsum, other);
    }
    if (lane == 0u) {
      const uint64_t boff = uint64_t(blockIdx.x) * 3ULL;
      partials_out[boff + 0ULL] = bsum.c0;
      partials_out[boff + 1ULL] = bsum.c1;
      partials_out[boff + 2ULL] = bsum.c2;
    }
  }
  __syncthreads();

  if (threadIdx.x < 8u) {
    s_c0[threadIdx.x] = 0ULL;
    s_c1[threadIdx.x] = 0ULL;
    s_c2[threadIdx.x] = 0ULL;
  }
  warp_or_err(bad, err);
}

// Kernel 4: Constant-flow single-block GF(p^3) reduction of Secret block partials into 1 ext3.
// Scrubs shared memory after barrier before exit.
__global__ void k_descale_lc_reduce(const uint64_t* __restrict__ partials_in,
                                    uint32_t nb,
                                    uint64_t* __restrict__ lc_out,
                                    uint32_t* __restrict__ err) {
  __shared__ uint64_t s_c0[8];
  __shared__ uint64_t s_c1[8];
  __shared__ uint64_t s_c2[8];

  fasr::ext3 acc = fasr::e3_zero();
  uint32_t bad = 0u;
  for (uint32_t b = threadIdx.x; b < nb; b += blockDim.x) {
    const uint64_t off = uint64_t(b) * 3ULL;
    const uint64_t r0 = partials_in[off + 0ULL];
    const uint64_t r1 = partials_in[off + 1ULL];
    const uint64_t r2 = partials_in[off + 2ULL];
    const uint64_t ok = ct_lt_u64(r0, GL_P) & ct_lt_u64(r1, GL_P) & ct_lt_u64(r2, GL_P);
    const uint64_t cm = 0ULL - ok;
    bad |= static_cast<uint32_t>(1ULL ^ ok) * ERR_NONCANON;
    acc = fasr::e3_add(acc, fasr::ext3{r0 & cm, r1 & cm, r2 & cm});
  }

  const fasr::ext3 ws = warp_sum_e3(acc);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  if (lane == 0u) {
    s_c0[warp] = ws.c0;
    s_c1[warp] = ws.c1;
    s_c2[warp] = ws.c2;
  }
  __syncthreads();

  if (warp == 0u) {
    fasr::ext3 bsum = fasr::e3_zero();
    if (lane < 8u) {
      bsum = fasr::ext3{s_c0[lane], s_c1[lane], s_c2[lane]};
    }
    for (int off = 4; off > 0; off >>= 1) {
      fasr::ext3 other{
          shfl_xor_u64(bsum.c0, off),
          shfl_xor_u64(bsum.c1, off),
          shfl_xor_u64(bsum.c2, off),
      };
      bsum = fasr::e3_add(bsum, other);
    }
    if (lane == 0u) {
      lc_out[0] = bsum.c0;
      lc_out[1] = bsum.c1;
      lc_out[2] = bsum.c2;
    }
  }
  __syncthreads();

  if (threadIdx.x < 8u) {
    s_c0[threadIdx.x] = 0ULL;
    s_c1[threadIdx.x] = 0ULL;
    s_c2[threadIdx.x] = 0ULL;
  }
  warp_or_err(bad, err);
}

static inline bool stream_ok(cudaStream_t st) {
  return st != NULL && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

static inline bool shape_ok(uint64_t n, uint32_t k) {
  return n >= 1ULL && n <= MAX_N && k >= K_MIN && k <= K_MAX;
}

static inline uint32_t blocks_for(uint64_t n) {
  uint64_t b = (n + TPB - 1ULL) / TPB;
  if (b < 1ULL) b = 1ULL;
  if (b > MAX_BLOCKS) b = MAX_BLOCKS;
  return static_cast<uint32_t>(b);
}

}  // namespace p1_descale

extern "C" int zkml_1to1_p1_descale_decompose(const uint64_t* z_in,
                                              uint64_t n,
                                              uint32_t k,
                                              uint64_t* q_out,
                                              uint64_t* rem_out,
                                              uint32_t* err,
                                              cudaStream_t st) {
  (void)cudaGetLastError();
  if (!p1_descale::stream_ok(st)) return -10;
  if (!p1_descale::shape_ok(n, k)) return -11;
  if (!z_in || !q_out || !rem_out || !err) return -12;
  if (q_out == rem_out) return -11;
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return static_cast<int>(e);
  const uint32_t nb = p1_descale::blocks_for(n);
  p1_descale::k_descale_decompose<<<nb, p1_descale::TPB, 0, st>>>(z_in, n, k, q_out, rem_out, err);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int zkml_1to1_p1_descale_check(const uint64_t* z_in,
                                          const uint64_t* q_in,
                                          const uint64_t* rem_in,
                                          uint64_t n,
                                          uint32_t k,
                                          uint32_t* err,
                                          cudaStream_t st) {
  (void)cudaGetLastError();
  if (!p1_descale::stream_ok(st)) return -10;
  if (!p1_descale::shape_ok(n, k)) return -11;
  if (!z_in || !q_in || !rem_in || !err) return -12;
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return static_cast<int>(e);
  const uint32_t nb = p1_descale::blocks_for(n);
  p1_descale::k_descale_check<<<nb, p1_descale::TPB, 0, st>>>(z_in, q_in, rem_in, n, k, err);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int zkml_1to1_p1_descale_lc(const uint64_t* z_in,
                                       const uint64_t* q_in,
                                       const uint64_t* rem_in,
                                       uint64_t n,
                                       uint32_t k,
                                       uint64_t g0,
                                       uint64_t g1,
                                       uint64_t g2,
                                       uint64_t* partials_scratch,
                                       uint32_t partials_cap_blocks,
                                       uint64_t* lc_out,
                                       uint32_t* err,
                                       cudaStream_t st) {
  (void)cudaGetLastError();
  if (!p1_descale::stream_ok(st)) return -10;
  if (!p1_descale::shape_ok(n, k)) return -11;
  if (g0 >= p1_descale::GL_P || g1 >= p1_descale::GL_P || g2 >= p1_descale::GL_P) return -11;
  if (!z_in || !q_in || !rem_in || !partials_scratch || !lc_out || !err) return -12;
  const uint32_t nb = p1_descale::blocks_for(n);
  if (partials_cap_blocks < nb) return -11;
  const uint64_t stride = uint64_t(nb) * uint64_t(p1_descale::TPB);
  const fasr::ext3 g_step = p1_descale::e3_pow_host(fasr::ext3{g0, g1, g2}, stride);
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return static_cast<int>(e);
  p1_descale::k_descale_lc_chunk<<<nb, p1_descale::TPB, 0, st>>>(
      z_in, q_in, rem_in, n, k, g0, g1, g2, g_step.c0, g_step.c1, g_step.c2, partials_scratch, err);
  e = cudaGetLastError();
  if (e != cudaSuccess) return static_cast<int>(e);
  p1_descale::k_descale_lc_reduce<<<1, p1_descale::TPB, 0, st>>>(partials_scratch, nb, lc_out, err);
  return static_cast<int>(cudaGetLastError());
}
