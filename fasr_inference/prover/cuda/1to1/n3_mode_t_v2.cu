#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace n3v2_cf {

using fasr::GL_P;
using fasr::ext3;
using fasr::e3_add;
using fasr::e3_from_base;
using fasr::e3_mul;
using fasr::e3_one;
using fasr::e3_scale;
using fasr::e3_sqr;
using fasr::e3_sub;
using fasr::e3_zero;

constexpr uint32_t N3V2_TPB = 256u;
constexpr uint32_t N3V2_UB_TPB = 128u;
constexpr uint32_t N3V2_X0_ROUND_MAX_BLOCKS = 512u;
constexpr uint32_t N3V2_UB_ROUND_MAX_BLOCKS = 128u;

constexpr uint64_t RADIX_B = 1ull << 17;
constexpr uint64_t RADIX_B_MASK = RADIX_B - 1ull;
constexpr uint64_t RADIX_B_SQ = 1ull << 34;
constexpr uint64_t DEAD_U = 16385ull;
constexpr uint64_t T83_D4 = 32768ull;

constexpr uint32_t N3V2_ERR_NON_CANON = 1u << 0;
constexpr uint32_t N3V2_ERR_BIG = 1u << 1;
constexpr uint32_t N3V2_ERR_SCARRY = 1u << 2;
constexpr uint32_t N3V2_ERR_U_OVF = 1u << 3;
constexpr uint32_t N3V2_ERR_CONV_OVF = 1u << 4;
constexpr uint32_t N3V2_ERR_BRW_UDF = 1u << 5;

// Exact 9-color chromatic schedule (0..=8) for the 108 atoms of U_B v2
// (matches zkml-reduction/src/fasr_next/n3_mode_t_v2.rs UB_V2_COLORS).
static __constant__ uint8_t C_UB_V2_COLORS[108] = {
    // 0..=6: u, lo, hi, live, S_inv, is_u1, u_m1_inv
    1, 1, 1, 0, 2, 0, 2,
    // 7..=11: S_digs[0..5]
    3, 3, 3, 3, 3,
    // 12..=15: S_carries[0..4]
    8, 8, 8, 8,
    // 16..=18: lower[0..3]
    5, 6, 7,
    // 19..=21: upper[0..3]
    5, 6, 7,
    // 22..=26: lower_sq_digs[0..5]
    4, 4, 4, 4, 4,
    // 27..=30: lower_sq_carries[0..4]
    8, 8, 8, 8,
    // 31..=35: upper_sq_digs[0..5]
    4, 4, 4, 4, 4,
    // 36..=39: upper_sq_carries[0..4]
    8, 8, 8, 8,
    // 40..=48: p_lo_digs[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 49..=56: p_lo_carries[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 57..=65: p_hi_digs[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 66..=73: p_hi_carries[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 74..=82: slack_lo[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 83..=90: b_lo[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 91..=99: slack_hi[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 100..=107: b_hi[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
};

// Exact x0(gather) RTIE witness packing tables
// (matches X0_RANGE17_EXACT_COLS, X0_RANGE17_SUB_SPECS, X0_RANGE20_COLS).
static __constant__ uint8_t C_X0_R17_EXACT[50] = {
    0,
    6, 7, 8,
    10, 11, 13, 14,
    16, 17, 18, 19,
    25, 26, 27, 28,
    34, 35, 36, 37, 38, 39, 40, 41,
    51, 52, 53, 54, 55, 56, 57, 58,
    68, 69, 70, 71, 72, 73, 74, 75, 76,
    85, 86, 87, 88, 89, 90, 91, 92, 93,
};

static __constant__ uint8_t C_X0_R17_SUB_COL[6] = {
    1, 9, 20, 29, 42, 59,
};

static __constant__ uint64_t C_X0_R17_SUB_SHIFT[6] = {
    (1ull << 17) - (1ull << 16),
    (1ull << 17) - (1ull << 4),
    (1ull << 17) - (1ull << 2),
    (1ull << 17) - (1ull << 2),
    (1ull << 17) - (1ull << 15),
    (1ull << 17) - (1ull << 15),
};

static __constant__ uint8_t C_X0_R20_COL[24] = {
    21, 22, 23, 24,
    30, 31, 32, 33,
    43, 44, 45, 46, 47, 48, 49, 50,
    60, 61, 62, 63, 64, 65, 66, 67,
};

// ---- Constant-flow scalar and field primitives ----

__device__ __forceinline__ uint64_t gl_add_cf(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_add(a, b);
#else
  return fasr::gl_add(a, b);
#endif
}

__device__ __forceinline__ uint64_t gl_sub_cf(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_sub(a, b);
#else
  return fasr::gl_sub(a, b);
#endif
}

__device__ __forceinline__ uint64_t gl_mul_cf(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_mul(a, b);
#else
  return fasr::gl_mul(a, b);
#endif
}

__device__ __forceinline__ uint32_t cf_is_zero_u64(uint64_t x) {
  const uint64_t nz = x | (0ull - x);
  return (uint32_t)((~nz) >> 63);
}

__device__ __forceinline__ uint32_t cf_is_ge_u64(uint64_t a, uint64_t b) {
  uint32_t res;
  asm("{\n\t.reg .pred p;\n\t"
      "setp.ge.u64 p, %1, %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}\n\t"
      : "=r"(res)
      : "l"(a), "l"(b));
  return res;
}

__device__ __forceinline__ uint32_t cf_is_lt_u64(uint64_t a, uint64_t b) {
  uint32_t res;
  asm("{\n\t.reg .pred p;\n\t"
      "setp.lt.u64 p, %1, %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}\n\t"
      : "=r"(res)
      : "l"(a), "l"(b));
  return res;
}

__device__ __forceinline__ uint32_t cf_le_u32(uint32_t a, uint32_t b) {
  uint32_t res;
  asm("{\n\t.reg .pred p;\n\t"
      "setp.le.u32 p, %1, %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}\n\t"
      : "=r"(res)
      : "r"(a), "r"(b));
  return res;
}

__device__ __forceinline__ uint64_t cf_sel_u64(uint32_t cond, uint64_t t_val, uint64_t f_val) {
  const uint64_t mask = 0ull - (uint64_t)(cond & 1u);
  return (t_val & mask) | (f_val & ~mask);
}

__device__ __forceinline__ uint32_t cf_e3_non_canon(ext3 a) {
  return cf_is_ge_u64(a.c0, GL_P) | cf_is_ge_u64(a.c1, GL_P) | cf_is_ge_u64(a.c2, GL_P);
}

__device__ __forceinline__ ext3 cf_e3_safe(uint32_t nc, ext3 a) {
  return ext3{
      cf_sel_u64(nc, 0ull, a.c0),
      cf_sel_u64(nc, 0ull, a.c1),
      cf_sel_u64(nc, 0ull, a.c2),
  };
}

__device__ __forceinline__ ext3 cf_e3_mask(uint32_t cond, ext3 a) {
  const uint64_t mask = 0ull - (uint64_t)(cond & 1u);
  return ext3{a.c0 & mask, a.c1 & mask, a.c2 & mask};
}

__device__ __forceinline__ ext3 ld_e3(const uint64_t* base_ptr, size_t idx) {
  const uint64_t* p = base_ptr + 3u * idx;
  return ext3{p[0], p[1], p[2]};
}

__device__ __forceinline__ void st_e3(uint64_t* base_ptr, size_t idx, ext3 v) {
  uint64_t* p = base_ptr + 3u * idx;
  p[0] = v.c0;
  p[1] = v.c1;
  p[2] = v.c2;
}

__device__ __forceinline__ uint32_t bitrev_u32(uint32_t x, uint32_t bits) {
  return (bits == 0u) ? 0u : (__brev(x) >> (32u - bits));
}

// Public-only power-of-2 log2 without FLO/UFLO.
__device__ __forceinline__ uint32_t pub_log2_u32(uint32_t n) {
  uint32_t k = 0u;
  while (n > 1u) {
    n >>= 1;
    ++k;
  }
  return k;
}

__device__ __forceinline__ uint64_t gl_sqrn_cf(uint64_t x, int n) {
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    x = gl_mul_cf(x, x);
  }
  return x;
}

// Constant-flow Goldilocks inverse x^(p-2) mod p (64 sqr + 9 mul = 73 muls; returns 0 on 0).
__device__ __forceinline__ uint64_t ct_gl_inv(uint64_t x) {
  const uint64_t x2 = gl_mul_cf(gl_mul_cf(x, x), x);
  const uint64_t x3 = gl_mul_cf(gl_mul_cf(x2, x2), x);
  const uint64_t x6 = gl_mul_cf(gl_sqrn_cf(x3, 3), x3);
  const uint64_t x12 = gl_mul_cf(gl_sqrn_cf(x6, 6), x6);
  const uint64_t x24 = gl_mul_cf(gl_sqrn_cf(x12, 12), x12);
  const uint64_t x30 = gl_mul_cf(gl_sqrn_cf(x24, 6), x6);
  const uint64_t x31 = gl_mul_cf(gl_mul_cf(x30, x30), x);
  const uint64_t x32 = gl_mul_cf(gl_mul_cf(x31, x31), x);
  const uint64_t hi = gl_sqrn_cf(x31, 33);
  return gl_mul_cf(hi, x32);
}

// CTA-wide OR reduction in SMEM with explicit zero-scrub before return.
template <uint32_t TPB>
__device__ __forceinline__ void cta_or_err_and_scrub(
    uint32_t* s_err, uint32_t local_err, uint32_t* err_flag) {
  const uint32_t tid = threadIdx.x;
  s_err[tid] = local_err;
  __syncthreads();
  for (uint32_t stride = TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      s_err[tid] |= s_err[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0u) {
    atomicOr(err_flag, s_err[0]);
  }
  __syncthreads();
  s_err[tid] = 0u;
  __syncthreads();
}

// Constant-flow BF16 squared-digit decoder exact for all producer fracs f in 21..=48 (read fx=21).
// Returns 5 base-2^17 digits sq[0..5] of (X_int)^2 and big in {0, 1}.
__device__ __forceinline__ void sq_parts_v2_ct(
    uint16_t code,
    uint64_t& sq0,
    uint64_t& sq1,
    uint64_t& sq2,
    uint64_t& sq3,
    uint64_t& sq4,
    uint32_t& big) {
  const uint32_t e = ((uint32_t)code >> 7) & 0xFFu;
  const uint32_t m = (uint32_t)code & 0x7Fu;
  const uint32_t is0 = cf_is_zero_u64((uint64_t)code);
  const uint32_t diff = e - 113u;
  const uint32_t valid = cf_le_u32(diff, 27u);
  const uint64_t vmask = 0ull - (uint64_t)valid;
  const uint32_t t2 = (diff << 1) & (0u - valid);
  const uint64_t sig = 128ull + (uint64_t)m;
  const uint64_t sig2 = sig * sig;
  const uint64_t lo64 = sig2 << t2;
  const uint64_t hi64 = (sig2 >> 1) >> (63u - t2);
  sq0 = (lo64 & RADIX_B_MASK) & vmask;
  sq1 = ((lo64 >> 17) & RADIX_B_MASK) & vmask;
  sq2 = ((lo64 >> 34) & RADIX_B_MASK) & vmask;
  sq3 = (((lo64 >> 51) | (hi64 << 13)) & RADIX_B_MASK) & vmask;
  sq4 = ((hi64 >> 4) & 0x3ull) & vmask;
  big = 1u ^ (valid | is0);
}

// Constant-flow test: f^2 * (s0 + s1 * 2^64) <= 2^83 for f < 2^35 and S < 2^81.
__device__ __forceinline__ uint32_t prod_sq_le_t83(uint64_t f, uint64_t s0, uint64_t s1) {
  const uint64_t f0 = f * f;
  const uint64_t f1 = __umul64hi(f, f);
  const uint64_t a0 = f0 * s0;
  const uint64_t a1 = __umul64hi(f0, s0);
  const uint64_t b0 = f0 * s1;
  const uint64_t b1 = __umul64hi(f0, s1);
  const uint64_t c0 = f1 * s0;
  const uint64_t c1 = __umul64hi(f1, s0);
  const uint64_t d0 = f1 * s1;
  uint64_t p0 = a0;
  uint64_t p1 = a1;
  uint64_t p2 = d0;
  asm("add.cc.u64  %0, %0, %2;\n\t"
      "addc.u64    %1, %1, %3;\n\t"
      : "+l"(p1), "+l"(p2)
      : "l"(b0), "l"(b1));
  asm("add.cc.u64  %0, %0, %2;\n\t"
      "addc.u64    %1, %1, %3;\n\t"
      : "+l"(p1), "+l"(p2)
      : "l"(c0), "l"(c1));
  const uint64_t t83_hi = 1ull << 19;
  const uint32_t lt = cf_is_zero_u64(p2) & cf_is_lt_u64(p1, t83_hi);
  const uint32_t eq = cf_is_zero_u64(p2 | (p1 ^ t83_hi) | p0);
  return lt | eq;
}

// One constant-flow base-2^17 subtraction step with borrow.
__device__ __forceinline__ void sub_step_b17(
    uint64_t lhs_i,
    uint64_t rhs_i,
    uint64_t& brw,
    uint32_t live,
    uint64_t& d_out,
    uint64_t& b_out) {
  const int64_t v = (int64_t)lhs_i - (int64_t)rhs_i - (int64_t)brw;
  const uint64_t nb = (uint64_t)v >> 63;
  const uint64_t d = (uint64_t)v + (nb << 17);
  d_out = cf_sel_u64(live, d, 0ull);
  b_out = cf_sel_u64(live, nb, 0ull);
  brw = nb;
}

// ---- Kernel 1: BF16 row squared-sum reduction into 5 base-2^17 digits + 4 carries ----
__global__ void k_n3v2_bf16_sq_reduce(
    const uint16_t* codes,
    uint64_t* s_digs_out,
    uint64_t* s_carries_out,
    uint32_t* err_flag,
    uint32_t rows,
    uint32_t cols) {
  __shared__ uint64_t sh[5][N3V2_TPB];
  __shared__ uint32_t sh_big[N3V2_TPB];

  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  uint64_t acc0 = 0ull, acc1 = 0ull, acc2 = 0ull, acc3 = 0ull, acc4 = 0ull;
  uint32_t big_or = 0u;

  if (row < rows) {
    const size_t row_off = (size_t)row * (size_t)cols;
    for (uint32_t c = tid; c < cols; c += N3V2_TPB) {
      const uint16_t code = codes[row_off + (size_t)c];
      uint64_t sq0, sq1, sq2, sq3, sq4;
      uint32_t big;
      sq_parts_v2_ct(code, sq0, sq1, sq2, sq3, sq4, big);
      acc0 += sq0;
      acc1 += sq1;
      acc2 += sq2;
      acc3 += sq3;
      acc4 += sq4;
      big_or |= big;
    }
  }

  sh[0][tid] = acc0;
  sh[1][tid] = acc1;
  sh[2][tid] = acc2;
  sh[3][tid] = acc3;
  sh[4][tid] = acc4;
  sh_big[tid] = big_or;
  __syncthreads();

  for (uint32_t stride = N3V2_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      sh[0][tid] += sh[0][tid + stride];
      sh[1][tid] += sh[1][tid + stride];
      sh[2][tid] += sh[2][tid + stride];
      sh[3][tid] += sh[3][tid + stride];
      sh[4][tid] += sh[4][tid + stride];
      sh_big[tid] |= sh_big[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0u && row < rows) {
    const uint64_t v0 = sh[0][0];
    const uint64_t d0 = v0 & RADIX_B_MASK;
    const uint64_t c0 = v0 >> 17;

    const uint64_t v1 = sh[1][0] + c0;
    const uint64_t d1 = v1 & RADIX_B_MASK;
    const uint64_t c1 = v1 >> 17;

    const uint64_t v2 = sh[2][0] + c1;
    const uint64_t d2 = v2 & RADIX_B_MASK;
    const uint64_t c2 = v2 >> 17;

    const uint64_t v3 = sh[3][0] + c2;
    const uint64_t d3 = v3 & RADIX_B_MASK;
    const uint64_t c3 = v3 >> 17;

    const uint64_t v4 = sh[4][0] + c3;
    const uint64_t d4 = v4 & RADIX_B_MASK;
    const uint64_t c4 = v4 >> 17;

    const uint32_t bad_sc =
        cf_is_ge_u64(c0, 1ull << 12) | cf_is_ge_u64(c1, 1ull << 12) |
        cf_is_ge_u64(c2, 1ull << 12) | cf_is_ge_u64(c3, 1ull << 12) |
        (1u ^ cf_is_zero_u64(c4)) | cf_is_ge_u64(d4, 1ull << 13);

    s_digs_out[(size_t)0u * rows + row] = d0;
    s_digs_out[(size_t)1u * rows + row] = d1;
    s_digs_out[(size_t)2u * rows + row] = d2;
    s_digs_out[(size_t)3u * rows + row] = d3;
    s_digs_out[(size_t)4u * rows + row] = d4;

    if (s_carries_out != nullptr) {
      s_carries_out[(size_t)0u * rows + row] = c0;
      s_carries_out[(size_t)1u * rows + row] = c1;
      s_carries_out[(size_t)2u * rows + row] = c2;
      s_carries_out[(size_t)3u * rows + row] = c3;
    }

    const uint32_t row_err = ((sh_big[0] & 1u) << 1) | (bad_sc << 2);
    atomicOr(err_flag, row_err);
  }

  __syncthreads();
  sh[0][tid] = 0ull;
  sh[1][tid] = 0ull;
  sh[2][tid] = 0ull;
  sh[3][tid] = 0ull;
  sh[4][tid] = 0ull;
  sh_big[tid] = 0u;
  __syncthreads();
}

// ---- Kernel 2: Field-element row squared-sum reduction (serves x0 and forward sites) ----
__global__ void k_n3v2_field_sq_reduce(
    const uint64_t* vals,
    uint64_t* s_digs_out,
    uint64_t* s_carries_out,
    uint32_t* err_flag,
    uint64_t p2_scale,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_abs_bits) {
  __shared__ uint64_t sh[5][N3V2_TPB];
  __shared__ uint32_t sh_err[N3V2_TPB];

  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint64_t half_p_up = (GL_P + 1ull) >> 1;
  const uint64_t mag_lim = 1ull << max_abs_bits;

  uint64_t acc0 = 0ull, acc1 = 0ull, acc2 = 0ull, acc3 = 0ull, acc4 = 0ull;
  uint32_t err_or = 0u;

  if (row < rows) {
    const size_t row_off = (size_t)row * (size_t)cols;
    for (uint32_t c = tid; c < cols; c += N3V2_TPB) {
      const uint64_t v = vals[row_off + (size_t)c];
      const uint32_t nc = cf_is_ge_u64(v, GL_P);
      const uint64_t v_safe = cf_sel_u64(nc, 0ull, v);
      const uint64_t t = gl_mul_cf(v_safe, p2_scale);
      const uint32_t is_neg = cf_is_ge_u64(t, half_p_up);
      const uint64_t mag = cf_sel_u64(is_neg, GL_P - t, t);
      const uint32_t big = cf_is_ge_u64(mag, mag_lim);
      const uint64_t mag_safe = cf_sel_u64(big | nc, 0ull, mag);
      const uint64_t lo64 = mag_safe * mag_safe;
      const uint64_t hi64 = __umul64hi(mag_safe, mag_safe);

      acc0 += lo64 & RADIX_B_MASK;
      acc1 += (lo64 >> 17) & RADIX_B_MASK;
      acc2 += (lo64 >> 34) & RADIX_B_MASK;
      acc3 += ((lo64 >> 51) | (hi64 << 13)) & RADIX_B_MASK;
      acc4 += (hi64 >> 4) & 0x3ull;
      err_or |= nc | (big << 1);
    }
  }

  sh[0][tid] = acc0;
  sh[1][tid] = acc1;
  sh[2][tid] = acc2;
  sh[3][tid] = acc3;
  sh[4][tid] = acc4;
  sh_err[tid] = err_or;
  __syncthreads();

  for (uint32_t stride = N3V2_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      sh[0][tid] += sh[0][tid + stride];
      sh[1][tid] += sh[1][tid + stride];
      sh[2][tid] += sh[2][tid + stride];
      sh[3][tid] += sh[3][tid + stride];
      sh[4][tid] += sh[4][tid + stride];
      sh_err[tid] |= sh_err[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0u && row < rows) {
    const uint64_t v0 = sh[0][0];
    const uint64_t d0 = v0 & RADIX_B_MASK;
    const uint64_t c0 = v0 >> 17;

    const uint64_t v1 = sh[1][0] + c0;
    const uint64_t d1 = v1 & RADIX_B_MASK;
    const uint64_t c1 = v1 >> 17;

    const uint64_t v2 = sh[2][0] + c1;
    const uint64_t d2 = v2 & RADIX_B_MASK;
    const uint64_t c2 = v2 >> 17;

    const uint64_t v3 = sh[3][0] + c2;
    const uint64_t d3 = v3 & RADIX_B_MASK;
    const uint64_t c3 = v3 >> 17;

    const uint64_t v4 = sh[4][0] + c3;
    const uint64_t d4 = v4 & RADIX_B_MASK;
    const uint64_t c4 = v4 >> 17;

    uint32_t bad_sc =
        cf_is_ge_u64(c0, 1ull << 12) | cf_is_ge_u64(c1, 1ull << 12) |
        cf_is_ge_u64(c2, 1ull << 12) | cf_is_ge_u64(c3, 1ull << 12) |
        (1u ^ cf_is_zero_u64(c4)) | cf_is_ge_u64(d4, 1ull << 13);
    if (max_abs_bits == 22u) {
      bad_sc |= (1u ^ cf_is_zero_u64(d4)) | cf_is_ge_u64(d3, 16ull);
    }

    s_digs_out[(size_t)0u * rows + row] = d0;
    s_digs_out[(size_t)1u * rows + row] = d1;
    s_digs_out[(size_t)2u * rows + row] = d2;
    s_digs_out[(size_t)3u * rows + row] = d3;
    s_digs_out[(size_t)4u * rows + row] = d4;

    if (s_carries_out != nullptr) {
      s_carries_out[(size_t)0u * rows + row] = c0;
      s_carries_out[(size_t)1u * rows + row] = c1;
      s_carries_out[(size_t)2u * rows + row] = c2;
      s_carries_out[(size_t)3u * rows + row] = c3;
    }

    atomicOr(err_flag, sh_err[0] | (bad_sc << 2));
  }

  __syncthreads();
  sh[0][tid] = 0ull;
  sh[1][tid] = 0ull;
  sh[2][tid] = 0ull;
  sh[3][tid] = 0ull;
  sh[4][tid] = 0ull;
  sh_err[tid] = 0u;
  __syncthreads();
}

// ---- Kernel 3: Exact 33-step binary search + full 107/102-column Mode T v2 witness ----
// Pure scalar registers (zero local arrays -> 0 B stack / 0 LDL / 0 STL).
__global__ void __launch_bounds__(N3V2_TPB, 1) k_n3v2_row_witness(
    const uint64_t* s_digs_in,
    const uint64_t* s_carries_in,
    uint64_t* cols_out,
    uint64_t* u_out,
    uint64_t* lo_out,
    uint64_t* hi_out,
    uint64_t* r_out,
    uint32_t* err_flag,
    uint32_t rows,
    uint32_t is_x0,
    uint64_t inv_2_14) {
  __shared__ uint32_t s_err[N3V2_TPB];
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;

  if (row < rows) {
    const uint64_t sd0_r = s_digs_in[(size_t)0u * rows + row];
    const uint64_t sd1_r = s_digs_in[(size_t)1u * rows + row];
    const uint64_t sd2_r = s_digs_in[(size_t)2u * rows + row];
    const uint64_t sd3_r = s_digs_in[(size_t)3u * rows + row];
    const uint64_t sd4_r = s_digs_in[(size_t)4u * rows + row];

    uint32_t bad_s =
        cf_is_ge_u64(sd0_r, RADIX_B) | cf_is_ge_u64(sd1_r, RADIX_B) |
        cf_is_ge_u64(sd2_r, RADIX_B) | cf_is_ge_u64(sd3_r, RADIX_B) |
        cf_is_ge_u64(sd4_r, 1ull << 13);
    if (is_x0 != 0u) {
      bad_s |= (1u ^ cf_is_zero_u64(sd4_r)) | cf_is_ge_u64(sd3_r, 16ull);
    }
    bad |= (bad_s << 2);

    const uint64_t sd0 = cf_sel_u64(bad_s, 0ull, sd0_r);
    const uint64_t sd1 = cf_sel_u64(bad_s, 0ull, sd1_r);
    const uint64_t sd2 = cf_sel_u64(bad_s, 0ull, sd2_r);
    const uint64_t sd3 = cf_sel_u64(bad_s, 0ull, sd3_r);
    const uint64_t sd4 = cf_sel_u64(bad_s, 0ull, sd4_r);

    // Pack S < 2^81 into (s0, s1) where S = s0 + s1 * 2^64.
    const uint64_t s0 = sd0 | (sd1 << 17) | (sd2 << 34) | ((sd3 & 0x1FFFull) << 51);
    const uint64_t s1 = (sd3 >> 13) | (sd4 << 4);
    const uint32_t live = 1u ^ cf_is_zero_u64(s0 | s1);

    // Exact 33-step constant-flow binary search for w in [0, 2^33).
    uint64_t w = 0ull;
#pragma unroll 1
    for (int bit = 32; bit >= 0; --bit) {
      const uint64_t cand_w = w | (1ull << bit);
      const uint64_t f = (cand_w << 2) - 1ull;
      const uint32_t accept = prod_sq_le_t83(f, s0, s1);
      w = cf_sel_u64(accept, cand_w, w);
    }

    const uint64_t u = cf_sel_u64(live, 1ull + (w << 1), DEAD_U);
    const uint64_t w_final = (u - 1ull) >> 1;
    const uint64_t lo = w_final & RADIX_B_MASK;
    const uint64_t hi = w_final >> 17;

    const uint64_t upper_val = (u << 1) + 1ull;
    const uint32_t u_ovf = live & prod_sq_le_t83(upper_val, s0, s1);
    bad |= (u_ovf << 3);

    if (u_out != nullptr) {
      u_out[row] = u;
    }
    if (lo_out != nullptr) {
      lo_out[row] = lo;
    }
    if (hi_out != nullptr) {
      hi_out[row] = hi;
    }
    if (r_out != nullptr) {
      r_out[row] = gl_mul_cf(u, inv_2_14);
    }

    if (cols_out != nullptr) {
      const uint64_t s_sum = sd0 + sd1 + sd2 + sd3 + sd4;
      const uint64_t s_inv = cf_sel_u64(live, ct_gl_inv(s_sum), 0ull);
      const uint32_t is_u1 = cf_is_zero_u64(u - 1ull);
      const uint64_t u_m1_inv = cf_sel_u64(is_u1, 0ull, ct_gl_inv(u - 1ull));

      cols_out[(size_t)0u * rows + row] = lo;
      cols_out[(size_t)1u * rows + row] = hi;
      cols_out[(size_t)2u * rows + row] = (uint64_t)live;
      cols_out[(size_t)3u * rows + row] = s_inv;
      cols_out[(size_t)4u * rows + row] = (uint64_t)is_u1;
      cols_out[(size_t)5u * rows + row] = u_m1_inv;
      cols_out[(size_t)6u * rows + row] = sd0;
      cols_out[(size_t)7u * rows + row] = sd1;
      cols_out[(size_t)8u * rows + row] = sd2;
      cols_out[(size_t)9u * rows + row] = sd3;

      if (is_x0 == 0u) {
        cols_out[(size_t)10u * rows + row] = sd4;
        const uint64_t sc0_r = s_carries_in[(size_t)0u * rows + row];
        const uint64_t sc1_r = s_carries_in[(size_t)1u * rows + row];
        const uint64_t sc2_r = s_carries_in[(size_t)2u * rows + row];
        const uint64_t sc3_r = s_carries_in[(size_t)3u * rows + row];
        const uint32_t bad_c =
            cf_is_ge_u64(sc0_r, 1ull << 12) | cf_is_ge_u64(sc1_r, 1ull << 12) |
            cf_is_ge_u64(sc2_r, 1ull << 12) | cf_is_ge_u64(sc3_r, 1ull << 12);
        bad |= (bad_c << 2);
        cols_out[(size_t)11u * rows + row] = cf_sel_u64(bad_c, 0ull, sc0_r);
        cols_out[(size_t)12u * rows + row] = cf_sel_u64(bad_c, 0ull, sc1_r);
        cols_out[(size_t)13u * rows + row] = cf_sel_u64(bad_c, 0ull, sc2_r);
        cols_out[(size_t)14u * rows + row] = cf_sel_u64(bad_c, 0ull, sc3_r);
      }

      const size_t base = (is_x0 == 0u) ? 15u : 10u;
      uint32_t conv_ovf = 0u;
      uint32_t brw_udf = 0u;
      const uint64_t c20_lim = 1ull << 20;

      // ---- Lower branch: lower -> lower^2 -> p_lo = lower^2 * S -> slack_lo / b_lo ----
      {
        const uint64_t lower_val = cf_sel_u64(is_u1, 0ull, (u << 1) - 3ull);
        const uint64_t a0 = lower_val & RADIX_B_MASK;
        const uint64_t a1 = (lower_val >> 17) & RADIX_B_MASK;
        const uint64_t a2 = lower_val >> 34;
        cols_out[(base + 0u) * rows + row] = a0;
        cols_out[(base + 1u) * rows + row] = a1;
        cols_out[(base + 2u) * rows + row] = a2;

        // 3x3 square: lsq = lower^2
        uint64_t acc = a0 * a0;
        const uint64_t l0 = acc & RADIX_B_MASK;
        uint64_t cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 6u) * rows + row] = l0;
        cols_out[(base + 11u) * rows + row] = cy;

        acc = cy + ((a0 * a1) << 1);
        const uint64_t l1 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 7u) * rows + row] = l1;
        cols_out[(base + 12u) * rows + row] = cy;

        acc = cy + ((a0 * a2) << 1) + a1 * a1;
        const uint64_t l2 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 8u) * rows + row] = l2;
        cols_out[(base + 13u) * rows + row] = cy;

        acc = cy + ((a1 * a2) << 1);
        const uint64_t l3 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 9u) * rows + row] = l3;
        cols_out[(base + 14u) * rows + row] = cy;

        acc = cy + a2 * a2;
        const uint64_t l4 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= (1u ^ cf_is_zero_u64(cy));
        cols_out[(base + 10u) * rows + row] = l4;

        // 5x5 multiply: plo = lsq * S, interleaved with cmp_lo = 2^83 - plo
        uint64_t brw = 0ull;
        uint64_t d_out, b_out;

        acc = l0 * sd0;
        uint64_t pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 24u) * rows + row] = pd;
        cols_out[(base + 33u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 58u) * rows + row] = d_out;
        cols_out[(base + 67u) * rows + row] = b_out;

        acc = cy + l0 * sd1 + l1 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 25u) * rows + row] = pd;
        cols_out[(base + 34u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 59u) * rows + row] = d_out;
        cols_out[(base + 68u) * rows + row] = b_out;

        acc = cy + l0 * sd2 + l1 * sd1 + l2 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 26u) * rows + row] = pd;
        cols_out[(base + 35u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 60u) * rows + row] = d_out;
        cols_out[(base + 69u) * rows + row] = b_out;

        acc = cy + l0 * sd3 + l1 * sd2 + l2 * sd1 + l3 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 27u) * rows + row] = pd;
        cols_out[(base + 36u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 61u) * rows + row] = d_out;
        cols_out[(base + 70u) * rows + row] = b_out;

        acc = cy + l0 * sd4 + l1 * sd3 + l2 * sd2 + l3 * sd1 + l4 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 28u) * rows + row] = pd;
        cols_out[(base + 37u) * rows + row] = cy;
        sub_step_b17(T83_D4, pd, brw, live, d_out, b_out);
        cols_out[(base + 62u) * rows + row] = d_out;
        cols_out[(base + 71u) * rows + row] = b_out;

        acc = cy + l1 * sd4 + l2 * sd3 + l3 * sd2 + l4 * sd1;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 29u) * rows + row] = pd;
        cols_out[(base + 38u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 63u) * rows + row] = d_out;
        cols_out[(base + 72u) * rows + row] = b_out;

        acc = cy + l2 * sd4 + l3 * sd3 + l4 * sd2;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 30u) * rows + row] = pd;
        cols_out[(base + 39u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 64u) * rows + row] = d_out;
        cols_out[(base + 73u) * rows + row] = b_out;

        acc = cy + l3 * sd4 + l4 * sd3;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 31u) * rows + row] = pd;
        cols_out[(base + 40u) * rows + row] = cy;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 65u) * rows + row] = d_out;
        cols_out[(base + 74u) * rows + row] = b_out;

        acc = cy + l4 * sd4;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= (1u ^ cf_is_zero_u64(cy));
        cols_out[(base + 32u) * rows + row] = pd;
        sub_step_b17(0ull, pd, brw, live, d_out, b_out);
        cols_out[(base + 66u) * rows + row] = d_out;
        brw_udf |= live & (uint32_t)brw;
      }

      // ---- Upper branch: upper -> upper^2 -> p_hi = upper^2 * S -> slack_hi / b_hi ----
      {
        const uint64_t a0 = upper_val & RADIX_B_MASK;
        const uint64_t a1 = (upper_val >> 17) & RADIX_B_MASK;
        const uint64_t a2 = upper_val >> 34;
        cols_out[(base + 3u) * rows + row] = a0;
        cols_out[(base + 4u) * rows + row] = a1;
        cols_out[(base + 5u) * rows + row] = a2;

        // 3x3 square: usq = upper^2
        uint64_t acc = a0 * a0;
        const uint64_t u0 = acc & RADIX_B_MASK;
        uint64_t cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 15u) * rows + row] = u0;
        cols_out[(base + 20u) * rows + row] = cy;

        acc = cy + ((a0 * a1) << 1);
        const uint64_t u1 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 16u) * rows + row] = u1;
        cols_out[(base + 21u) * rows + row] = cy;

        acc = cy + ((a0 * a2) << 1) + a1 * a1;
        const uint64_t u2 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 17u) * rows + row] = u2;
        cols_out[(base + 22u) * rows + row] = cy;

        acc = cy + ((a1 * a2) << 1);
        const uint64_t u3 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 18u) * rows + row] = u3;
        cols_out[(base + 23u) * rows + row] = cy;

        acc = cy + a2 * a2;
        const uint64_t u4 = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= (1u ^ cf_is_zero_u64(cy));
        cols_out[(base + 19u) * rows + row] = u4;

        // 5x5 multiply: phi = usq * S, interleaved with cmp_hi = phi - (2^83 + 1)
        uint64_t brw = 0ull;
        uint64_t d_out, b_out;

        acc = u0 * sd0;
        uint64_t pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 41u) * rows + row] = pd;
        cols_out[(base + 50u) * rows + row] = cy;
        sub_step_b17(pd, 1ull, brw, live, d_out, b_out);
        cols_out[(base + 75u) * rows + row] = d_out;
        cols_out[(base + 84u) * rows + row] = b_out;

        acc = cy + u0 * sd1 + u1 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 42u) * rows + row] = pd;
        cols_out[(base + 51u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 76u) * rows + row] = d_out;
        cols_out[(base + 85u) * rows + row] = b_out;

        acc = cy + u0 * sd2 + u1 * sd1 + u2 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 43u) * rows + row] = pd;
        cols_out[(base + 52u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 77u) * rows + row] = d_out;
        cols_out[(base + 86u) * rows + row] = b_out;

        acc = cy + u0 * sd3 + u1 * sd2 + u2 * sd1 + u3 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 44u) * rows + row] = pd;
        cols_out[(base + 53u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 78u) * rows + row] = d_out;
        cols_out[(base + 87u) * rows + row] = b_out;

        acc = cy + u0 * sd4 + u1 * sd3 + u2 * sd2 + u3 * sd1 + u4 * sd0;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 45u) * rows + row] = pd;
        cols_out[(base + 54u) * rows + row] = cy;
        sub_step_b17(pd, T83_D4, brw, live, d_out, b_out);
        cols_out[(base + 79u) * rows + row] = d_out;
        cols_out[(base + 88u) * rows + row] = b_out;

        acc = cy + u1 * sd4 + u2 * sd3 + u3 * sd2 + u4 * sd1;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 46u) * rows + row] = pd;
        cols_out[(base + 55u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 80u) * rows + row] = d_out;
        cols_out[(base + 89u) * rows + row] = b_out;

        acc = cy + u2 * sd4 + u3 * sd3 + u4 * sd2;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 47u) * rows + row] = pd;
        cols_out[(base + 56u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 81u) * rows + row] = d_out;
        cols_out[(base + 90u) * rows + row] = b_out;

        acc = cy + u3 * sd4 + u4 * sd3;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= cf_is_ge_u64(cy, c20_lim);
        cols_out[(base + 48u) * rows + row] = pd;
        cols_out[(base + 57u) * rows + row] = cy;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 82u) * rows + row] = d_out;
        cols_out[(base + 91u) * rows + row] = b_out;

        acc = cy + u4 * sd4;
        pd = acc & RADIX_B_MASK;
        cy = acc >> 17;
        conv_ovf |= (1u ^ cf_is_zero_u64(cy));
        cols_out[(base + 49u) * rows + row] = pd;
        sub_step_b17(pd, 0ull, brw, live, d_out, b_out);
        cols_out[(base + 83u) * rows + row] = d_out;
        brw_udf |= live & (uint32_t)brw;
      }

      bad |= (conv_ovf << 4) | (brw_udf << 5);
    }
  }

  cta_or_err_and_scrub<N3V2_TPB>(s_err, bad, err_flag);
}

__global__ void k_n3v2_ut_bf16_contract(
    const uint16_t* codes,
    const uint64_t* eq_e3,
    const uint64_t* lam5_e3,
    uint64_t* out_e3,
    uint32_t* err_flag,
    uint32_t nd,
    uint32_t ns,
    uint32_t phase) {
  __shared__ uint64_t sh[3u * N3V2_TPB];
  __shared__ uint32_t s_err[N3V2_TPB];

  const uint32_t tid = threadIdx.x;
  const uint32_t n_cols = 1u << nd;
  const uint32_t n_rows = 1u << ns;
  uint32_t bad = 0u;

  const ext3 l0_r = ld_e3(lam5_e3, 0u);
  const ext3 l1_r = ld_e3(lam5_e3, 1u);
  const ext3 l2_r = ld_e3(lam5_e3, 2u);
  const ext3 l3_r = ld_e3(lam5_e3, 3u);
  const ext3 l4_r = ld_e3(lam5_e3, 4u);
  const uint32_t ncl = cf_e3_non_canon(l0_r) | cf_e3_non_canon(l1_r) | cf_e3_non_canon(l2_r) |
                       cf_e3_non_canon(l3_r) | cf_e3_non_canon(l4_r);
  bad |= ncl;
  const ext3 l0 = cf_e3_safe(ncl, l0_r);
  const ext3 l1 = cf_e3_safe(ncl, l1_r);
  const ext3 l2 = cf_e3_safe(ncl, l2_r);
  const ext3 l3 = cf_e3_safe(ncl, l3_r);
  const ext3 l4 = cf_e3_safe(ncl, l4_r);

  ext3 acc = e3_zero();
  if (phase == 0u) {
    const uint32_t c = blockIdx.x;
    if (c < n_cols) {
      for (uint32_t i = tid; i < n_rows; i += N3V2_TPB) {
        const uint16_t code = codes[(size_t)i * (size_t)n_cols + (size_t)c];
        uint64_t sq0, sq1, sq2, sq3, sq4;
        uint32_t big;
        sq_parts_v2_ct(code, sq0, sq1, sq2, sq3, sq4, big);
        ext3 g = e3_from_base(sq0);
        g = e3_add(g, e3_scale(l0, sq1));
        g = e3_add(g, e3_scale(l1, sq2));
        g = e3_add(g, e3_scale(l2, sq3));
        g = e3_add(g, e3_scale(l3, sq4));
        g = e3_add(g, cf_e3_mask(big, l4));
        const ext3 eq_r = ld_e3(eq_e3, (size_t)i);
        const uint32_t nce = cf_e3_non_canon(eq_r);
        bad |= nce;
        acc = e3_add(acc, e3_mul(cf_e3_safe(nce, eq_r), g));
      }
    }
  } else {
    const uint32_t i = blockIdx.x;
    if (i < n_rows) {
      const size_t row_off = (size_t)i * (size_t)n_cols;
      for (uint32_t c = tid; c < n_cols; c += N3V2_TPB) {
        const uint16_t code = codes[row_off + (size_t)c];
        uint64_t sq0, sq1, sq2, sq3, sq4;
        uint32_t big;
        sq_parts_v2_ct(code, sq0, sq1, sq2, sq3, sq4, big);
        ext3 g = e3_from_base(sq0);
        g = e3_add(g, e3_scale(l0, sq1));
        g = e3_add(g, e3_scale(l1, sq2));
        g = e3_add(g, e3_scale(l2, sq3));
        g = e3_add(g, e3_scale(l3, sq4));
        g = e3_add(g, cf_e3_mask(big, l4));
        const ext3 eq_r = ld_e3(eq_e3, (size_t)c);
        const uint32_t nce = cf_e3_non_canon(eq_r);
        bad |= nce;
        acc = e3_add(acc, e3_mul(cf_e3_safe(nce, eq_r), g));
      }
    }
  }

  sh[3u * tid + 0u] = acc.c0;
  sh[3u * tid + 1u] = acc.c1;
  sh[3u * tid + 2u] = acc.c2;
  __syncthreads();

  for (uint32_t stride = N3V2_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ext3 a = ext3{sh[3u * tid], sh[3u * tid + 1u], sh[3u * tid + 2u]};
      const ext3 b = ext3{
          sh[3u * (tid + stride)],
          sh[3u * (tid + stride) + 1u],
          sh[3u * (tid + stride) + 2u]};
      const ext3 s = e3_add(a, b);
      sh[3u * tid + 0u] = s.c0;
      sh[3u * tid + 1u] = s.c1;
      sh[3u * tid + 2u] = s.c2;
    }
    __syncthreads();
  }

  if (tid == 0u) {
    const ext3 sum = ext3{sh[0u], sh[1u], sh[2u]};
    if (phase == 0u) {
      if (blockIdx.x < n_cols) {
        st_e3(out_e3, (size_t)bitrev_u32(blockIdx.x, nd), sum);
      }
    } else {
      if (blockIdx.x < n_rows) {
        st_e3(out_e3, (size_t)bitrev_u32(blockIdx.x, ns), sum);
      }
    }
  }

  __syncthreads();
  sh[3u * tid + 0u] = 0ull;
  sh[3u * tid + 1u] = 0ull;
  sh[3u * tid + 2u] = 0ull;
  __syncthreads();

  cta_or_err_and_scrub<N3V2_TPB>(s_err, bad, err_flag);
}

__global__ void k_n3v2_ut_x0_col_round(
    const uint64_t* x0_cur,
    const uint64_t* eq_tau_e3,
    uint64_t* partials_e3,
    uint32_t* err_flag,
    uint64_t p2_scale,
    uint32_t rows,
    uint32_t cur_cols,
    uint32_t is_base_u64) {
  __shared__ uint64_t sh0[3u * N3V2_TPB];
  __shared__ uint64_t sh1[3u * N3V2_TPB];
  __shared__ uint64_t sh2[3u * N3V2_TPB];
  __shared__ uint32_t s_err[N3V2_TPB];

  const uint32_t tid = threadIdx.x;
  const uint32_t half_cols = cur_cols >> 1;
  const uint32_t log_half = pub_log2_u32(half_cols);
  const uint64_t half_mask = (uint64_t)(half_cols - 1u);
  const uint64_t total_pairs = (uint64_t)rows * (uint64_t)half_cols;
  const uint64_t gtid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)tid;
  const uint64_t gstride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

  ext3 acc0 = e3_zero();
  ext3 acc1 = e3_zero();
  ext3 acc2 = e3_zero();
  uint32_t bad = 0u;

  for (uint64_t p = gtid; p < total_pairs; p += gstride) {
    const uint32_t i = (uint32_t)(p >> log_half);
    const uint32_t c_lo = (uint32_t)(p & half_mask);
    const size_t idx0 = ((size_t)i << (log_half + 1u)) + (size_t)c_lo;
    const size_t idx1 = idx0 + (size_t)half_cols;

    const ext3 eq_r = ld_e3(eq_tau_e3, (size_t)i);
    const uint32_t nce = cf_e3_non_canon(eq_r);
    bad |= nce;
    const ext3 eq_i = cf_e3_safe(nce, eq_r);

    if (is_base_u64 != 0u) {
      const uint64_t u0 = x0_cur[idx0];
      const uint64_t u1 = x0_cur[idx1];
      const uint32_t ncx = cf_is_ge_u64(u0, GL_P) | cf_is_ge_u64(u1, GL_P);
      bad |= ncx;
      const uint64_t a0 = gl_mul_cf(cf_sel_u64(ncx, 0ull, u0), p2_scale);
      const uint64_t a1 = gl_mul_cf(cf_sel_u64(ncx, 0ull, u1), p2_scale);
      const uint64_t a2 = gl_sub_cf(gl_add_cf(a1, a1), a0);
      const uint64_t s0 = gl_mul_cf(a0, a0);
      const uint64_t s1 = gl_mul_cf(a1, a1);
      const uint64_t s2 = gl_mul_cf(a2, a2);
      acc0 = e3_add(acc0, e3_scale(eq_i, s0));
      acc1 = e3_add(acc1, e3_scale(eq_i, s1));
      acc2 = e3_add(acc2, e3_scale(eq_i, s2));
    } else {
      const ext3 a0_r = ld_e3(x0_cur, idx0);
      const ext3 a1_r = ld_e3(x0_cur, idx1);
      const uint32_t ncx = cf_e3_non_canon(a0_r) | cf_e3_non_canon(a1_r);
      bad |= ncx;
      const ext3 a0 = cf_e3_safe(ncx, a0_r);
      const ext3 a1 = cf_e3_safe(ncx, a1_r);
      const ext3 a2 = e3_sub(e3_add(a1, a1), a0);
      acc0 = e3_add(acc0, e3_mul(eq_i, e3_sqr(a0)));
      acc1 = e3_add(acc1, e3_mul(eq_i, e3_sqr(a1)));
      acc2 = e3_add(acc2, e3_mul(eq_i, e3_sqr(a2)));
    }
  }

  sh0[3u * tid + 0u] = acc0.c0;
  sh0[3u * tid + 1u] = acc0.c1;
  sh0[3u * tid + 2u] = acc0.c2;
  sh1[3u * tid + 0u] = acc1.c0;
  sh1[3u * tid + 1u] = acc1.c1;
  sh1[3u * tid + 2u] = acc1.c2;
  sh2[3u * tid + 0u] = acc2.c0;
  sh2[3u * tid + 1u] = acc2.c1;
  sh2[3u * tid + 2u] = acc2.c2;
  __syncthreads();

  for (uint32_t stride = N3V2_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ext3 s0 = e3_add(
          ext3{sh0[3u * tid], sh0[3u * tid + 1u], sh0[3u * tid + 2u]},
          ext3{sh0[3u * (tid + stride)], sh0[3u * (tid + stride) + 1u], sh0[3u * (tid + stride) + 2u]});
      sh0[3u * tid + 0u] = s0.c0;
      sh0[3u * tid + 1u] = s0.c1;
      sh0[3u * tid + 2u] = s0.c2;

      const ext3 s1 = e3_add(
          ext3{sh1[3u * tid], sh1[3u * tid + 1u], sh1[3u * tid + 2u]},
          ext3{sh1[3u * (tid + stride)], sh1[3u * (tid + stride) + 1u], sh1[3u * (tid + stride) + 2u]});
      sh1[3u * tid + 0u] = s1.c0;
      sh1[3u * tid + 1u] = s1.c1;
      sh1[3u * tid + 2u] = s1.c2;

      const ext3 s2 = e3_add(
          ext3{sh2[3u * tid], sh2[3u * tid + 1u], sh2[3u * tid + 2u]},
          ext3{sh2[3u * (tid + stride)], sh2[3u * (tid + stride) + 1u], sh2[3u * (tid + stride) + 2u]});
      sh2[3u * tid + 0u] = s2.c0;
      sh2[3u * tid + 1u] = s2.c1;
      sh2[3u * tid + 2u] = s2.c2;
    }
    __syncthreads();
  }

  if (tid == 0u) {
    const size_t nb = (size_t)gridDim.x;
    const size_t bx = (size_t)blockIdx.x;
    st_e3(partials_e3, 0u * nb + bx, ext3{sh0[0u], sh0[1u], sh0[2u]});
    st_e3(partials_e3, 1u * nb + bx, ext3{sh1[0u], sh1[1u], sh1[2u]});
    st_e3(partials_e3, 2u * nb + bx, ext3{sh2[0u], sh2[1u], sh2[2u]});
  }

  __syncthreads();
  sh0[3u * tid + 0u] = 0ull;
  sh0[3u * tid + 1u] = 0ull;
  sh0[3u * tid + 2u] = 0ull;
  sh1[3u * tid + 0u] = 0ull;
  sh1[3u * tid + 1u] = 0ull;
  sh1[3u * tid + 2u] = 0ull;
  sh2[3u * tid + 0u] = 0ull;
  sh2[3u * tid + 1u] = 0ull;
  sh2[3u * tid + 2u] = 0ull;
  __syncthreads();

  cta_or_err_and_scrub<N3V2_TPB>(s_err, bad, err_flag);
}

// ---- Kernel 6: U_T_x0 Phase 1 column fold (cur_cols -> cur_cols / 2) ----
// is_base_u64 bit 0: 1 = input is base u64 scaled by p2_scale, 0 = input is ext3.
// is_base_u64 bit 1: 1 = bit-reverse output row index when cur_cols == 2 (for Phase 2 ak3::Sc).
__global__ void k_n3v2_ut_x0_col_fold(
    const uint64_t* x0_cur,
    uint64_t* x0_next,
    uint64_t p2_scale,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t rows,
    uint32_t cur_cols,
    uint32_t is_base_u64) {
  const uint32_t half_cols = cur_cols >> 1;
  const uint32_t log_half = pub_log2_u32(half_cols);
  const uint64_t half_mask = (uint64_t)(half_cols - 1u);
  const uint64_t total_pairs = (uint64_t)rows * (uint64_t)half_cols;
  const uint64_t gtid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
  const uint64_t gstride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
  const uint32_t base_mode = is_base_u64 & 1u;
  const uint32_t bitrev_rows = (is_base_u64 >> 1) & 1u;
  const uint32_t log_rows = (bitrev_rows != 0u) ? pub_log2_u32(rows) : 0u;
  const ext3 r = ext3{r0, r1, r2};

  for (uint64_t p = gtid; p < total_pairs; p += gstride) {
    const uint32_t i = (uint32_t)(p >> log_half);
    const uint32_t c_lo = (uint32_t)(p & half_mask);
    const size_t idx0 = ((size_t)i << (log_half + 1u)) + (size_t)c_lo;
    const size_t idx1 = idx0 + (size_t)half_cols;

    ext3 folded;
    if (base_mode != 0u) {
      const uint64_t u0 = x0_cur[idx0];
      const uint64_t u1 = x0_cur[idx1];
      const uint32_t ncx = cf_is_ge_u64(u0, GL_P) | cf_is_ge_u64(u1, GL_P);
      const uint64_t a0 = gl_mul_cf(cf_sel_u64(ncx, 0ull, u0), p2_scale);
      const uint64_t a1 = gl_mul_cf(cf_sel_u64(ncx, 0ull, u1), p2_scale);
      folded = e3_add(e3_from_base(a0), e3_scale(r, gl_sub_cf(a1, a0)));
    } else {
      const ext3 a0_r = ld_e3(x0_cur, idx0);
      const ext3 a1_r = ld_e3(x0_cur, idx1);
      const uint32_t ncx = cf_e3_non_canon(a0_r) | cf_e3_non_canon(a1_r);
      const ext3 a0 = cf_e3_safe(ncx, a0_r);
      const ext3 a1 = cf_e3_safe(ncx, a1_r);
      folded = e3_add(a0, e3_mul(r, e3_sub(a1, a0)));
    }

    const size_t dst = (bitrev_rows != 0u) ? (size_t)bitrev_u32(i, log_rows) : (size_t)p;
    st_e3(x0_next, dst, folded);
  }
}

// ---- Kernel 7: Lift 108 base columns + eq(zeta) into bit-reversed ext3 tables for U_B ----
__global__ void k_n3v2_ub_init_e3(
    const uint64_t* u_col,
    const uint64_t* cols_in,
    const uint64_t* eq_zeta_msb,
    uint64_t* tabs_e3,
    uint64_t* eq_lsb_e3,
    uint32_t ns,
    uint32_t is_x0) {
  const uint32_t rows = 1u << ns;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t by = blockIdx.y;

  if (i < rows) {
    const uint32_t ri = bitrev_u32(i, ns);
    if (by == 108u) {
      const ext3 eq_r = ld_e3(eq_zeta_msb, (size_t)i);
      const uint32_t nc = cf_e3_non_canon(eq_r);
      st_e3(eq_lsb_e3, (size_t)ri, cf_e3_safe(nc, eq_r));
    } else if (by == 0u) {
      const uint64_t v = u_col[i];
      const uint32_t nc = cf_is_ge_u64(v, GL_P);
      st_e3(tabs_e3, (size_t)ri, e3_from_base(cf_sel_u64(nc, 0ull, v)));
    } else {
      uint64_t val = 0ull;
      if (is_x0 == 0u) {
        const uint64_t v = cols_in[(size_t)(by - 1u) * (size_t)rows + (size_t)i];
        const uint32_t nc = cf_is_ge_u64(v, GL_P);
        val = cf_sel_u64(nc, 0ull, v);
      } else {
        if (by <= 10u || by >= 16u) {
          const uint32_t x0_col = (by <= 10u) ? (by - 1u) : (by - 6u);
          const uint64_t v = cols_in[(size_t)x0_col * (size_t)rows + (size_t)i];
          const uint32_t nc = cf_is_ge_u64(v, GL_P);
          val = cf_sel_u64(nc, 0ull, v);
        }
      }
      st_e3(tabs_e3, (size_t)by * (size_t)rows + (size_t)ri, e3_from_base(val));
    }
  }
}

// Helper for k_n3v2_ub_round: evaluates atom `a` at public point t_idx in 0..=deg.
__device__ __forceinline__ ext3 ub_eval_atom(
    const uint64_t* tabs_e3,
    const uint64_t* m_cols_e3,
    uint32_t cur_len,
    uint32_t pair_idx,
    uint32_t a,
    uint32_t round_j,
    uint32_t t_idx,
    uint64_t t_u64,
    uint64_t kt_u64) {
  const size_t base = (size_t)a * (size_t)cur_len + ((size_t)pair_idx << 1);
  if (t_idx == 0u) {
    return ld_e3(tabs_e3, base);
  }
  if (t_idx == 1u) {
    return ld_e3(tabs_e3, base + 1u);
  }
  const ext3 lo = ld_e3(tabs_e3, base);
  const ext3 hi = ld_e3(tabs_e3, base + 1u);
  ext3 v = e3_add(lo, e3_scale(e3_sub(hi, lo), t_u64));
  if ((uint32_t)C_UB_V2_COLORS[a] == round_j) {
    const ext3 m = ld_e3(m_cols_e3, (size_t)a);
    v = e3_add(v, e3_scale(m, kt_u64));
  }
  return v;
}

// ---- Kernel 8: Streaming register-only 110-equation chromatic U_B v2 / U_B_x0 round ----
// Grid: (n_blocks, deg + 1), Block: 128. Writes partials_e3[t * n_blocks + blockIdx.x].
__global__ void __launch_bounds__(N3V2_UB_TPB, 1) k_n3v2_ub_round(
    const uint64_t* tabs_e3,
    const uint64_t* eq_e3,
    const uint64_t* m_cols_e3,
    const uint64_t* delta_e3,
    uint64_t* partials_e3,
    uint32_t cur_len,
    uint32_t round_j,
    uint32_t deg) {
  __shared__ uint64_t sh[3u * N3V2_UB_TPB];

  const uint32_t tid = threadIdx.x;
  const uint32_t t_idx = blockIdx.y;
  const uint32_t pairs = cur_len >> 1;
  const uint64_t t_u64 = (uint64_t)t_idx;
  const uint64_t t_tm1 = (t_idx > 1u) ? (t_u64 * (t_u64 - 1ull)) : 0ull;
  const uint64_t kt_u64 = (t_tm1 == 0ull) ? 0ull : (GL_P - t_tm1);

  const ext3 one = e3_one();
  const ext3 three_e3 = e3_from_base(3ull);
  const ext3 dead_u_e3 = e3_from_base(DEAD_U);
  const ext3 t83_d4_e3 = e3_from_base(T83_D4);

  ext3 acc = e3_zero();
  const uint32_t gtid = blockIdx.x * blockDim.x + tid;
  const uint32_t gstride = gridDim.x * blockDim.x;

  if (t_idx <= deg) {
    for (uint32_t p = gtid; p < pairs; p += gstride) {
      ext3 eq_acc = e3_zero();

      const ext3 u = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 0u, round_j, t_idx, t_u64, kt_u64);
      const ext3 live = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 3u, round_j, t_idx, t_u64, kt_u64);
      const ext3 one_m_live = e3_sub(one, live);

      // 1. u_recomb (eq 0): u - 1 - 2*(lo + B*hi)
      {
        const ext3 lo = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 1u, round_j, t_idx, t_u64, kt_u64);
        const ext3 hi = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 2u, round_j, t_idx, t_u64, kt_u64);
        const ext3 s = e3_add(lo, e3_scale(hi, RADIX_B));
        const ext3 eq0 = e3_sub(e3_sub(u, one), e3_add(s, s));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 0u), eq0));
      }

      // 2. Live selector (eqs 1..5)
      {
        ext3 s_sum = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 7u, round_j, t_idx, t_u64, kt_u64);
        s_sum = e3_add(s_sum, ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 8u, round_j, t_idx, t_u64, kt_u64));
        s_sum = e3_add(s_sum, ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 9u, round_j, t_idx, t_u64, kt_u64));
        s_sum = e3_add(s_sum, ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 10u, round_j, t_idx, t_u64, kt_u64));
        s_sum = e3_add(s_sum, ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 11u, round_j, t_idx, t_u64, kt_u64));
        const ext3 s_inv = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 4u, round_j, t_idx, t_u64, kt_u64);

        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 1u), e3_mul(live, one_m_live)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 2u), e3_sub(e3_mul(s_sum, s_inv), live)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 3u), e3_mul(one_m_live, s_sum)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 4u), e3_mul(one_m_live, s_inv)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 5u), e3_mul(one_m_live, e3_sub(u, dead_u_e3))));
      }

      // 3. is_u1 indicator (eqs 6..9) and 4. lower/upper factors (eqs 10..13)
      {
        const ext3 is_u1 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 5u, round_j, t_idx, t_u64, kt_u64);
        const ext3 u_m1_inv = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 6u, round_j, t_idx, t_u64, kt_u64);
        const ext3 one_m_u1 = e3_sub(one, is_u1);
        const ext3 u_m1 = e3_sub(u, one);

        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 6u), e3_mul(is_u1, one_m_u1)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 7u), e3_mul(is_u1, u_m1)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 8u), e3_sub(e3_mul(u_m1, u_m1_inv), one_m_u1)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 9u), e3_mul(is_u1, u_m1_inv)));

        const ext3 lo0 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 16u, round_j, t_idx, t_u64, kt_u64);
        const ext3 lo1 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 17u, round_j, t_idx, t_u64, kt_u64);
        const ext3 lo2 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 18u, round_j, t_idx, t_u64, kt_u64);
        const ext3 hi0 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 19u, round_j, t_idx, t_u64, kt_u64);
        const ext3 hi1 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 20u, round_j, t_idx, t_u64, kt_u64);
        const ext3 hi2 = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 21u, round_j, t_idx, t_u64, kt_u64);
        const ext3 two_u = e3_add(u, u);

        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 10u), e3_mul(lo2, e3_sub(one, lo2))));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 11u), e3_mul(hi2, e3_sub(one, hi2))));
        const ext3 low_comb = e3_add(e3_add(lo0, e3_scale(lo1, RADIX_B)), e3_scale(lo2, RADIX_B_SQ));
        eq_acc = e3_add(
            eq_acc,
            e3_mul(ld_e3(delta_e3, 12u), e3_sub(low_comb, e3_mul(one_m_u1, e3_sub(two_u, three_e3)))));
        const ext3 upp_comb = e3_add(e3_add(hi0, e3_scale(hi1, RADIX_B)), e3_scale(hi2, RADIX_B_SQ));
        eq_acc = e3_add(
            eq_acc,
            e3_mul(ld_e3(delta_e3, 13u), e3_sub(upp_comb, e3_add(two_u, one))));
      }

      // 5. lower_sq = lower^2 (eqs 14..18)
#pragma unroll 1
      for (uint32_t i = 0u; i < 5u; ++i) {
        const ext3 prev = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 26u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 curr = (i < 4u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 27u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        ext3 conv = e3_zero();
#pragma unroll 1
        for (uint32_t j = 0u; j < 3u; ++j) {
          if (i >= j && i - j < 3u) {
            const ext3 a = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 16u + j, round_j, t_idx, t_u64, kt_u64);
            const ext3 b = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 16u + i - j, round_j, t_idx, t_u64, kt_u64);
            conv = e3_add(conv, e3_mul(a, b));
          }
        }
        const ext3 di = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 22u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 eqv = e3_sub(e3_sub(e3_add(prev, conv), di), e3_scale(curr, RADIX_B));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 14u + i), eqv));
      }

      // 6. upper_sq = upper^2 (eqs 19..23)
#pragma unroll 1
      for (uint32_t i = 0u; i < 5u; ++i) {
        const ext3 prev = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 35u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 curr = (i < 4u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 36u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        ext3 conv = e3_zero();
#pragma unroll 1
        for (uint32_t j = 0u; j < 3u; ++j) {
          if (i >= j && i - j < 3u) {
            const ext3 a = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 19u + j, round_j, t_idx, t_u64, kt_u64);
            const ext3 b = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 19u + i - j, round_j, t_idx, t_u64, kt_u64);
            conv = e3_add(conv, e3_mul(a, b));
          }
        }
        const ext3 di = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 31u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 eqv = e3_sub(e3_sub(e3_add(prev, conv), di), e3_scale(curr, RADIX_B));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 19u + i), eqv));
      }

      // 7. p_lo = lower_sq * S (eqs 24..32)
#pragma unroll 1
      for (uint32_t i = 0u; i < 9u; ++i) {
        const ext3 prev = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 48u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 curr = (i < 8u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 49u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        ext3 conv = e3_zero();
#pragma unroll 1
        for (uint32_t j = 0u; j < 5u; ++j) {
          if (i >= j && i - j < 5u) {
            const ext3 a = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 22u + j, round_j, t_idx, t_u64, kt_u64);
            const ext3 b = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 7u + i - j, round_j, t_idx, t_u64, kt_u64);
            conv = e3_add(conv, e3_mul(a, b));
          }
        }
        const ext3 di = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 40u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 eqv = e3_sub(e3_sub(e3_add(prev, conv), di), e3_scale(curr, RADIX_B));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 24u + i), eqv));
      }

      // 8. p_hi = upper_sq * S (eqs 33..41)
#pragma unroll 1
      for (uint32_t i = 0u; i < 9u; ++i) {
        const ext3 prev = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 65u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 curr = (i < 8u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 66u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        ext3 conv = e3_zero();
#pragma unroll 1
        for (uint32_t j = 0u; j < 5u; ++j) {
          if (i >= j && i - j < 5u) {
            const ext3 a = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 31u + j, round_j, t_idx, t_u64, kt_u64);
            const ext3 b = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 7u + i - j, round_j, t_idx, t_u64, kt_u64);
            conv = e3_add(conv, e3_mul(a, b));
          }
        }
        const ext3 di = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 57u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 eqv = e3_sub(e3_sub(e3_add(prev, conv), di), e3_scale(curr, RADIX_B));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 33u + i), eqv));
      }

      // 9. cmp_lo (eqs 42..75: 9 main + 9 dead-slack + 8 dead-borrow + 8 bool-borrow)
#pragma unroll 1
      for (uint32_t i = 0u; i < 9u; ++i) {
        const ext3 t83_i = (i == 4u) ? t83_d4_e3 : e3_zero();
        const ext3 pb = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 82u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 cb = (i < 8u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 83u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 plo_i = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 40u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 slo_i = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 74u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 inner = e3_sub(e3_add(e3_sub(e3_sub(t83_i, plo_i), pb), e3_scale(cb, RADIX_B)), slo_i);
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 42u + i), e3_mul(live, inner)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 51u + i), e3_mul(one_m_live, slo_i)));
      }
#pragma unroll 1
      for (uint32_t i = 0u; i < 8u; ++i) {
        const ext3 bi = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 83u + i, round_j, t_idx, t_u64, kt_u64);
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 60u + i), e3_mul(one_m_live, bi)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 68u + i), e3_mul(bi, e3_sub(one, bi))));
      }

      // 10. cmp_hi (eqs 76..109: 9 main + 9 dead-slack + 8 dead-borrow + 8 bool-borrow)
#pragma unroll 1
      for (uint32_t i = 0u; i < 9u; ++i) {
        const ext3 t83p1_i = (i == 0u) ? one : ((i == 4u) ? t83_d4_e3 : e3_zero());
        const ext3 pb = (i > 0u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 99u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 cb = (i < 8u)
            ? ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 100u + i, round_j, t_idx, t_u64, kt_u64)
            : e3_zero();
        const ext3 phi_i = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 57u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 shi_i = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 91u + i, round_j, t_idx, t_u64, kt_u64);
        const ext3 inner = e3_sub(e3_add(e3_sub(e3_sub(phi_i, t83p1_i), pb), e3_scale(cb, RADIX_B)), shi_i);
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 76u + i), e3_mul(live, inner)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 85u + i), e3_mul(one_m_live, shi_i)));
      }
#pragma unroll 1
      for (uint32_t i = 0u; i < 8u; ++i) {
        const ext3 bi = ub_eval_atom(tabs_e3, m_cols_e3, cur_len, p, 100u + i, round_j, t_idx, t_u64, kt_u64);
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 94u + i), e3_mul(one_m_live, bi)));
        eq_acc = e3_add(eq_acc, e3_mul(ld_e3(delta_e3, 102u + i), e3_mul(bi, e3_sub(one, bi))));
      }

      ext3 eq_t;
      const size_t ep = (size_t)p << 1;
      if (t_idx == 0u) {
        eq_t = ld_e3(eq_e3, ep);
      } else if (t_idx == 1u) {
        eq_t = ld_e3(eq_e3, ep + 1u);
      } else {
        const ext3 elo = ld_e3(eq_e3, ep);
        const ext3 ehi = ld_e3(eq_e3, ep + 1u);
        eq_t = e3_add(elo, e3_scale(e3_sub(ehi, elo), t_u64));
      }

      acc = e3_add(acc, e3_mul(eq_t, eq_acc));
    }
  }

  sh[3u * tid + 0u] = acc.c0;
  sh[3u * tid + 1u] = acc.c1;
  sh[3u * tid + 2u] = acc.c2;
  __syncthreads();

  for (uint32_t stride = N3V2_UB_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ext3 a = ext3{sh[3u * tid], sh[3u * tid + 1u], sh[3u * tid + 2u]};
      const ext3 b = ext3{
          sh[3u * (tid + stride)],
          sh[3u * (tid + stride) + 1u],
          sh[3u * (tid + stride) + 2u]};
      const ext3 s = e3_add(a, b);
      sh[3u * tid + 0u] = s.c0;
      sh[3u * tid + 1u] = s.c1;
      sh[3u * tid + 2u] = s.c2;
    }
    __syncthreads();
  }

  if (tid == 0u && t_idx <= deg) {
    const size_t out_idx = (size_t)t_idx * (size_t)gridDim.x + (size_t)blockIdx.x;
    st_e3(partials_e3, out_idx, ext3{sh[0u], sh[1u], sh[2u]});
  }

  __syncthreads();
  sh[3u * tid + 0u] = 0ull;
  sh[3u * tid + 1u] = 0ull;
  sh[3u * tid + 2u] = 0ull;
  __syncthreads();
}

// ---- Kernel 9: Chromatic U_B v2 / U_B_x0 fold + raised-atom mask shift ----
__global__ void k_n3v2_ub_fold(
    const uint64_t* tabs_in,
    const uint64_t* eq_in,
    const uint64_t* m_cols_e3,
    uint64_t* tabs_out,
    uint64_t* eq_out,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t cur_len,
    uint32_t round_j) {
  const uint32_t next_len = cur_len >> 1;
  const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t by = blockIdx.y;
  const ext3 r = ext3{r0, r1, r2};

  if (p < next_len) {
    if (by == 108u) {
      const ext3 lo = ld_e3(eq_in, (size_t)p << 1);
      const ext3 hi = ld_e3(eq_in, ((size_t)p << 1) + 1u);
      st_e3(eq_out, (size_t)p, e3_add(lo, e3_mul(r, e3_sub(hi, lo))));
    } else if (by < 108u) {
      const size_t in_base = (size_t)by * (size_t)cur_len + ((size_t)p << 1);
      const ext3 lo = ld_e3(tabs_in, in_base);
      const ext3 hi = ld_e3(tabs_in, in_base + 1u);
      ext3 folded = e3_add(lo, e3_mul(r, e3_sub(hi, lo)));
      if ((uint32_t)C_UB_V2_COLORS[by] == round_j) {
        const ext3 kap = e3_mul(r, e3_sub(e3_one(), r));
        folded = e3_add(folded, e3_mul(kap, ld_e3(m_cols_e3, (size_t)by)));
      }
      st_e3(tabs_out, (size_t)by * (size_t)next_len + (size_t)p, folded);
    }
  }
}

// ---- Kernel 10: Deterministic CTA-tree partial reduction ([n_pts][n_blocks] -> [n_pts]) ----
__global__ void k_n3v2_reduce_partials(
    const uint64_t* partials_e3,
    uint64_t* out_e3,
    uint32_t n_blocks,
    uint32_t n_pts) {
  __shared__ uint64_t sh[3u * N3V2_TPB];

  const uint32_t pt = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  ext3 acc = e3_zero();

  if (pt < n_pts) {
    const size_t base = (size_t)pt * (size_t)n_blocks;
    for (uint32_t b = tid; b < n_blocks; b += N3V2_TPB) {
      acc = e3_add(acc, ld_e3(partials_e3, base + (size_t)b));
    }
  }

  sh[3u * tid + 0u] = acc.c0;
  sh[3u * tid + 1u] = acc.c1;
  sh[3u * tid + 2u] = acc.c2;
  __syncthreads();

  for (uint32_t stride = N3V2_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ext3 a = ext3{sh[3u * tid], sh[3u * tid + 1u], sh[3u * tid + 2u]};
      const ext3 b = ext3{
          sh[3u * (tid + stride)],
          sh[3u * (tid + stride) + 1u],
          sh[3u * (tid + stride) + 2u]};
      const ext3 s = e3_add(a, b);
      sh[3u * tid + 0u] = s.c0;
      sh[3u * tid + 1u] = s.c1;
      sh[3u * tid + 2u] = s.c2;
    }
    __syncthreads();
  }

  if (tid == 0u && pt < n_pts) {
    st_e3(out_e3, (size_t)pt, ext3{sh[0u], sh[1u], sh[2u]});
  }

  __syncthreads();
  sh[3u * tid + 0u] = 0ull;
  sh[3u * tid + 1u] = 0ull;
  sh[3u * tid + 2u] = 0ull;
  __syncthreads();
}

__global__ void k_n3v2_pack_x0_rtie_wit(
    const uint64_t* cols_102_dev,
    uint64_t* wit17_out,
    uint64_t* wit20_out,
    uint32_t ns) {
  const uint32_t rows = 1u << ns;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t by = blockIdx.y;

  if (i < rows) {
    if (by < 50u) {
      const uint32_t c = (uint32_t)C_X0_R17_EXACT[by];
      wit17_out[(size_t)by * (size_t)rows + (size_t)i] =
          cols_102_dev[(size_t)c * (size_t)rows + (size_t)i];
    } else if (by < 56u) {
      const uint32_t k = by - 50u;
      const uint32_t c = (uint32_t)C_X0_R17_SUB_COL[k];
      wit17_out[(size_t)by * (size_t)rows + (size_t)i] =
          cols_102_dev[(size_t)c * (size_t)rows + (size_t)i];
    } else if (by < 62u) {
      const uint32_t k = by - 56u;
      const uint32_t c = (uint32_t)C_X0_R17_SUB_COL[k];
      const uint64_t v = cols_102_dev[(size_t)c * (size_t)rows + (size_t)i];
      const uint32_t nc = cf_is_ge_u64(v, GL_P);
      const uint64_t vs = cf_sel_u64(nc, 0ull, v);
      wit17_out[(size_t)by * (size_t)rows + (size_t)i] = gl_add_cf(vs, C_X0_R17_SUB_SHIFT[k]);
    } else if (by < 64u) {
      wit17_out[(size_t)by * (size_t)rows + (size_t)i] = 0ull;
    } else if (by < 88u) {
      const uint32_t slot = by - 64u;
      const uint32_t c = (uint32_t)C_X0_R20_COL[slot];
      wit20_out[(size_t)slot * (size_t)rows + (size_t)i] =
          cols_102_dev[(size_t)c * (size_t)rows + (size_t)i];
    } else if (by < 96u) {
      const uint32_t slot = by - 64u;
      wit20_out[(size_t)slot * (size_t)rows + (size_t)i] = 0ull;
    }
  }
}

}  // namespace n3v2_cf

extern "C" int zkml_1to1_n3v2_bf16_sq_reduce(
    const uint16_t* codes,
    uint64_t* s_digs_out,
    uint64_t* s_carries_out,
    uint32_t* err_flag,
    uint32_t rows,
    uint32_t cols,
    void* stream) {
  (void)cudaGetLastError();
  if (codes == nullptr || s_digs_out == nullptr || err_flag == nullptr || rows == 0u ||
      cols == 0u) {
    return -1;
  }
  n3v2_cf::k_n3v2_bf16_sq_reduce<<<rows, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      codes, s_digs_out, s_carries_out, err_flag, rows, cols);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_field_sq_reduce(
    const uint64_t* vals,
    uint64_t* s_digs_out,
    uint64_t* s_carries_out,
    uint32_t* err_flag,
    uint64_t p2_scale,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_abs_bits,
    void* stream) {
  (void)cudaGetLastError();
  if (vals == nullptr || s_digs_out == nullptr || err_flag == nullptr || rows == 0u ||
      cols == 0u || max_abs_bits == 0u || max_abs_bits > 35u || p2_scale >= fasr::GL_P) {
    return -1;
  }
  n3v2_cf::k_n3v2_field_sq_reduce<<<rows, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      vals, s_digs_out, s_carries_out, err_flag, p2_scale, rows, cols, max_abs_bits);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_row_witness(
    const uint64_t* s_digs_in,
    const uint64_t* s_carries_in,
    uint64_t* cols_out,
    uint64_t* u_out,
    uint64_t* lo_out,
    uint64_t* hi_out,
    uint64_t* r_out,
    uint32_t* err_flag,
    uint32_t rows,
    uint32_t is_x0,
    uint64_t inv_2_14,
    void* stream) {
  (void)cudaGetLastError();
  if (s_digs_in == nullptr || err_flag == nullptr || rows == 0u || is_x0 > 1u ||
      inv_2_14 >= fasr::GL_P) {
    return -1;
  }
  if (is_x0 == 0u && cols_out != nullptr && s_carries_in == nullptr) {
    return -1;
  }
  const uint32_t blocks = (rows + n3v2_cf::N3V2_TPB - 1u) / n3v2_cf::N3V2_TPB;
  n3v2_cf::k_n3v2_row_witness<<<blocks, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      s_digs_in, s_carries_in, cols_out, u_out, lo_out, hi_out, r_out, err_flag, rows, is_x0,
      inv_2_14);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ut_bf16_contract(
    const uint16_t* codes,
    const uint64_t* eq_e3,
    const uint64_t* lam5_e3,
    uint64_t* out_e3,
    uint32_t* err_flag,
    uint32_t nd,
    uint32_t ns,
    uint32_t phase,
    void* stream) {
  (void)cudaGetLastError();
  if (codes == nullptr || eq_e3 == nullptr || lam5_e3 == nullptr || out_e3 == nullptr ||
      err_flag == nullptr || nd == 0u || nd > 16u || ns == 0u || ns > 24u || phase > 1u) {
    return -1;
  }
  const uint32_t grid = (phase == 0u) ? (1u << nd) : (1u << ns);
  n3v2_cf::k_n3v2_ut_bf16_contract<<<grid, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      codes, eq_e3, lam5_e3, out_e3, err_flag, nd, ns, phase);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ut_x0_col_round(
    const uint64_t* x0_cur,
    const uint64_t* eq_tau_e3,
    uint64_t* partials_e3,
    uint32_t* err_flag,
    uint64_t p2_scale,
    uint32_t rows,
    uint32_t cur_cols,
    uint32_t is_base_u64,
    void* stream) {
  (void)cudaGetLastError();
  if (x0_cur == nullptr || eq_tau_e3 == nullptr || partials_e3 == nullptr || err_flag == nullptr ||
      rows == 0u || cur_cols < 2u || (cur_cols & (cur_cols - 1u)) != 0u || is_base_u64 > 1u ||
      p2_scale >= fasr::GL_P) {
    return -1;
  }
  const uint64_t total_pairs = (uint64_t)rows * (uint64_t)(cur_cols >> 1);
  uint64_t blocks64 = (total_pairs + n3v2_cf::N3V2_TPB - 1ull) / n3v2_cf::N3V2_TPB;
  if (blocks64 == 0ull) {
    blocks64 = 1ull;
  }
  if (blocks64 > n3v2_cf::N3V2_X0_ROUND_MAX_BLOCKS) {
    blocks64 = n3v2_cf::N3V2_X0_ROUND_MAX_BLOCKS;
  }
  n3v2_cf::k_n3v2_ut_x0_col_round<<<(uint32_t)blocks64, n3v2_cf::N3V2_TPB, 0,
                                    (cudaStream_t)stream>>>(
      x0_cur, eq_tau_e3, partials_e3, err_flag, p2_scale, rows, cur_cols, is_base_u64);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ut_x0_col_fold(
    const uint64_t* x0_cur,
    uint64_t* x0_next,
    uint64_t p2_scale,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t rows,
    uint32_t cur_cols,
    uint32_t is_base_u64,
    void* stream) {
  (void)cudaGetLastError();
  if (x0_cur == nullptr || x0_next == nullptr || x0_cur == x0_next || rows == 0u ||
      cur_cols < 2u || (cur_cols & (cur_cols - 1u)) != 0u || is_base_u64 > 3u ||
      p2_scale >= fasr::GL_P || r0 >= fasr::GL_P || r1 >= fasr::GL_P || r2 >= fasr::GL_P) {
    return -1;
  }
  if ((is_base_u64 & 2u) != 0u && (cur_cols != 2u || (rows & (rows - 1u)) != 0u)) {
    return -1;
  }
  const uint64_t total_pairs = (uint64_t)rows * (uint64_t)(cur_cols >> 1);
  uint64_t blocks64 = (total_pairs + n3v2_cf::N3V2_TPB - 1ull) / n3v2_cf::N3V2_TPB;
  if (blocks64 == 0ull) {
    blocks64 = 1ull;
  }
  if (blocks64 > 65535ull) {
    blocks64 = 65535ull;
  }
  n3v2_cf::k_n3v2_ut_x0_col_fold<<<(uint32_t)blocks64, n3v2_cf::N3V2_TPB, 0,
                                   (cudaStream_t)stream>>>(
      x0_cur, x0_next, p2_scale, r0, r1, r2, rows, cur_cols, is_base_u64);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ub_init_e3(
    const uint64_t* u_col,
    const uint64_t* cols_in,
    const uint64_t* eq_zeta_msb,
    uint64_t* tabs_e3,
    uint64_t* eq_lsb_e3,
    uint32_t ns,
    uint32_t is_x0,
    void* stream) {
  (void)cudaGetLastError();
  if (u_col == nullptr || cols_in == nullptr || eq_zeta_msb == nullptr || tabs_e3 == nullptr ||
      eq_lsb_e3 == nullptr || ns == 0u || ns > 24u || is_x0 > 1u) {
    return -1;
  }
  const uint32_t rows = 1u << ns;
  const uint32_t bx = (rows + n3v2_cf::N3V2_TPB - 1u) / n3v2_cf::N3V2_TPB;
  const dim3 grid(bx, 109u, 1u);
  n3v2_cf::k_n3v2_ub_init_e3<<<grid, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      u_col, cols_in, eq_zeta_msb, tabs_e3, eq_lsb_e3, ns, is_x0);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ub_round(
    const uint64_t* tabs_e3,
    const uint64_t* eq_e3,
    const uint64_t* m_cols_e3,
    const uint64_t* delta_e3,
    uint64_t* partials_e3,
    uint32_t cur_len,
    uint32_t round_j,
    uint32_t deg,
    void* stream) {
  (void)cudaGetLastError();
  if (tabs_e3 == nullptr || eq_e3 == nullptr || m_cols_e3 == nullptr || delta_e3 == nullptr ||
      partials_e3 == nullptr || cur_len < 2u || (cur_len & (cur_len - 1u)) != 0u || deg == 0u ||
      deg > 5u) {
    return -1;
  }
  const uint32_t pairs = cur_len >> 1;
  uint32_t blocks = (pairs + n3v2_cf::N3V2_UB_TPB - 1u) / n3v2_cf::N3V2_UB_TPB;
  if (blocks == 0u) {
    blocks = 1u;
  }
  if (blocks > n3v2_cf::N3V2_UB_ROUND_MAX_BLOCKS) {
    blocks = n3v2_cf::N3V2_UB_ROUND_MAX_BLOCKS;
  }
  const dim3 grid(blocks, deg + 1u, 1u);
  n3v2_cf::k_n3v2_ub_round<<<grid, n3v2_cf::N3V2_UB_TPB, 0, (cudaStream_t)stream>>>(
      tabs_e3, eq_e3, m_cols_e3, delta_e3, partials_e3, cur_len, round_j, deg);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_ub_fold(
    const uint64_t* tabs_in,
    const uint64_t* eq_in,
    const uint64_t* m_cols_e3,
    uint64_t* tabs_out,
    uint64_t* eq_out,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t cur_len,
    uint32_t round_j,
    void* stream) {
  (void)cudaGetLastError();
  if (tabs_in == nullptr || eq_in == nullptr || m_cols_e3 == nullptr || tabs_out == nullptr ||
      eq_out == nullptr || tabs_in == tabs_out || eq_in == eq_out || cur_len < 2u ||
      (cur_len & (cur_len - 1u)) != 0u || r0 >= fasr::GL_P || r1 >= fasr::GL_P ||
      r2 >= fasr::GL_P) {
    return -1;
  }
  const uint32_t next_len = cur_len >> 1;
  const uint32_t bx = (next_len + n3v2_cf::N3V2_TPB - 1u) / n3v2_cf::N3V2_TPB;
  const dim3 grid(bx, 109u, 1u);
  n3v2_cf::k_n3v2_ub_fold<<<grid, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      tabs_in, eq_in, m_cols_e3, tabs_out, eq_out, r0, r1, r2, cur_len, round_j);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_reduce_partials(
    const uint64_t* partials_e3,
    uint64_t* out_e3,
    uint32_t n_blocks,
    uint32_t n_pts,
    void* stream) {
  (void)cudaGetLastError();
  if (partials_e3 == nullptr || out_e3 == nullptr || n_blocks == 0u || n_pts == 0u ||
      n_pts > 8u) {
    return -1;
  }
  n3v2_cf::k_n3v2_reduce_partials<<<n_pts, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      partials_e3, out_e3, n_blocks, n_pts);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_n3v2_pack_x0_rtie_wit(
    const uint64_t* cols_102_dev,
    uint64_t* wit17_out,
    uint64_t* wit20_out,
    uint32_t ns,
    void* stream) {
  (void)cudaGetLastError();
  if (cols_102_dev == nullptr || wit17_out == nullptr || wit20_out == nullptr || ns == 0u ||
      ns > 24u) {
    return -1;
  }
  const uint32_t rows = 1u << ns;
  const uint32_t bx = (rows + n3v2_cf::N3V2_TPB - 1u) / n3v2_cf::N3V2_TPB;
  const dim3 grid(bx, 96u, 1u);
  n3v2_cf::k_n3v2_pack_x0_rtie_wit<<<grid, n3v2_cf::N3V2_TPB, 0, (cudaStream_t)stream>>>(
      cols_102_dev, wit17_out, wit20_out, ns);
  return (int)cudaGetLastError();
}
