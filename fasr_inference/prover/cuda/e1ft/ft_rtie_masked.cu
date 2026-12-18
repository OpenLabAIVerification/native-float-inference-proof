#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace rtie_cf {

using fasr::GL_P;
using fasr::ext3;
using fasr::e3_add;
using fasr::e3_from_base;
using fasr::e3_mul;
using fasr::e3_one;
using fasr::e3_sub;
using fasr::e3_zero;

// Error bit positions for err_flag:
//   bit 0: NON_CANON, bit 1: WIT_RANGE, bit 2: DEN_ZERO, bit 3: KAP_ZERO.
constexpr uint32_t RTIE_TPB = 256u;
constexpr uint32_t RTIE_ROUND_TPB = 128u;
constexpr uint32_t RTIE_MAX_DEPTH = 20u;

// Pure bitwise constant-flow zero test: returns 1u if x == 0 else 0u.
__device__ __forceinline__ uint32_t cf_is_zero_u64(uint64_t x) {
  const uint64_t nz = x | (0ull - x);
  return (uint32_t)((~nz) >> 63);
}

// Constant-flow >= test via PTX setp + selp (allowed under DEC-62): returns 1u if a >= b else 0u.
__device__ __forceinline__ uint32_t cf_is_ge_u64(uint64_t a, uint64_t b) {
  uint32_t res;
  asm("{\n\t.reg .pred p;\n\t"
      "setp.ge.u64 p, %1, %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}\n\t"
      : "=r"(res)
      : "l"(a), "l"(b));
  return res;
}

// Pure bitwise mux: returns t_val if (cond & 1u) != 0 else f_val.
__device__ __forceinline__ uint64_t cf_sel_u64(uint32_t cond, uint64_t t_val, uint64_t f_val) {
  const uint64_t mask = 0ull - (uint64_t)(cond & 1u);
  return (t_val & mask) | (f_val & ~mask);
}

__device__ __forceinline__ uint32_t cf_e3_is_zero(ext3 a) {
  return cf_is_zero_u64(a.c0 | a.c1 | a.c2);
}

__device__ __forceinline__ uint32_t cf_e3_non_canon(ext3 a) {
  return cf_is_ge_u64(a.c0, GL_P) | cf_is_ge_u64(a.c1, GL_P) | cf_is_ge_u64(a.c2, GL_P);
}

__device__ __forceinline__ ext3 cf_e3_safe(uint32_t non_canon, ext3 a) {
  return ext3{
      cf_sel_u64(non_canon, 0ull, a.c0),
      cf_sel_u64(non_canon, 0ull, a.c1),
      cf_sel_u64(non_canon, 0ull, a.c2),
  };
}

__device__ __forceinline__ ext3 ld_e3(const uint64_t* base_ptr, size_t idx) {
  const uint64_t* p = base_ptr + 3 * idx;
  return ext3{p[0], p[1], p[2]};
}

__device__ __forceinline__ void st_e3(uint64_t* base_ptr, size_t idx, ext3 v) {
  uint64_t* p = base_ptr + 3 * idx;
  p[0] = v.c0;
  p[1] = v.c1;
  p[2] = v.c2;
}

__device__ __forceinline__ ext3 e3_kappa(ext3 r) {
  return e3_mul(r, e3_sub(e3_one(), r));
}

__device__ __forceinline__ ext3 e3_lerp(ext3 v0, ext3 v1, ext3 r) {
  const ext3 one_m = e3_sub(e3_one(), r);
  return e3_add(e3_mul(one_m, v0), e3_mul(r, v1));
}

__device__ __forceinline__ ext3 eval_poly_cf(
    const uint64_t* poly_ptr, uint32_t deg, ext3 x, uint32_t* nc_acc) {
  ext3 acc = e3_zero();
  ext3 xp = e3_one();
  for (uint32_t d = 0u; d <= deg; ++d) {
    const ext3 c_raw = ld_e3(poly_ptr, (size_t)d);
    const uint32_t nc = cf_e3_non_canon(c_raw);
    *nc_acc |= nc;
    acc = e3_add(acc, e3_mul(cf_e3_safe(nc, c_raw), xp));
    xp = e3_mul(xp, x);
  }
  return acc;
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

// 1. Build 2 * n_real leaves (real half + pad unit (0, 1)) for W (is_tab=0) or T (is_tab=1).
//    raw_limb=0: 0xF6 odd-scale mode (v = 2*w + 1 < 2^max_mag_bits, w = v >> 1).
//    raw_limb=1: 0xF7 raw-limb mode (0 <= v < 2^max_mag_bits, w = v).
__global__ void k_rtie_build_leaves(
    const uint64_t* col_in,
    uint64_t* p_dst,
    uint64_t* q_dst,
    uint32_t* err_flag,
    uint64_t alpha0,
    uint64_t alpha1,
    uint64_t alpha2,
    uint32_t n_real,
    uint32_t is_tab,
    uint32_t max_mag_bits,
    uint32_t raw_limb) {
  __shared__ uint32_t s_err[RTIE_TPB];
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t n_total = n_real << 1;
  uint32_t bad = 0u;

  const ext3 alpha_raw = ext3{alpha0, alpha1, alpha2};
  const uint32_t nc_alpha = cf_e3_non_canon(alpha_raw);
  const ext3 alpha = cf_e3_safe(nc_alpha, alpha_raw);
  bad |= nc_alpha;

  if (idx < n_real) {
    const uint64_t v = col_in[idx];
    const uint32_t nc = cf_is_ge_u64(v, GL_P);
    if (is_tab == 0u) {
      const uint32_t bad_even = (raw_limb == 0u) ? (1u - (uint32_t)(v & 1ull)) : 0u;
      const uint64_t limit = 1ull << max_mag_bits;
      const uint32_t bad_rng = cf_is_ge_u64(v, limit);
      const uint64_t w_raw = (raw_limb == 0u) ? (v >> 1) : v;
      const uint64_t w_safe = cf_sel_u64(nc, 0ull, w_raw);
      const ext3 p = e3_one();
      const ext3 q = e3_sub(alpha, e3_from_base(w_safe));
      st_e3(p_dst, (size_t)idx, p);
      st_e3(q_dst, (size_t)idx, q);
      bad |= nc | ((bad_even | bad_rng) << 1);
    } else {
      const uint64_t m_safe = cf_sel_u64(nc, 0ull, v);
      const ext3 p = e3_from_base(m_safe);
      const ext3 q = e3_sub(alpha, e3_from_base((uint64_t)idx));
      st_e3(p_dst, (size_t)idx, p);
      st_e3(q_dst, (size_t)idx, q);
      bad |= nc;
    }
  } else if (idx < n_total) {
    st_e3(p_dst, (size_t)idx, e3_zero());
    st_e3(q_dst, (size_t)idx, e3_one());
  }

  cta_or_err_and_scrub<RTIE_TPB>(s_err, bad, err_flag);
}

// 2. Binary fraction-tree merge: 2 * n_out -> n_out pairs (p0*q1 + p1*q0, q0*q1).
__global__ void k_rtie_merge_level(
    const uint64_t* p_src,
    const uint64_t* q_src,
    uint64_t* p_dst,
    uint64_t* q_dst,
    uint32_t* err_flag,
    uint32_t n_out) {
  __shared__ uint32_t s_err[RTIE_TPB];
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;

  if (idx < n_out) {
    const size_t i0 = (size_t)idx << 1;
    const size_t i1 = i0 + 1u;
    const ext3 p0_r = ld_e3(p_src, i0);
    const ext3 q0_r = ld_e3(q_src, i0);
    const ext3 p1_r = ld_e3(p_src, i1);
    const ext3 q1_r = ld_e3(q_src, i1);
    const uint32_t nc =
        cf_e3_non_canon(p0_r) | cf_e3_non_canon(q0_r) | cf_e3_non_canon(p1_r) | cf_e3_non_canon(q1_r);
    bad |= nc;
    const ext3 p0 = cf_e3_safe(nc, p0_r);
    const ext3 q0 = cf_e3_safe(nc, q0_r);
    const ext3 p1 = cf_e3_safe(nc, p1_r);
    const ext3 q1 = cf_e3_safe(nc, q1_r);
    const ext3 p_new = e3_add(e3_mul(p0, q1), e3_mul(p1, q0));
    const ext3 q_new = e3_mul(q0, q1);
    st_e3(p_dst, (size_t)idx, p_new);
    st_e3(q_dst, (size_t)idx, q_new);
  }

  cta_or_err_and_scrub<RTIE_TPB>(s_err, bad, err_flag);
}

// 3. Blind top root (P_0, Q_0) with secret (c_0, d_0):
//    secret an_ad_buf = [P_0 + c_0*Q_0, 0, Q_0, 1], public unit_out = [(P_0 + c_0*Q_0)*d_0, Q_0*d_0].
__global__ void k_rtie_unit_root(
    const uint64_t* p_top,
    const uint64_t* q_top,
    const uint64_t* blind_cd,
    uint64_t* an_ad_buf,
    uint64_t* unit_out,
    uint32_t* err_flag) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  const ext3 p0_r = ld_e3(p_top, 0u);
  const ext3 q0_r = ld_e3(q_top, 0u);
  const ext3 cb_r = ld_e3(blind_cd, 0u);
  const ext3 db_r = ld_e3(blind_cd, 1u);
  const uint32_t nc =
      cf_e3_non_canon(p0_r) | cf_e3_non_canon(q0_r) | cf_e3_non_canon(cb_r) | cf_e3_non_canon(db_r);
  const ext3 p0 = cf_e3_safe(nc, p0_r);
  const ext3 q0 = cf_e3_safe(nc, q0_r);
  const ext3 cb = cf_e3_safe(nc, cb_r);
  const ext3 db = cf_e3_safe(nc, db_r);

  const ext3 an0 = e3_add(p0, e3_mul(cb, q0));
  const ext3 ad0 = q0;
  const ext3 un0 = e3_mul(an0, db);
  const ext3 ud0 = e3_mul(ad0, db);
  const uint32_t z_den = cf_e3_is_zero(q0) | cf_e3_is_zero(db) | cf_e3_is_zero(ud0);

  st_e3(an_ad_buf, 0u, an0);
  st_e3(an_ad_buf, 1u, e3_zero());
  st_e3(an_ad_buf, 2u, ad0);
  st_e3(an_ad_buf, 3u, e3_one());
  st_e3(an_ad_buf, 4u, db);
  st_e3(an_ad_buf, 5u, e3_one());
  st_e3(an_ad_buf, 6u, cb);
  st_e3(an_ad_buf, 7u, e3_zero());
  st_e3(unit_out, 0u, un0);
  st_e3(unit_out, 1u, ud0);

  const uint32_t err_bits = nc | (z_den << 2);
  atomicOr(err_flag, err_bits);
}

// 4. Ragged level A (is_b=0) or B (is_b=1), k = 1 variable:
//    phase=0 -> computes public mu_t = (1-z0)*M(0) + z0*M(1) in out_msg[0..3].
//    phase=1 -> computes public [G(0), G(2), G(3), G(4)] in out_msg[0..12].
__global__ void k_rtie_ragged_round(
    const uint64_t* x_arr,
    const uint64_t* y_arr,
    const uint64_t* z_arr,
    const uint64_t* u_mask,
    const uint64_t* m_poly,
    const uint64_t* prev_off_p,
    const uint64_t* prev_off_q,
    uint64_t* out_msg,
    uint32_t* err_flag,
    uint64_t z0_0,
    uint64_t z0_1,
    uint64_t z0_2,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint64_t eps0,
    uint64_t eps1,
    uint64_t eps2,
    uint32_t is_b,
    uint32_t phase) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  uint32_t nc = 0u;
  const ext3 z0_r = ext3{z0_0, z0_1, z0_2};
  const ext3 lam_r = ext3{lam0, lam1, lam2};
  const ext3 eps_r = ext3{eps0, eps1, eps2};
  nc |= cf_e3_non_canon(z0_r) | cf_e3_non_canon(lam_r) | cf_e3_non_canon(eps_r);
  const ext3 z0 = cf_e3_safe(nc, z0_r);
  const ext3 lam = cf_e3_safe(nc, lam_r);
  const ext3 eps = cf_e3_safe(nc, eps_r);

  if (phase == 0u) {
    const ext3 m0 = eval_poly_cf(m_poly, 4u, e3_zero(), &nc);
    const ext3 m1 = eval_poly_cf(m_poly, 4u, e3_one(), &nc);
    const ext3 mu_t = e3_lerp(m0, m1, z0);
    st_e3(out_msg, 0u, mu_t);
    atomicOr(err_flag, nc);
    return;
  }

  const ext3 x0_r = ld_e3(x_arr, 0u);
  const ext3 x1_r = ld_e3(x_arr, 1u);
  const ext3 y0_r = ld_e3(y_arr, 0u);
  const ext3 y1_r = ld_e3(y_arr, 1u);
  const ext3 z0a_r = ld_e3(z_arr, 0u);
  const ext3 z1a_r = ld_e3(z_arr, 1u);
  const ext3 u0_r = ld_e3(u_mask, 0u);
  const ext3 u1_r = ld_e3(u_mask, 1u);
  const ext3 u2_r = ld_e3(u_mask, 2u);
  nc |= cf_e3_non_canon(x0_r) | cf_e3_non_canon(x1_r) | cf_e3_non_canon(y0_r) |
        cf_e3_non_canon(y1_r) | cf_e3_non_canon(z0a_r) | cf_e3_non_canon(z1a_r) |
        cf_e3_non_canon(u0_r) | cf_e3_non_canon(u1_r) | cf_e3_non_canon(u2_r);
  const ext3 x0 = cf_e3_safe(nc, x0_r);
  const ext3 x1 = cf_e3_safe(nc, x1_r);
  const ext3 y0 = cf_e3_safe(nc, y0_r);
  const ext3 y1 = cf_e3_safe(nc, y1_r);
  const ext3 z0a = cf_e3_safe(nc, z0a_r);
  const ext3 z1a = cf_e3_safe(nc, z1a_r);
  const ext3 u0 = cf_e3_safe(nc, u0_r);
  const ext3 u1 = cf_e3_safe(nc, u1_r);
  const ext3 u2 = cf_e3_safe(nc, u2_r);

  ext3 off_in = e3_zero();
  if (is_b != 0u) {
    const ext3 op_r = ld_e3(prev_off_p, 0u);
    const ext3 oq_r = ld_e3(prev_off_q, 0u);
    nc |= cf_e3_non_canon(op_r) | cf_e3_non_canon(oq_r);
    off_in = e3_add(cf_e3_safe(nc, op_r), e3_mul(lam, cf_e3_safe(nc, oq_r)));
  }

  for (uint32_t slot = 0u; slot < 4u; ++slot) {
    const uint64_t x_u64 = (slot == 0u) ? 0ull : (uint64_t)(slot + 1u);
    const ext3 xv_pt = e3_from_base(x_u64);
    const ext3 kap = e3_kappa(xv_pt);
    const ext3 xv = e3_add(e3_lerp(x0, x1, xv_pt), e3_mul(kap, u0));
    const ext3 yv = e3_add(e3_lerp(y0, y1, xv_pt), e3_mul(kap, u1));
    const ext3 zv = e3_add(e3_lerp(z0a, z1a, xv_pt), e3_mul(kap, u2));
    ext3 sv;
    if (is_b == 0u) {
      sv = e3_mul(e3_add(xv, e3_mul(lam, yv)), zv);
    } else {
      sv = e3_add(e3_add(xv, e3_mul(zv, yv)), e3_add(e3_mul(lam, yv), off_in));
    }
    const ext3 mv = eval_poly_cf(m_poly, 4u, xv_pt, &nc);
    st_e3(out_msg, (size_t)slot, e3_add(e3_mul(eps, sv), mv));
  }
  atomicOr(err_flag, nc);
}

// 5. Ragged children at challenge rho + update secret off_p, off_q, outer_eval.
__global__ void k_rtie_ragged_children(
    const uint64_t* x_arr,
    const uint64_t* y_arr,
    const uint64_t* z_arr,
    const uint64_t* u_mask,
    const uint64_t* m_poly,
    uint64_t* out_ch,
    uint64_t* off_p_buf,
    uint64_t* off_q_buf,
    uint64_t* outer_eval_buf,
    uint32_t* err_flag,
    uint64_t rho0,
    uint64_t rho1,
    uint64_t rho2) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  uint32_t nc = 0u;
  const ext3 rho_r = ext3{rho0, rho1, rho2};
  const ext3 x0_r = ld_e3(x_arr, 0u);
  const ext3 x1_r = ld_e3(x_arr, 1u);
  const ext3 y0_r = ld_e3(y_arr, 0u);
  const ext3 y1_r = ld_e3(y_arr, 1u);
  const ext3 z0_r = ld_e3(z_arr, 0u);
  const ext3 z1_r = ld_e3(z_arr, 1u);
  const ext3 u0_r = ld_e3(u_mask, 0u);
  const ext3 u1_r = ld_e3(u_mask, 1u);
  const ext3 u2_r = ld_e3(u_mask, 2u);
  nc |= cf_e3_non_canon(rho_r) | cf_e3_non_canon(x0_r) | cf_e3_non_canon(x1_r) |
        cf_e3_non_canon(y0_r) | cf_e3_non_canon(y1_r) | cf_e3_non_canon(z0_r) |
        cf_e3_non_canon(z1_r) | cf_e3_non_canon(u0_r) | cf_e3_non_canon(u1_r) |
        cf_e3_non_canon(u2_r);
  const ext3 rho = cf_e3_safe(nc, rho_r);
  const ext3 kap = e3_kappa(rho);
  const uint32_t bad_kap = cf_e3_is_zero(kap);

  const ext3 u0 = cf_e3_safe(nc, u0_r);
  const ext3 u1 = cf_e3_safe(nc, u1_r);
  const ext3 u2 = cf_e3_safe(nc, u2_r);
  const ext3 c0 = e3_add(e3_lerp(cf_e3_safe(nc, x0_r), cf_e3_safe(nc, x1_r), rho), e3_mul(kap, u0));
  const ext3 c1 = e3_add(e3_lerp(cf_e3_safe(nc, y0_r), cf_e3_safe(nc, y1_r), rho), e3_mul(kap, u1));
  const ext3 c2 = e3_add(e3_lerp(cf_e3_safe(nc, z0_r), cf_e3_safe(nc, z1_r), rho), e3_mul(kap, u2));
  st_e3(out_ch, 0u, c0);
  st_e3(out_ch, 1u, c1);
  st_e3(out_ch, 2u, c2);

  st_e3(off_p_buf, 0u, e3_mul(kap, u0));
  st_e3(off_q_buf, 0u, e3_mul(kap, u1));
  st_e3(outer_eval_buf, 0u, eval_poly_cf(m_poly, 4u, rho, &nc));

  atomicOr(err_flag, nc | (bad_kap << 3));
}

// 6. Split 2*n_par child layer elements into even/odd arrays (p0, q0, p1, q1) on device.
__global__ void k_rtie_split_pairs(
    const uint64_t* p_in,
    const uint64_t* q_in,
    uint64_t* p0_dst,
    uint64_t* q0_dst,
    uint64_t* p1_dst,
    uint64_t* q1_dst,
    uint32_t n_par) {
  const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < n_par) {
    const size_t i0 = (size_t)m << 1;
    st_e3(p0_dst, (size_t)m, ld_e3(p_in, i0));
    st_e3(q0_dst, (size_t)m, ld_e3(q_in, i0));
    st_e3(p1_dst, (size_t)m, ld_e3(p_in, i0 + 1u));
    st_e3(q1_dst, (size_t)m, ld_e3(q_in, i0 + 1u));
  }
}

// 7. Deep level preparation (1 block, 1 thread):
//    Computes secret off_in = prev_off_p + lam*prev_off_q, secret suffix_buf[0..j+1],
//    zeroes secret prefix_buf, and writes ONLY public mu_t = suffix_buf[0] to mu_out.
__global__ void k_rtie_deep_prep(
    const uint64_t* z_coords,
    const uint64_t* prev_off_p,
    const uint64_t* prev_off_q,
    const uint64_t* m_polys,
    uint64_t* off_in_buf,
    uint64_t* prefix_buf,
    uint64_t* suffix_buf,
    uint64_t* mu_out,
    uint32_t* err_flag,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint32_t j_vars) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  uint32_t nc = 0u;
  const ext3 lam_r = ext3{lam0, lam1, lam2};
  const ext3 op_r = ld_e3(prev_off_p, 0u);
  const ext3 oq_r = ld_e3(prev_off_q, 0u);
  nc |= cf_e3_non_canon(lam_r) | cf_e3_non_canon(op_r) | cf_e3_non_canon(oq_r);
  const ext3 lam = cf_e3_safe(nc, lam_r);
  const ext3 off_in = e3_add(cf_e3_safe(nc, op_r), e3_mul(lam, cf_e3_safe(nc, oq_r)));
  st_e3(off_in_buf, 0u, off_in);
  st_e3(prefix_buf, 0u, e3_zero());

  ext3 running = e3_zero();
  st_e3(suffix_buf, (size_t)j_vars, running);
  for (uint32_t step = 0u; step < j_vars; ++step) {
    const uint32_t i = j_vars - 1u - step;
    const uint32_t deg = (i + 1u == j_vars) ? 4u : 3u;
    const uint64_t* mp = m_polys + (size_t)i * 15u;  // 5 ext3 per polynomial stride
    const ext3 zi_r = ld_e3(z_coords, (size_t)i);
    nc |= cf_e3_non_canon(zi_r);
    const ext3 zi = cf_e3_safe(nc, zi_r);
    const ext3 m0 = eval_poly_cf(mp, deg, e3_zero(), &nc);
    const ext3 m1 = eval_poly_cf(mp, deg, e3_one(), &nc);
    running = e3_add(running, e3_lerp(m0, m1, zi));
    st_e3(suffix_buf, (size_t)i, running);
  }
  st_e3(mu_out, 0u, running);
  atomicOr(err_flag, nc);
}

// 8. Build eq(z_coords[0..n_vars], .) table of length (1 << n_vars) on device.
__global__ void k_rtie_eq_table(
    const uint64_t* z_coords,
    uint64_t* eq_buf,
    uint32_t* err_flag,
    uint32_t n_vars) {
  __shared__ uint32_t s_err[RTIE_TPB];
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = 1u << n_vars;
  uint32_t bad = 0u;

  if (idx < total) {
    ext3 w = e3_one();
    for (uint32_t b = 0u; b < n_vars; ++b) {
      const ext3 zb_r = ld_e3(z_coords, (size_t)b);
      const uint32_t nc = cf_e3_non_canon(zb_r);
      bad |= nc;
      const ext3 zb = cf_e3_safe(nc, zb_r);
      const ext3 factor = ((idx >> b) & 1u) ? zb : e3_sub(e3_one(), zb);
      w = e3_mul(w, factor);
    }
    st_e3(eq_buf, (size_t)idx, w);
  }

  cta_or_err_and_scrub<RTIE_TPB>(s_err, bad, err_flag);
}

// 9. Deep level round partial sums S_i(x) for x in {0, 2, 3 (, 4)} (indexed by public blockIdx.y).
//    1 accumulator per CTA -> low registers, 0 spills. SMEM fully scrubbed before return.
__global__ void k_rtie_deep_round(
    const uint64_t* p0_src,
    const uint64_t* q0_src,
    const uint64_t* p1_src,
    const uint64_t* q1_src,
    const uint64_t* eq_buf,
    const uint64_t* u_mask,
    uint64_t* part_buf,
    uint32_t* err_flag,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint32_t pairs,
    uint32_t is_last) {
  __shared__ uint64_t s_acc[3u * RTIE_ROUND_TPB];
  __shared__ uint32_t s_err[RTIE_ROUND_TPB];
  const uint32_t tid = threadIdx.x;
  const uint32_t by = blockIdx.y;
  uint32_t bad = 0u;

  const ext3 lam_r = ext3{lam0, lam1, lam2};
  const uint32_t nc_lam = cf_e3_non_canon(lam_r);
  bad |= nc_lam;
  const ext3 lam = cf_e3_safe(nc_lam, lam_r);

  const uint64_t x_u64 = (by == 0u) ? 0ull : (uint64_t)(by + 1u);
  const ext3 x_e3 = e3_from_base(x_u64);
  const ext3 one_m = e3_sub(e3_one(), x_e3);

  ext3 ku0 = e3_zero();
  ext3 ku1 = e3_zero();
  ext3 ku2 = e3_zero();
  ext3 ku3 = e3_zero();
  if (is_last != 0u) {
    const ext3 kap = e3_kappa(x_e3);
    const ext3 u0_r = ld_e3(u_mask, 0u);
    const ext3 u1_r = ld_e3(u_mask, 1u);
    const ext3 u2_r = ld_e3(u_mask, 2u);
    const ext3 u3_r = ld_e3(u_mask, 3u);
    const uint32_t ncu =
        cf_e3_non_canon(u0_r) | cf_e3_non_canon(u1_r) | cf_e3_non_canon(u2_r) | cf_e3_non_canon(u3_r);
    bad |= ncu;
    ku0 = e3_mul(kap, cf_e3_safe(ncu, u0_r));
    ku1 = e3_mul(kap, cf_e3_safe(ncu, u1_r));
    ku2 = e3_mul(kap, cf_e3_safe(ncu, u2_r));
    ku3 = e3_mul(kap, cf_e3_safe(ncu, u3_r));
  }

  ext3 acc = e3_zero();
  const uint32_t gtid = blockIdx.x * blockDim.x + tid;
  const uint32_t gstride = gridDim.x * blockDim.x;
  for (uint32_t m = gtid; m < pairs; m += gstride) {
    const size_t i0 = (size_t)m << 1;
    const size_t i1 = i0 + 1u;

    const ext3 p00_r = ld_e3(p0_src, i0);
    const ext3 p01_r = ld_e3(p0_src, i1);
    const ext3 q00_r = ld_e3(q0_src, i0);
    const ext3 q01_r = ld_e3(q0_src, i1);
    const ext3 p10_r = ld_e3(p1_src, i0);
    const ext3 p11_r = ld_e3(p1_src, i1);
    const ext3 q10_r = ld_e3(q1_src, i0);
    const ext3 q11_r = ld_e3(q1_src, i1);
    const ext3 eq_r = ld_e3(eq_buf, (size_t)m);

    const uint32_t ncm = cf_e3_non_canon(p00_r) | cf_e3_non_canon(p01_r) |
                         cf_e3_non_canon(q00_r) | cf_e3_non_canon(q01_r) |
                         cf_e3_non_canon(p10_r) | cf_e3_non_canon(p11_r) |
                         cf_e3_non_canon(q10_r) | cf_e3_non_canon(q11_r) |
                         cf_e3_non_canon(eq_r);
    bad |= ncm;

    const ext3 a0 = e3_add(
        e3_add(e3_mul(one_m, cf_e3_safe(ncm, p00_r)), e3_mul(x_e3, cf_e3_safe(ncm, p01_r))), ku0);
    const ext3 b0 = e3_add(
        e3_add(e3_mul(one_m, cf_e3_safe(ncm, q00_r)), e3_mul(x_e3, cf_e3_safe(ncm, q01_r))), ku1);
    const ext3 a1 = e3_add(
        e3_add(e3_mul(one_m, cf_e3_safe(ncm, p10_r)), e3_mul(x_e3, cf_e3_safe(ncm, p11_r))), ku2);
    const ext3 b1 = e3_add(
        e3_add(e3_mul(one_m, cf_e3_safe(ncm, q10_r)), e3_mul(x_e3, cf_e3_safe(ncm, q11_r))), ku3);

    const ext3 rel = e3_add(
        e3_add(e3_mul(a0, b1), e3_mul(a1, b0)),
        e3_mul(lam, e3_mul(b0, b1)));
    acc = e3_add(acc, e3_mul(cf_e3_safe(ncm, eq_r), rel));
  }

  s_acc[3u * tid + 0u] = acc.c0;
  s_acc[3u * tid + 1u] = acc.c1;
  s_acc[3u * tid + 2u] = acc.c2;
  __syncthreads();
  for (uint32_t stride = RTIE_ROUND_TPB >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ext3 lo = ext3{s_acc[3u * tid], s_acc[3u * tid + 1u], s_acc[3u * tid + 2u]};
      const ext3 hi = ext3{
          s_acc[3u * (tid + stride)],
          s_acc[3u * (tid + stride) + 1u],
          s_acc[3u * (tid + stride) + 2u]};
      const ext3 sum = e3_add(lo, hi);
      s_acc[3u * tid + 0u] = sum.c0;
      s_acc[3u * tid + 1u] = sum.c1;
      s_acc[3u * tid + 2u] = sum.c2;
    }
    __syncthreads();
  }
  if (tid == 0u) {
    const size_t out_idx = (size_t)by * (size_t)gridDim.x + (size_t)blockIdx.x;
    st_e3(part_buf, out_idx, ext3{s_acc[0u], s_acc[1u], s_acc[2u]});
  }
  __syncthreads();
  // Explicit zero-scrub of secret accumulators in SMEM.
  s_acc[3u * tid + 0u] = 0ull;
  s_acc[3u * tid + 1u] = 0ull;
  s_acc[3u * tid + 2u] = 0ull;
  __syncthreads();

  cta_or_err_and_scrub<RTIE_ROUND_TPB>(s_err, bad, err_flag);
}

// 10. Deep round message finish (phase=0) or secret prefix update (phase=1).
__global__ void k_rtie_deep_finish_msg(
    const uint64_t* part_buf,
    const uint64_t* off_in_buf,
    uint64_t* prefix_buf,
    const uint64_t* suffix_buf,
    const uint64_t* m_polys,
    uint64_t* out_msg,
    uint64_t* outer_eval_buf,
    uint32_t* err_flag,
    uint64_t eps_or_r0,
    uint64_t eps_or_r1,
    uint64_t eps_or_r2,
    uint32_t n_blocks,
    uint32_t round_idx,
    uint32_t is_last,
    uint32_t phase) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  uint32_t nc = 0u;
  const uint32_t deg = (is_last != 0u) ? 4u : 3u;
  const uint64_t* mp = m_polys + (size_t)round_idx * 15u;
  const ext3 v_r = ext3{eps_or_r0, eps_or_r1, eps_or_r2};
  nc |= cf_e3_non_canon(v_r);
  const ext3 val = cf_e3_safe(nc, v_r);

  if (phase != 0u) {
    const ext3 pre_r = ld_e3(prefix_buf, 0u);
    nc |= cf_e3_non_canon(pre_r);
    const ext3 pre_new = e3_add(cf_e3_safe(nc, pre_r), eval_poly_cf(mp, deg, val, &nc));
    st_e3(prefix_buf, 0u, pre_new);
    if (is_last != 0u) {
      st_e3(outer_eval_buf, 0u, pre_new);
    }
    atomicOr(err_flag, nc);
    return;
  }

  const ext3 off_r = ld_e3(off_in_buf, 0u);
  const ext3 pre_r = ld_e3(prefix_buf, 0u);
  const ext3 suf_r = ld_e3(suffix_buf, (size_t)(round_idx + 1u));
  nc |= cf_e3_non_canon(off_r) | cf_e3_non_canon(pre_r) | cf_e3_non_canon(suf_r);
  const ext3 off_in = cf_e3_safe(nc, off_r);
  const ext3 pre = cf_e3_safe(nc, pre_r);
  const ext3 suf = cf_e3_safe(nc, suf_r);

  const uint32_t n_pts = (is_last != 0u) ? 4u : 3u;
  for (uint32_t slot = 0u; slot < n_pts; ++slot) {
    ext3 s_sum = e3_zero();
    const size_t base = (size_t)slot * (size_t)n_blocks;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
      const ext3 pb_r = ld_e3(part_buf, base + (size_t)b);
      nc |= cf_e3_non_canon(pb_r);
      s_sum = e3_add(s_sum, cf_e3_safe(nc, pb_r));
    }
    const uint64_t x_u64 = (slot == 0u) ? 0ull : (uint64_t)(slot + 1u);
    const ext3 mv = eval_poly_cf(mp, deg, e3_from_base(x_u64), &nc);
    const ext3 g_val = e3_add(e3_mul(val, e3_add(s_sum, off_in)), e3_add(e3_add(pre, mv), suf));
    st_e3(out_msg, (size_t)slot, g_val);
  }
  atomicOr(err_flag, nc);
}

// 11. Deep round fold by public r_chal; at is_last=1 (pairs=1) emits masked children [a0',b0',a1',b1'].
__global__ void k_rtie_deep_fold(
    const uint64_t* p0_src,
    const uint64_t* q0_src,
    const uint64_t* p1_src,
    const uint64_t* q1_src,
    const uint64_t* u_mask,
    uint64_t* p0_dst,
    uint64_t* q0_dst,
    uint64_t* p1_dst,
    uint64_t* q1_dst,
    uint64_t* out_ch,
    uint32_t* err_flag,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t pairs,
    uint32_t is_last) {
  __shared__ uint32_t s_err[RTIE_TPB];
  const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;

  const ext3 r_r = ext3{r0, r1, r2};
  const uint32_t ncr = cf_e3_non_canon(r_r);
  bad |= ncr;
  const ext3 r = cf_e3_safe(ncr, r_r);

  if (m < pairs) {
    const size_t i0 = (size_t)m << 1;
    const size_t i1 = i0 + 1u;
    const ext3 p00_r = ld_e3(p0_src, i0);
    const ext3 p01_r = ld_e3(p0_src, i1);
    const ext3 q00_r = ld_e3(q0_src, i0);
    const ext3 q01_r = ld_e3(q0_src, i1);
    const ext3 p10_r = ld_e3(p1_src, i0);
    const ext3 p11_r = ld_e3(p1_src, i1);
    const ext3 q10_r = ld_e3(q1_src, i0);
    const ext3 q11_r = ld_e3(q1_src, i1);
    const uint32_t ncm = cf_e3_non_canon(p00_r) | cf_e3_non_canon(p01_r) |
                         cf_e3_non_canon(q00_r) | cf_e3_non_canon(q01_r) |
                         cf_e3_non_canon(p10_r) | cf_e3_non_canon(p11_r) |
                         cf_e3_non_canon(q10_r) | cf_e3_non_canon(q11_r);
    bad |= ncm;

    const ext3 np0 = e3_lerp(cf_e3_safe(ncm, p00_r), cf_e3_safe(ncm, p01_r), r);
    const ext3 nq0 = e3_lerp(cf_e3_safe(ncm, q00_r), cf_e3_safe(ncm, q01_r), r);
    const ext3 np1 = e3_lerp(cf_e3_safe(ncm, p10_r), cf_e3_safe(ncm, p11_r), r);
    const ext3 nq1 = e3_lerp(cf_e3_safe(ncm, q10_r), cf_e3_safe(ncm, q11_r), r);
    st_e3(p0_dst, (size_t)m, np0);
    st_e3(q0_dst, (size_t)m, nq0);
    st_e3(p1_dst, (size_t)m, np1);
    st_e3(q1_dst, (size_t)m, nq1);

    if (is_last != 0u && m == 0u) {
      const ext3 kap = e3_kappa(r);
      const uint32_t bad_kap = cf_e3_is_zero(kap);
      const ext3 u0_r = ld_e3(u_mask, 0u);
      const ext3 u1_r = ld_e3(u_mask, 1u);
      const ext3 u2_r = ld_e3(u_mask, 2u);
      const ext3 u3_r = ld_e3(u_mask, 3u);
      const uint32_t ncu =
          cf_e3_non_canon(u0_r) | cf_e3_non_canon(u1_r) | cf_e3_non_canon(u2_r) | cf_e3_non_canon(u3_r);
      bad |= ncu | (bad_kap << 3);
      st_e3(out_ch, 0u, e3_add(np0, e3_mul(kap, cf_e3_safe(ncu, u0_r))));
      st_e3(out_ch, 1u, e3_add(nq0, e3_mul(kap, cf_e3_safe(ncu, u1_r))));
      st_e3(out_ch, 2u, e3_add(np1, e3_mul(kap, cf_e3_safe(ncu, u2_r))));
      st_e3(out_ch, 3u, e3_add(nq1, e3_mul(kap, cf_e3_safe(ncu, u3_r))));
    }
  }

  cta_or_err_and_scrub<RTIE_TPB>(s_err, bad, err_flag);
}

// 12. Update secret prev_off_p, prev_off_q on device after squeezing xi at end of deep level.
__global__ void k_rtie_deep_update_off(
    const uint64_t* u_mask,
    uint64_t* off_p_buf,
    uint64_t* off_q_buf,
    uint32_t* err_flag,
    uint64_t rlast0,
    uint64_t rlast1,
    uint64_t rlast2,
    uint64_t xi0,
    uint64_t xi1,
    uint64_t xi2) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) {
    return;
  }
  const ext3 rl_r = ext3{rlast0, rlast1, rlast2};
  const ext3 xi_r = ext3{xi0, xi1, xi2};
  const ext3 u0_r = ld_e3(u_mask, 0u);
  const ext3 u1_r = ld_e3(u_mask, 1u);
  const ext3 u2_r = ld_e3(u_mask, 2u);
  const ext3 u3_r = ld_e3(u_mask, 3u);
  const uint32_t nc = cf_e3_non_canon(rl_r) | cf_e3_non_canon(xi_r) | cf_e3_non_canon(u0_r) |
                      cf_e3_non_canon(u1_r) | cf_e3_non_canon(u2_r) | cf_e3_non_canon(u3_r);
  const ext3 kap = e3_kappa(cf_e3_safe(nc, rl_r));
  const uint32_t bad_kap = cf_e3_is_zero(kap);
  const ext3 xi = cf_e3_safe(nc, xi_r);
  const ext3 op = e3_mul(kap, e3_lerp(cf_e3_safe(nc, u0_r), cf_e3_safe(nc, u2_r), xi));
  const ext3 oq = e3_mul(kap, e3_lerp(cf_e3_safe(nc, u1_r), cf_e3_safe(nc, u3_r), xi));
  st_e3(off_p_buf, 0u, op);
  st_e3(off_q_buf, 0u, oq);
  atomicOr(err_flag, nc | (bad_kap << 3));
}

// 13. Pack secret RTIE O_end scalars (q = 1223..=1382, up to 160 scalars) into aligned 4-cell
//     oracle-6 home slots [c0, c1, c2, 0] in Class::Secret device memory.
__global__ void k_rtie_pack_oend_homes(
    const uint64_t* scalars_in,
    uint64_t* homes_out,
    uint32_t* err_flag,
    uint32_t n_scalars) {
  __shared__ uint32_t s_err[RTIE_TPB];
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;

  if (idx < n_scalars) {
    const ext3 v_r = ld_e3(scalars_in, (size_t)idx);
    const uint32_t nc = cf_e3_non_canon(v_r);
    bad |= nc;
    const ext3 v = cf_e3_safe(nc, v_r);
    uint64_t* dst = homes_out + 4u * (size_t)idx;
    dst[0] = v.c0;
    dst[1] = v.c1;
    dst[2] = v.c2;
    dst[3] = 0ull;
  }

  cta_or_err_and_scrub<RTIE_TPB>(s_err, bad, err_flag);
}

}  // namespace rtie_cf

// ---- C FFI launchers (k0 convention: extern "C" int zkml_1to1_*, (void)cudaGetLastError() first) ----

extern "C" int zkml_1to1_rtie_build_leaves_v2(
    const uint64_t* col_in,
    uint64_t* p_dst,
    uint64_t* q_dst,
    uint32_t* err_flag,
    uint64_t alpha0,
    uint64_t alpha1,
    uint64_t alpha2,
    uint32_t n_real,
    uint32_t is_tab,
    uint32_t max_mag_bits,
    uint32_t raw_limb,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_real == 0u || max_mag_bits == 0u || max_mag_bits >= 63u || raw_limb > 1u) {
    return -1;
  }
  const uint32_t n_total = n_real << 1;
  const uint32_t blocks = (n_total + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_build_leaves<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      col_in, p_dst, q_dst, err_flag, alpha0, alpha1, alpha2, n_real, is_tab, max_mag_bits,
      raw_limb);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_build_leaves(
    const uint64_t* col_in,
    uint64_t* p_dst,
    uint64_t* q_dst,
    uint32_t* err_flag,
    uint64_t alpha0,
    uint64_t alpha1,
    uint64_t alpha2,
    uint32_t n_real,
    uint32_t is_tab,
    uint32_t max_mag_bits,
    cudaStream_t stream) {
  return zkml_1to1_rtie_build_leaves_v2(
      col_in, p_dst, q_dst, err_flag, alpha0, alpha1, alpha2, n_real, is_tab, max_mag_bits, 0u,
      stream);
}

extern "C" int zkml_1to1_rtie_merge_level(
    const uint64_t* p_src,
    const uint64_t* q_src,
    uint64_t* p_dst,
    uint64_t* q_dst,
    uint32_t* err_flag,
    uint32_t n_out,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_out == 0u) {
    return -1;
  }
  const uint32_t blocks = (n_out + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_merge_level<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      p_src, q_src, p_dst, q_dst, err_flag, n_out);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_unit_root(
    const uint64_t* p_top,
    const uint64_t* q_top,
    const uint64_t* blind_cd,
    uint64_t* an_ad_buf,
    uint64_t* unit_out,
    uint32_t* err_flag,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  rtie_cf::k_rtie_unit_root<<<1, 1, 0, stream>>>(
      p_top, q_top, blind_cd, an_ad_buf, unit_out, err_flag);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_ragged_round(
    const uint64_t* x_arr,
    const uint64_t* y_arr,
    const uint64_t* z_arr,
    const uint64_t* u_mask,
    const uint64_t* m_poly,
    const uint64_t* prev_off_p,
    const uint64_t* prev_off_q,
    uint64_t* out_msg,
    uint32_t* err_flag,
    uint64_t z0_0,
    uint64_t z0_1,
    uint64_t z0_2,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint64_t eps0,
    uint64_t eps1,
    uint64_t eps2,
    uint32_t is_b,
    uint32_t phase,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  rtie_cf::k_rtie_ragged_round<<<1, 1, 0, stream>>>(
      x_arr, y_arr, z_arr, u_mask, m_poly, prev_off_p, prev_off_q, out_msg, err_flag,
      z0_0, z0_1, z0_2, lam0, lam1, lam2, eps0, eps1, eps2, is_b, phase);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_ragged_children(
    const uint64_t* x_arr,
    const uint64_t* y_arr,
    const uint64_t* z_arr,
    const uint64_t* u_mask,
    const uint64_t* m_poly,
    uint64_t* out_ch,
    uint64_t* off_p_buf,
    uint64_t* off_q_buf,
    uint64_t* outer_eval_buf,
    uint32_t* err_flag,
    uint64_t rho0,
    uint64_t rho1,
    uint64_t rho2,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  rtie_cf::k_rtie_ragged_children<<<1, 1, 0, stream>>>(
      x_arr, y_arr, z_arr, u_mask, m_poly, out_ch, off_p_buf, off_q_buf, outer_eval_buf,
      err_flag, rho0, rho1, rho2);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_split_pairs(
    const uint64_t* p_in,
    const uint64_t* q_in,
    uint64_t* p0_dst,
    uint64_t* q0_dst,
    uint64_t* p1_dst,
    uint64_t* q1_dst,
    uint32_t n_par,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_par == 0u) {
    return -1;
  }
  const uint32_t blocks = (n_par + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_split_pairs<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      p_in, q_in, p0_dst, q0_dst, p1_dst, q1_dst, n_par);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_deep_prep(
    const uint64_t* z_coords,
    const uint64_t* prev_off_p,
    const uint64_t* prev_off_q,
    const uint64_t* m_polys,
    uint64_t* off_in_buf,
    uint64_t* prefix_buf,
    uint64_t* suffix_buf,
    uint64_t* mu_out,
    uint32_t* err_flag,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint32_t j_vars,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (j_vars == 0u || j_vars > rtie_cf::RTIE_MAX_DEPTH) {
    return -1;
  }
  rtie_cf::k_rtie_deep_prep<<<1, 1, 0, stream>>>(
      z_coords, prev_off_p, prev_off_q, m_polys, off_in_buf, prefix_buf, suffix_buf, mu_out,
      err_flag, lam0, lam1, lam2, j_vars);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_eq_table(
    const uint64_t* z_coords,
    uint64_t* eq_buf,
    uint32_t* err_flag,
    uint32_t n_vars,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_vars > rtie_cf::RTIE_MAX_DEPTH) {
    return -1;
  }
  const uint32_t total = 1u << n_vars;
  const uint32_t blocks = (total + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_eq_table<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      z_coords, eq_buf, err_flag, n_vars);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_deep_round(
    const uint64_t* p0_src,
    const uint64_t* q0_src,
    const uint64_t* p1_src,
    const uint64_t* q1_src,
    const uint64_t* eq_buf,
    const uint64_t* u_mask,
    uint64_t* part_buf,
    uint32_t* err_flag,
    uint64_t lam0,
    uint64_t lam1,
    uint64_t lam2,
    uint32_t pairs,
    uint32_t n_blocks,
    uint32_t is_last,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (pairs == 0u || n_blocks == 0u) {
    return -1;
  }
  const uint32_t n_pts = (is_last != 0u) ? 4u : 3u;
  const dim3 grid(n_blocks, n_pts, 1u);
  rtie_cf::k_rtie_deep_round<<<grid, rtie_cf::RTIE_ROUND_TPB, 0, stream>>>(
      p0_src, q0_src, p1_src, q1_src, eq_buf, u_mask, part_buf, err_flag,
      lam0, lam1, lam2, pairs, is_last);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_deep_finish_msg(
    const uint64_t* part_buf,
    const uint64_t* off_in_buf,
    uint64_t* prefix_buf,
    const uint64_t* suffix_buf,
    const uint64_t* m_polys,
    uint64_t* out_msg,
    uint64_t* outer_eval_buf,
    uint32_t* err_flag,
    uint64_t eps_or_r0,
    uint64_t eps_or_r1,
    uint64_t eps_or_r2,
    uint32_t n_blocks,
    uint32_t round_idx,
    uint32_t is_last,
    uint32_t phase,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_blocks == 0u) {
    return -1;
  }
  rtie_cf::k_rtie_deep_finish_msg<<<1, 1, 0, stream>>>(
      part_buf, off_in_buf, prefix_buf, suffix_buf, m_polys, out_msg, outer_eval_buf, err_flag,
      eps_or_r0, eps_or_r1, eps_or_r2, n_blocks, round_idx, is_last, phase);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_deep_fold(
    const uint64_t* p0_src,
    const uint64_t* q0_src,
    const uint64_t* p1_src,
    const uint64_t* q1_src,
    const uint64_t* u_mask,
    uint64_t* p0_dst,
    uint64_t* q0_dst,
    uint64_t* p1_dst,
    uint64_t* q1_dst,
    uint64_t* out_ch,
    uint32_t* err_flag,
    uint64_t r0,
    uint64_t r1,
    uint64_t r2,
    uint32_t pairs,
    uint32_t is_last,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (pairs == 0u) {
    return -1;
  }
  const uint32_t blocks = (pairs + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_deep_fold<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      p0_src, q0_src, p1_src, q1_src, u_mask, p0_dst, q0_dst, p1_dst, q1_dst, out_ch, err_flag,
      r0, r1, r2, pairs, is_last);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_deep_update_off(
    const uint64_t* u_mask,
    uint64_t* off_p_buf,
    uint64_t* off_q_buf,
    uint32_t* err_flag,
    uint64_t rlast0,
    uint64_t rlast1,
    uint64_t rlast2,
    uint64_t xi0,
    uint64_t xi1,
    uint64_t xi2,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  rtie_cf::k_rtie_deep_update_off<<<1, 1, 0, stream>>>(
      u_mask, off_p_buf, off_q_buf, err_flag, rlast0, rlast1, rlast2, xi0, xi1, xi2);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_rtie_pack_oend_homes(
    const uint64_t* scalars_in,
    uint64_t* homes_out,
    uint32_t* err_flag,
    uint32_t n_scalars,
    cudaStream_t stream) {
  (void)cudaGetLastError();
  if (n_scalars == 0u || n_scalars > 160u) {
    return -1;
  }
  const uint32_t blocks = (n_scalars + rtie_cf::RTIE_TPB - 1u) / rtie_cf::RTIE_TPB;
  rtie_cf::k_rtie_pack_oend_homes<<<blocks, rtie_cf::RTIE_TPB, 0, stream>>>(
      scalars_in, homes_out, err_flag, n_scalars);
  return (int)cudaGetLastError();
}
