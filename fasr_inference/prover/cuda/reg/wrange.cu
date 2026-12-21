// R-WRANGE constant-flow GPU twin (DEC-62: branch 0, index 0, guard 0, varlat 0).
// Matches zkml-verifier/src/registration_v4/wrange.rs and src/registration_prove.rs
// over Goldilocks GF(p^3) = F[X]/(X^3 - 7).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace wrange_cf {

using fasr::ext3;
using fasr::e3_add;
using fasr::e3_mul;
using fasr::e3_one;
using fasr::e3_scale;
using fasr::e3_sub;
using fasr::e3_zero;

constexpr uint32_t BLOCK = 256;
constexpr uint32_t MAX_GRID_LEN = 4096;
constexpr uint32_t MAX_HIST_BLOCKS = 4096;
constexpr uint32_t MAX_SC_BLOCKS = 4096;

__device__ __forceinline__ ext3 e3_ld(const uint64_t* buf, size_t idx) {
    const uint64_t* p = buf + idx * 3;
    return ext3{p[0], p[1], p[2]};
}

__device__ __forceinline__ void e3_st(uint64_t* buf, size_t idx, ext3 v) {
    uint64_t* p = buf + idx * 3;
    p[0] = v.c0;
    p[1] = v.c1;
    p[2] = v.c2;
}

// Constant-flow 64-bit equality: returns 1 if a == b else 0 (pure bitwise).
__device__ __forceinline__ uint64_t ct_u64_eq(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    return (((d | (0ULL - d)) >> 63) ^ 1ULL);
}

// Constant-flow signed i64 -> canonical Goldilocks [0, p) and unsigned |w|.
// Valid for all int64_t including INT64_MIN (|INT64_MIN| = 2^63 < p).
__device__ __forceinline__ uint64_t ct_i64_to_gl(int64_t w, uint64_t* abs_out) {
    uint64_t uw = (uint64_t)w;
    uint64_t sign_mask = (uint64_t)(w >> 63);
    uint64_t mag = (uw ^ sign_mask) - sign_mask;
    *abs_out = mag;
    uint64_t neg_val = fasr::GL_P - mag;
    return (mag & ~sign_mask) | (neg_val & sign_mask);
}

__device__ __forceinline__ ext3 ct_e3_select(uint64_t mask, ext3 a, ext3 b) {
    return ext3{
        (a.c0 & mask) | (b.c0 & ~mask),
        (a.c1 & mask) | (b.c1 & ~mask),
        (a.c2 & mask) | (b.c2 & ~mask),
    };
}

__device__ __forceinline__ uint64_t wrange_gl_add(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
    return fasr::e3_ptx::gl_add(a, b);
#else
    return fasr::gl_add(a, b);
#endif
}

__device__ __forceinline__ uint64_t wrange_gl_sub(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
    return fasr::e3_ptx::gl_sub(a, b);
#else
    return fasr::gl_sub(a, b);
#endif
}

__device__ __forceinline__ uint64_t wrange_gl_mul(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
    return fasr::e3_ptx::gl_mul(a, b);
#else
    return fasr::gl_mul(a, b);
#endif
}

__device__ __forceinline__ uint64_t wrange_gl_mul7(uint64_t a) {
#ifdef FASR_E3_PTX_DEV
    return fasr::e3_ptx::gl_mul7(a);
#else
    return fasr::gl_mul7(a);
#endif
}

__device__ __forceinline__ uint64_t gl_sqrn(uint64_t x, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        x = wrange_gl_mul(x, x);
    }
    return x;
}

// Constant-flow Goldilocks inverse x^(p-2) mod p; returns 0 when x == 0.
// p - 2 = 0xFFFFFFFE_FFFFFFFF = (2^31 - 1) * 2^33 + (2^32 - 1).
__device__ __forceinline__ uint64_t ct_gl_inv(uint64_t x) {
    uint64_t x2 = wrange_gl_mul(wrange_gl_mul(x, x), x);
    uint64_t x3 = wrange_gl_mul(wrange_gl_mul(x2, x2), x);
    uint64_t x6 = wrange_gl_mul(gl_sqrn(x3, 3), x3);
    uint64_t x12 = wrange_gl_mul(gl_sqrn(x6, 6), x6);
    uint64_t x24 = wrange_gl_mul(gl_sqrn(x12, 12), x12);
    uint64_t x30 = wrange_gl_mul(gl_sqrn(x24, 6), x6);
    uint64_t x31 = wrange_gl_mul(wrange_gl_mul(x30, x30), x);
    uint64_t x32 = wrange_gl_mul(wrange_gl_mul(x31, x31), x);
    uint64_t hi = gl_sqrn(x31, 33);
    return wrange_gl_mul(hi, x32);
}

// Constant-flow GF(p^3) inverse (X^3 = 7); sets *is_zero = 1 iff a == 0.
__device__ __forceinline__ ext3 ct_e3_inv(ext3 a, uint32_t* is_zero) {
    uint64_t a0 = a.c0, a1 = a.c1, a2 = a.c2;
    uint64_t x0 = wrange_gl_sub(wrange_gl_mul(a0, a0), wrange_gl_mul7(wrange_gl_mul(a1, a2)));
    uint64_t x1 = wrange_gl_sub(wrange_gl_mul7(wrange_gl_mul(a2, a2)), wrange_gl_mul(a0, a1));
    uint64_t x2 = wrange_gl_sub(wrange_gl_mul(a1, a1), wrange_gl_mul(a0, a2));
    uint64_t norm = wrange_gl_add(
        wrange_gl_mul(a0, x0),
        wrange_gl_mul7(wrange_gl_add(wrange_gl_mul(a1, x2), wrange_gl_mul(a2, x1))));
    *is_zero = (uint32_t)ct_u64_eq(norm, 0ULL);
    uint64_t ninv = ct_gl_inv(norm);
    return ext3{wrange_gl_mul(x0, ninv), wrange_gl_mul(x1, ninv), wrange_gl_mul(x2, ninv)};
}

// Evaluate degree-4 univariate mask polynomial q_l(x) by Horner's rule.
__device__ __forceinline__ ext3 eval_q(const uint64_t* coeffs, uint32_t l, ext3 x) {
    size_t base = (size_t)l * 5;
    ext3 acc = e3_ld(coeffs, base + 4);
    #pragma unroll 1
    for (int j = 3; j >= 0; --j) {
        acc = e3_add(e3_mul(acc, x), e3_ld(coeffs, base + (size_t)j));
    }
    return acc;
}

__device__ __forceinline__ ext3 eval_q01(const uint64_t* coeffs, uint32_t l) {
    size_t base = (size_t)l * 5;
    ext3 c0 = e3_ld(coeffs, base + 0);
    ext3 q1 = c0;
    #pragma unroll 1
    for (uint32_t j = 1; j < 5; ++j) {
        q1 = e3_add(q1, e3_ld(coeffs, base + j));
    }
    return e3_add(c0, q1);
}

// Linear extrapolation lo + x * (hi - lo) at pair j.
__device__ __forceinline__ ext3 lin_at(const uint64_t* buf, size_t j, uint64_t x) {
    ext3 lo = e3_ld(buf, 2 * j);
    ext3 hi = e3_ld(buf, 2 * j + 1);
    return e3_add(lo, e3_scale(e3_sub(hi, lo), x));
}

// 1. Constant-flow predicated-compare histogram + X_R and a' column lift.
// Dynamic shared memory: grid_len * sizeof(unsigned long long).
__global__ void wrange_hist_chunk_k(
    const int64_t* __restrict__ cells,
    const int64_t* __restrict__ grid_vals,
    uint64_t* __restrict__ x_r_e3,
    uint64_t* __restrict__ a_e3,
    uint64_t* __restrict__ mu_out,
    uint32_t* __restrict__ err_flag,
    size_t n_cells_run,
    uint32_t grid_len,
    uint32_t want_abs
) {
    extern __shared__ unsigned long long s_mu[];
    __shared__ uint64_t s_bad[8];
    __shared__ uint32_t s_wcnt[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    // want_abs: 0 = a' zero, 1 = |m| (down, o), 2 = m^2 (gate, up; OI-22).
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);

    for (uint32_t e = tid; e < grid_len; e += BLOCK) {
        s_mu[e] = 0ULL;
    }
    __syncthreads();

    const size_t n_padded = ((n_cells_run + (size_t)(BLOCK - 1)) / (size_t)BLOCK) * (size_t)BLOCK;
    uint64_t bad_acc = 0ULL;

    for (size_t base = (size_t)blockIdx.x * BLOCK; base < n_padded; base += (size_t)gridDim.x * BLOCK) {
        const size_t idx = base + tid;
        const bool in_bounds = (idx < n_cells_run);
        const uint64_t active = in_bounds ? 1ULL : 0ULL;

        const int64_t w = in_bounds ? cells[idx] : 0LL;
        uint64_t mag = 0ULL;
        const uint64_t w_gl = ct_i64_to_gl(w, &mag);
        // |m| < 2^31 on grids, so m^2 < 2^62 < p; gl_mul stays canonical.
        const uint64_t mag_sq = wrange_gl_mul(mag, mag);
        const uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);

        if (in_bounds) {
            e3_st(x_r_e3, idx, ext3{w_gl, 0ULL, 0ULL});
            e3_st(a_e3, idx, ext3{a_gl, 0ULL, 0ULL});
        }

        uint64_t hit = 0ULL;
        #pragma unroll 1
        for (uint32_t e = 0; e < grid_len; ++e) {
            const int64_t gv = grid_vals[e];
            const uint64_t eq = ct_u64_eq((uint64_t)w, (uint64_t)gv) & active;
            hit += eq;
            uint32_t cnt = (uint32_t)eq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                cnt += __shfl_down_sync(0xffffffffu, cnt, off);
            }
            if (lane == 0u) {
                s_wcnt[warp] = cnt;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t bsum = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3]
                              + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                s_mu[e] += (unsigned long long)bsum;
            }
            __syncthreads();
        }
        bad_acc |= (hit ^ 1ULL) & active;
    }
    __syncthreads();

    for (uint32_t e = tid; e < grid_len; e += BLOCK) {
        atomicAdd((unsigned long long*)(mu_out + e), s_mu[e]);
        s_mu[e] = 0ULL;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        bad_acc |= __shfl_down_sync(0xffffffffu, bad_acc, off);
    }
    if (lane == 0u) {
        s_bad[warp] = bad_acc;
        s_wcnt[warp] = 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t merged = 0ULL;
        #pragma unroll
        for (uint32_t w_id = 0; w_id < 8; ++w_id) {
            merged |= s_bad[w_id];
            s_bad[w_id] = 0ULL;
        }
        const uint32_t any_bad = (uint32_t)(1ULL ^ ct_u64_eq(merged, 0ULL));
        atomicOr(err_flag, any_bad);
    }
}

// 2. Scatter u64 multiplicity counts into ext3 mu column at table_start.
__global__ void wrange_scatter_mu_e3_k(
    const uint64_t* __restrict__ mu_cnt,
    uint64_t* __restrict__ mu_e3,
    size_t table_start,
    size_t table_len
) {
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         t < table_len;
         t += (size_t)gridDim.x * blockDim.x) {
        e3_st(mu_e3, table_start + t, ext3{mu_cnt[t], 0ULL, 0ULL});
    }
}

// 3. Constant-flow denominator d_i = alpha - kappa_c - beta*m_i - beta^2*a'_i
//    and warp-batched Montgomery inversion h_i = 1 / d_i in GF(p^3).
__global__ void wrange_denom_inv_k(
    const uint64_t* __restrict__ x_r_e3,
    const uint64_t* __restrict__ a_e3,
    uint64_t* __restrict__ h_e3,
    uint32_t* __restrict__ err_flag,
    size_t n_cells_run,
    ext3 alpha_minus_kc,
    ext3 beta,
    ext3 beta2
) {
    __shared__ uint64_t s_a[BLOCK * 3];
    __shared__ uint64_t s_b[BLOCK * 3];
    __shared__ uint64_t s_pre[BLOCK * 3];
    __shared__ uint64_t s_inv[8 * 3];
    __shared__ uint64_t s_bad[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t n_padded = ((n_cells_run + (size_t)(BLOCK - 1)) / (size_t)BLOCK) * (size_t)BLOCK;
    uint64_t bad_acc = 0ULL;

    for (size_t base = (size_t)blockIdx.x * BLOCK; base < n_padded; base += (size_t)gridDim.x * BLOCK) {
        const size_t idx = base + tid;
        const bool in_bounds = (idx < n_cells_run);
        const uint64_t active = in_bounds ? 1ULL : 0ULL;

        ext3 safe_d = e3_one();
        uint64_t zmask = 0ULL;
        if (in_bounds) {
            ext3 m = e3_ld(x_r_e3, idx);
            ext3 a = e3_ld(a_e3, idx);
            ext3 d = e3_sub(e3_sub(alpha_minus_kc, e3_mul(beta, m)), e3_mul(beta2, a));
            uint64_t is_z = ct_u64_eq(d.c0, 0ULL) & ct_u64_eq(d.c1, 0ULL) & ct_u64_eq(d.c2, 0ULL) & active;
            bad_acc |= is_z;
            zmask = 0ULL - is_z;
            safe_d = ct_e3_select(zmask, e3_one(), d);
        }

        // Inclusive prefix product within each 32-lane warp.
        e3_st(s_a, tid, safe_d);
        __syncthreads();
        uint64_t* cur = s_a;
        uint64_t* nxt = s_b;
        #pragma unroll 1
        for (uint32_t off = 1; off < 32; off <<= 1) {
            ext3 v = e3_ld(cur, tid);
            if (lane >= off) {
                v = e3_mul(e3_ld(cur, tid - off), v);
            }
            e3_st(nxt, tid, v);
            __syncthreads();
            uint64_t* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        ext3 pre = (lane == 0u) ? e3_one() : e3_ld(cur, tid - 1);
        e3_st(s_pre, tid, pre);
        if (lane == 31u) {
            uint32_t zf = 0u;
            ext3 inv_all = ct_e3_inv(e3_ld(cur, tid), &zf);
            e3_st(s_inv, warp, inv_all);
            bad_acc |= (uint64_t)zf;
        }
        __syncthreads();

        // Inclusive suffix product within each 32-lane warp.
        e3_st(s_a, tid, safe_d);
        __syncthreads();
        cur = s_a;
        nxt = s_b;
        #pragma unroll 1
        for (uint32_t off = 1; off < 32; off <<= 1) {
            ext3 v = e3_ld(cur, tid);
            if (lane + off < 32u) {
                v = e3_mul(v, e3_ld(cur, tid + off));
            }
            e3_st(nxt, tid, v);
            __syncthreads();
            uint64_t* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        ext3 suf = (lane == 31u) ? e3_one() : e3_ld(cur, tid + 1);
        ext3 inv_all = e3_ld(s_inv, warp);
        ext3 h = e3_mul(e3_mul(e3_ld(s_pre, tid), suf), inv_all);
        h = ct_e3_select(zmask, e3_zero(), h);
        if (in_bounds) {
            e3_st(h_e3, idx, h);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        bad_acc |= __shfl_down_sync(0xffffffffu, bad_acc, off);
    }
    if (lane == 0u) {
        s_bad[warp] = bad_acc;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t merged = 0ULL;
        #pragma unroll
        for (uint32_t w_id = 0; w_id < 8; ++w_id) {
            merged |= s_bad[w_id];
            s_bad[w_id] = 0ULL;
        }
        const uint32_t any_bad = (uint32_t)(1ULL ^ ct_u64_eq(merged, 0ULL));
        atomicOr(err_flag, any_bad << 1);
    }

    // Scrub shared buffers before returning.
    e3_st(s_a, tid, e3_zero());
    e3_st(s_b, tid, e3_zero());
    e3_st(s_pre, tid, e3_zero());
    if (tid < 8u) {
        e3_st(s_inv, tid, e3_zero());
    }
}

__global__ void wrange_eq_table_k(
    const uint64_t* __restrict__ tau,
    uint64_t* __restrict__ out,
    uint32_t n_vars
) {
    const size_t n_cells = (size_t)1ULL << n_vars;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_cells;
         idx += (size_t)gridDim.x * blockDim.x) {
        ext3 acc = e3_one();
        #pragma unroll 1
        for (uint32_t i = 0; i < n_vars; ++i) {
            ext3 ti = e3_ld(tau, i);
            ext3 fac = ((idx >> i) & 1ULL) ? ti : e3_sub(e3_one(), ti);
            acc = e3_mul(acc, fac);
        }
        e3_st(out, idx, acc);
    }
}

// 5. Sum-check round partial evaluation for G0(x) at x in {0, 1, 2, 3, 4}.
__global__ void wrange_sc_round_k(
    const uint64_t* __restrict__ mm,
    const uint64_t* __restrict__ aa,
    const uint64_t* __restrict__ hh,
    const uint64_t* __restrict__ mu,
    const uint64_t* __restrict__ l_t,
    const uint64_t* __restrict__ k_t,
    const uint64_t* __restrict__ p_t,
    const uint64_t* __restrict__ eq_t,
    uint64_t* __restrict__ partials,
    size_t half,
    ext3 alpha,
    ext3 beta,
    ext3 beta2,
    ext3 lambda
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t j = (size_t)blockIdx.x * BLOCK + tid; j < half; j += (size_t)gridDim.x * BLOCK) {

        ext3 d0 = e3_sub(
            e3_sub(e3_sub(alpha, e3_ld(k_t, 2 * j)), e3_mul(beta, e3_ld(mm, 2 * j))),
            e3_mul(beta2, e3_ld(aa, 2 * j)));
        ext3 d1 = e3_sub(
            e3_sub(e3_sub(alpha, e3_ld(k_t, 2 * j + 1)), e3_mul(beta, e3_ld(mm, 2 * j + 1))),
            e3_mul(beta2, e3_ld(aa, 2 * j + 1)));
        ext3 dd = e3_sub(d1, d0);

        #pragma unroll 1
        for (uint32_t x = 0; x < 5; ++x) {
            ext3 d = e3_add(d0, e3_scale(dd, (uint64_t)x));
            ext3 h = lin_at(hh, j, (uint64_t)x);
            ext3 l = lin_at(l_t, j, (uint64_t)x);
            ext3 p = lin_at(p_t, j, (uint64_t)x);
            ext3 mu_ = lin_at(mu, j, (uint64_t)x);
            ext3 e = lin_at(eq_t, j, (uint64_t)x);
            ext3 t1 = e3_mul(e3_mul(e, l), e3_sub(e3_mul(h, d), e3_one()));
            ext3 t2 = e3_mul(lambda, e3_sub(e3_mul(l, h), e3_mul(p, mu_)));
            ext3 term = e3_add(t1, t2);
            if (x == 0u) acc0 = e3_add(acc0, term);
            else if (x == 1u) acc1 = e3_add(acc1, term);
            else if (x == 2u) acc2 = e3_add(acc2, term);
            else if (x == 3u) acc3 = e3_add(acc3, term);
            else acc4 = e3_add(acc4, term);
        }
    }

    #pragma unroll 1
    for (uint32_t x = 0; x < 5; ++x) {
        ext3 v = (x == 0u) ? acc0 : (x == 1u) ? acc1 : (x == 2u) ? acc2 : (x == 3u) ? acc3 : acc4;
        e3_st(sh, tid, v);
        __syncthreads();
        for (uint32_t s = BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                e3_st(sh, tid, e3_add(e3_ld(sh, tid), e3_ld(sh, tid + s)));
            }
            __syncthreads();
        }
        if (tid == 0u) {
            e3_st(partials, (size_t)blockIdx.x * 5 + x, e3_ld(sh, 0));
        }
        __syncthreads();
    }
    e3_st(sh, tid, e3_zero());
}

// 6. Reduce block partials and add secret mask contribution on device.
// Only the final masked 5-point wire message leaves the device.
__global__ void wrange_sc_reduce_masked_k(
    const uint64_t* __restrict__ partials,
    const uint64_t* __restrict__ mask_add,
    uint64_t* __restrict__ out_msg,
    uint32_t nb
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;
    const uint32_t x = blockIdx.x;

    ext3 acc = e3_zero();
    for (uint32_t b = tid; b < nb; b += BLOCK) {
        acc = e3_add(acc, e3_ld(partials, (size_t)b * 5 + x));
    }
    e3_st(sh, tid, acc);
    __syncthreads();
    for (uint32_t s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            e3_st(sh, tid, e3_add(e3_ld(sh, tid), e3_ld(sh, tid + s)));
        }
        __syncthreads();
    }
    if (tid == 0u) {
        ext3 total = e3_ld(sh, 0);
        if (mask_add != nullptr) {
            total = e3_add(total, e3_ld(mask_add, x));
        }
        e3_st(out_msg, x, total);
    }
    __syncthreads();
    e3_st(sh, tid, e3_zero());
}

// 7. Fold an ext3 table: dst[j] = src[2*j] + (src[2*j + 1] - src[2*j]) * r.
__global__ void wrange_sc_fold_k(
    const uint64_t* __restrict__ src,
    uint64_t* __restrict__ dst,
    size_t half,
    ext3 r
) {
    for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         j < half;
         j += (size_t)gridDim.x * blockDim.x) {
        ext3 lo = e3_ld(src, 2 * j);
        ext3 hi = e3_ld(src, 2 * j + 1);
        e3_st(dst, j, e3_add(lo, e3_mul(e3_sub(hi, lo), r)));
    }
}

// 8. Compute S_H = (sum_l (q_l(0) + q_l(1))) * 2^(n-1) on device.
__global__ void wrange_mask_sh_k(
    const uint64_t* __restrict__ coeffs,
    uint64_t* __restrict__ out_sh,
    uint32_t n_vars,
    uint32_t drop_mask
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        if (drop_mask != 0u) {
            e3_st(out_sh, 0, e3_zero());
        } else {
            ext3 sum = e3_zero();
            #pragma unroll 1
            for (uint32_t l = 0; l < n_vars; ++l) {
                sum = e3_add(sum, eval_q01(coeffs, l));
            }
            uint64_t half_scale = 1ULL << (n_vars - 1u);
            e3_st(out_sh, 0, e3_scale(sum, half_scale));
        }
    }
}

// 9. Compute eps * hpart(x) for x in 0..4 on device into secret mask_add[0..4].
__global__ void wrange_mask_round_k(
    const uint64_t* __restrict__ coeffs,
    const uint64_t* __restrict__ r_chals,
    uint64_t* __restrict__ mask_add,
    ext3 eps,
    uint32_t n_vars,
    uint32_t round_idx,
    uint32_t drop_mask
) {
    if (blockIdx.x == 0u && threadIdx.x < 5u) {
        const uint32_t x = threadIdx.x;
        if (drop_mask != 0u) {
            e3_st(mask_add, x, e3_zero());
        } else {
            ext3 bound = e3_zero();
            #pragma unroll 1
            for (uint32_t l = 0; l < round_idx; ++l) {
                bound = e3_add(bound, eval_q(coeffs, l, e3_ld(r_chals, l)));
            }
            ext3 later = e3_zero();
            #pragma unroll 1
            for (uint32_t l = round_idx + 1u; l < n_vars; ++l) {
                later = e3_add(later, eval_q01(coeffs, l));
            }
            const uint64_t nrem = 1ULL << (n_vars - 1u - round_idx);
            ext3 qi = eval_q(coeffs, round_idx, ext3{(uint64_t)x, 0ULL, 0ULL});
            ext3 hpart = e3_scale(e3_add(bound, qi), nrem);
            if (round_idx + 1u < n_vars) {
                hpart = e3_add(hpart, e3_scale(later, nrem >> 1));
            }
            e3_st(mask_add, x, e3_mul(eps, hpart));
        }
    }
}

// 10. Compute the 4 wire finals [h_r, d_r, mu_r, hm_r] on device.
// Only joint d_r = beta * m~(r) + beta^2 * a'~(r) crosses D2H.
__global__ void wrange_finals_k(
    const uint64_t* __restrict__ mm0,
    const uint64_t* __restrict__ aa0,
    const uint64_t* __restrict__ hh0,
    const uint64_t* __restrict__ mu0,
    const uint64_t* __restrict__ coeffs,
    const uint64_t* __restrict__ r_chals,
    uint64_t* __restrict__ out_finals,
    ext3 beta,
    ext3 beta2,
    uint32_t n_vars,
    uint32_t drop_mask
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        ext3 h_r = e3_ld(hh0, 0);
        ext3 d_r = e3_add(e3_mul(beta, e3_ld(mm0, 0)), e3_mul(beta2, e3_ld(aa0, 0)));
        ext3 mu_r = e3_ld(mu0, 0);
        ext3 hm_r = e3_zero();
        if (drop_mask == 0u) {
            #pragma unroll 1
            for (uint32_t l = 0; l < n_vars; ++l) {
                hm_r = e3_add(hm_r, eval_q(coeffs, l, e3_ld(r_chals, l)));
            }
        }
        e3_st(out_finals, 0, h_r);
        e3_st(out_finals, 1, d_r);
        e3_st(out_finals, 2, mu_r);
        e3_st(out_finals, 3, hm_r);
    }
}

}  // namespace wrange_cf

static inline fasr::ext3 load_host_e3(const uint64_t* p) {
    return fasr::ext3{p[0], p[1], p[2]};
}

extern "C" int zkml_reg_wrange_hist_chunk(
    const int64_t* cells,
    const int64_t* grid_vals,
    uint64_t* x_r_e3,
    uint64_t* a_e3,
    uint64_t* mu_out,
    uint32_t* err_flag,
    size_t n_cells_run,
    uint32_t grid_len,
    uint32_t want_abs,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells_run == 0) return 0;
    if (!cells || !grid_vals || !x_r_e3 || !a_e3 || !mu_out || !err_flag) return -1;
    if (grid_len == 0 || grid_len > wrange_cf::MAX_GRID_LEN) return -2;
    size_t nb = (n_cells_run + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    if (nb > wrange_cf::MAX_HIST_BLOCKS) nb = wrange_cf::MAX_HIST_BLOCKS;
    size_t smem = (size_t)grid_len * sizeof(unsigned long long);
    wrange_cf::wrange_hist_chunk_k<<<(unsigned)nb, wrange_cf::BLOCK, smem, stream>>>(
        cells, grid_vals, x_r_e3, a_e3, mu_out, err_flag, n_cells_run, grid_len, want_abs);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_scatter_mu_e3(
    const uint64_t* mu_cnt,
    uint64_t* mu_e3,
    size_t table_start,
    size_t table_len,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (table_len == 0) return 0;
    if (!mu_cnt || !mu_e3) return -1;
    size_t nb = (table_len + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    if (nb > wrange_cf::MAX_HIST_BLOCKS) nb = wrange_cf::MAX_HIST_BLOCKS;
    wrange_cf::wrange_scatter_mu_e3_k<<<(unsigned)nb, wrange_cf::BLOCK, 0, stream>>>(
        mu_cnt, mu_e3, table_start, table_len);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_denom_inv(
    const uint64_t* x_r_e3,
    const uint64_t* a_e3,
    uint64_t* h_e3,
    uint32_t* err_flag,
    size_t n_cells_run,
    const uint64_t* alpha_minus_kc3,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells_run == 0) return 0;
    if (!x_r_e3 || !a_e3 || !h_e3 || !err_flag || !alpha_minus_kc3 || !beta3 || !beta2_3) return -1;
    size_t nb = (n_cells_run + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    if (nb > wrange_cf::MAX_HIST_BLOCKS) nb = wrange_cf::MAX_HIST_BLOCKS;
    wrange_cf::wrange_denom_inv_k<<<(unsigned)nb, wrange_cf::BLOCK, 0, stream>>>(
        x_r_e3, a_e3, h_e3, err_flag, n_cells_run,
        load_host_e3(alpha_minus_kc3), load_host_e3(beta3), load_host_e3(beta2_3));
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_eq_table(
    const uint64_t* tau,
    uint64_t* out,
    uint32_t n_vars,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!tau || !out || n_vars == 0 || n_vars > 40) return -1;
    size_t n_cells = (size_t)1ULL << n_vars;
    size_t nb = (n_cells + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    if (nb > wrange_cf::MAX_SC_BLOCKS) nb = wrange_cf::MAX_SC_BLOCKS;
    wrange_cf::wrange_eq_table_k<<<(unsigned)nb, wrange_cf::BLOCK, 0, stream>>>(tau, out, n_vars);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_sc_round(
    const uint64_t* mm,
    const uint64_t* aa,
    const uint64_t* hh,
    const uint64_t* mu,
    const uint64_t* l_t,
    const uint64_t* k_t,
    const uint64_t* p_t,
    const uint64_t* eq_t,
    uint64_t* partials,
    const uint64_t* mask_add,
    uint64_t* out_msg,
    size_t half,
    uint32_t max_blocks,
    const uint64_t* alpha3,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    const uint64_t* lambda3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!mm || !aa || !hh || !mu || !l_t || !k_t || !p_t || !eq_t || !partials || !out_msg) return -1;
    if (!alpha3 || !beta3 || !beta2_3 || !lambda3 || half == 0 || max_blocks == 0) return -2;
    size_t nb = (half + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    uint32_t cap = max_blocks < wrange_cf::MAX_SC_BLOCKS ? max_blocks : wrange_cf::MAX_SC_BLOCKS;
    if (nb > (size_t)cap) nb = (size_t)cap;
    wrange_cf::wrange_sc_round_k<<<(unsigned)nb, wrange_cf::BLOCK, 0, stream>>>(
        mm, aa, hh, mu, l_t, k_t, p_t, eq_t, partials, half,
        load_host_e3(alpha3), load_host_e3(beta3), load_host_e3(beta2_3), load_host_e3(lambda3));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    wrange_cf::wrange_sc_reduce_masked_k<<<5u, wrange_cf::BLOCK, 0, stream>>>(
        partials, mask_add, out_msg, (uint32_t)nb);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_sc_fold(
    const uint64_t* src,
    uint64_t* dst,
    size_t half,
    const uint64_t* r3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!src || !dst || !r3 || half == 0) return -1;
    size_t nb = (half + wrange_cf::BLOCK - 1) / wrange_cf::BLOCK;
    if (nb > wrange_cf::MAX_SC_BLOCKS) nb = wrange_cf::MAX_SC_BLOCKS;
    wrange_cf::wrange_sc_fold_k<<<(unsigned)nb, wrange_cf::BLOCK, 0, stream>>>(
        src, dst, half, load_host_e3(r3));
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_mask_sh(
    const uint64_t* coeffs,
    uint64_t* out_sh,
    uint32_t n_vars,
    uint32_t drop_mask,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!coeffs || !out_sh || n_vars == 0 || n_vars > 40) return -1;
    wrange_cf::wrange_mask_sh_k<<<1u, 1u, 0, stream>>>(coeffs, out_sh, n_vars, drop_mask);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_mask_round(
    const uint64_t* coeffs,
    const uint64_t* r_chals,
    uint64_t* mask_add,
    const uint64_t* eps3,
    uint32_t n_vars,
    uint32_t round_idx,
    uint32_t drop_mask,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!coeffs || !mask_add || !eps3 || n_vars == 0 || n_vars > 40 || round_idx >= n_vars) return -1;
    if (round_idx > 0 && !r_chals) return -2;
    wrange_cf::wrange_mask_round_k<<<1u, 32u, 0, stream>>>(
        coeffs, r_chals, mask_add, load_host_e3(eps3), n_vars, round_idx, drop_mask);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_finals(
    const uint64_t* mm0,
    const uint64_t* aa0,
    const uint64_t* hh0,
    const uint64_t* mu0,
    const uint64_t* coeffs,
    const uint64_t* r_chals,
    uint64_t* out_finals,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    uint32_t n_vars,
    uint32_t drop_mask,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!mm0 || !aa0 || !hh0 || !mu0 || !coeffs || !r_chals || !out_finals || !beta3 || !beta2_3) return -1;
    if (n_vars == 0 || n_vars > 40) return -2;
    wrange_cf::wrange_finals_k<<<1u, 1u, 0, stream>>>(
        mm0, aa0, hh0, mu0, coeffs, r_chals, out_finals,
        load_host_e3(beta3), load_host_e3(beta2_3), n_vars, drop_mask);
    return (int)cudaGetLastError();
}
