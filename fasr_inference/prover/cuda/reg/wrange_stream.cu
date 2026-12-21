// R-STREAM chunked streaming R-WRANGE GPU twin (DEC-62: branch 0, index 0,
// guard 0, varlat 0). Preserves exact transcript and Proof<Gl>::to_bytes() of
// wrange.rs / registration_prove.rs over Goldilocks GF(p^3) = F[X]/(X^3 - 7).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace wrange_stream_cf {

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

// Constant-flow 64-bit equality: returns 1 if a == b else 0.
__device__ __forceinline__ uint64_t ct_u64_eq(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    return (((d | (0ULL - d)) >> 63) ^ 1ULL);
}

// Constant-flow signed i64 -> canonical Goldilocks [0, p) and unsigned |w|.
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

__device__ __forceinline__ uint64_t gl_mul7_cf(uint64_t a) {
#ifdef FASR_E3_PTX_DEV
    return fasr::e3_ptx::gl_mul7(a);
#else
    return fasr::gl_mul7(a);
#endif
}

__device__ __forceinline__ uint64_t gl_sqrn(uint64_t x, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        x = gl_mul_cf(x, x);
    }
    return x;
}

// Constant-flow Goldilocks inverse x^(p-2) mod p (64 sqr + 9 mul = 73 muls).
__device__ __forceinline__ uint64_t ct_gl_inv(uint64_t x) {
    uint64_t x2 = gl_mul_cf(gl_mul_cf(x, x), x);
    uint64_t x3 = gl_mul_cf(gl_mul_cf(x2, x2), x);
    uint64_t x6 = gl_mul_cf(gl_sqrn(x3, 3), x3);
    uint64_t x12 = gl_mul_cf(gl_sqrn(x6, 6), x6);
    uint64_t x24 = gl_mul_cf(gl_sqrn(x12, 12), x12);
    uint64_t x30 = gl_mul_cf(gl_sqrn(x24, 6), x6);
    uint64_t x31 = gl_mul_cf(gl_mul_cf(x30, x30), x);
    uint64_t x32 = gl_mul_cf(gl_mul_cf(x31, x31), x);
    uint64_t hi = gl_sqrn(x31, 33);
    return gl_mul_cf(hi, x32);
}

// Constant-flow GF(p^3) inverse (X^3 = 7); sets *is_zero = 1 iff a == 0.
__device__ __forceinline__ ext3 ct_e3_inv(ext3 a, uint32_t* is_zero) {
    uint64_t a0 = a.c0, a1 = a.c1, a2 = a.c2;
    uint64_t x0 = gl_sub_cf(gl_mul_cf(a0, a0), gl_mul7_cf(gl_mul_cf(a1, a2)));
    uint64_t x1 = gl_sub_cf(gl_mul7_cf(gl_mul_cf(a2, a2)), gl_mul_cf(a0, a1));
    uint64_t x2 = gl_sub_cf(gl_mul_cf(a1, a1), gl_mul_cf(a0, a2));
    uint64_t norm = gl_add_cf(
        gl_mul_cf(a0, x0),
        gl_mul7_cf(gl_add_cf(gl_mul_cf(a1, x2), gl_mul_cf(a2, x1))));
    *is_zero = (uint32_t)ct_u64_eq(norm, 0ULL);
    uint64_t ninv = ct_gl_inv(norm);
    return ext3{gl_mul_cf(x0, ninv), gl_mul_cf(x1, ninv), gl_mul_cf(x2, ninv)};
}

// 1. Constant-flow histogram + range check directly over compact i32 cells.
// Writes no x_r or a' columns (0 B witness column storage).
__global__ void wrange_stream_hist_i32_k(
    const int32_t* __restrict__ cells,
    const int64_t* __restrict__ grid_vals,
    uint64_t* __restrict__ mu_out,
    uint32_t* __restrict__ err_flag,
    size_t n_cells_run,
    uint32_t grid_len
) {
    extern __shared__ unsigned long long s_mu[];
    __shared__ uint64_t s_bad[8];
    __shared__ uint32_t s_wcnt[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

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
        const int64_t w = in_bounds ? (int64_t)cells[idx] : 0LL;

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
        // Flag every hit != 1 (not just even hit counts).
        bad_acc |= (1ULL ^ ct_u64_eq(hit, 1ULL)) & active;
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

// 2. Per-chunk denominator d_i and warp-batched Montgomery inverse h_i = 1 /
// d_i directly from compact i32 weights into a reusable 2^chunk_log scratch
// buffer.
__global__ void wrange_stream_chunk_h_i32_k(
    const int32_t* __restrict__ cells,
    uint64_t* __restrict__ h_chunk,
    uint32_t* __restrict__ err_flag,
    size_t n_cells,
    uint32_t want_abs,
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
    // want_abs: 0 = a' zero, 1 = |m| (down, o), 2 = m^2 (gate, up; OI-22).
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);
    const size_t n_padded = ((n_cells + (size_t)(BLOCK - 1)) / (size_t)BLOCK) * (size_t)BLOCK;
    uint64_t bad_acc = 0ULL;

    for (size_t base = (size_t)blockIdx.x * BLOCK; base < n_padded; base += (size_t)gridDim.x * BLOCK) {
        const size_t idx = base + tid;
        const bool in_bounds = (idx < n_cells);
        const uint64_t active = in_bounds ? 1ULL : 0ULL;

        ext3 safe_d = e3_one();
        uint64_t zmask = 0ULL;
        if (in_bounds) {
            int64_t w = (int64_t)cells[idx];
            uint64_t mag = 0ULL;
            uint64_t w_gl = ct_i64_to_gl(w, &mag);
            uint64_t mag_sq = gl_mul_cf(mag, mag);
            uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
            ext3 d = e3_sub(e3_sub(alpha_minus_kc, e3_scale(beta, w_gl)), e3_scale(beta2, a_gl));
            uint64_t is_z = ct_u64_eq(d.c0, 0ULL) & ct_u64_eq(d.c1, 0ULL) & ct_u64_eq(d.c2, 0ULL) & active;
            bad_acc |= is_z;
            zmask = 0ULL - is_z;
            safe_d = ct_e3_select(zmask, e3_one(), d);
        }

        // Inclusive prefix product per 32-lane warp.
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

        // Inclusive suffix product per 32-lane warp.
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
            e3_st(h_chunk, idx, h);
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

    e3_st(s_a, tid, e3_zero());
    e3_st(s_b, tid, e3_zero());
    e3_st(s_pre, tid, e3_zero());
    if (tid < 8u) {
        e3_st(s_inv, tid, e3_zero());
    }
}

// 3. Streamed sum-check round (rounds 0..r_mat-1) over 1 non-Zero data chunk.
// Folds stride = 2^i cells on the fly using eq_r[0..stride) and writes block
// partials[blockIdx.x * 5 + x] in fixed order.
__global__ void wrange_stream_data_round_k(
    const int32_t* __restrict__ cells,
    const uint64_t* __restrict__ h_chunk,
    const uint64_t* __restrict__ eq_r,
    const uint64_t* __restrict__ eq_in,
    uint64_t* __restrict__ partials,
    size_t half,
    uint32_t stride,
    uint32_t want_abs,
    ext3 alpha_minus_kc,
    ext3 beta,
    ext3 beta2,
    ext3 lambda,
    ext3 eq_c
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;
    // want_abs: 0 = a' zero, 1 = |m| (down, o), 2 = m^2 (gate, up; OI-22).
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t j = (size_t)blockIdx.x * BLOCK + tid; j < half; j += (size_t)gridDim.x * BLOCK) {
        ext3 d_lo, h_lo;
        {
            ext3 m_lo = e3_zero();
            ext3 a_lo = e3_zero();
            h_lo = e3_zero();
            const size_t base_lo = (2 * j) * (size_t)stride;
            #pragma unroll 1
            for (uint32_t u = 0; u < stride; ++u) {
                const int64_t w = (int64_t)cells[base_lo + u];
                uint64_t mag = 0ULL;
                const uint64_t w_gl = ct_i64_to_gl(w, &mag);
                const uint64_t mag_sq = gl_mul_cf(mag, mag);
                const uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
                const ext3 eqv = e3_ld(eq_r, u);
                m_lo = e3_add(m_lo, e3_scale(eqv, w_gl));
                a_lo = e3_add(a_lo, e3_scale(eqv, a_gl));
                h_lo = e3_add(h_lo, e3_mul(eqv, e3_ld(h_chunk, base_lo + u)));
            }
            d_lo = e3_sub(e3_sub(alpha_minus_kc, e3_mul(beta, m_lo)), e3_mul(beta2, a_lo));
        }

        ext3 d_hi, h_hi;
        {
            ext3 m_hi = e3_zero();
            ext3 a_hi = e3_zero();
            h_hi = e3_zero();
            const size_t base_hi = (2 * j + 1) * (size_t)stride;
            #pragma unroll 1
            for (uint32_t u = 0; u < stride; ++u) {
                const int64_t w = (int64_t)cells[base_hi + u];
                uint64_t mag = 0ULL;
                const uint64_t w_gl = ct_i64_to_gl(w, &mag);
                const uint64_t mag_sq = gl_mul_cf(mag, mag);
                const uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
                const ext3 eqv = e3_ld(eq_r, u);
                m_hi = e3_add(m_hi, e3_scale(eqv, w_gl));
                a_hi = e3_add(a_hi, e3_scale(eqv, a_gl));
                h_hi = e3_add(h_hi, e3_mul(eqv, e3_ld(h_chunk, base_hi + u)));
            }
            d_hi = e3_sub(e3_sub(alpha_minus_kc, e3_mul(beta, m_hi)), e3_mul(beta2, a_hi));
        }

        const ext3 dd = e3_sub(d_hi, d_lo);
        const ext3 dh = e3_sub(h_hi, h_lo);
        const ext3 e_lo = e3_mul(eq_c, e3_ld(eq_in, 2 * j));
        const ext3 de = e3_sub(e3_mul(eq_c, e3_ld(eq_in, 2 * j + 1)), e_lo);

        #pragma unroll 1
        for (uint32_t x = 0; x < 5; ++x) {
            const ext3 d = e3_add(d_lo, e3_scale(dd, (uint64_t)x));
            const ext3 h = e3_add(h_lo, e3_scale(dh, (uint64_t)x));
            const ext3 e = e3_add(e_lo, e3_scale(de, (uint64_t)x));
            const ext3 t1 = e3_mul(e, e3_sub(e3_mul(h, d), e3_one()));
            const ext3 t2 = e3_mul(lambda, h);
            const ext3 term = e3_add(t1, t2);
            acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
            acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
            acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
            acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
            acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
        }
    }

    #pragma unroll 1
    for (uint32_t x = 0; x < 5; ++x) {
        ext3 v = acc4;
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), acc3, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), acc2, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), acc1, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), acc0, v);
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

// 4. Table-region sum-check contribution: -lambda * p(x) * mu(x) for x in 0..4.
__global__ void wrange_stream_table_round_k(
    const uint64_t* __restrict__ tab_mu,
    const uint64_t* __restrict__ tab_p,
    uint64_t* __restrict__ partials,
    size_t tab_half,
    ext3 neg_lambda
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t j = (size_t)blockIdx.x * BLOCK + tid; j < tab_half; j += (size_t)gridDim.x * BLOCK) {
        const ext3 mu_lo = e3_ld(tab_mu, 2 * j);
        const ext3 dmu = e3_sub(e3_ld(tab_mu, 2 * j + 1), mu_lo);
        const ext3 p_lo = e3_ld(tab_p, 2 * j);
        const ext3 dp = e3_sub(e3_ld(tab_p, 2 * j + 1), p_lo);

        #pragma unroll 1
        for (uint32_t x = 0; x < 5; ++x) {
            const ext3 mu_v = e3_add(mu_lo, e3_scale(dmu, (uint64_t)x));
            const ext3 p_v = e3_add(p_lo, e3_scale(dp, (uint64_t)x));
            const ext3 term = e3_mul(neg_lambda, e3_mul(p_v, mu_v));
            acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
            acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
            acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
            acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
            acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
        }
    }

    #pragma unroll 1
    for (uint32_t x = 0; x < 5; ++x) {
        ext3 v = acc4;
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), acc3, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), acc2, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), acc1, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), acc0, v);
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

// 5. Fixed-order block-partial reduction, accumulated into acc_inout[x].
__global__ void wrange_stream_acc_partials_k(
    const uint64_t* __restrict__ partials,
    uint64_t* __restrict__ acc_inout,
    uint32_t nb,
    uint32_t stride_cols
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;
    const uint32_t x = blockIdx.x;

    ext3 acc = e3_zero();
    for (uint32_t b = tid; b < nb; b += BLOCK) {
        acc = e3_add(acc, e3_ld(partials, (size_t)b * (size_t)stride_cols + x));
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
        e3_st(acc_inout, x, e3_add(e3_ld(acc_inout, x), e3_ld(sh, 0)));
    }
    __syncthreads();
    e3_st(sh, tid, e3_zero());
}

// 6. Round message: out_msg[x] = acc_in[x] + zero_const + mask_add[x].
__global__ void wrange_stream_finalize_msg_k(
    const uint64_t* __restrict__ acc_in,
    const uint64_t* __restrict__ mask_add,
    uint64_t* __restrict__ out_msg,
    ext3 zero_const
) {
    if (blockIdx.x == 0u && threadIdx.x < 5u) {
        const uint32_t x = threadIdx.x;
        ext3 total = e3_add(e3_ld(acc_in, x), zero_const);
        if (mask_add != nullptr) {
            total = e3_add(total, e3_ld(mask_add, x));
        }
        e3_st(out_msg, x, total);
    }
}

// 7. Materialize one data chunk folded by eq_r[0..stride) at round r_mat.
__global__ void wrange_stream_materialize_chunk_k(
    const int32_t* __restrict__ cells,
    const uint64_t* __restrict__ h_chunk,
    const uint64_t* __restrict__ eq_r,
    uint64_t* __restrict__ mm_out,
    uint64_t* __restrict__ aa_out,
    uint64_t* __restrict__ hh_out,
    size_t sub_len,
    uint32_t stride,
    uint32_t want_abs
) {
    // want_abs: 0 = a' zero, 1 = |m| (down, o), 2 = m^2 (gate, up; OI-22).
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < sub_len;
         k += (size_t)gridDim.x * blockDim.x) {
        ext3 m_acc = e3_zero();
        ext3 a_acc = e3_zero();
        ext3 h_acc = e3_zero();
        const size_t base = k * (size_t)stride;
        #pragma unroll 1
        for (uint32_t u = 0; u < stride; ++u) {
            const int64_t w = (int64_t)cells[base + u];
            uint64_t mag = 0ULL;
            const uint64_t w_gl = ct_i64_to_gl(w, &mag);
            const uint64_t mag_sq = gl_mul_cf(mag, mag);
            const uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
            const ext3 eqv = e3_ld(eq_r, u);
            m_acc = e3_add(m_acc, e3_scale(eqv, w_gl));
            a_acc = e3_add(a_acc, e3_scale(eqv, a_gl));
            h_acc = e3_add(h_acc, e3_mul(eqv, e3_ld(h_chunk, base + u)));
        }
        e3_st(mm_out, k, m_acc);
        e3_st(aa_out, k, a_acc);
        e3_st(hh_out, k, h_acc);
    }
}

// 8. Compact materialized sum-check round (rounds r_mat..chunk_log-1) over all
// non-Zero data chunks in 1 launch (direct public indexing, 0 indirect loads).
__global__ void wrange_stream_mat_round_k(
    const uint64_t* __restrict__ mm,
    const uint64_t* __restrict__ aa,
    const uint64_t* __restrict__ hh,
    const uint64_t* __restrict__ eq_in,
    const uint64_t* __restrict__ eq_chunk_data,
    const uint64_t* __restrict__ chunk_alpha_kc,
    uint64_t* __restrict__ partials,
    size_t total_pairs,
    uint32_t sub_half_log,
    ext3 beta,
    ext3 beta2,
    ext3 lambda
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;
    const size_t j_mask = ((size_t)1ULL << sub_half_log) - 1;

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t pair_idx = (size_t)blockIdx.x * BLOCK + tid;
         pair_idx < total_pairs;
         pair_idx += (size_t)gridDim.x * BLOCK) {
        const size_t d_idx = pair_idx >> sub_half_log;
        const size_t j = pair_idx & j_mask;

        const ext3 akc = e3_ld(chunk_alpha_kc, d_idx);
        const ext3 eq_c = e3_ld(eq_chunk_data, d_idx);

        const ext3 d_lo = e3_sub(
            e3_sub(akc, e3_mul(beta, e3_ld(mm, 2 * pair_idx))),
            e3_mul(beta2, e3_ld(aa, 2 * pair_idx)));
        const ext3 d_hi = e3_sub(
            e3_sub(akc, e3_mul(beta, e3_ld(mm, 2 * pair_idx + 1))),
            e3_mul(beta2, e3_ld(aa, 2 * pair_idx + 1)));
        const ext3 dd = e3_sub(d_hi, d_lo);

        const ext3 h_lo = e3_ld(hh, 2 * pair_idx);
        const ext3 dh = e3_sub(e3_ld(hh, 2 * pair_idx + 1), h_lo);

        const ext3 e_lo = e3_mul(eq_c, e3_ld(eq_in, 2 * j));
        const ext3 de = e3_sub(e3_mul(eq_c, e3_ld(eq_in, 2 * j + 1)), e_lo);

        #pragma unroll 1
        for (uint32_t x = 0; x < 5; ++x) {
            const ext3 d = e3_add(d_lo, e3_scale(dd, (uint64_t)x));
            const ext3 h = e3_add(h_lo, e3_scale(dh, (uint64_t)x));
            const ext3 e = e3_add(e_lo, e3_scale(de, (uint64_t)x));
            const ext3 t1 = e3_mul(e, e3_sub(e3_mul(h, d), e3_one()));
            const ext3 t2 = e3_mul(lambda, h);
            const ext3 term = e3_add(t1, t2);
            acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
            acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
            acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
            acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
            acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
        }
    }

    #pragma unroll 1
    for (uint32_t x = 0; x < 5; ++x) {
        ext3 v = acc4;
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), acc3, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), acc2, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), acc1, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), acc0, v);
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

// 9. Inner product <pad_chunk, eq_r_chunk> for 1 pad chunk at round chunk_log.
__global__ void wrange_stream_pad_dot_k(
    const uint64_t* __restrict__ pad_chunk,
    const uint64_t* __restrict__ eq_r_chunk,
    uint64_t* __restrict__ partials,
    size_t n_cells
) {
    __shared__ uint64_t sh[BLOCK * 3];
    const uint32_t tid = threadIdx.x;

    ext3 acc = e3_zero();
    for (size_t idx = (size_t)blockIdx.x * BLOCK + tid;
         idx < n_cells;
         idx += (size_t)gridDim.x * BLOCK) {
        acc = e3_add(acc, e3_mul(e3_ld(pad_chunk, idx), e3_ld(eq_r_chunk, idx)));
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
        e3_st(partials, (size_t)blockIdx.x, e3_ld(sh, 0));
    }
    __syncthreads();
    e3_st(sh, tid, e3_zero());
}

}  // namespace wrange_stream_cf

static inline fasr::ext3 stream_load_e3(const uint64_t* p) {
    return fasr::ext3{p[0], p[1], p[2]};
}

extern "C" int zkml_reg_wrange_stream_hist_i32(
    const int32_t* cells,
    const int64_t* grid_vals,
    uint64_t* mu_out,
    uint32_t* err_flag,
    size_t n_cells_run,
    uint32_t grid_len,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells_run == 0) return 0;
    if (!cells || !grid_vals || !mu_out || !err_flag) return -1;
    if (grid_len == 0 || grid_len > wrange_stream_cf::MAX_GRID_LEN) return -2;
    size_t nb = (n_cells_run + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    if (nb > wrange_stream_cf::MAX_HIST_BLOCKS) nb = wrange_stream_cf::MAX_HIST_BLOCKS;
    size_t smem = (size_t)grid_len * sizeof(unsigned long long);
    wrange_stream_cf::wrange_stream_hist_i32_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, smem, stream>>>(
        cells, grid_vals, mu_out, err_flag, n_cells_run, grid_len);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_chunk_h_i32(
    const int32_t* cells,
    uint64_t* h_chunk,
    uint32_t* err_flag,
    size_t n_cells,
    uint32_t want_abs,
    const uint64_t* alpha_minus_kc3,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells == 0) return 0;
    if (!cells || !h_chunk || !err_flag || !alpha_minus_kc3 || !beta3 || !beta2_3) return -1;
    size_t nb = (n_cells + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    if (nb > wrange_stream_cf::MAX_HIST_BLOCKS) nb = wrange_stream_cf::MAX_HIST_BLOCKS;
    wrange_stream_cf::wrange_stream_chunk_h_i32_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        cells, h_chunk, err_flag, n_cells, want_abs,
        stream_load_e3(alpha_minus_kc3), stream_load_e3(beta3), stream_load_e3(beta2_3));
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_data_round(
    const int32_t* cells,
    const uint64_t* h_chunk,
    const uint64_t* eq_r,
    const uint64_t* eq_in,
    uint64_t* partials,
    uint64_t* acc_inout,
    size_t half,
    uint32_t stride,
    uint32_t want_abs,
    uint32_t max_blocks,
    const uint64_t* alpha_minus_kc3,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    const uint64_t* lambda3,
    const uint64_t* eq_c3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!cells || !h_chunk || !eq_r || !eq_in || !partials || !acc_inout) return -1;
    if (!alpha_minus_kc3 || !beta3 || !beta2_3 || !lambda3 || !eq_c3) return -1;
    if (half == 0 || stride == 0 || stride > 64 || max_blocks == 0) return -2;
    size_t nb = (half + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    uint32_t cap = max_blocks < wrange_stream_cf::MAX_SC_BLOCKS ? max_blocks : wrange_stream_cf::MAX_SC_BLOCKS;
    if (nb > (size_t)cap) nb = (size_t)cap;
    wrange_stream_cf::wrange_stream_data_round_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        cells, h_chunk, eq_r, eq_in, partials, half, stride, want_abs,
        stream_load_e3(alpha_minus_kc3), stream_load_e3(beta3), stream_load_e3(beta2_3),
        stream_load_e3(lambda3), stream_load_e3(eq_c3));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    wrange_stream_cf::wrange_stream_acc_partials_k<<<5u, wrange_stream_cf::BLOCK, 0, stream>>>(
        partials, acc_inout, (uint32_t)nb, 5u);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_table_round(
    const uint64_t* tab_mu,
    const uint64_t* tab_p,
    uint64_t* partials,
    uint64_t* acc_inout,
    size_t tab_half,
    uint32_t max_blocks,
    const uint64_t* neg_lambda3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (tab_half == 0) return 0;
    if (!tab_mu || !tab_p || !partials || !acc_inout || !neg_lambda3) return -1;
    if (max_blocks == 0) return -2;
    size_t nb = (tab_half + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    uint32_t cap = max_blocks < wrange_stream_cf::MAX_SC_BLOCKS ? max_blocks : wrange_stream_cf::MAX_SC_BLOCKS;
    if (nb > (size_t)cap) nb = (size_t)cap;
    wrange_stream_cf::wrange_stream_table_round_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        tab_mu, tab_p, partials, tab_half, stream_load_e3(neg_lambda3));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    wrange_stream_cf::wrange_stream_acc_partials_k<<<5u, wrange_stream_cf::BLOCK, 0, stream>>>(
        partials, acc_inout, (uint32_t)nb, 5u);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_finalize_msg(
    const uint64_t* acc_in,
    const uint64_t* mask_add,
    uint64_t* out_msg,
    const uint64_t* zero_const3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!acc_in || !out_msg || !zero_const3) return -1;
    wrange_stream_cf::wrange_stream_finalize_msg_k<<<1u, 32u, 0, stream>>>(
        acc_in, mask_add, out_msg, stream_load_e3(zero_const3));
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_materialize_chunk(
    const int32_t* cells,
    const uint64_t* h_chunk,
    const uint64_t* eq_r,
    uint64_t* mm_out,
    uint64_t* aa_out,
    uint64_t* hh_out,
    size_t sub_len,
    uint32_t stride,
    uint32_t want_abs,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (sub_len == 0) return 0;
    if (!cells || !h_chunk || !eq_r || !mm_out || !aa_out || !hh_out) return -1;
    if (stride == 0 || stride > 64) return -2;
    size_t nb = (sub_len + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    if (nb > wrange_stream_cf::MAX_SC_BLOCKS) nb = wrange_stream_cf::MAX_SC_BLOCKS;
    wrange_stream_cf::wrange_stream_materialize_chunk_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        cells, h_chunk, eq_r, mm_out, aa_out, hh_out, sub_len, stride, want_abs);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_mat_round(
    const uint64_t* mm,
    const uint64_t* aa,
    const uint64_t* hh,
    const uint64_t* eq_in,
    const uint64_t* eq_chunk_data,
    const uint64_t* chunk_alpha_kc,
    uint64_t* partials,
    uint64_t* acc_inout,
    size_t total_pairs,
    uint32_t sub_half_log,
    uint32_t max_blocks,
    const uint64_t* beta3,
    const uint64_t* beta2_3,
    const uint64_t* lambda3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (total_pairs == 0) return 0;
    if (!mm || !aa || !hh || !eq_in || !eq_chunk_data || !chunk_alpha_kc || !partials || !acc_inout) return -1;
    if (!beta3 || !beta2_3 || !lambda3 || sub_half_log > 30 || max_blocks == 0) return -2;
    size_t nb = (total_pairs + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    uint32_t cap = max_blocks < wrange_stream_cf::MAX_SC_BLOCKS ? max_blocks : wrange_stream_cf::MAX_SC_BLOCKS;
    if (nb > (size_t)cap) nb = (size_t)cap;
    wrange_stream_cf::wrange_stream_mat_round_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        mm, aa, hh, eq_in, eq_chunk_data, chunk_alpha_kc, partials, total_pairs, sub_half_log,
        stream_load_e3(beta3), stream_load_e3(beta2_3), stream_load_e3(lambda3));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    wrange_stream_cf::wrange_stream_acc_partials_k<<<5u, wrange_stream_cf::BLOCK, 0, stream>>>(
        partials, acc_inout, (uint32_t)nb, 5u);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_pad_dot(
    const uint64_t* pad_chunk,
    const uint64_t* eq_r_chunk,
    uint64_t* partials,
    uint64_t* dst_slot,
    size_t n_cells,
    uint32_t max_blocks,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells == 0) return 0;
    if (!pad_chunk || !eq_r_chunk || !partials || !dst_slot) return -1;
    if (max_blocks == 0) return -2;
    size_t nb = (n_cells + wrange_stream_cf::BLOCK - 1) / wrange_stream_cf::BLOCK;
    uint32_t cap = max_blocks < wrange_stream_cf::MAX_SC_BLOCKS ? max_blocks : wrange_stream_cf::MAX_SC_BLOCKS;
    if (nb > (size_t)cap) nb = (size_t)cap;
    wrange_stream_cf::wrange_stream_pad_dot_k<<<(unsigned)nb, wrange_stream_cf::BLOCK, 0, stream>>>(
        pad_chunk, eq_r_chunk, partials, n_cells);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    wrange_stream_cf::wrange_stream_acc_partials_k<<<1u, wrange_stream_cf::BLOCK, 0, stream>>>(
        partials, dst_slot, (uint32_t)nb, 1u);
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_wrange_stream_d2d_copy(
    void* dst,
    const void* src,
    size_t bytes,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    if (!dst || !src) return -1;
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    return (int)e;
}

extern "C" int zkml_reg_wrange_stream_zero(
    void* dst,
    size_t bytes,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    if (!dst) return -1;
    cudaError_t e = cudaMemsetAsync(dst, 0, bytes, stream);
    return (int)e;
}
