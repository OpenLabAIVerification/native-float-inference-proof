#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace ew_norm_cf {

static constexpr uint32_t BLOCK = 256u;
static constexpr uint32_t MAX_COL_BLOCKS = 4096u;
static constexpr uint32_t MAX_SC_BLOCKS = 1024u;
static constexpr uint32_t MAX_STRIDE = 64u;

using ext3 = fasr::ext3;

__device__ __forceinline__ ext3 e3_ld(const uint64_t* buf, size_t idx) {
    const size_t base = idx * 3;
    ext3 r;
    r.c0 = buf[base + 0];
    r.c1 = buf[base + 1];
    r.c2 = buf[base + 2];
    return r;
}

__device__ __forceinline__ void e3_st(uint64_t* buf, size_t idx, ext3 v) {
    const size_t base = idx * 3;
    buf[base + 0] = v.c0;
    buf[base + 1] = v.c1;
    buf[base + 2] = v.c2;
}

__device__ __forceinline__ ext3 e3_zero() {
    ext3 z;
    z.c0 = 0ULL;
    z.c1 = 0ULL;
    z.c2 = 0ULL;
    return z;
}

__device__ __forceinline__ ext3 e3_one() {
    ext3 o;
    o.c0 = 1ULL;
    o.c1 = 0ULL;
    o.c2 = 0ULL;
    return o;
}

using fasr::e3_add;
using fasr::e3_sub;
using fasr::e3_mul;

__device__ __forceinline__ uint64_t ct_u64_eq(uint64_t a, uint64_t b) {
    const uint64_t d = a ^ b;
    return (((d | (0ULL - d)) >> 63) ^ 1ULL);
}

__device__ __forceinline__ ext3 ct_e3_select(uint64_t mask, ext3 a, ext3 b) {
    ext3 r;
    r.c0 = (a.c0 & mask) | (b.c0 & ~mask);
    r.c1 = (a.c1 & mask) | (b.c1 & ~mask);
    r.c2 = (a.c2 & mask) | (b.c2 & ~mask);
    return r;
}

__device__ __forceinline__ uint64_t ct_a_prime_i32(
    int32_t w32,
    uint64_t abs_mask,
    uint64_t sq_mask
) {
    const int64_t w = (int64_t)w32;
    const uint64_t uw = (uint64_t)w;
    const uint64_t sm = (uint64_t)(w >> 63);
    const uint64_t mag = (uw ^ sm) - sm;
    const uint64_t mag_sq = mag * mag;
    return (mag & abs_mask) | (mag_sq & sq_mask);
}

// Exact 128-bit unsigned accumulation: (*hi:*lo) += addend, zero branches.
__device__ __forceinline__ void ct_u128_add_u64(
    uint64_t* lo,
    uint64_t* hi,
    uint64_t addend
) {
    uint64_t l = *lo;
    uint64_t h = *hi;
    asm("add.cc.u64 %0, %0, %2;\n\t"
        "addc.u64   %1, %1, 0;\n\t"
        : "+l"(l), "+l"(h)
        : "l"(addend));
    *lo = l;
    *hi = h;
}

// Unsigned 64-bit subtraction with borrow bit (1 iff a < b), zero branches.
__device__ __forceinline__ uint64_t ct_u64_sub_borrow(
    uint64_t a,
    uint64_t b,
    uint64_t* diff_out
) {
    uint64_t diff;
    uint32_t brw;
    asm("sub.cc.u64 %0, %2, %3;\n\t"
        "subc.u32   %1, 0, 0;\n\t"
        : "=l"(diff), "=r"(brw)
        : "l"(a), "l"(b));
    *diff_out = diff;
    return (uint64_t)(brw & 1u);
}

__device__ __forceinline__ uint64_t gl_canon_cf(uint64_t x) {
#if defined(FASR_E3_PTX_DEV)
    return fasr::e3_ptx::gl_canon(x);
#else
    return fasr::gl_canon(x);
#endif
}

__device__ __forceinline__ uint64_t gl_add_cf(uint64_t a, uint64_t b) {
#if defined(FASR_E3_PTX_DEV)
    return fasr::e3_ptx::gl_add(a, b);
#else
    return fasr::gl_add(a, b);
#endif
}

__device__ __forceinline__ uint64_t gl_sub_cf(uint64_t a, uint64_t b) {
#if defined(FASR_E3_PTX_DEV)
    return fasr::e3_ptx::gl_sub(a, b);
#else
    return fasr::gl_sub(a, b);
#endif
}

__device__ __forceinline__ uint64_t gl_mul_cf(uint64_t a, uint64_t b) {
#if defined(FASR_E3_PTX_DEV)
    return fasr::e3_ptx::gl_mul(a, b);
#else
    return fasr::gl_mul(a, b);
#endif
}

// Shared-memory tree reduction for 5 ext3 accumulators + zero scrub.
__device__ __forceinline__ void reduce5_add_and_scrub(
    uint64_t* sh,
    uint32_t tid,
    uint32_t bid,
    uint32_t nb,
    ext3 a0,
    ext3 a1,
    ext3 a2,
    ext3 a3,
    ext3 a4,
    uint64_t* partials
) {
    #pragma unroll 1
    for (uint32_t x = 0u; x < 5u; ++x) {
        ext3 v = e3_zero();
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), a0, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), a1, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), a2, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), a3, v);
        v = ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), a4, v);
        e3_st(sh, tid, v);
        __syncthreads();
        for (uint32_t off = BLOCK >> 1; off > 0u; off >>= 1) {
            if (tid < off) {
                e3_st(sh, tid, e3_add(e3_ld(sh, tid), e3_ld(sh, tid + off)));
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const size_t dst = (size_t)x * (size_t)nb + (size_t)bid;
            e3_st(partials, dst, e3_add(e3_ld(partials, dst), e3_ld(sh, 0)));
        }
        __syncthreads();
    }
    e3_st(sh, tid, e3_zero());
}

// Kernel 1: exact 128-bit per-column sum of a'(m) over n_rows x 2^col_bits.
__global__ void ew_norm_colsum_i32_k(
    const int32_t* __restrict__ cells,
    uint64_t* __restrict__ col_sums,
    size_t n_rows,
    uint32_t col_bits,
    uint32_t want_abs
) {
    const uint64_t abs_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 1ULL);
    const uint64_t sq_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 2ULL);
    const size_t cols = (size_t)1ULL << col_bits;
    const size_t grid_stride = (size_t)gridDim.x * (size_t)BLOCK;
    for (size_t j = (size_t)blockIdx.x * (size_t)BLOCK + (size_t)threadIdx.x;
         j < cols;
         j += grid_stride) {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        for (size_t row = 0; row < n_rows; ++row) {
            const int32_t w32 = cells[(row << col_bits) + j];
            const uint64_t ap = ct_a_prime_i32(w32, abs_mask, sq_mask);
            ct_u128_add_u64(&lo, &hi, ap);
        }
        col_sums[j * 2 + 0] = lo;
        col_sums[j * 2 + 1] = hi;
    }
}

// Kernel 2: constant-flow over-cap check + K-bit slack decomposition into z_e3.
__global__ void ew_norm_zbits_k(
    const uint64_t* __restrict__ col_sums,
    uint64_t* __restrict__ z_e3,
    uint32_t* __restrict__ err_flag,
    uint32_t col_bits,
    uint32_t k_bits,
    uint64_t cap,
    uint32_t kind_bit,
    uint32_t non_boolean
) {
    const uint32_t tid = threadIdx.x;
    const size_t cols = (size_t)1ULL << col_bits;
    const size_t cols_padded = ((cols + (size_t)BLOCK - 1) / (size_t)BLOCK) * (size_t)BLOCK;
    const size_t grid_stride = (size_t)gridDim.x * (size_t)BLOCK;
    uint32_t bad_acc = 0u;

    for (size_t j = (size_t)blockIdx.x * (size_t)BLOCK + (size_t)tid;
         j < cols_padded;
         j += grid_stride) {
        if (j < cols) {
            const uint64_t s_lo = col_sums[j * 2 + 0];
            const uint64_t s_hi = col_sums[j * 2 + 1];
            uint64_t slack_lo = 0ULL;
            const uint64_t brw = ct_u64_sub_borrow(cap, s_lo, &slack_lo);
            const uint64_t hi_nz = ct_u64_eq(s_hi, 0ULL) ^ 1ULL;
            const uint32_t over = (uint32_t)(brw | hi_nz);
            bad_acc |= over;

            if (non_boolean == 0u) {
                for (uint32_t t = 0u; t < k_bits; ++t) {
                    ext3 bit;
                    bit.c0 = (slack_lo >> t) & 1ULL;
                    bit.c1 = 0ULL;
                    bit.c2 = 0ULL;
                    e3_st(z_e3, ((size_t)t << col_bits) + j, bit);
                }
            } else {
                // Test-only cheat_non_boolean: write (cap - sum) mod p at t=0.
                const uint64_t lo_p = gl_canon_cf(s_lo);
                const uint64_t hi_p = gl_mul_cf(gl_canon_cf(s_hi), 0xFFFFFFFFULL);
                const uint64_t sum_p = gl_add_cf(lo_p, hi_p);
                ext3 sl;
                sl.c0 = gl_sub_cf(cap, sum_p);
                sl.c1 = 0ULL;
                sl.c2 = 0ULL;
                e3_st(z_e3, j, sl);
            }
        }
    }

    // Warp + block OR reduction; unconditional shared store/scrub and atomicOr on tid == 0.
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        bad_acc |= __shfl_down_sync(0xffffffffu, bad_acc, off);
    }
    __shared__ uint32_t s_bad[BLOCK];
    s_bad[tid] = bad_acc;
    __syncthreads();
    if (tid == 0u) {
        uint32_t b = 0u;
        for (uint32_t w = 0u; w < (BLOCK / 32u); ++w) {
            b |= s_bad[w * 32u];
        }
        const uint32_t any_bad = (uint32_t)(ct_u64_eq((uint64_t)b, 0ULL) ^ 1ULL);
        atomicOr(err_flag, any_bad << kind_bit);
    }
    __syncthreads();
    s_bad[tid] = 0u;
}

// Kernel 3: streamed Term A (w * a') round i < r_mat for 1 normed matrix.
// Adds block partials into SoA partials[x * nb + blockIdx.x] for x in 0..5.
__global__ void ew_norm_stream_round_k(
    const int32_t* __restrict__ cells,
    const uint64_t* __restrict__ eq_r,
    const uint64_t* __restrict__ w_tab,
    uint64_t* __restrict__ partials,
    size_t half,
    size_t w_pair_mask,
    uint32_t stride,
    uint32_t want_abs,
    uint32_t nb,
    ext3 em
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint64_t abs_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 1ULL);
    const uint64_t sq_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 2ULL);
    const size_t grid_stride = (size_t)gridDim.x * (size_t)BLOCK;

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t j = (size_t)bid * (size_t)BLOCK + (size_t)tid;
         j < half;
         j += grid_stride) {
        const size_t base_lo = (2 * j) * (size_t)stride;
        const size_t base_hi = (2 * j + 1) * (size_t)stride;
        ext3 a_lo = e3_zero();
        ext3 a_hi = e3_zero();
        for (uint32_t k = 0u; k < stride; ++k) {
            const ext3 ek = e3_ld(eq_r, (size_t)k);
            ext3 ap_lo;
            ap_lo.c0 = ct_a_prime_i32(cells[base_lo + k], abs_mask, sq_mask);
            ap_lo.c1 = 0ULL;
            ap_lo.c2 = 0ULL;
            ext3 ap_hi;
            ap_hi.c0 = ct_a_prime_i32(cells[base_hi + k], abs_mask, sq_mask);
            ap_hi.c1 = 0ULL;
            ap_hi.c2 = 0ULL;
            a_lo = e3_add(a_lo, e3_mul(ap_lo, ek));
            a_hi = e3_add(a_hi, e3_mul(ap_hi, ek));
        }

        const size_t wp = j & w_pair_mask;
        const ext3 w_lo = e3_mul(em, e3_ld(w_tab, 2 * wp));
        const ext3 w_hi = e3_mul(em, e3_ld(w_tab, 2 * wp + 1));

        const ext3 da = e3_sub(a_hi, a_lo);
        const ext3 dw = e3_sub(w_hi, w_lo);
        ext3 a_cur = a_lo;
        ext3 w_cur = w_lo;
        #pragma unroll 1
        for (uint32_t x = 0u; x < 5u; ++x) {
            const ext3 term = e3_mul(w_cur, a_cur);
            acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
            acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
            acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
            acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
            acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
            a_cur = e3_add(a_cur, da);
            w_cur = e3_add(w_cur, dw);
        }
    }

    __shared__ uint64_t sh[BLOCK * 3u];
    reduce5_add_and_scrub(sh, tid, bid, nb, acc0, acc1, acc2, acc3, acc4, partials);
}

// Kernel 4: materialize folded a'(m) from i32 cells into ext3 at round r_mat.
__global__ void ew_norm_materialize_k(
    const int32_t* __restrict__ cells,
    const uint64_t* __restrict__ eq_r,
    uint64_t* __restrict__ aa_out,
    size_t sub_len,
    uint32_t stride,
    uint32_t want_abs
) {
    const uint64_t abs_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 1ULL);
    const uint64_t sq_mask = 0ULL - ct_u64_eq((uint64_t)want_abs, 2ULL);
    const size_t grid_stride = (size_t)gridDim.x * (size_t)BLOCK;
    for (size_t j = (size_t)blockIdx.x * (size_t)BLOCK + (size_t)threadIdx.x;
         j < sub_len;
         j += grid_stride) {
        const size_t base = j * (size_t)stride;
        ext3 acc = e3_zero();
        for (uint32_t k = 0u; k < stride; ++k) {
            ext3 ap;
            ap.c0 = ct_a_prime_i32(cells[base + k], abs_mask, sq_mask);
            ap.c1 = 0ULL;
            ap.c2 = 0ULL;
            acc = e3_add(acc, e3_mul(ap, e3_ld(eq_r, (size_t)k)));
        }
        e3_st(aa_out, j, acc);
    }
}

// Kernel 5: dense Term A and/or Term Z sum-check round (sub-chunk or chunk).
// mode bits (public scalar):
//   bit 0 (1): include Term A = w * a'
//   bit 1 (2): include Term Z = om * z + [lambda * eq * lz * z * (1 - z)]
//   bit 2 (4): skip booleanity term (test-only cheat_non_boolean)
__global__ void ew_norm_dense_round_k(
    const uint64_t* __restrict__ aa,
    const uint64_t* __restrict__ w_tab,
    const uint64_t* __restrict__ zz,
    const uint64_t* __restrict__ om,
    const uint64_t* __restrict__ lz,
    const uint64_t* __restrict__ eq_hi,
    const uint64_t* __restrict__ eq_in,
    uint64_t* __restrict__ partials,
    size_t half,
    size_t w_pair_mask,
    uint32_t sub_half_log,
    uint32_t mode,
    uint32_t nb,
    ext3 em,
    ext3 lambda
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t has_a = mode & 1u;
    const uint32_t has_z = (mode >> 1u) & 1u;
    const uint32_t do_bool = ((mode >> 2u) & 1u) ^ 1u;
    const size_t in_mask = ((size_t)1ULL << sub_half_log) - 1;
    const size_t grid_stride = (size_t)gridDim.x * (size_t)BLOCK;
    const ext3 one = e3_one();

    ext3 acc0 = e3_zero();
    ext3 acc1 = e3_zero();
    ext3 acc2 = e3_zero();
    ext3 acc3 = e3_zero();
    ext3 acc4 = e3_zero();

    for (size_t j = (size_t)bid * (size_t)BLOCK + (size_t)tid;
         j < half;
         j += grid_stride) {
        if (has_a != 0u) {
            const ext3 a_lo = e3_ld(aa, 2 * j);
            const ext3 a_hi = e3_ld(aa, 2 * j + 1);
            const size_t wp = j & w_pair_mask;
            const ext3 w_lo = e3_mul(em, e3_ld(w_tab, 2 * wp));
            const ext3 w_hi = e3_mul(em, e3_ld(w_tab, 2 * wp + 1));
            const ext3 da = e3_sub(a_hi, a_lo);
            const ext3 dw = e3_sub(w_hi, w_lo);
            ext3 a_cur = a_lo;
            ext3 w_cur = w_lo;
            #pragma unroll 1
            for (uint32_t x = 0u; x < 5u; ++x) {
                const ext3 term = e3_mul(w_cur, a_cur);
                acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
                acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
                acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
                acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
                acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
                a_cur = e3_add(a_cur, da);
                w_cur = e3_add(w_cur, dw);
            }
        }
        if (has_z != 0u) {
            const ext3 z_lo = e3_ld(zz, 2 * j);
            const ext3 z_hi = e3_ld(zz, 2 * j + 1);
            const ext3 om_lo = e3_ld(om, 2 * j);
            const ext3 om_hi = e3_ld(om, 2 * j + 1);
            const ext3 lz_lo = e3_ld(lz, 2 * j);
            const ext3 lz_hi = e3_ld(lz, 2 * j + 1);
            const size_t c_idx = j >> sub_half_log;
            const size_t in_j = j & in_mask;
            const ext3 e_hi_c = e3_ld(eq_hi, c_idx);
            const ext3 eq_lo = e3_mul(e_hi_c, e3_ld(eq_in, 2 * in_j));
            const ext3 eq_hi_v = e3_mul(e_hi_c, e3_ld(eq_in, 2 * in_j + 1));

            const ext3 dz = e3_sub(z_hi, z_lo);
            const ext3 dom = e3_sub(om_hi, om_lo);
            const ext3 dlz = e3_sub(lz_hi, lz_lo);
            const ext3 deq = e3_sub(eq_hi_v, eq_lo);
            ext3 z_cur = z_lo;
            ext3 om_cur = om_lo;
            ext3 lz_cur = lz_lo;
            ext3 eq_cur = eq_lo;
            #pragma unroll 1
            for (uint32_t x = 0u; x < 5u; ++x) {
                ext3 term = e3_mul(om_cur, z_cur);
                if (do_bool != 0u) {
                    const ext3 oz = e3_sub(one, z_cur);
                    const ext3 zb = e3_mul(z_cur, oz);
                    const ext3 e_lz = e3_mul(eq_cur, lz_cur);
                    const ext3 b_term = e3_mul(lambda, e3_mul(e_lz, zb));
                    term = e3_add(term, b_term);
                }
                acc0 = e3_add(acc0, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 0ULL), term, e3_zero()));
                acc1 = e3_add(acc1, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 1ULL), term, e3_zero()));
                acc2 = e3_add(acc2, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 2ULL), term, e3_zero()));
                acc3 = e3_add(acc3, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 3ULL), term, e3_zero()));
                acc4 = e3_add(acc4, ct_e3_select(0ULL - ct_u64_eq((uint64_t)x, 4ULL), term, e3_zero()));
                z_cur = e3_add(z_cur, dz);
                om_cur = e3_add(om_cur, dom);
                lz_cur = e3_add(lz_cur, dlz);
                eq_cur = e3_add(eq_cur, deq);
            }
        }
    }

    __shared__ uint64_t sh[BLOCK * 3u];
    reduce5_add_and_scrub(sh, tid, bid, nb, acc0, acc1, acc2, acc3, acc4, partials);
}

static inline ext3 load_host_e3(const uint64_t* p) {
    ext3 r;
    r.c0 = p[0];
    r.c1 = p[1];
    r.c2 = p[2];
    return r;
}

}  // namespace ew_norm_cf

extern "C" int zkml_reg_ew_norm_colsum_i32(
    const int32_t* cells,
    uint64_t* col_sums,
    size_t n_rows,
    uint32_t col_bits,
    uint32_t want_abs,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!cells || !col_sums) return -1;
    if (n_rows == 0 || col_bits > 20u || want_abs > 2u) return -2;
    const size_t cols = (size_t)1ULL << col_bits;
    size_t nb = (cols + ew_norm_cf::BLOCK - 1) / ew_norm_cf::BLOCK;
    if (nb > ew_norm_cf::MAX_COL_BLOCKS) nb = ew_norm_cf::MAX_COL_BLOCKS;
    ew_norm_cf::ew_norm_colsum_i32_k<<<(unsigned)nb, ew_norm_cf::BLOCK, 0, stream>>>(
        cells, col_sums, n_rows, col_bits, want_abs
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_ew_norm_zbits(
    const uint64_t* col_sums,
    uint64_t* z_e3,
    uint32_t* err_flag,
    uint32_t col_bits,
    uint32_t k_bits,
    uint64_t cap,
    uint32_t kind_bit,
    uint32_t non_boolean,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!col_sums || !z_e3 || !err_flag) return -1;
    if (col_bits > 20u || k_bits == 0u || k_bits > 63u || kind_bit >= 32u || non_boolean > 1u) {
        return -2;
    }
    const size_t cols = (size_t)1ULL << col_bits;
    size_t nb = (cols + ew_norm_cf::BLOCK - 1) / ew_norm_cf::BLOCK;
    if (nb > ew_norm_cf::MAX_COL_BLOCKS) nb = ew_norm_cf::MAX_COL_BLOCKS;
    ew_norm_cf::ew_norm_zbits_k<<<(unsigned)nb, ew_norm_cf::BLOCK, 0, stream>>>(
        col_sums, z_e3, err_flag, col_bits, k_bits, cap, kind_bit, non_boolean
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_ew_norm_stream_round(
    const int32_t* cells,
    const uint64_t* eq_r,
    const uint64_t* w_tab,
    uint64_t* partials,
    size_t half,
    size_t w_pair_mask,
    uint32_t stride,
    uint32_t want_abs,
    uint32_t nb,
    const uint64_t* em3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!cells || !eq_r || !w_tab || !partials || !em3) return -1;
    if (half == 0 || stride == 0u || stride > ew_norm_cf::MAX_STRIDE ||
        want_abs > 2u || nb == 0u || nb > ew_norm_cf::MAX_SC_BLOCKS) {
        return -2;
    }
    size_t nb_launch = (half + ew_norm_cf::BLOCK - 1) / ew_norm_cf::BLOCK;
    if (nb_launch > (size_t)nb) nb_launch = (size_t)nb;
    ew_norm_cf::ew_norm_stream_round_k<<<(unsigned)nb_launch, ew_norm_cf::BLOCK, 0, stream>>>(
        cells, eq_r, w_tab, partials, half, w_pair_mask, stride, want_abs, nb,
        ew_norm_cf::load_host_e3(em3)
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_ew_norm_materialize(
    const int32_t* cells,
    const uint64_t* eq_r,
    uint64_t* aa_out,
    size_t sub_len,
    uint32_t stride,
    uint32_t want_abs,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (sub_len == 0) return 0;
    if (!cells || !eq_r || !aa_out) return -1;
    if (stride == 0u || stride > ew_norm_cf::MAX_STRIDE || want_abs > 2u) return -2;
    size_t nb = (sub_len + ew_norm_cf::BLOCK - 1) / ew_norm_cf::BLOCK;
    if (nb > ew_norm_cf::MAX_SC_BLOCKS) nb = ew_norm_cf::MAX_SC_BLOCKS;
    ew_norm_cf::ew_norm_materialize_k<<<(unsigned)nb, ew_norm_cf::BLOCK, 0, stream>>>(
        cells, eq_r, aa_out, sub_len, stride, want_abs
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_ew_norm_dense_round(
    const uint64_t* aa,
    const uint64_t* w_tab,
    const uint64_t* zz,
    const uint64_t* om,
    const uint64_t* lz,
    const uint64_t* eq_hi,
    const uint64_t* eq_in,
    uint64_t* partials,
    size_t half,
    size_t w_pair_mask,
    uint32_t sub_half_log,
    uint32_t mode,
    uint32_t nb,
    const uint64_t* em3,
    const uint64_t* lambda3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!partials || !em3 || !lambda3) return -1;
    if (half == 0 || nb == 0u || nb > ew_norm_cf::MAX_SC_BLOCKS ||
        sub_half_log > 31u || (mode & 3u) == 0u || mode > 7u) {
        return -2;
    }
    if ((mode & 1u) != 0u && (!aa || !w_tab)) return -1;
    if ((mode & 2u) != 0u && (!zz || !om || !lz || !eq_hi || !eq_in)) return -1;
    size_t nb_launch = (half + ew_norm_cf::BLOCK - 1) / ew_norm_cf::BLOCK;
    if (nb_launch > (size_t)nb) nb_launch = (size_t)nb;
    ew_norm_cf::ew_norm_dense_round_k<<<(unsigned)nb_launch, ew_norm_cf::BLOCK, 0, stream>>>(
        aa, w_tab, zz, om, lz, eq_hi, eq_in, partials,
        half, w_pair_mask, sub_half_log, mode, nb,
        ew_norm_cf::load_host_e3(em3),
        ew_norm_cf::load_host_e3(lambda3)
    );
    return (int)cudaGetLastError();
}
