#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"

namespace wrange_rowgen_cf {

using fasr::ext3;
using fasr::e3_add;
using fasr::e3_mul;
using fasr::e3_one;
using fasr::e3_scale;
using fasr::e3_sub;
using fasr::e3_zero;

constexpr uint32_t BLOCK = 256;
constexpr uint32_t MAX_GRID_BLOCKS = 4096;
constexpr uint32_t MAX_REDUCE_BLOCKS = 1024;
constexpr uint32_t MAX_SPARSE_PAIRS = 8;

struct alignas(8) Coef8 {
    ext3 w[8];
};

struct alignas(8) SparsePairs {
    uint64_t pair[MAX_SPARSE_PAIRS];
    ext3 w0[MAX_SPARSE_PAIRS];
    ext3 w1[MAX_SPARSE_PAIRS];
    uint32_t count;
    uint32_t pad_;
};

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

__device__ __forceinline__ uint64_t ct_u64_eq(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    return (((d | (0ULL - d)) >> 63) ^ 1ULL);
}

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

__device__ __forceinline__ ext3 warp_sum_e3(ext3 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o0 = __shfl_down_sync(0xffffffffu, v.c0, off);
        uint64_t o1 = __shfl_down_sync(0xffffffffu, v.c1, off);
        uint64_t o2 = __shfl_down_sync(0xffffffffu, v.c2, off);
        v = e3_add(v, ext3{o0, o1, o2});
    }
    return v;
}

static inline ext3 load_host_e3(const uint64_t* p) {
    return ext3{p[0], p[1], p[2]};
}

// 1. Lift base-field u64 cells to E3(c0, 0, 0) on device (single pad source).
__global__ void rg_lift_base_to_e3_k(
    const uint64_t* __restrict__ src_u64,
    uint64_t* __restrict__ dst_e3,
    size_t n_cells
) {
    for (size_t idx = (size_t)blockIdx.x * BLOCK + threadIdx.x;
         idx < n_cells;
         idx += (size_t)gridDim.x * BLOCK) {
        uint64_t* out = dst_e3 + idx * 3;
        out[0] = src_u64[idx];
        out[1] = 0ULL;
        out[2] = 0ULL;
    }
}

// 2. Scale an E3 device vector in-place by a public base-field scalar scale_f.
__global__ void rg_scale_e3_base_k(
    uint64_t* __restrict__ vec_e3,
    size_t n_cells,
    uint64_t scale_f
) {
    for (size_t idx = (size_t)blockIdx.x * BLOCK + threadIdx.x;
         idx < n_cells;
         idx += (size_t)gridDim.x * BLOCK) {
        ext3 v = e3_ld(vec_e3, idx);
        e3_st(vec_e3, idx, ext3{
            gl_mul_cf(v.c0, scale_f),
            gl_mul_cf(v.c1, scale_f),
            gl_mul_cf(v.c2, scale_f),
        });
    }
}

// 3. GEN_A weight run: compute a'(w) (0, |w|, or w^2) for 1 group into rows8.
__global__ void __launch_bounds__(256) rg_gen_a_weights_k(
    const int32_t* __restrict__ w_cells,
    uint64_t* __restrict__ rows8,
    uint64_t row_len,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols,
    uint64_t w_off,
    uint32_t want_abs
) {
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);
    for (uint64_t k = (uint64_t)blockIdx.x * BLOCK + threadIdx.x;
         k < ncols;
         k += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t base_e = w_off + (k << log_m) + 8ULL * (uint64_t)grp;
        const int4 lo = *reinterpret_cast<const int4*>(w_cells + base_e);
        const int4 hi = *reinterpret_cast<const int4*>(w_cells + base_e + 4);
        const int32_t xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint64_t mag = 0ULL;
            uint64_t w_gl = ct_i64_to_gl((int64_t)xv[r], &mag);
            uint64_t mag_sq = gl_mul_cf(mag, mag);
            uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
#if defined(WRANGE_ROWGEN_TAINT_MUTANT) && (WRANGE_ROWGEN_TAINT_MUTANT == 1)
            // Planted mutant 1 (branch): secret-dependent early return.
            if (w_gl == 0x123456789ULL) {
                rows8[(uint64_t)r * row_len + col0 + k] = 0ULL;
                return;
            }
            rows8[(uint64_t)r * row_len + col0 + k] = a_gl;
#elif defined(WRANGE_ROWGEN_TAINT_MUTANT) && (WRANGE_ROWGEN_TAINT_MUTANT == 2)
            // Planted mutant 2 (index): secret-dependent row offset write.
            rows8[(w_gl & 7ULL) * row_len + col0 + k] = a_gl;
#elif defined(WRANGE_ROWGEN_TAINT_MUTANT) && (WRANGE_ROWGEN_TAINT_MUTANT == 3)
            // Planted mutant 3 (guard): secret-predicated global store.
            if (w_gl != 0ULL) {
                rows8[(uint64_t)r * row_len + col0 + k] = a_gl;
            }
#elif defined(WRANGE_ROWGEN_TAINT_MUTANT) && (WRANGE_ROWGEN_TAINT_MUTANT == 4)
            // Planted mutant 4 (varlat): secret 64-bit integer division.
            rows8[(uint64_t)r * row_len + col0 + k] = a_gl / (w_gl | 1ULL);
#else
            (void)w_gl;
            rows8[(uint64_t)r * row_len + col0 + k] = a_gl;
#endif
        }
    }
}

// 4. General public-bounds slice scatter into rows8 for group grp.
// Supports arbitrary dst_cell0 alignment and word stride (1 for u64, 3 for E3).
__global__ void __launch_bounds__(256) rg_scatter_slice_k(
    const uint64_t* __restrict__ src_words,
    uint64_t* __restrict__ rows8,
    uint64_t row_len,
    uint32_t log_m,
    uint32_t grp,
    uint64_t dst_cell0,
    uint64_t n_cells,
    uint32_t stride_words,
    uint32_t word_off
) {
    const uint64_t m_size = 1ULL << log_m;
    const uint64_t b0 = dst_cell0 >> log_m;
    const uint64_t b1 = (dst_cell0 + n_cells + m_size - 1ULL) >> log_m;
    const uint64_t n_items = (b1 - b0) * 8ULL;
    const uint64_t dst_end = dst_cell0 + n_cells;
    for (uint64_t item = (uint64_t)blockIdx.x * BLOCK + threadIdx.x;
         item < n_items;
         item += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t col = b0 + (item >> 3);
        const uint64_t loc = item & 7ULL;
        const uint64_t cell = (col << log_m) + 8ULL * (uint64_t)grp + loc;
        if (cell >= dst_cell0 && cell < dst_end) {
            const uint64_t src_idx = cell - dst_cell0;
            rows8[loc * row_len + col] =
                src_words[src_idx * (uint64_t)stride_words + (uint64_t)word_off];
        }
    }
}

// 5. GEN_H chunk: warp-batched base-norm Montgomery inversion of d_i in GF(p^3),
// writing all 3 coordinates h.c0, h.c1, h.c2 into rows8 at col, cube_cols+col,
// and 2*cube_cols+col. Strictly constant flow; zero shared-mem retention on exit.
__global__ void __launch_bounds__(256) rg_gen_h_chunk_k(
    const int32_t* __restrict__ w_cells,
    uint64_t* __restrict__ rows8,
    uint32_t* __restrict__ err_flag,
    uint64_t row_len,
    uint64_t cube_cols,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols,
    uint64_t w_off,
    uint32_t want_abs,
    ext3 alpha_minus_kc,
    ext3 beta_c,
    ext3 beta2
) {
    __shared__ uint64_t s_a[BLOCK];
    __shared__ uint64_t s_b[BLOCK];
    __shared__ uint64_t s_pre[BLOCK];
    __shared__ uint64_t s_inv[8];
    __shared__ uint64_t s_bad[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint64_t abs_mask = 0ULL - (uint64_t)(want_abs == 1u);
    const uint64_t sq_mask = 0ULL - (uint64_t)(want_abs == 2u);
    const uint64_t n_items = ncols * 8ULL;
    const uint64_t n_padded = ((n_items + (uint64_t)(BLOCK - 1)) / (uint64_t)BLOCK) * (uint64_t)BLOCK;
    uint64_t bad_acc = 0ULL;

    for (uint64_t base = (uint64_t)blockIdx.x * BLOCK;
         base < n_padded;
         base += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t item = base + tid;
        const bool in_bounds = (item < n_items);
        const uint64_t active = in_bounds ? 1ULL : 0ULL;

        uint64_t x0 = 0ULL, x1 = 0ULL, x2 = 0ULL;
        uint64_t safe_nv = 1ULL;
        uint64_t zmask = 0ULL;
        uint64_t loc = 0ULL;
        uint64_t col = 0ULL;

        if (in_bounds) {
            const uint64_t k_col = item >> 3;
            loc = item & 7ULL;
            col = col0 + k_col;
            const uint64_t w_idx = w_off + (k_col << log_m) + 8ULL * (uint64_t)grp + loc;
            int64_t w = (int64_t)w_cells[w_idx];
            uint64_t mag = 0ULL;
            uint64_t w_gl = ct_i64_to_gl(w, &mag);
            uint64_t mag_sq = gl_mul_cf(mag, mag);
            uint64_t a_gl = (mag & abs_mask) | (mag_sq & sq_mask);
            ext3 d = e3_sub(e3_sub(alpha_minus_kc, e3_scale(beta_c, w_gl)), e3_scale(beta2, a_gl));

            // Adjoint and base-field norm in GF(p)[X] / (X^3 - 7).
            const uint64_t a0 = d.c0, a1 = d.c1, a2 = d.c2;
            x0 = gl_sub_cf(gl_mul_cf(a0, a0), gl_mul7_cf(gl_mul_cf(a1, a2)));
            x1 = gl_sub_cf(gl_mul7_cf(gl_mul_cf(a2, a2)), gl_mul_cf(a0, a1));
            x2 = gl_sub_cf(gl_mul_cf(a1, a1), gl_mul_cf(a0, a2));
            const uint64_t t12 = gl_add_cf(gl_mul_cf(a1, x2), gl_mul_cf(a2, x1));
            const uint64_t nv = gl_add_cf(gl_mul_cf(a0, x0), gl_mul7_cf(t12));

            const uint64_t is_z = ct_u64_eq(nv, 0ULL) & active;
            bad_acc |= is_z;
            zmask = 0ULL - is_z;
            safe_nv = (1ULL & zmask) | (nv & ~zmask);
        }

        // Inclusive prefix product over base-field norms per 32-lane warp.
        s_a[tid] = safe_nv;
        __syncthreads();
        uint64_t* cur = s_a;
        uint64_t* nxt = s_b;
        #pragma unroll 1
        for (uint32_t off = 1; off < 32; off <<= 1) {
            uint64_t v = cur[tid];
            if (lane >= off) {
                v = gl_mul_cf(cur[tid - off], v);
            }
            nxt[tid] = v;
            __syncthreads();
            uint64_t* swp = cur;
            cur = nxt;
            nxt = swp;
        }
        s_pre[tid] = (lane == 0u) ? 1ULL : cur[tid - 1];
        if (lane == 31u) {
            s_inv[warp] = ct_gl_inv(cur[tid]);
        }
        __syncthreads();

        // Inclusive suffix product over base-field norms per 32-lane warp.
        s_a[tid] = safe_nv;
        __syncthreads();
        cur = s_a;
        nxt = s_b;
        #pragma unroll 1
        for (uint32_t off = 1; off < 32; off <<= 1) {
            uint64_t v = cur[tid];
            if (lane + off < 32u) {
                v = gl_mul_cf(v, cur[tid + off]);
            }
            nxt[tid] = v;
            __syncthreads();
            uint64_t* swp = cur;
            cur = nxt;
            nxt = swp;
        }
        const uint64_t suf = (lane == 31u) ? 1ULL : cur[tid + 1];
        const uint64_t ninv = gl_mul_cf(gl_mul_cf(s_pre[tid], suf), s_inv[warp]);
        const ext3 h_raw = ext3{
            gl_mul_cf(x0, ninv),
            gl_mul_cf(x1, ninv),
            gl_mul_cf(x2, ninv),
        };
        const ext3 h = ct_e3_select(zmask, e3_zero(), h_raw);

        if (in_bounds) {
            const uint64_t row_base = loc * row_len + col;
            rows8[row_base] = h.c0;
            rows8[row_base + cube_cols] = h.c1;
            rows8[row_base + 2ULL * cube_cols] = h.c2;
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

    s_a[tid] = 0ULL;
    s_b[tid] = 0ULL;
    s_pre[tid] = 0ULL;
    if (tid < 8u) {
        s_inv[tid] = 0ULL;
    }
}

// 6. Fill a public constant E3 value across 3 cube slices of rows8 (Zero chunks).
__global__ void __launch_bounds__(256) rg_fill_const_e3_cols_k(
    uint64_t* __restrict__ rows8,
    uint64_t row_len,
    uint64_t cube_cols,
    uint64_t col0,
    uint64_t ncols,
    ext3 const_val
) {
    for (uint64_t k = (uint64_t)blockIdx.x * BLOCK + threadIdx.x;
         k < ncols;
         k += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t col = col0 + k;
        #pragma unroll
        for (uint64_t loc = 0; loc < 8; ++loc) {
            const uint64_t row_base = loc * row_len + col;
            rows8[row_base] = const_val.c0;
            rows8[row_base + cube_cols] = const_val.c1;
            rows8[row_base + 2ULL * cube_cols] = const_val.c2;
        }
    }
}

// 7. F-17 replacing guard: constant-flow comparison of GEN_H rows8 against
// wrange_stream's h_ref_e3 for 1 chunk, emitting only a 4-byte mismatch count.
__global__ void __launch_bounds__(256) rg_cmp_h_chunk_k(
    const uint64_t* __restrict__ h_ref_e3,
    const uint64_t* __restrict__ rows8,
    uint32_t* __restrict__ mismatch_cnt,
    uint64_t row_len,
    uint64_t cube_cols,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint64_t n_items = ncols * 8ULL;
    uint32_t local_diff = 0u;

    for (uint64_t item = (uint64_t)blockIdx.x * BLOCK + tid;
         item < n_items;
         item += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t k_col = item >> 3;
        const uint64_t loc = item & 7ULL;
        const uint64_t col = col0 + k_col;
        const uint64_t cell_local = (k_col << log_m) + 8ULL * (uint64_t)grp + loc;
        const ext3 ref = e3_ld(h_ref_e3, (size_t)cell_local);
        const uint64_t row_base = loc * row_len + col;
        const uint64_t eq0 = ct_u64_eq(ref.c0, rows8[row_base]);
        const uint64_t eq1 = ct_u64_eq(ref.c1, rows8[row_base + cube_cols]);
        const uint64_t eq2 = ct_u64_eq(ref.c2, rows8[row_base + 2ULL * cube_cols]);
        local_diff += (uint32_t)(1ULL ^ (eq0 & eq1 & eq2));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_diff += __shfl_down_sync(0xffffffffu, local_diff, off);
    }
    if (lane == 0u) {
        atomicAdd(mismatch_cnt, local_diff);
    }
}

// 8. Collapse 8 rows in rows8 into dst_e3[col << stretch] with public Coef8.
// Used for both T4 reduction collapse (stretch=0) and T6 h accumulation.
__global__ void __launch_bounds__(256) rg_rows8_collapse_k(
    const uint64_t* __restrict__ rows8,
    uint64_t* __restrict__ dst_e3,
    uint64_t row_len,
    uint64_t col0,
    uint64_t ncols,
    uint32_t stretch,
    Coef8 coef8
) {
    for (uint64_t k = (uint64_t)blockIdx.x * BLOCK + threadIdx.x;
         k < ncols;
         k += (uint64_t)gridDim.x * BLOCK) {
        const uint64_t src_col = col0 + k;
        ext3 acc = e3_zero();
        #pragma unroll
        for (uint32_t loc = 0; loc < 8; ++loc) {
            const uint64_t cell = rows8[(uint64_t)loc * row_len + src_col];
            acc = e3_add(acc, e3_scale(coef8.w[loc], cell));
        }
        const uint64_t dst_col = src_col << stretch;
        e3_st(dst_e3, (size_t)dst_col, e3_add(e3_ld(dst_e3, (size_t)dst_col), acc));
    }
}

// 9a. T5 row_vals partial dot products: dot(rows8[loc], eq_r_e3) for loc=0..7.
__global__ void __launch_bounds__(256) rg_rows8_rowvals_k(
    const uint64_t* __restrict__ rows8,
    const uint64_t* __restrict__ eq_r_e3,
    uint64_t* __restrict__ partials_e3,
    uint64_t row_len,
    uint32_t n_blocks
) {
    __shared__ uint64_t s_warp[8 * 8 * 3];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    ext3 acc[8];
    #pragma unroll
    for (uint32_t loc = 0; loc < 8; ++loc) {
        acc[loc] = e3_zero();
    }

    for (uint64_t col = (uint64_t)blockIdx.x * BLOCK + tid;
         col < row_len;
         col += (uint64_t)n_blocks * BLOCK) {
        const ext3 eqv = e3_ld(eq_r_e3, (size_t)col);
        #pragma unroll
        for (uint32_t loc = 0; loc < 8; ++loc) {
            const uint64_t cell = rows8[(uint64_t)loc * row_len + col];
            acc[loc] = e3_add(acc[loc], e3_scale(eqv, cell));
        }
    }

    #pragma unroll
    for (uint32_t loc = 0; loc < 8; ++loc) {
        ext3 wsum = warp_sum_e3(acc[loc]);
        if (lane == 0u) {
            e3_st(s_warp, (size_t)(loc * 8u + warp), wsum);
        }
    }
    __syncthreads();

    if (tid < 8u) {
        ext3 bsum = e3_zero();
        #pragma unroll
        for (uint32_t w_id = 0; w_id < 8; ++w_id) {
            bsum = e3_add(bsum, e3_ld(s_warp, (size_t)(tid * 8u + w_id)));
        }
        e3_st(partials_e3, (size_t)((uint64_t)blockIdx.x * 8ULL + (uint64_t)tid), bsum);
    }
    __syncthreads();

    if (tid < 64u) {
        e3_st(s_warp, tid, e3_zero());
    }
}

// 9b. Reduce n_blocks x 8 partials into out8_e3[0..8) (192 B public wire bytes).
__global__ void __launch_bounds__(256) rg_reduce8_final_k(
    const uint64_t* __restrict__ partials_e3,
    uint64_t* __restrict__ out8_e3,
    uint32_t n_blocks
) {
    __shared__ uint64_t s_warp[8 * 8 * 3];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    ext3 acc[8];
    #pragma unroll
    for (uint32_t loc = 0; loc < 8; ++loc) {
        acc[loc] = e3_zero();
    }

    for (uint32_t b = tid; b < n_blocks; b += BLOCK) {
        #pragma unroll
        for (uint32_t loc = 0; loc < 8; ++loc) {
            acc[loc] = e3_add(acc[loc], e3_ld(partials_e3, (size_t)(b * 8u + loc)));
        }
    }

    #pragma unroll
    for (uint32_t loc = 0; loc < 8; ++loc) {
        ext3 wsum = warp_sum_e3(acc[loc]);
        if (lane == 0u) {
            e3_st(s_warp, (size_t)(loc * 8u + warp), wsum);
        }
    }
    __syncthreads();

    if (tid < 8u) {
        ext3 tot = e3_zero();
        #pragma unroll
        for (uint32_t w_id = 0; w_id < 8; ++w_id) {
            tot = e3_add(tot, e3_ld(s_warp, (size_t)(tid * 8u + w_id)));
        }
        e3_st(out8_e3, tid, tot);
    }
    __syncthreads();

    if (tid < 64u) {
        e3_st(s_warp, tid, e3_zero());
    }
}

// 10. T4 sparse-W round polynomial for mask-block claims: evaluates s(0), s(1),
// s(2) over <= 8 public (pair, w0, w1) entries in 1 warp with 0 W device memory.
__global__ void __launch_bounds__(32) rg_sparse_round_k(
    const uint64_t* __restrict__ f_e3,
    uint64_t* __restrict__ out3_e3,
    uint64_t half,
    SparsePairs sp
) {
    const uint32_t lane = threadIdx.x;
    ext3 s0 = e3_zero();
    ext3 s1 = e3_zero();
    ext3 s2 = e3_zero();

    if (lane < sp.count && sp.pair[lane] < half) {
        const uint64_t p = sp.pair[lane];
        const ext3 f0 = e3_ld(f_e3, (size_t)(2ULL * p));
        const ext3 f1 = e3_ld(f_e3, (size_t)(2ULL * p + 1ULL));
        const ext3 w0 = sp.w0[lane];
        const ext3 w1 = sp.w1[lane];
        s0 = e3_mul(f0, w0);
        s1 = e3_mul(f1, w1);
        const ext3 f2 = e3_sub(e3_add(f1, f1), f0);
        const ext3 w2 = e3_sub(e3_add(w1, w1), w0);
        s2 = e3_mul(f2, w2);
    }

    s0 = warp_sum_e3(s0);
    s1 = warp_sum_e3(s1);
    s2 = warp_sum_e3(s2);

    if (lane == 0u) {
        e3_st(out3_e3, 0, s0);
        e3_st(out3_e3, 1, s1);
        e3_st(out3_e3, 2, s2);
    }
}

}  // namespace wrange_rowgen_cf

static inline unsigned rg_blocks(uint64_t items, uint32_t cap) {
    uint64_t nb = (items + wrange_rowgen_cf::BLOCK - 1ULL) / wrange_rowgen_cf::BLOCK;
    if (nb == 0ULL) nb = 1ULL;
    if (nb > (uint64_t)cap) nb = (uint64_t)cap;
    return (unsigned)nb;
}

extern "C" int zkml_reg_rg_lift_base_to_e3(
    const uint64_t* src_u64,
    uint64_t* dst_e3,
    size_t n_cells,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells == 0) return 0;
    if (!src_u64 || !dst_e3) return -1;
    unsigned nb = rg_blocks((uint64_t)n_cells, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_lift_base_to_e3_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        src_u64, dst_e3, n_cells
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_scale_e3_base(
    uint64_t* vec_e3,
    size_t n_cells,
    uint64_t scale_f,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells == 0) return 0;
    if (!vec_e3) return -1;
    unsigned nb = rg_blocks((uint64_t)n_cells, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_scale_e3_base_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        vec_e3, n_cells, scale_f
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_gen_a_weights(
    const int32_t* w_cells,
    uint64_t* rows8,
    uint64_t row_len,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols,
    uint64_t w_off,
    uint32_t want_abs,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (ncols == 0) return 0;
    if (!w_cells || !rows8) return -1;
    if (log_m < 3u || log_m > 8u || want_abs > 2u || col0 + ncols > row_len) return -2;
    if (grp >= (1u << (log_m - 3u))) return -2;
    unsigned nb = rg_blocks(ncols, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_gen_a_weights_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        w_cells, rows8, row_len, log_m, grp, col0, ncols, w_off, want_abs
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_scatter_slice(
    const uint64_t* src_words,
    uint64_t* rows8,
    uint64_t row_len,
    uint32_t log_m,
    uint32_t grp,
    uint64_t dst_cell0,
    uint64_t n_cells,
    uint32_t stride_words,
    uint32_t word_off,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (n_cells == 0) return 0;
    if (!src_words || !rows8) return -1;
    if (log_m < 3u || log_m > 8u || stride_words == 0u || word_off >= stride_words) return -2;
    if (grp >= (1u << (log_m - 3u))) return -2;
    const uint64_t m_size = 1ULL << log_m;
    const uint64_t b0 = dst_cell0 >> log_m;
    const uint64_t b1 = (dst_cell0 + n_cells + m_size - 1ULL) >> log_m;
    if (b1 > row_len) return -2;
    unsigned nb = rg_blocks((b1 - b0) * 8ULL, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_scatter_slice_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        src_words, rows8, row_len, log_m, grp, dst_cell0, n_cells, stride_words, word_off
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_gen_h_chunk(
    const int32_t* w_cells,
    uint64_t* rows8,
    uint32_t* err_flag,
    uint64_t row_len,
    uint64_t cube_cols,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols,
    uint64_t w_off,
    uint32_t want_abs,
    const uint64_t* akc3,
    const uint64_t* beta_c3,
    const uint64_t* beta23,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (ncols == 0) return 0;
    if (!w_cells || !rows8 || !err_flag || !akc3 || !beta_c3 || !beta23) return -1;
    if (log_m < 3u || log_m > 8u || want_abs > 2u) return -2;
    if (grp >= (1u << (log_m - 3u))) return -2;
    if (col0 + ncols > cube_cols || 3ULL * cube_cols > row_len) return -2;
    unsigned nb = rg_blocks(ncols * 8ULL, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_gen_h_chunk_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        w_cells, rows8, err_flag, row_len, cube_cols, log_m, grp, col0, ncols, w_off, want_abs,
        wrange_rowgen_cf::load_host_e3(akc3),
        wrange_rowgen_cf::load_host_e3(beta_c3),
        wrange_rowgen_cf::load_host_e3(beta23)
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_fill_const_e3_cols(
    uint64_t* rows8,
    uint64_t row_len,
    uint64_t cube_cols,
    uint64_t col0,
    uint64_t ncols,
    const uint64_t* val3,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (ncols == 0) return 0;
    if (!rows8 || !val3) return -1;
    if (col0 + ncols > cube_cols || 3ULL * cube_cols > row_len) return -2;
    unsigned nb = rg_blocks(ncols, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_fill_const_e3_cols_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        rows8, row_len, cube_cols, col0, ncols, wrange_rowgen_cf::load_host_e3(val3)
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_cmp_h_chunk(
    const uint64_t* h_ref_e3,
    const uint64_t* rows8,
    uint32_t* mismatch_cnt,
    uint64_t row_len,
    uint64_t cube_cols,
    uint32_t log_m,
    uint32_t grp,
    uint64_t col0,
    uint64_t ncols,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (ncols == 0) return 0;
    if (!h_ref_e3 || !rows8 || !mismatch_cnt) return -1;
    if (log_m < 3u || log_m > 8u || grp >= (1u << (log_m - 3u))) return -2;
    if (col0 + ncols > cube_cols || 3ULL * cube_cols > row_len) return -2;
    unsigned nb = rg_blocks(ncols * 8ULL, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_cmp_h_chunk_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        h_ref_e3, rows8, mismatch_cnt, row_len, cube_cols, log_m, grp, col0, ncols
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_rows8_collapse(
    const uint64_t* rows8,
    uint64_t* dst_e3,
    uint64_t row_len,
    uint64_t col0,
    uint64_t ncols,
    uint32_t stretch,
    const uint64_t* coef8_u64,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (ncols == 0) return 0;
    if (!rows8 || !dst_e3 || !coef8_u64) return -1;
    if (col0 + ncols > row_len || stretch > 16u) return -2;
    wrange_rowgen_cf::Coef8 c8;
    for (int i = 0; i < 8; ++i) {
        c8.w[i] = wrange_rowgen_cf::load_host_e3(coef8_u64 + (size_t)i * 3);
    }
    unsigned nb = rg_blocks(ncols, wrange_rowgen_cf::MAX_GRID_BLOCKS);
    wrange_rowgen_cf::rg_rows8_collapse_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        rows8, dst_e3, row_len, col0, ncols, stretch, c8
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_rows8_rowvals(
    const uint64_t* rows8,
    const uint64_t* eq_r_e3,
    uint64_t* partials_e3,
    uint64_t* out8_e3,
    uint64_t row_len,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!rows8 || !eq_r_e3 || !partials_e3 || !out8_e3) return -1;
    if (row_len == 0) return -2;
    unsigned nb = rg_blocks(row_len, wrange_rowgen_cf::MAX_REDUCE_BLOCKS);
    wrange_rowgen_cf::rg_rows8_rowvals_k<<<nb, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        rows8, eq_r_e3, partials_e3, row_len, (uint32_t)nb
    );
    cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) return (int)e1;
    wrange_rowgen_cf::rg_reduce8_final_k<<<1, wrange_rowgen_cf::BLOCK, 0, stream>>>(
        partials_e3, out8_e3, (uint32_t)nb
    );
    return (int)cudaGetLastError();
}

extern "C" int zkml_reg_rg_sparse_round(
    const uint64_t* f_e3,
    uint64_t* out3_e3,
    uint64_t half,
    const uint64_t* pairs,
    const uint64_t* w0_u64,
    const uint64_t* w1_u64,
    uint32_t count,
    cudaStream_t stream
) {
    (void)cudaGetLastError();
    if (!f_e3 || !out3_e3) return -1;
    if (count > wrange_rowgen_cf::MAX_SPARSE_PAIRS || half == 0) return -2;
    if (count > 0 && (!pairs || !w0_u64 || !w1_u64)) return -1;
    wrange_rowgen_cf::SparsePairs sp{};
    sp.count = count;
    for (uint32_t i = 0; i < count; ++i) {
        sp.pair[i] = pairs[i];
        sp.w0[i] = wrange_rowgen_cf::load_host_e3(w0_u64 + (size_t)i * 3);
        sp.w1[i] = wrange_rowgen_cf::load_host_e3(w1_u64 + (size_t)i * 3);
    }
    wrange_rowgen_cf::rg_sparse_round_k<<<1, 32, 0, stream>>>(f_e3, out3_e3, half, sp);
    return (int)cudaGetLastError();
}
