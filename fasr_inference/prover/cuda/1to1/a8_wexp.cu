#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"
#include "../fasr/a8_imma_lut256.cuh"

typedef unsigned __int128 u128;

#define A8_WEXP_THREADS 256

// Constant-flow wide exp (R-SC5): public loop bounds, masks on secret data.
#define A8_WEXP_CF_TAB 2048
#define A8_WEXP_CF_ND 16
#define A8_WEXP_CF_G 16
#define A8_WEXP_CF_SROW 4096
#define A8_WEXP_CF_BCACHE 4

struct A8WexpCfLens {
    unsigned n[A8_WEXP_CF_ND];
};

// Exact canonical Goldilocks multiply on FMA carry chain + zero-ISETP reduce.
static __device__ __forceinline__ uint64_t a8_gl_mul_cf(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 lo0, lo1, hi0, hi1, brw, np0, np1;\n\t"
        "mul.lo.u32     lo0, %2, %4;\n\t"
        "mul.hi.u32     lo1, %2, %4;\n\t"
        "mad.lo.cc.u32  lo1, %2, %5, lo1;\n\t"
        "madc.hi.u32    hi0, %2, %5, 0;\n\t"
        "mad.lo.cc.u32  lo1, %3, %4, lo1;\n\t"
        "madc.hi.cc.u32 hi0, %3, %4, hi0;\n\t"
        "addc.u32       hi1, 0, 0;\n\t"
        "mad.lo.cc.u32  hi0, %3, %5, hi0;\n\t"
        "madc.hi.u32    hi1, %3, %5, hi1;\n\t"
        "sub.cc.u32     %0, lo0, hi1;\n\t"
        "subc.cc.u32    %1, lo1, 0;\n\t"
        "subc.u32       brw, 0, 0;\n\t"
        "sub.cc.u32     %0, %0, brw;\n\t"
        "subc.u32       %1, %1, 0;\n\t"
        "add.cc.u32     np0, hi0, 1;\n\t"
        "madc.lo.u32    np1, hi0, 0xffffffff, 0xffffffff;\n\t"
        "sub.cc.u32     %0, %0, np0;\n\t"
        "subc.cc.u32    %1, %1, np1;\n\t"
        "subc.u32       brw, 0, 0;\n\t"
        "sub.cc.u32     %0, %0, brw;\n\t"
        "subc.u32       %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
    return ((uint64_t)r1 << 32) | r0;
#else
    return gl_mul(a, b);
#endif
}

// Centred decode into signed int64_t (exact: |centred| <= 2^63 - 2^31 < 2^63).
static __device__ __forceinline__ int64_t a8_centred_cf64(uint64_t v) {
    const uint64_t half = (GL_P - 1) / 2;
    const uint64_t neg = (uint64_t)0 - ((half - v) >> 63);
    return (int64_t)(v + (0xFFFFFFFFULL & neg));
}

// Constant-flow signed 64-bit max via select (DEC-62 compliant, zero wrap).
static __device__ __forceinline__ int64_t a8_max_cf64(int64_t a, int64_t b) {
    return a < b ? b : a;
}

// One entry by a mask scan of the public prefix: e |= t[k] & (k == d).
static __device__ __forceinline__ uint64_t a8_sel_scan(const uint32_t* t, unsigned len, uint64_t d) {
    uint64_t e = 0;
    for (unsigned k = 0; k < len; ++k) {
        const uint64_t x = (uint64_t)k ^ d;
        const uint64_t ne = (uint64_t)0 - ((x | ((uint64_t)0 - x)) >> 63);
        e |= (uint64_t)t[k] & ~ne;
    }
    return e;
}

// Grouped scan: public loop over groups of 16, mask from d >> 4, lane by mask.
static __device__ __forceinline__ uint64_t a8_sel_grouped(const uint32_t* t, unsigned len, uint64_t d) {
    const unsigned dg = (unsigned)(d >> 4);
    const unsigned dl = (unsigned)d & 15u;
    constexpr int G = A8_WEXP_CF_G;
    uint32_t acc[G];
#pragma unroll
    for (int l = 0; l < G; ++l) acc[l] = 0;
    const unsigned ng = (len + G - 1) / G;
    for (unsigned g = 0; g < ng; ++g) {
        const unsigned x = dg ^ g;
        const uint32_t m = ~(uint32_t)((int)(x | (0u - x)) >> 31);
        uint4 v[G / 4];
        const uint4* tp = reinterpret_cast<const uint4*>(t + (size_t)g * G);
#pragma unroll
        for (int q = 0; q < G / 4; ++q) v[q] = tp[q];
        uint32_t w[G];
        __builtin_memcpy(w, v, sizeof(w));
#pragma unroll
        for (int l = 0; l < G; ++l) acc[l] |= w[l] & m;
    }
#pragma unroll
    for (int b = 3; b >= 0; --b) {
        const uint32_t mk = (uint32_t)0 - ((dl >> b) & 1u);
#pragma unroll
        for (int l = 0; l < (1 << b); ++l) acc[l] ^= (acc[l] ^ acc[l + (1 << b)]) & mk;
    }
    return (uint64_t)acc[0];
}

#define A8_WEXP_LEG_MAXDB 30

static __device__ __forceinline__ uint64_t a8_leg_scan(const uint64_t* __restrict__ t, unsigned w, uint32_t d) {
    uint64_t e = 0;
    for (unsigned k = 0; k < w; ++k) {
        const uint32_t x = (uint32_t)k ^ d;
        const uint32_t m32 = ~(uint32_t)((int)(x | (0u - x)) >> 31);
        e |= t[k] & (((uint64_t)m32 << 32) | m32);
    }
    return e;
}

static __device__ __forceinline__ uint64_t a8_leg_grouped(const uint64_t* __restrict__ t, unsigned w, uint32_t d) {
    const uint32_t dg = d >> 4;
    const uint32_t dl = d & 15u;
    uint64_t acc[16];
#pragma unroll
    for (int l = 0; l < 16; ++l) acc[l] = 0;
    const unsigned ng = w >> 4;
    for (unsigned g = 0; g < ng; ++g) {
        const uint32_t x = dg ^ g;
        const uint32_t m32 = ~(uint32_t)((int)(x | (0u - x)) >> 31);
        const uint64_t m = ((uint64_t)m32 << 32) | m32;
        const ulonglong2* tp = reinterpret_cast<const ulonglong2*>(t + (size_t)g * 16);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const ulonglong2 v = tp[q];
            acc[2 * q] |= v.x & m;
            acc[2 * q + 1] |= v.y & m;
        }
    }
    // Level b folds acc[l + 2^b] into acc[l] when bit b of the secret lane is set.
    const uint64_t m3 = (uint64_t)0 - (uint64_t)((dl >> 3) & 1u);
    const uint64_t m2 = (uint64_t)0 - (uint64_t)((dl >> 2) & 1u);
    const uint64_t m1 = (uint64_t)0 - (uint64_t)((dl >> 1) & 1u);
    const uint64_t m0 = (uint64_t)0 - (uint64_t)(dl & 1u);
#pragma unroll
    for (int l = 0; l < 8; ++l) acc[l] ^= (acc[l] ^ acc[l + 8]) & m3;
#pragma unroll
    for (int l = 0; l < 4; ++l) acc[l] ^= (acc[l] ^ acc[l + 4]) & m2;
#pragma unroll
    for (int l = 0; l < 2; ++l) acc[l] ^= (acc[l] ^ acc[l + 2]) & m1;
    acc[0] ^= (acc[0] ^ acc[1]) & m0;
    return acc[0];
}

// Fast form (a public fact of the public table, read by the block): db 8, up to 8 digit rows
// of 256 entries, each row a nonzero prefix then zeros, every entry at most 2^shift with shift at
// most 31. Then acc stays at most 2^shift and the chain is exact in 64 bits (a product below
// 2^62); the lookup is the INT8 Tensor Core one, and a row of 0, 1 or 2 live entries is a mask.
// Every other table takes the mask scans and the u128 chain. The choice depends on the public
// table, shift and shape only; both forms give the bits of the gather kernel they replace.
#define A8_WEXP_LEG_IMMA_ND 8

static __global__ void __launch_bounds__(A8_WEXP_THREADS) a8_wexp_kernel(
    const uint64_t* __restrict__ sc, long long cols, uint64_t p2, unsigned cap,
    const uint64_t* __restrict__ tab, unsigned db, unsigned nd, unsigned shift,
    uint64_t* __restrict__ out, unsigned* __restrict__ err) {
    __shared__ int64_t red[A8_WEXP_THREADS];
    __shared__ __align__(16) uint32_t s_t[A8_WEXP_LEG_IMMA_ND * 256];
    __shared__ uint2 s_b[A8_WEXP_LEG_IMMA_ND][4][32];
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t* row = sc + (long long)blockIdx.x * cols;
    uint64_t* o = out + (long long)blockIdx.x * cols;
    int wide = 1;  // 0: the fast form is exact for this table
    unsigned len[A8_WEXP_LEG_IMMA_ND];
#pragma unroll
    for (unsigned j = 0; j < (unsigned)A8_WEXP_LEG_IMMA_ND; ++j) len[j] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (db == 8u && nd <= (unsigned)A8_WEXP_LEG_IMMA_ND && blockDim.x == 256u) {
        int bad_t = 0;
        const uint64_t lim = shift <= 31u ? ((uint64_t)1 << shift) : (uint64_t)0;
#pragma unroll
        for (unsigned j = 0; j < (unsigned)A8_WEXP_LEG_IMMA_ND; ++j) {
            const uint64_t v = j < nd ? tab[j * 256u + threadIdx.x] : (uint64_t)0;
            s_t[j * 256u + threadIdx.x] = (uint32_t)v;
            const unsigned cnt = __reduce_max_sync(0xffffffffu, (unsigned)__syncthreads_count(v != 0));
            len[j] = cnt;
            // Entry k is live exactly for k < cnt (a nonzero prefix), and no entry is above 2^shift.
            bad_t |= (int)(v > lim) | (int)(threadIdx.x < cnt ? v == 0 : v != 0);
        }
        wide = __any_sync(0xffffffffu, __syncthreads_or(bad_t));  // block-uniform; the vote makes it warp-uniform
        if (wide == 0 && threadIdx.x < 32u) {
            for (unsigned j = 0; j < nd; ++j) {
                uint2 B[4];
                a8_imma_load_b(s_t + j * 256u, 256u, B);
#pragma unroll
                for (unsigned q = 0; q < 4u; ++q) s_b[j][q][threadIdx.x] = B[q];
            }
        }
    }
#endif
    // Row max: public strides, select-only max, warp shuffles on public lanes.
    int64_t m = (-9223372036854775807LL - 1LL);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x)
        m = a8_max_cf64(m, a8_centred_cf64(a8_gl_mul_cf(row[c], p2)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, (uint32_t)(uint64_t)m, off);
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, (uint32_t)((uint64_t)m >> 32), off);
        m = a8_max_cf64(m, (int64_t)(((uint64_t)hi << 32) | lo));
    }
    red[threadIdx.x] = m;
    __syncthreads();
    int64_t mx = red[0];
#pragma unroll
    for (int k = 1; k < A8_WEXP_THREADS / 32; ++k) mx = a8_max_cf64(mx, red[k * 32]);

    const uint64_t mask = (1ULL << db) - 1;
    const unsigned w = 1u << db;
    const unsigned capc = cap < 64 ? cap : 0;
    const uint64_t capm = cap < 64 ? ~0ULL : 0ULL;
    uint64_t bad = 0;
    // Uniform trip count per warp: the Tensor Core lookup needs all 32 lanes.
    for (long long c0 = 0; c0 < cols; c0 += blockDim.x) {
        const long long c = c0 + threadIdx.x;
        const bool inb = c < cols;
        const uint64_t x = inb ? row[c] : 0;
        const int64_t cv = a8_centred_cf64(a8_gl_mul_cf(x, p2));
        const uint64_t delta = inb ? (uint64_t)mx - (uint64_t)cv : 0;
        bad |= (delta >> capc) & capm;
        uint64_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (wide == 0) {
            uint64_t acc = (uint64_t)1 << (shift & 63u);
#pragma unroll
            for (unsigned j = 0; j < (unsigned)A8_WEXP_LEG_IMMA_ND; ++j) {
                if (j < nd) {
                    const uint32_t d = (uint32_t)((delta >> (8u * j)) & 255u);
                    const unsigned ln = len[j];
                    uint64_t e;
                    if (ln == 0u) {
                        e = 0;
                    } else if (ln == 1u) {
                        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
                        e = s_t[j * 256u] & m0;
                    } else if (ln == 2u) {
                        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
                        const uint32_t x1 = d ^ 1u;
                        const uint32_t m1 = ~(uint32_t)((int)(x1 | (0u - x1)) >> 31);
                        e = (s_t[j * 256u] & m0) | (s_t[j * 256u + 1u] & m1);
                    } else {
                        uint2 B[4];
#pragma unroll
                        for (unsigned q = 0; q < 4u; ++q) B[q] = s_b[j][q][lane];
                        e = a8_imma_lut256(B, d);
                    }
                    acc = (acc * e) >> shift;
                }
            }
            v = acc;
        } else
#endif
        {
            u128 acc = (u128)1 << shift;
#pragma unroll 1
            for (unsigned j = 0; j < nd; ++j) {
                const unsigned sh = j * db;
                const uint32_t d = sh >= 64 ? 0u : (uint32_t)((delta >> sh) & mask);
                const uint64_t* tj = tab + (size_t)j * w;
                const uint64_t e = db >= 4u ? a8_leg_grouped(tj, w, d) : a8_leg_scan(tj, w, d);
                acc = (acc * (u128)e) >> shift;
            }
            v = (uint64_t)acc;
        }
        // 2^64 - p = 2^32 - 1: the carry is 1 exactly when v >= p.
        const uint64_t ge = (uint64_t)(((u128)v + (u128)0xFFFFFFFFULL) >> 64);
        if (inb) o[c] = v - (GL_P & ((uint64_t)0 - ge));
    }
    // One word gets the refusal bit; the writing lanes are public.
    const unsigned bit = (unsigned)((bad | ((uint64_t)0 - bad)) >> 63);
    __syncwarp();
    const unsigned r = __reduce_or_sync(0xffffffffu, bit);
    if (lane == 0u) atomicOr(err, r);
}

// Exact 64x32 -> 96-bit multiply + right shift by shift in [16, 31].
// Caller guarantees result < 2^64 (holds for j=2 at shift>=16 and all j<8 at shift>=28).
static __device__ __forceinline__ uint64_t a8_mul64x32_shr(uint64_t a, uint32_t b, unsigned shift) {
    const uint32_t a0 = (uint32_t)a;
    const uint32_t a1 = (uint32_t)(a >> 32);
    const uint64_t p0 = (uint64_t)a0 * (uint64_t)b;
    const uint64_t p1 = (uint64_t)a1 * (uint64_t)b + (p0 >> 32);
    const uint32_t r0 = __funnelshift_r((uint32_t)p0, (uint32_t)p1, shift);
    const uint32_t r1 = __funnelshift_r((uint32_t)p1, (uint32_t)(p1 >> 32), shift);
    return ((uint64_t)r1 << 32) | r0;
}

// Exact wrapping (u128(lo, hi) * b) >> shift for shift in [1, 31], zero branches.
static __device__ __forceinline__ void a8_mul128x32_shr(
    uint64_t lo, uint64_t hi, uint32_t b, unsigned shift,
    uint64_t& out_lo, uint64_t& out_hi) {
    const uint64_t p0 = (uint64_t)(uint32_t)lo * (uint64_t)b;
    const uint64_t p1 = (uint64_t)(uint32_t)(lo >> 32) * (uint64_t)b + (p0 >> 32);
    const uint64_t p2 = (uint64_t)(uint32_t)hi * (uint64_t)b + (p1 >> 32);
    const uint32_t w0 = (uint32_t)p0;
    const uint32_t w1 = (uint32_t)p1;
    const uint32_t w2 = (uint32_t)p2;
    const uint32_t w3 = (uint32_t)(hi >> 32) * b + (uint32_t)(p2 >> 32);
    const uint32_t r0 = __funnelshift_r(w0, w1, shift);
    const uint32_t r1 = __funnelshift_r(w1, w2, shift);
    const uint32_t r2 = __funnelshift_r(w2, w3, shift);
    const uint32_t r3 = w3 >> shift;
    out_lo = ((uint64_t)r1 << 32) | r0;
    out_hi = ((uint64_t)r3 << 32) | r2;
}

// Lookup 1 digit with public len, t0_pub, t1_pub; uses SMEM IMMA B for j < BCACHE.
static __device__ __forceinline__ uint32_t a8_cf_digit(
    int j, unsigned len, uint32_t t0_pub, uint32_t t1_pub,
    const uint32_t* ts, const uint2 (*sb)[4][32], uint32_t d) {
    if (len == 0u) return 0u;
    if (len == 1u) {
        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
        return t0_pub & m0;
    }
    if (len == 2u) {
        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
        const uint32_t x1 = d ^ 1u;
        const uint32_t m1 = ~(uint32_t)((int)(x1 | (0u - x1)) >> 31);
        return (t0_pub & m0) | (t1_pub & m1);
    }
    if (len <= 4u) return (uint32_t)a8_sel_scan(ts, len, d);
    if (len <= 256u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 B[4];
        if (j < A8_WEXP_CF_BCACHE) {
            const unsigned lane = threadIdx.x & 31u;
#pragma unroll
            for (unsigned s = 0; s < 4u; ++s) B[s] = sb[j][s][lane];
        } else {
            a8_imma_load_b(ts, len, B);
        }
        return a8_imma_lut256(B, d);
#else
        return (uint32_t)a8_sel_grouped(ts, len, d);
#endif
    }
    return (uint32_t)a8_sel_grouped(ts, len, d);
}

// ND is a template parameter: lens.n[j] sits at a fixed constant-bank offset.
template <int ND>
static __global__ void __launch_bounds__(A8_WEXP_THREADS, 3) a8_wexp_cf_kernel(
    const uint64_t* __restrict__ sc, long long cols, uint64_t p2, unsigned cap,
    const uint64_t* __restrict__ tab, unsigned db, unsigned shift, A8WexpCfLens lens,
    uint64_t* __restrict__ out, unsigned* __restrict__ err) {
    __shared__ int64_t red[A8_WEXP_THREADS];
    __shared__ __align__(16) uint32_t stab[A8_WEXP_CF_TAB];
    __shared__ __align__(16) int64_t srow[A8_WEXP_CF_SROW];
    __shared__ __align__(16) uint2 sb[A8_WEXP_CF_BCACHE][4][32];

    // Phase 1 (public): load stab and pack IMMA B into SMEM.
    const unsigned lane = threadIdx.x & 31u;
    const unsigned w = 1u << db;
#pragma unroll
    for (int j = 0; j < ND; ++j) {
        const unsigned lj = lens.n[j];
        for (unsigned k = threadIdx.x; k < w; k += blockDim.x) {
            stab[(unsigned)j * w + k] = (k < lj) ? (uint32_t)tab[(unsigned)j * w + k] : 0u;
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (threadIdx.x < 32u) {
#pragma unroll
        for (int j = 0; j < A8_WEXP_CF_BCACHE; ++j) {
            if (j < ND && lens.n[j] > 4u && lens.n[j] <= 256u) {
                uint2 B[4];
                a8_imma_load_b(stab + (unsigned)j * w, lens.n[j], B);
#pragma unroll
                for (unsigned s = 0; s < 4u; ++s) sb[j][s][threadIdx.x] = B[s];
            }
        }
    }
    __syncthreads();
#endif

    // Phase 2 (secret): decode centred values, cache in srow when cols <= 4096,
    // and compute exact row max via public-offset warp shuffles + unguarded red store.
    const uint64_t* row = sc + (long long)blockIdx.x * cols;
    uint64_t* o = out + (long long)blockIdx.x * cols;
    const bool use_srow = (cols <= A8_WEXP_CF_SROW);
    int64_t m = (-9223372036854775807LL - 1LL);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        const int64_t cv = a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
        if (use_srow) srow[c] = cv;
        m = a8_max_cf64(m, cv);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, (uint32_t)(uint64_t)m, off);
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, (uint32_t)((uint64_t)m >> 32), off);
        m = a8_max_cf64(m, (int64_t)(((uint64_t)hi << 32) | lo));
    }
    red[threadIdx.x] = m;
    __syncthreads();

    int64_t mx = red[0];
#pragma unroll
    for (int k = 1; k < A8_WEXP_THREADS / 32; ++k) mx = a8_max_cf64(mx, red[k * 32]);

    // Phase 3 (secret): constant-flow exp digit product chain.
    const uint64_t mask = (1ULL << db) - 1;
    const unsigned capc = cap < 64 ? cap : 0;
    const uint64_t capm = cap < 64 ? ~0ULL : 0ULL;
    uint64_t bad = 0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

    const bool prod_imma = (ND == 8) && (db == 8u) && (shift >= 16u && shift <= 31u)
        && (lens.n[0] > 4u && lens.n[0] <= 256u)
        && (lens.n[1] > 4u && lens.n[1] <= 256u)
        && (lens.n[2] > 4u && lens.n[2] <= 256u)
        && (lens.n[3] <= 4u)
        && (lens.n[4] <= 1u) && (lens.n[5] <= 1u)
        && (lens.n[6] <= 1u) && (lens.n[7] <= 1u);
    if (prod_imma) {
        const unsigned gid = lane >> 2;
        uint2 B0[4], B1[4], B2[4];
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            B0[s] = sb[0][s][lane];
            B1[s] = sb[1][s][lane];
            B2[s] = sb[2][s][lane];
        }
        const unsigned len3 = lens.n[3];
        const uint32_t* ts3 = stab + 3u * 256u;
        for (long long c0 = 0; c0 < cols; c0 += blockDim.x) {
            const long long c = c0 + threadIdx.x;
            const bool inb = (c < cols);
            uint64_t delta = 0;
            if (inb) {
                const int64_t cv = use_srow ? srow[c] : a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
                delta = (uint64_t)mx - (uint64_t)cv;
                bad |= (delta >> capc) & capm;
            }
            // Shuffle low 32 bits of delta once for digits 0, 1, 2 (4 shuffles total).
            const uint32_t dlo = (uint32_t)delta;
            const uint32_t dl_h0_r0 = __shfl_sync(0xffffffffu, dlo, gid);
            const uint32_t dl_h0_r1 = __shfl_sync(0xffffffffu, dlo, gid + 8u);
            const uint32_t dl_h1_r0 = __shfl_sync(0xffffffffu, dlo, 16u + gid);
            const uint32_t dl_h1_r1 = __shfl_sync(0xffffffffu, dlo, 24u + gid);

            const uint32_t e0 = a8_imma_lut256_pre(
                B0, dl_h0_r0 & 255u, dl_h0_r1 & 255u, dl_h1_r0 & 255u, dl_h1_r1 & 255u, dlo & 255u);
            const uint32_t e1 = a8_imma_lut256_pre(
                B1, (dl_h0_r0 >> 8) & 255u, (dl_h0_r1 >> 8) & 255u,
                (dl_h1_r0 >> 8) & 255u, (dl_h1_r1 >> 8) & 255u, (dlo >> 8) & 255u);
            uint64_t acc = ((uint64_t)e0 * (uint64_t)e1) >> shift;
            const uint32_t e2 = a8_imma_lut256_pre(
                B2, (dl_h0_r0 >> 16) & 255u, (dl_h0_r1 >> 16) & 255u,
                (dl_h1_r0 >> 16) & 255u, (dl_h1_r1 >> 16) & 255u, (dlo >> 16) & 255u);
            acc = a8_mul64x32_shr(acc, e2, shift);

            const uint32_t d3 = (dlo >> 24) & 255u;
            uint32_t e3;
            if (len3 == 0u) {
                e3 = 0u;
            } else if (len3 == 1u) {
                const uint32_t m0 = ~(uint32_t)((int)(d3 | (0u - d3)) >> 31);
                e3 = ts3[0] & m0;
            } else if (len3 == 2u) {
                const uint32_t m0 = ~(uint32_t)((int)(d3 | (0u - d3)) >> 31);
                const uint32_t x1 = d3 ^ 1u;
                const uint32_t m1 = ~(uint32_t)((int)(x1 | (0u - x1)) >> 31);
                e3 = (ts3[0] & m0) | (ts3[1] & m1);
            } else {
                e3 = (uint32_t)a8_sel_scan(ts3, len3, d3);
            }
            const uint32_t dhi = (uint32_t)(delta >> 32);
            if (shift >= 28u) {
                acc = a8_mul64x32_shr(acc, e3, shift);
#pragma unroll
                for (int j = 4; j < 8; ++j) {
                    const uint32_t dj = (dhi >> ((unsigned)(j - 4) * 8u)) & 255u;
                    const uint32_t m0 = ~(uint32_t)((int)(dj | (0u - dj)) >> 31);
                    const uint32_t ej = (lens.n[j] == 0u) ? 0u : (stab[(unsigned)j * 256u] & m0);
                    acc = a8_mul64x32_shr(acc, ej, shift);
                }
                if (inb) o[c] = acc;
            } else {
                uint64_t acc_lo = acc, acc_hi = 0ULL;
                a8_mul128x32_shr(acc_lo, acc_hi, e3, shift, acc_lo, acc_hi);
#pragma unroll
                for (int j = 4; j < 8; ++j) {
                    const uint32_t dj = (dhi >> ((unsigned)(j - 4) * 8u)) & 255u;
                    const uint32_t m0 = ~(uint32_t)((int)(dj | (0u - dj)) >> 31);
                    const uint32_t ej = (lens.n[j] == 0u) ? 0u : (stab[(unsigned)j * 256u] & m0);
                    a8_mul128x32_shr(acc_lo, acc_hi, ej, shift, acc_lo, acc_hi);
                }
                if (inb) {
                    const uint64_t ge = (uint64_t)(((u128)acc_lo + (u128)0xFFFFFFFFULL) >> 64);
                    o[c] = acc_lo - (GL_P & ((uint64_t)0 - ge));
                }
            }
        }
    } else
#endif
    {
        unsigned lane_len = 0u;
        uint32_t lane_t0 = 0u, lane_t1 = 0u;
#pragma unroll
        for (int j = 0; j < ND; ++j) {
            if (lane == (unsigned)j) {
                lane_len = lens.n[j];
                lane_t0 = stab[(unsigned)j * w];
                lane_t1 = stab[(unsigned)j * w + 1u];
            }
        }
        for (long long c0 = 0; c0 < cols; c0 += blockDim.x) {
            const long long c = c0 + threadIdx.x;
            const bool inb = (c < cols);
            uint64_t delta = 0;
            if (inb) {
                const int64_t cv = use_srow ? srow[c] : a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
                delta = (uint64_t)mx - (uint64_t)cv;
                bad |= (delta >> capc) & capm;
            }
            u128 acc = (u128)1 << shift;
#pragma unroll 1
            for (int j = 0; j < ND; ++j) {
                const unsigned sh = (unsigned)j * db;
                const uint32_t d = sh >= 64 ? 0u : (uint32_t)((delta >> sh) & mask);
                const unsigned len = __shfl_sync(0xffffffffu, lane_len, j);
                const uint32_t t0_pub = __shfl_sync(0xffffffffu, lane_t0, j);
                const uint32_t t1_pub = __shfl_sync(0xffffffffu, lane_t1, j);
                const uint32_t* ts = stab + (unsigned)j * w;
                const uint32_t e = a8_cf_digit(j, len, t0_pub, t1_pub, ts, sb, d);
                acc = (acc * (u128)e) >> shift;
            }
            if (inb) {
                const uint64_t v = (uint64_t)acc;
                // 2^64 - p = 2^32 - 1: the carry is 1 exactly when v >= p.
                const uint64_t ge = (uint64_t)(((u128)v + (u128)0xFFFFFFFFULL) >> 64);
                o[c] = v - (GL_P & ((uint64_t)0 - ge));
            }
        }
    }
    // One word gets the refusal bit; the writing lanes are public.
    const unsigned bit = (unsigned)((bad | ((uint64_t)0 - bad)) >> 63);
    __syncwarp();
    const unsigned r = __reduce_or_sync(0xffffffffu, bit);
    if (lane == 0u) atomicOr(err, r);
}

// SC-02: zero-fill raw device buffer on its stream and synchronize before freeing.
static inline void a8_wexp_scrub_and_free(void* p, size_t bytes, cudaStream_t st) {
    if (!p) return;
    cudaError_t se = cudaSuccess;
    if (bytes > 0) {
        se = cudaMemsetAsync(p, 0, bytes, st);
        if (se == cudaSuccess) se = cudaStreamSynchronize(st);
    }
#ifdef ZKML_DEVPOOL_H
    if (se == cudaSuccess) {
        (void)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, st);
        return;
    }
#else
    (void)se;
#endif
    (void)cudaFree(p);
}

// tab: nd x 2^db u64. *out: a new cudaMalloc of rows*cols u64; null on error.
extern "C" int zkml_1to1_a8_wexp(const uint64_t* sc, long long rows, long long cols, uint64_t p2, unsigned cap,
                                 const uint64_t* tab, unsigned db, unsigned nd, unsigned shift, unsigned* err,
                                 uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (rows <= 0 || cols <= 0 || rows > 2147483647LL) return -20;
    if (db == 0 || db > A8_WEXP_LEG_MAXDB || shift > 127) return -22;
    if (((uintptr_t)tab & 15u) != 0) return -24;
    const size_t y_bytes = (size_t)rows * (size_t)cols * sizeof(uint64_t);
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, y_bytes);
    if (e != cudaSuccess) return (int)e;
    a8_wexp_kernel<<<(unsigned)rows, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, nd, shift, y, err);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        a8_wexp_scrub_and_free(y, y_bytes, st);
        return (int)e;
    }
    *out = y;
    return 0;
}

// lens: nd public prefix lengths on the host; nd 4 or 8, db 4 to 11.
extern "C" int zkml_1to1_a8_wexp_cf(const uint64_t* sc, long long rows, long long cols, uint64_t p2, unsigned cap,
                                    const uint64_t* tab, unsigned db, unsigned nd, unsigned shift, const unsigned* lens,
                                    unsigned* err, uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (rows <= 0 || cols <= 0 || rows > 2147483647LL) return -20;
    if (db < 4 || db > 11 || shift > 127) return -22;
    if ((nd != 8 && nd != 4) || ((unsigned long long)nd << db) > A8_WEXP_CF_TAB || lens == nullptr) return -23;
    A8WexpCfLens l;
    for (unsigned j = 0; j < A8_WEXP_CF_ND; ++j) l.n[j] = 0;
    for (unsigned j = 0; j < nd; ++j) {
        if (lens[j] > (1u << db)) return -23;
        l.n[j] = lens[j];
    }
    const size_t y_bytes = (size_t)rows * (size_t)cols * sizeof(uint64_t);
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, y_bytes);
    if (e != cudaSuccess) return (int)e;
    const unsigned g = (unsigned)rows;
    if (nd == 8) {
        a8_wexp_cf_kernel<8><<<g, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, shift, l, y, err);
    } else {
        a8_wexp_cf_kernel<4><<<g, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, shift, l, y, err);
    }
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        a8_wexp_scrub_and_free(y, y_bytes, st);
        return (int)e;
    }
    *out = y;
    return 0;
}
