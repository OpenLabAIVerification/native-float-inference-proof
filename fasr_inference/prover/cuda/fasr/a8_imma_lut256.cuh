#ifndef FASR_A8_IMMA_LUT256_CUH
#define FASR_A8_IMMA_LUT256_CUH

#include <cstdint>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Load public table t_sm[0..len-1] (len <= 256) into IMMA B fragments (4 x uint2).
// Cols 0..3 hold bytes 0..3 of t[0..127]; cols 4..7 hold bytes 0..3 of t[128..255].
static __device__ __forceinline__ void a8_imma_load_b(const uint32_t* t_sm, unsigned len, uint2 B[4]) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned half = gid >> 2;
    const unsigned bsh = (gid & 3u) << 3;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const unsigned base0 = (half << 7) + (s << 5) + (tid4 << 2);
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (unsigned q = 0; q < 4u; ++q) {
            const unsigned i0 = base0 + q;
            const unsigned i1 = base0 + 16u + q;
            const uint32_t v0 = (i0 < len) ? ((t_sm[i0] >> bsh) & 0xFFu) : 0u;
            const uint32_t v1 = (i1 < len) ? ((t_sm[i1] >> bsh) & 0xFFu) : 0u;
            w0 |= v0 << (q << 3);
            w1 |= v1 << (q << 3);
        }
        B[s] = make_uint2(w0, w1);
    }
}

// Constant-flow 256-entry LUT via INT8 Tensor Core m16n8k32.u8.u8.s32.
// Takes pre-shuffled half-warp digits (d_h0_r0, d_h0_r1, d_h1_r0, d_h1_r1) and
// lane's own d; uses only 6 warp shuffles total (all public lane indices).
static __device__ __forceinline__ uint32_t a8_imma_lut256_pre(
    const uint2 B[4], uint32_t d_h0_r0, uint32_t d_h0_r1,
    uint32_t d_h1_r0, uint32_t d_h1_r1, uint32_t d_mine) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned tid4 = lane & 3u;
    const unsigned src_lo = ((lane & 7u) << 2) | ((lane >> 3) & 1u);
    const unsigned src_hi = src_lo | 2u;
    const bool odd_t4 = (lane & 1u) != 0u;
    const bool hi_half = (d_mine & 128u) != 0u;
    uint32_t res = 0u;
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h) {
        const uint32_t d_r0 = (h == 0u) ? d_h0_r0 : d_h1_r0;
        const uint32_t d_r1 = (h == 0u) ? d_h0_r1 : d_h1_r1;
        const uint32_t w0 = (d_r0 & 127u) >> 2;
        const uint32_t w1 = (d_r1 & 127u) >> 2;
        const uint32_t oh0 = (d_r0 < 256u && ((w0 & 3u) == tid4)) ? (1u << ((d_r0 & 3u) << 3)) : 0u;
        const uint32_t oh1 = (d_r1 < 256u && ((w1 & 3u) == tid4)) ? (1u << ((d_r1 & 3u) << 3)) : 0u;
        const uint32_t g0 = w0 >> 2;
        const uint32_t g1 = w1 >> 2;
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const uint32_t a0 = (g0 == 2u * s) ? oh0 : 0u;
            const uint32_t a1 = (g1 == 2u * s) ? oh1 : 0u;
            const uint32_t a2 = (g0 == 2u * s + 1u) ? oh0 : 0u;
            const uint32_t a3 = (g1 == 2u * s + 1u) ? oh1 : 0u;
            asm(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(B[s].x), "r"(B[s].y)
            );
        }
        // Pack r0 (lo16) and r1 (hi16) into 1 u32 so 1 shfl_xor exchanges both.
        const uint32_t p_lo = (uint32_t)c0 + (uint32_t)c1 * 256u;
        const uint32_t p_hi = (uint32_t)c2 + (uint32_t)c3 * 256u;
        const uint32_t p01 = p_lo + p_hi * 65536u;
        const uint32_t p01_o = __shfl_xor_sync(0xffffffffu, p01, 1);
        const uint32_t val_mine = odd_t4
            ? __byte_perm(p01_o, p01, 0x7632u)
            : __byte_perm(p01, p01_o, 0x5410u);
        const uint32_t v_lo = __shfl_sync(0xffffffffu, val_mine, src_lo);
        const uint32_t v_hi = __shfl_sync(0xffffffffu, val_mine, src_hi);
        const uint32_t mine = hi_half ? v_hi : v_lo;
        if (h == 0u) res = mine;
        else if ((lane & 16u) != 0u) res = mine;
    }
    return res;
}

static __device__ __forceinline__ uint32_t a8_imma_lut256(const uint2 B[4], uint32_t d) {
    const unsigned gid = (threadIdx.x & 31u) >> 2;
    const uint32_t d_h0_r0 = __shfl_sync(0xffffffffu, d, gid);
    const uint32_t d_h0_r1 = __shfl_sync(0xffffffffu, d, gid + 8u);
    const uint32_t d_h1_r0 = __shfl_sync(0xffffffffu, d, 16u + gid);
    const uint32_t d_h1_r1 = __shfl_sync(0xffffffffu, d, 24u + gid);
    return a8_imma_lut256_pre(B, d_h0_r0, d_h0_r1, d_h1_r0, d_h1_r1, d);
}
#endif

#endif  // FASR_A8_IMMA_LUT256_CUH
