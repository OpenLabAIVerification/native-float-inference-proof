// fasr-cuda ext3.cuh: cubic extension GF(p^3) = GF(p)[X] / (X^3 - 7).
// field_id 0x474C0307. Element c0 + c1 X + c2 X^2, stored as 3 canonical u64,
// coordinate 0 first (the write_le bytes). 7 is not a cube mod p, so X^3 - 7
// is irreducible. Inputs canonical, outputs canonical. Host and device.
//
// Multiply forms (all KAT-checked against Python big ints, tests/kat3_*):
//   e3_mul        = e3_mul_school: 9 wide products, lazy 192-bit sums, 3
//                 reduces. Fewest SASS instructions of the 3 forms on sm_90
//   e3_mul_kara   Karatsuba, 6 wide products, lazy 192-bit combine (twin)
//   e3_mul_eager  Karatsuba, 6 reduced products, mod-p combine (twin)
// Sums of products: e3acc (Karatsuba, 6 lazy sums, reduce once) needs about
// half the instructions per term of a reduced running sum on sm_90.
// Lazy sums: a 128-bit accumulator overflows at 2 products of (p-1)^2, so
// every lazy sum uses 3 words (u192) and 1 reduce at the end, with
// 2^128 == -2^32 (mod p). Subtractions inside a lazy sum add a multiple of p
// (OFS = 2 p^2) first, so the integer never goes below 0.
// FASR_E3_PTX (device only): the 3 u192 helpers use PTX carry chains
// (add.cc/addc, sub.cc/subc, mad.lo.cc/madc.hi.cc); host code is unchanged.
#ifndef FASR_EXT3_CUH
#define FASR_EXT3_CUH

#include "gl64.cuh"
#ifdef FASR_E3_DEBUG
#include <assert.h>
#endif

namespace fasr {

constexpr uint64_t EXT3_W = 7;  // X^3 = 7
constexpr uint32_t EXT3_FIELD_ID = 0x474C0307u;
// Frobenius: omega = 7^((p-1)/3) = p - 2^32 == 2^128, omega^2 == 2^64 (mod p).
constexpr unsigned EXT3_FROB_K1 = 128;
constexpr unsigned EXT3_FROB_K2 = 64;

struct ext3 {
  uint64_t c0, c1, c2;
};

// 192-bit unsigned integer w2 2^128 + w1 2^64 + w0 for lazy sums.
struct u192 {
  uint64_t w0, w1, w2;
};

FASR_HD ext3 e3_make(uint64_t c0, uint64_t c1, uint64_t c2) { return ext3{c0, c1, c2}; }
FASR_HD ext3 e3_zero() { return ext3{0, 0, 0}; }
FASR_HD ext3 e3_one() { return ext3{1, 0, 0}; }
FASR_HD ext3 e3_from_base(uint64_t a) { return ext3{a, 0, 0}; }
FASR_HD bool e3_eq(ext3 a, ext3 b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2; }

// ---- canonical in and out --------------------------------------------------

FASR_HD bool e3_canonical(ext3 a) { return a.c0 < GL_P && a.c1 < GL_P && a.c2 < GL_P; }

// Any u64 is below 2p, so 1 conditional subtract gives x mod p.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && defined(FASR_E3_PTX)
#define FASR_E3_PTX_DEV 1
#endif

#ifdef FASR_E3_PTX_DEV
namespace e3_ptx {

__device__ __forceinline__ uint64_t gl_canon(uint64_t x) {
  uint32_t r0 = (uint32_t)x, r1 = (uint32_t)(x >> 32);
  asm("{\n\t.reg .u32 brw;\n\t"
      "sub.cc.u32  %0, %0, 1;\n\t"
      "subc.cc.u32 %1, %1, 0xffffffff;\n\t"
      "subc.u32    brw, 0, 0;\n\t"
      "sub.cc.u32  %0, %0, brw;\n\t"
      "subc.u32    %1, %1, 0;\n\t}\n\t"
      : "+r"(r0), "+r"(r1));
  return ((uint64_t)r1 << 32) | r0;
}

__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
  uint32_t r0 = (uint32_t)a, r1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  asm("{\n\t.reg .u32 nb0, nb1, brw;\n\t"
      "sub.cc.u32  nb0, 1, %2;\n\t"
      "subc.u32    nb1, 0xffffffff, %3;\n\t"
      "sub.cc.u32  %0, %0, nb0;\n\t"
      "subc.cc.u32 %1, %1, nb1;\n\t"
      "subc.u32    brw, 0, 0;\n\t"
      "sub.cc.u32  %0, %0, brw;\n\t"
      "subc.u32    %1, %1, 0;\n\t}\n\t"
      : "+r"(r0), "+r"(r1)
      : "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
}

__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) {
  uint32_t r0 = (uint32_t)a, r1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  asm("{\n\t.reg .u32 t0, brw;\n\t"
      "sub.cc.u32  t0, %0, %2;\n\t"
      "subc.cc.u32 %1, %1, %3;\n\t"
      "subc.u32    brw, 0, 0;\n\t"
      "sub.cc.u32  %0, t0, brw;\n\t"
      "subc.u32    %1, %1, 0;\n\t}\n\t"
      : "+r"(r0), "+r"(r1)
      : "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
}

__device__ __forceinline__ uint64_t gl_neg(uint64_t a) { return gl_sub(0ULL, a); }

// Canonical reduce for w2 <= 2^32 - 2: zero ISETP/SEL, output strictly < p.
__device__ __forceinline__ uint64_t u160_red(uint32_t lo0, uint32_t lo1, uint32_t hi0,
                                             uint32_t hi1, uint32_t w2) {
  asm("{\n\t.reg .u32 t0, brw, np0, np1;\n\t"
      "not.b32      np1, %2;\n\t"
      "add.cc.u32   np0, %2, 1;\n\t"
      "addc.u32     np1, np1, 0;\n\t"
      "sub.cc.u32   t0, %0, %3;\n\t"
      "subc.cc.u32  %1, %1, %4;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, t0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "sub.cc.u32   %0, %0, np0;\n\t"
      "subc.cc.u32  %1, %1, np1;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t}\n\t"
      : "+r"(lo0), "+r"(lo1)
      : "r"(hi0), "r"(hi1), "r"(w2));
  return ((uint64_t)lo1 << 32) | lo0;
}

__device__ __forceinline__ uint64_t u128_red(uint32_t lo0, uint32_t lo1, uint32_t hi0,
                                             uint32_t hi1) {
  asm("{\n\t.reg .u32 t0, brw, np0, np1;\n\t"
      "not.b32      np1, %2;\n\t"
      "add.cc.u32   np0, %2, 1;\n\t"
      "addc.u32     np1, np1, 0;\n\t"
      "sub.cc.u32   t0, %0, %3;\n\t"
      "subc.cc.u32  %1, %1, 0;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, t0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "sub.cc.u32   %0, %0, np0;\n\t"
      "subc.cc.u32  %1, %1, np1;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t}\n\t"
      : "+r"(lo0), "+r"(lo1)
      : "r"(hi0), "r"(hi1));
  return ((uint64_t)lo1 << 32) | lo0;
}

__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) {
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t e0, e1, e2, e3;
  asm("{\n\t.reg .u32 x0, x1, x2;\n\t"
      "mul.lo.u32     %0, %4, %6;\n\t"
      "mul.hi.u32     %1, %4, %6;\n\t"
      "mul.lo.u32     %2, %5, %7;\n\t"
      "mul.hi.u32     %3, %5, %7;\n\t"
      "mul.lo.u32     x0, %4, %7;\n\t"
      "mul.hi.u32     x1, %4, %7;\n\t"
      "mad.lo.cc.u32  x0, %5, %6, x0;\n\t"
      "madc.hi.cc.u32 x1, %5, %6, x1;\n\t"
      "addc.u32       x2, 0, 0;\n\t"
      "add.cc.u32     %1, %1, x0;\n\t"
      "addc.cc.u32    %2, %2, x1;\n\t"
      "addc.u32       %3, %3, x2;\n\t}\n\t"
      : "=&r"(e0), "=&r"(e1), "=&r"(e2), "=&r"(e3)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return u128_red(e0, e1, e2, e3);
}

__device__ __forceinline__ uint64_t gl_mul7(uint64_t x) {
  uint32_t r0 = (uint32_t)x, r1 = (uint32_t)(x >> 32);
  asm("{\n\t.reg .u32 t0, t1, hi0, np0, np1, brw;\n\t"
      "shl.b32         t0, %0, 3;\n\t"
      "shf.l.clamp.b32 t1, %0, %1, 3;\n\t"
      "sub.cc.u32      %0, t0, %0;\n\t"
      "shr.u32         t0, %1, 29;\n\t"
      "subc.cc.u32     %1, t1, %1;\n\t"
      "subc.u32        hi0, t0, 0;\n\t"
      "not.b32         np1, hi0;\n\t"
      "add.cc.u32      np0, hi0, 1;\n\t"
      "addc.u32        np1, np1, 0;\n\t"
      "sub.cc.u32      %0, %0, np0;\n\t"
      "subc.cc.u32     %1, %1, np1;\n\t"
      "subc.u32        brw, 0, 0;\n\t"
      "sub.cc.u32      %0, %0, brw;\n\t"
      "subc.u32        %1, %1, 0;\n\t}\n\t"
      : "+r"(r0), "+r"(r1));
  return ((uint64_t)r1 << 32) | r0;
}

// Even-odd split 64x64->128/160 accumulators: keeps IMAD.WIDE on even pairs.
__device__ __forceinline__ void eo_init(uint32_t& e0, uint32_t& e1, uint32_t& e2, uint32_t& e3,
                                        uint32_t& x0, uint32_t& x1, uint32_t& x2, uint64_t a,
                                        uint64_t b) {
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  asm("mul.lo.u32     %0, %7, %9;\n\t"
      "mul.hi.u32     %1, %7, %9;\n\t"
      "mul.lo.u32     %2, %8, %10;\n\t"
      "mul.hi.u32     %3, %8, %10;\n\t"
      "mul.lo.u32     %4, %7, %10;\n\t"
      "mul.hi.u32     %5, %7, %10;\n\t"
      "mad.lo.cc.u32  %4, %8, %9, %4;\n\t"
      "madc.hi.cc.u32 %5, %8, %9, %5;\n\t"
      "addc.u32       %6, 0, 0;\n\t"
      : "=&r"(e0), "=&r"(e1), "=&r"(e2), "=&r"(e3), "=&r"(x0), "=&r"(x1), "=&r"(x2)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void eo_merge128(uint32_t& e1, uint32_t& e2, uint32_t& e3, uint32_t x0,
                                            uint32_t x1, uint32_t x2) {
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, %4;\n\t"
      "addc.u32    %2, %2, %5;\n\t"
      : "+r"(e1), "+r"(e2), "+r"(e3)
      : "r"(x0), "r"(x1), "r"(x2));
}

}  // namespace e3_ptx
#endif

FASR_HD uint64_t gl_canon(uint64_t x) {
#ifdef FASR_E3_PTX_DEV
  return e3_ptx::gl_canon(x);
#else
  return x >= GL_P ? x - GL_P : x;
#endif
}
FASR_HD ext3 e3_canon(ext3 a) { return ext3{gl_canon(a.c0), gl_canon(a.c1), gl_canon(a.c2)}; }

// 24 bytes, little endian, coordinate 0 first. Input must be canonical.
FASR_HD void e3_store_le(ext3 a, uint8_t* out) {
  const uint64_t c[3] = {a.c0, a.c1, a.c2};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 8; j++) out[8 * i + j] = (uint8_t)(c[i] >> (8 * j));
}

// Decoder: refuses (returns false, writes zero) a limb >= p; never reduces.
FASR_HD bool e3_load_le(const uint8_t* in, ext3* out) {
  uint64_t c[3] = {0, 0, 0};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 8; j++) c[i] |= (uint64_t)in[8 * i + j] << (8 * j);
  ext3 a{c[0], c[1], c[2]};
  bool ok = e3_canonical(a);
  *out = ok ? a : e3_zero();
  return ok;
}

// ---- add, sub, neg, scale ---------------------------------------------------

FASR_HD ext3 e3_add(ext3 a, ext3 b) {
#ifdef FASR_E3_PTX_DEV
  return ext3{e3_ptx::gl_add(a.c0, b.c0), e3_ptx::gl_add(a.c1, b.c1), e3_ptx::gl_add(a.c2, b.c2)};
#else
  return ext3{gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)};
#endif
}
FASR_HD ext3 e3_sub(ext3 a, ext3 b) {
#ifdef FASR_E3_PTX_DEV
  return ext3{e3_ptx::gl_sub(a.c0, b.c0), e3_ptx::gl_sub(a.c1, b.c1), e3_ptx::gl_sub(a.c2, b.c2)};
#else
  return ext3{gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)};
#endif
}
FASR_HD ext3 e3_neg(ext3 a) {
#ifdef FASR_E3_PTX_DEV
  return ext3{e3_ptx::gl_neg(a.c0), e3_ptx::gl_neg(a.c1), e3_ptx::gl_neg(a.c2)};
#else
  return ext3{gl_neg(a.c0), gl_neg(a.c1), gl_neg(a.c2)};
#endif
}

// Base element times extension element: 3 base products.
FASR_HD ext3 e3_scale(ext3 a, uint64_t m) {
#ifdef FASR_E3_PTX_DEV
  return ext3{e3_ptx::gl_mul(a.c0, m), e3_ptx::gl_mul(a.c1, m), e3_ptx::gl_mul(a.c2, m)};
#else
  return ext3{gl_mul(a.c0, m), gl_mul(a.c1, m), gl_mul(a.c2, m)};
#endif
}

// 7 x = 8 x - x: 1 shift reduce, no general multiply.
static_assert(EXT3_W == 7, "gl_mul7 and u192_mul7 hard-code W = 7");
FASR_HD uint64_t gl_mul7(uint64_t x) {
#ifdef FASR_E3_PTX_DEV
  return e3_ptx::gl_mul7(x);
#else
  return gl_sub(gl_mul_pow2(x, 3), x);
#endif
}

// ---- u192 helpers (plain C, or PTX carry chains under FASR_E3_PTX) --------

FASR_HD u192 u192_zero() { return u192{0, 0, 0}; }

FASR_HD u192 u192_prod(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  uint32_t e0, e1, e2, e3, x0, x1, x2;
  e3_ptx::eo_init(e0, e1, e2, e3, x0, x1, x2, a, b);
  e3_ptx::eo_merge128(e1, e2, e3, x0, x1, x2);
  return u192{((uint64_t)e1 << 32) | e0, ((uint64_t)e3 << 32) | e2, 0};
#else
  return u192{a * b, gl_mulhi(a, b), 0};
#endif
}

FASR_HD void u192_add(u192& x, u192 y) {
#ifdef FASR_E3_PTX_DEV
  // 1 asm block: the carry flag does not survive between asm statements.
  asm("add.cc.u64 %0, %0, %3;\n\taddc.cc.u64 %1, %1, %4;\n\taddc.u64 %2, %2, %5;"
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(y.w0), "l"(y.w1), "l"(y.w2));
#else
  uint64_t l = x.w0 + y.w0;
  uint64_t c0 = l < y.w0;
  uint64_t m = x.w1 + y.w1;
  uint64_t c1 = m < y.w1;
  uint64_t m2 = m + c0;
  c1 += m2 < c0;
  x.w0 = l;
  x.w1 = m2;
  x.w2 += y.w2 + c1;
#endif
}

// x -= y; caller guarantees x >= y as integers.
FASR_HD void u192_sub(u192& x, u192 y) {
#ifdef FASR_E3_PTX_DEV
  asm("sub.cc.u64 %0, %0, %3;\n\tsubc.cc.u64 %1, %1, %4;\n\tsubc.u64 %2, %2, %5;"
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(y.w0), "l"(y.w1), "l"(y.w2));
#else
  uint64_t b0 = x.w0 < y.w0;
  uint64_t l = x.w0 - y.w0;
  uint64_t b1 = x.w1 < y.w1;
  uint64_t m = x.w1 - y.w1;
  b1 += m < b0;
  m -= b0;
  x.w0 = l;
  x.w1 = m;
  x.w2 = x.w2 - y.w2 - b1;
#endif
}

// Add the 128-bit product a b (a, b < 2^64) with carry into w2.
FASR_HD void u192_add_prod(u192& x, uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t s0 = (uint32_t)x.w0, s1 = (uint32_t)(x.w0 >> 32);
  uint32_t s2 = (uint32_t)x.w1, s3 = (uint32_t)(x.w1 >> 32);
  uint32_t s4 = (uint32_t)x.w2, s5 = (uint32_t)(x.w2 >> 32);
  asm("{\n\t.reg .u32 x0, x1, x2;\n\t"
      "mad.lo.cc.u32  %0, %6, %8, %0;\n\t"
      "madc.hi.cc.u32 %1, %6, %8, %1;\n\t"
      "madc.lo.cc.u32 %2, %7, %9, %2;\n\t"
      "madc.hi.cc.u32 %3, %7, %9, %3;\n\t"
      "addc.cc.u32    %4, %4, 0;\n\t"
      "addc.u32       %5, %5, 0;\n\t"
      "mul.lo.u32     x0, %6, %9;\n\t"
      "mul.hi.u32     x1, %6, %9;\n\t"
      "mad.lo.cc.u32  x0, %7, %8, x0;\n\t"
      "madc.hi.cc.u32 x1, %7, %8, x1;\n\t"
      "addc.u32       x2, 0, 0;\n\t"
      "add.cc.u32     %1, %1, x0;\n\t"
      "addc.cc.u32    %2, %2, x1;\n\t"
      "addc.cc.u32    %3, %3, x2;\n\t"
      "addc.cc.u32    %4, %4, 0;\n\t"
      "addc.u32       %5, %5, 0;\n\t}\n\t"
      : "+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(s4), "+r"(s5)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  x.w0 = ((uint64_t)s1 << 32) | s0;
  x.w1 = ((uint64_t)s3 << 32) | s2;
  x.w2 = ((uint64_t)s5 << 32) | s4;
#else
  uint64_t lo = a * b, hi = gl_mulhi(a, b);
  uint64_t l = x.w0 + lo;
  uint64_t c0 = l < lo;
  uint64_t m = x.w1 + hi;
  uint64_t c1 = m < hi;
  uint64_t m2 = m + c0;
  c1 += m2 < c0;
  x.w0 = l;
  x.w1 = m2;
  x.w2 += c1;
#endif
}

// 7 x = 8 x - x as integers; caller keeps x < 2^189.
FASR_HD u192 u192_mul7(u192 x) {
#ifdef FASR_E3_PTX_DEV
  uint32_t x0 = (uint32_t)x.w0, x1 = (uint32_t)(x.w0 >> 32);
  uint32_t x2 = (uint32_t)x.w1, x3 = (uint32_t)(x.w1 >> 32);
  uint32_t x4 = (uint32_t)x.w2, x5 = (uint32_t)(x.w2 >> 32);
  asm("{\n\t.reg .u32 t0, t1;\n\t"
      "shl.b32         t0, %0, 3;\n\t"
      "shf.l.clamp.b32 t1, %0, %1, 3;\n\t"
      "sub.cc.u32      %0, t0, %0;\n\t"
      "shf.l.clamp.b32 t0, %1, %2, 3;\n\t"
      "subc.cc.u32     %1, t1, %1;\n\t"
      "shf.l.clamp.b32 t1, %2, %3, 3;\n\t"
      "subc.cc.u32     %2, t0, %2;\n\t"
      "shf.l.clamp.b32 t0, %3, %4, 3;\n\t"
      "subc.cc.u32     %3, t1, %3;\n\t"
      "shf.l.clamp.b32 t1, %4, %5, 3;\n\t"
      "subc.cc.u32     %4, t0, %4;\n\t"
      "subc.u32        %5, t1, %5;\n\t}\n\t"
      : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4), "+r"(x5));
  return u192{((uint64_t)x1 << 32) | x0, ((uint64_t)x3 << 32) | x2, ((uint64_t)x5 << 32) | x4};
#else
  u192 e{x.w0 << 3, (x.w1 << 3) | (x.w0 >> 61), (x.w2 << 3) | (x.w1 >> 61)};
  u192_sub(e, x);
  return e;
#endif
}

// Canonical value of a u192: 2^128 == -2^32 (mod p). Any w2 < 2^64 is safe.
FASR_HD uint64_t u192_reduce(u192 x) {
#ifdef FASR_E3_PTX_DEV
  const uint64_t a = e3_ptx::u128_red((uint32_t)x.w0, (uint32_t)(x.w0 >> 32), (uint32_t)x.w1,
                                      (uint32_t)(x.w1 >> 32));
  const uint64_t b = e3_ptx::u128_red(0u, (uint32_t)x.w2, (uint32_t)(x.w2 >> 32), 0u);
  return e3_ptx::gl_sub(a, b);
#else
  return gl_sub(gl_reduce(x.w1, x.w0), gl_reduce(x.w2 >> 32, x.w2 << 32));
#endif
}

// Single-fold reduce when x.w2 <= 2^32 - 2 (n = hh + (w2 << 32) <= p - 2, so
// borrow adjust cannot underflow and output is strictly < p).
FASR_HD uint64_t u192_reduce_lt32(u192 x) {
#ifdef FASR_E3_DEBUG
  assert(x.w2 <= (1ull << 32) - 2);
#endif
#if !defined(__CUDA_ARCH__)
  return u192_reduce(x);
#elif defined(FASR_E3_PTX_DEV)
  return e3_ptx::u160_red((uint32_t)x.w0, (uint32_t)(x.w0 >> 32), (uint32_t)x.w1,
                          (uint32_t)(x.w1 >> 32), (uint32_t)x.w2);
#else
  const uint64_t hh = x.w1 >> 32, hl = x.w1 & GL_EPS;
  const uint64_t t1 = (hl << 32) - hl;
  const uint64_t n = hh + (x.w2 << 32);
  uint64_t t0 = x.w0 - n;
  if (x.w0 < n) t0 -= GL_EPS;
  uint64_t r = t0 + t1;
  if (r < t0) r += GL_EPS;
  return r >= GL_P ? r - GL_P : r;
#endif
}

// 2 p^2 = 2^129 - 2^98 + 3 2^65 - 2^34 + 2: keeps lazy sums >= 0.
constexpr u192 E3_OFS = {0xFFFFFFFC00000002ULL, 0xFFFFFFFC00000005ULL, 0x0000000000000001ULL};

// ---- multiply ----------------------------------------------------------------

// Karatsuba with lazy 192-bit combine (test twin; more SASS than school).
// Pre-adds are canonical (gl_add): a raw sum is 65 bits and its product
// would not fit 128 bits. Products v_i, m_ij < p^2 < 2^128.
// Bounds (as integers, before the 3 reduces):
//   x12 = m12 + OFS - v1 - v2 in (0, 3 p^2); c0 = v0 + 7 x12 < 22 p^2 < 2^133
//   x01 = m01 + OFS - v0 - v1 in (0, 3 p^2); c1 = x01 + 7 v2 < 10 p^2
//   x02 = m02 + OFS - v0 - v2 in (0, 3 p^2); c2 = x02 + v1 < 4 p^2
// so w2 < 2^5 at every reduce. OFS = 2 p^2 == 0 (mod p).
FASR_HD ext3 e3_mul_kara(ext3 a, ext3 b) {
  u192 v0 = u192_prod(a.c0, b.c0);
  u192 v1 = u192_prod(a.c1, b.c1);
  u192 v2 = u192_prod(a.c2, b.c2);
#ifdef FASR_E3_PTX_DEV
  u192 m01 = u192_prod(e3_ptx::gl_add(a.c0, a.c1), e3_ptx::gl_add(b.c0, b.c1));
  u192 m02 = u192_prod(e3_ptx::gl_add(a.c0, a.c2), e3_ptx::gl_add(b.c0, b.c2));
  u192 m12 = u192_prod(e3_ptx::gl_add(a.c1, a.c2), e3_ptx::gl_add(b.c1, b.c2));
#else
  u192 m01 = u192_prod(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
  u192 m02 = u192_prod(gl_add(a.c0, a.c2), gl_add(b.c0, b.c2));
  u192 m12 = u192_prod(gl_add(a.c1, a.c2), gl_add(b.c1, b.c2));
#endif
  u192_add(m12, E3_OFS);
  u192_sub(m12, v1);
  u192_sub(m12, v2);
  u192 c0 = u192_mul7(m12);
  u192_add(c0, v0);
  u192_add(m01, E3_OFS);
  u192_sub(m01, v0);
  u192_sub(m01, v1);
  u192_add(m01, u192_mul7(v2));
  u192_add(m02, E3_OFS);
  u192_sub(m02, v0);
  u192_sub(m02, v2);
  u192_add(m02, v1);
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(m01), u192_reduce_lt32(m02)};
}

// Schoolbook with lazy sums: 9 products, no subtraction.
// Bounds: B0 = a1b2 + a2b1 < 2 p^2; c0 = A0 + 7 B0 < 15 p^2; c1 = A1 + 7 B1
// < 9 p^2; c2 = A2 < 3 p^2. So w2 <= 14 <= 2^32 - 2 at every reduce.
FASR_HD ext3 e3_mul_school(ext3 a, ext3 b) {
#ifdef FASR_E3_PTX_DEV
  uint64_t o0, o1, o2;
  asm("{\n\t.reg .u32 a0,a1,a2,a3,a4,a5,b0,b1,b2,b3,b4,b5;\n\t"
      ".reg .u32 r0,r1,r2,r3,r4,x0,x1,x2,t0,t1,brw,np0,np1;\n\t"
      "mov.b64 {a0,a1}, %3; mov.b64 {a2,a3}, %4; mov.b64 {a4,a5}, %5;\n\t"
      "mov.b64 {b0,b1}, %6; mov.b64 {b2,b3}, %7; mov.b64 {b4,b5}, %8;\n\t"
      // c0 = 7*(a1*b2 + a2*b1) + a0*b0; w2 <= 14.
      "mul.lo.u32 r0,a2,b4; mul.hi.u32 r1,a2,b4; mul.lo.u32 r2,a3,b5; mul.hi.u32 r3,a3,b5;\n\t"
      "mul.lo.u32 x0,a2,b5; mul.hi.u32 x1,a2,b5; mad.lo.cc.u32 x0,a3,b4,x0; madc.hi.cc.u32 x1,a3,b4,x1; addc.u32 x2,0,0;\n\t"
      "mad.lo.cc.u32 r0,a4,b2,r0; madc.hi.cc.u32 r1,a4,b2,r1; madc.lo.cc.u32 r2,a5,b3,r2; madc.hi.cc.u32 r3,a5,b3,r3; addc.u32 r4,0,0;\n\t"
      "mad.lo.cc.u32 x0,a4,b3,x0; madc.hi.cc.u32 x1,a4,b3,x1; addc.u32 x2,x2,0;\n\t"
      "mad.lo.cc.u32 x0,a5,b2,x0; madc.hi.cc.u32 x1,a5,b2,x1; addc.u32 x2,x2,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "shl.b32 t0,r0,3; shf.l.clamp.b32 t1,r0,r1,3; sub.cc.u32 r0,t0,r0;\n\t"
      "shf.l.clamp.b32 t0,r1,r2,3; subc.cc.u32 r1,t1,r1;\n\t"
      "shf.l.clamp.b32 t1,r2,r3,3; subc.cc.u32 r2,t0,r2;\n\t"
      "shf.l.clamp.b32 t0,r3,r4,3; subc.cc.u32 r3,t1,r3; subc.u32 r4,t0,r4;\n\t"
      "mad.lo.cc.u32 r0,a0,b0,r0; madc.hi.cc.u32 r1,a0,b0,r1; madc.lo.cc.u32 r2,a1,b1,r2; madc.hi.cc.u32 r3,a1,b1,r3; addc.u32 r4,r4,0;\n\t"
      "mul.lo.u32 x0,a0,b1; mul.hi.u32 x1,a0,b1; mad.lo.cc.u32 x0,a1,b0,x0; madc.hi.cc.u32 x1,a1,b0,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %0,{r0,r1};\n\t"
      // c1 = 7*(a2*b2) + a0*b1 + a1*b0; w2 <= 8.
      "mul.lo.u32 r0,a4,b4; mul.hi.u32 r1,a4,b4; mul.lo.u32 r2,a5,b5; mul.hi.u32 r3,a5,b5;\n\t"
      "mul.lo.u32 x0,a4,b5; mul.hi.u32 x1,a4,b5; mad.lo.cc.u32 x0,a5,b4,x0; madc.hi.cc.u32 x1,a5,b4,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.u32 r3,r3,x2;\n\t"
      "shl.b32 t0,r0,3; shf.l.clamp.b32 t1,r0,r1,3; sub.cc.u32 r0,t0,r0;\n\t"
      "shf.l.clamp.b32 t0,r1,r2,3; subc.cc.u32 r1,t1,r1;\n\t"
      "shf.l.clamp.b32 t1,r2,r3,3; subc.cc.u32 r2,t0,r2;\n\t"
      "shr.u32 t0,r3,29; subc.cc.u32 r3,t1,r3; subc.u32 r4,t0,0;\n\t"
      "mad.lo.cc.u32 r0,a0,b2,r0; madc.hi.cc.u32 r1,a0,b2,r1; madc.lo.cc.u32 r2,a1,b3,r2; madc.hi.cc.u32 r3,a1,b3,r3; addc.u32 r4,r4,0;\n\t"
      "mul.lo.u32 x0,a0,b3; mul.hi.u32 x1,a0,b3; mad.lo.cc.u32 x0,a1,b2,x0; madc.hi.cc.u32 x1,a1,b2,x1; addc.u32 x2,0,0;\n\t"
      "mad.lo.cc.u32 r0,a2,b0,r0; madc.hi.cc.u32 r1,a2,b0,r1; madc.lo.cc.u32 r2,a3,b1,r2; madc.hi.cc.u32 r3,a3,b1,r3; addc.u32 r4,r4,0;\n\t"
      "mad.lo.cc.u32 x0,a2,b1,x0; madc.hi.cc.u32 x1,a2,b1,x1; addc.u32 x2,x2,0;\n\t"
      "mad.lo.cc.u32 x0,a3,b0,x0; madc.hi.cc.u32 x1,a3,b0,x1; addc.u32 x2,x2,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %1,{r0,r1};\n\t"
      // c2 = a0*b2 + a1*b1 + a2*b0; w2 <= 2.
      "mul.lo.u32 r0,a0,b4; mul.hi.u32 r1,a0,b4; mul.lo.u32 r2,a1,b5; mul.hi.u32 r3,a1,b5;\n\t"
      "mul.lo.u32 x0,a0,b5; mul.hi.u32 x1,a0,b5; mad.lo.cc.u32 x0,a1,b4,x0; madc.hi.cc.u32 x1,a1,b4,x1; addc.u32 x2,0,0;\n\t"
      "mad.lo.cc.u32 r0,a2,b2,r0; madc.hi.cc.u32 r1,a2,b2,r1; madc.lo.cc.u32 r2,a3,b3,r2; madc.hi.cc.u32 r3,a3,b3,r3; addc.u32 r4,0,0;\n\t"
      "mad.lo.cc.u32 x0,a2,b3,x0; madc.hi.cc.u32 x1,a2,b3,x1; addc.u32 x2,x2,0;\n\t"
      "mad.lo.cc.u32 x0,a3,b2,x0; madc.hi.cc.u32 x1,a3,b2,x1; addc.u32 x2,x2,0;\n\t"
      "mad.lo.cc.u32 r0,a4,b0,r0; madc.hi.cc.u32 r1,a4,b0,r1; madc.lo.cc.u32 r2,a5,b1,r2; madc.hi.cc.u32 r3,a5,b1,r3; addc.u32 r4,r4,0;\n\t"
      "mad.lo.cc.u32 x0,a4,b1,x0; madc.hi.cc.u32 x1,a4,b1,x1; addc.u32 x2,x2,0;\n\t"
      "mad.lo.cc.u32 x0,a5,b0,x0; madc.hi.cc.u32 x1,a5,b0,x1; addc.u32 x2,x2,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %2,{r0,r1};\n\t}"
      : "=&l"(o0), "=&l"(o1), "=l"(o2)
      : "l"(a.c0), "l"(a.c1), "l"(a.c2), "l"(b.c0), "l"(b.c1), "l"(b.c2));
  return ext3{o0, o1, o2};
#else
  u192 b0 = u192_prod(a.c1, b.c2);
  u192_add_prod(b0, a.c2, b.c1);
  u192 c0 = u192_mul7(b0);
  u192_add_prod(c0, a.c0, b.c0);
  u192 c1 = u192_mul7(u192_prod(a.c2, b.c2));
  u192_add_prod(c1, a.c0, b.c1);
  u192_add_prod(c1, a.c1, b.c0);
  u192 c2 = u192_prod(a.c0, b.c2);
  u192_add_prod(c2, a.c1, b.c1);
  u192_add_prod(c2, a.c2, b.c0);
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
#endif
}

FASR_HD ext3 e3_mul(ext3 a, ext3 b) { return e3_mul_school(a, b); }

// Karatsuba, every product reduced, mod-p combine (recipe 3 form; test twin).
FASR_HD ext3 e3_mul_eager(ext3 a, ext3 b) {
  uint64_t v0 = gl_mul(a.c0, b.c0), v1 = gl_mul(a.c1, b.c1), v2 = gl_mul(a.c2, b.c2);
  uint64_t m01 = gl_mul(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
  uint64_t m02 = gl_mul(gl_add(a.c0, a.c2), gl_add(b.c0, b.c2));
  uint64_t m12 = gl_mul(gl_add(a.c1, a.c2), gl_add(b.c1, b.c2));
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
  return ext3{c0, c1, c2};
}

// Square: 6 products, lazy. c0 = a0^2 + 14 a1a2 < 15 p^2; c1 = 2 a0a1 +
// 7 a2^2 < 9 p^2; c2 = 2 a0a2 + a1^2 < 3 p^2.
FASR_HD ext3 e3_sqr(ext3 a) {
#ifdef FASR_E3_PTX_DEV
  uint64_t o0, o1, o2;
  asm("{\n\t.reg .u32 a0,a1,a2,a3,a4,a5,r0,r1,r2,r3,r4,e0,e1,e2,e3,e4,x0,x1,x2,t0,t1,brw,np0,np1;\n\t"
      "mov.b64 {a0,a1}, %3; mov.b64 {a2,a3}, %4; mov.b64 {a4,a5}, %5;\n\t"
      // c0 = 14*(a1*a2) + a0^2; w2 <= 14.
      "mul.lo.u32 r0,a2,a4; mul.hi.u32 r1,a2,a4; mul.lo.u32 r2,a3,a5; mul.hi.u32 r3,a3,a5;\n\t"
      "mul.lo.u32 x0,a2,a5; mul.hi.u32 x1,a2,a5; mad.lo.cc.u32 x0,a3,a4,x0; madc.hi.cc.u32 x1,a3,a4,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.u32 r3,r3,x2;\n\t"
      "shl.b32 t0,r0,3; shf.l.clamp.b32 t1,r0,r1,3; sub.cc.u32 r0,t0,r0;\n\t"
      "shf.l.clamp.b32 t0,r1,r2,3; subc.cc.u32 r1,t1,r1;\n\t"
      "shf.l.clamp.b32 t1,r2,r3,3; subc.cc.u32 r2,t0,r2;\n\t"
      "shr.u32 t0,r3,29; subc.cc.u32 r3,t1,r3; subc.u32 r4,t0,0;\n\t"
      "add.cc.u32 r0,r0,r0; addc.cc.u32 r1,r1,r1; addc.cc.u32 r2,r2,r2; addc.cc.u32 r3,r3,r3; addc.u32 r4,r4,r4;\n\t"
      "mad.lo.cc.u32 r0,a0,a0,r0; madc.hi.cc.u32 r1,a0,a0,r1; madc.lo.cc.u32 r2,a1,a1,r2; madc.hi.cc.u32 r3,a1,a1,r3; addc.u32 r4,r4,0;\n\t"
      "mul.lo.u32 x0,a0,a1; mul.hi.u32 x1,a0,a1; add.cc.u32 x0,x0,x0; addc.cc.u32 x1,x1,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %0,{r0,r1};\n\t"
      // c1 = 7*(a2^2) + 2*(a0*a1); w2 <= 8.
      "mul.lo.u32 r0,a4,a4; mul.hi.u32 r1,a4,a4; mul.lo.u32 r2,a5,a5; mul.hi.u32 r3,a5,a5;\n\t"
      "mul.lo.u32 x0,a4,a5; mul.hi.u32 x1,a4,a5; add.cc.u32 x0,x0,x0; addc.cc.u32 x1,x1,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.u32 r3,r3,x2;\n\t"
      "shl.b32 t0,r0,3; shf.l.clamp.b32 t1,r0,r1,3; sub.cc.u32 r0,t0,r0;\n\t"
      "shf.l.clamp.b32 t0,r1,r2,3; subc.cc.u32 r1,t1,r1;\n\t"
      "shf.l.clamp.b32 t1,r2,r3,3; subc.cc.u32 r2,t0,r2;\n\t"
      "shr.u32 t0,r3,29; subc.cc.u32 r3,t1,r3; subc.u32 r4,t0,0;\n\t"
      "mul.lo.u32 e0,a0,a2; mul.hi.u32 e1,a0,a2; mul.lo.u32 e2,a1,a3; mul.hi.u32 e3,a1,a3;\n\t"
      "mul.lo.u32 x0,a0,a3; mul.hi.u32 x1,a0,a3; mad.lo.cc.u32 x0,a1,a2,x0; madc.hi.cc.u32 x1,a1,a2,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 e1,e1,x0; addc.cc.u32 e2,e2,x1; addc.u32 e3,e3,x2;\n\t"
      "add.cc.u32 e0,e0,e0; addc.cc.u32 e1,e1,e1; addc.cc.u32 e2,e2,e2; addc.cc.u32 e3,e3,e3; addc.u32 e4,0,0;\n\t"
      "add.cc.u32 r0,r0,e0; addc.cc.u32 r1,r1,e1; addc.cc.u32 r2,r2,e2; addc.cc.u32 r3,r3,e3; addc.u32 r4,r4,e4;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %1,{r0,r1};\n\t"
      // c2 = 2*(a0*a2) + a1^2; w2 <= 2.
      "mul.lo.u32 r0,a0,a4; mul.hi.u32 r1,a0,a4; mul.lo.u32 r2,a1,a5; mul.hi.u32 r3,a1,a5;\n\t"
      "mul.lo.u32 x0,a0,a5; mul.hi.u32 x1,a0,a5; mad.lo.cc.u32 x0,a1,a4,x0; madc.hi.cc.u32 x1,a1,a4,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.u32 r3,r3,x2;\n\t"
      "add.cc.u32 r0,r0,r0; addc.cc.u32 r1,r1,r1; addc.cc.u32 r2,r2,r2; addc.cc.u32 r3,r3,r3; addc.u32 r4,0,0;\n\t"
      "mad.lo.cc.u32 r0,a2,a2,r0; madc.hi.cc.u32 r1,a2,a2,r1; madc.lo.cc.u32 r2,a3,a3,r2; madc.hi.cc.u32 r3,a3,a3,r3; addc.u32 r4,r4,0;\n\t"
      "mul.lo.u32 x0,a2,a3; mul.hi.u32 x1,a2,a3; add.cc.u32 x0,x0,x0; addc.cc.u32 x1,x1,x1; addc.u32 x2,0,0;\n\t"
      "add.cc.u32 r1,r1,x0; addc.cc.u32 r2,r2,x1; addc.cc.u32 r3,r3,x2; addc.u32 r4,r4,0;\n\t"
      "sub.cc.u32 r0,r0,r3; subc.cc.u32 r1,r1,r4; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "not.b32 np1,r2; add.cc.u32 np0,r2,1; addc.u32 np1,np1,0;\n\t"
      "sub.cc.u32 r0,r0,np0; subc.cc.u32 r1,r1,np1; subc.u32 brw,0,0; sub.cc.u32 r0,r0,brw; subc.u32 r1,r1,0;\n\t"
      "mov.b64 %2,{r0,r1};\n\t}"
      : "=&l"(o0), "=&l"(o1), "=l"(o2)
      : "l"(a.c0), "l"(a.c1), "l"(a.c2));
  return ext3{o0, o1, o2};
#else
  u192 t12 = u192_prod(a.c1, a.c2);
  u192_add(t12, t12);
  u192 c0 = u192_mul7(t12);
  u192_add_prod(c0, a.c0, a.c0);
  u192 c1 = u192_mul7(u192_prod(a.c2, a.c2));
  u192 t01 = u192_prod(a.c0, a.c1);
  u192_add(t01, t01);
  u192_add(c1, t01);
  u192 c2 = u192_prod(a.c0, a.c2);
  u192_add(c2, c2);
  u192_add_prod(c2, a.c1, a.c1);
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
#endif
}

// ---- Frobenius and inverse --------------------------------------------------

// a^(p^j): coordinate i times omega^(i j). Shift twiddles only.
FASR_HD ext3 e3_frob(ext3 a, unsigned j) {
  switch (j % 3) {
    case 1: return ext3{a.c0, gl_mul_pow2(a.c1, EXT3_FROB_K1), gl_mul_pow2(a.c2, EXT3_FROB_K2)};
    case 2: return ext3{a.c0, gl_mul_pow2(a.c1, EXT3_FROB_K2), gl_mul_pow2(a.c2, EXT3_FROB_K1)};
    default: return a;
  }
}

// Adjugate inverse for X^3 = 7. Host and setup paths only (1 base inverse).
// N = a0 t0 + 7 (a2 t1 + a1 t2) is the norm, nonzero for a != 0.
// inv(0) = 0 by convention only: batch inversion must handle zero itself.
FASR_HD ext3 e3_inv(ext3 a) {
  uint64_t t0 = gl_sub(gl_sqr(a.c0), gl_mul7(gl_mul(a.c1, a.c2)));
  uint64_t t1 = gl_sub(gl_mul7(gl_sqr(a.c2)), gl_mul(a.c0, a.c1));
  uint64_t t2 = gl_sub(gl_sqr(a.c1), gl_mul(a.c0, a.c2));
  uint64_t n = gl_add(gl_mul(a.c0, t0), gl_mul7(gl_add(gl_mul(a.c2, t1), gl_mul(a.c1, t2))));
  uint64_t ni = gl_inv(n);
  return ext3{gl_mul(t0, ni), gl_mul(t1, ni), gl_mul(t2, ni)};
}

// ---- lazy dot product: sum_i a_i b_i, 1 set of reduces at the end ---------

// Karatsuba accumulator: 6 sums of products, each term < p^2 < 2^128, so
// after n terms w2 < n. Safe for any n < 2^64; reduce, then combine mod p.
struct e3acc {
  u192 v0, v1, v2, m01, m02, m12;
};

FASR_HD e3acc e3acc_zero() {
  return e3acc{u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero()};
}

// Pre-added operand (hoist for a fixed challenge r: 3 gl_add per r, not per term).
struct e3pre {
  uint64_t c0, c1, c2, s01, s02, s12;
};

FASR_HD e3pre e3_pre(ext3 a) {
#ifdef FASR_E3_PTX_DEV
  return e3pre{a.c0, a.c1, a.c2, e3_ptx::gl_add(a.c0, a.c1), e3_ptx::gl_add(a.c0, a.c2),
               e3_ptx::gl_add(a.c1, a.c2)};
#else
  return e3pre{a.c0, a.c1, a.c2, gl_add(a.c0, a.c1), gl_add(a.c0, a.c2), gl_add(a.c1, a.c2)};
#endif
}

FASR_HD void e3acc_add_pre(e3acc& s, e3pre a, e3pre b) {
  u192_add_prod(s.v0, a.c0, b.c0);
  u192_add_prod(s.v1, a.c1, b.c1);
  u192_add_prod(s.v2, a.c2, b.c2);
  u192_add_prod(s.m01, a.s01, b.s01);
  u192_add_prod(s.m02, a.s02, b.s02);
  u192_add_prod(s.m12, a.s12, b.s12);
}

FASR_HD void e3acc_add_prod(e3acc& s, ext3 a, ext3 b) { e3acc_add_pre(s, e3_pre(a), e3_pre(b)); }

// Subtractions happen only after the reduce (mod p), so no offset is needed.
FASR_HD ext3 e3acc_reduce(const e3acc& s) {
  uint64_t v0 = u192_reduce(s.v0), v1 = u192_reduce(s.v1), v2 = u192_reduce(s.v2);
  uint64_t m01 = u192_reduce(s.m01), m02 = u192_reduce(s.m02), m12 = u192_reduce(s.m12);
#ifdef FASR_E3_PTX_DEV
  uint64_t c0 = e3_ptx::gl_add(v0, gl_mul7(e3_ptx::gl_sub(m12, e3_ptx::gl_add(v1, v2))));
  uint64_t c1 = e3_ptx::gl_add(e3_ptx::gl_sub(m01, e3_ptx::gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = e3_ptx::gl_add(e3_ptx::gl_sub(m02, e3_ptx::gl_add(v0, v2)), v1);
#else
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
#endif
  return ext3{c0, c1, c2};
}

// Bounded variant for <= 2^32 - 1 accumulated products (each w2 <= 2^32 - 2).
FASR_HD ext3 e3acc_reduce_lt32(const e3acc& s) {
  uint64_t v0 = u192_reduce_lt32(s.v0), v1 = u192_reduce_lt32(s.v1), v2 = u192_reduce_lt32(s.v2);
  uint64_t m01 = u192_reduce_lt32(s.m01), m02 = u192_reduce_lt32(s.m02), m12 = u192_reduce_lt32(s.m12);
#ifdef FASR_E3_PTX_DEV
  uint64_t c0 = e3_ptx::gl_add(v0, gl_mul7(e3_ptx::gl_sub(m12, e3_ptx::gl_add(v1, v2))));
  uint64_t c1 = e3_ptx::gl_add(e3_ptx::gl_sub(m01, e3_ptx::gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = e3_ptx::gl_add(e3_ptx::gl_sub(m02, e3_ptx::gl_add(v0, v2)), v1);
#else
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
#endif
  return ext3{c0, c1, c2};
}

// Schoolbook accumulator (test twin): 5 sums, 9 products per term; w2 < 3 n.
struct e3acc_s {
  u192 a0, a1, a2, b0, b1;
};

FASR_HD e3acc_s e3acc_s_zero() {
  return e3acc_s{u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero()};
}

FASR_HD void e3acc_s_add_prod(e3acc_s& s, ext3 a, ext3 b) {
  u192_add_prod(s.a0, a.c0, b.c0);
  u192_add_prod(s.a1, a.c0, b.c1);
  u192_add_prod(s.a1, a.c1, b.c0);
  u192_add_prod(s.a2, a.c0, b.c2);
  u192_add_prod(s.a2, a.c1, b.c1);
  u192_add_prod(s.a2, a.c2, b.c0);
  u192_add_prod(s.b0, a.c1, b.c2);
  u192_add_prod(s.b0, a.c2, b.c1);
  u192_add_prod(s.b1, a.c2, b.c2);
}

FASR_HD ext3 e3acc_s_reduce(const e3acc_s& s) {
  uint64_t c0 = gl_add(u192_reduce(s.a0), gl_mul7(u192_reduce(s.b0)));
  uint64_t c1 = gl_add(u192_reduce(s.a1), gl_mul7(u192_reduce(s.b1)));
  return ext3{c0, c1, u192_reduce(s.a2)};
}

}  // namespace fasr
#endif
