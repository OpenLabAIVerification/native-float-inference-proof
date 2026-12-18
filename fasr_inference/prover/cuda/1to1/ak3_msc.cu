#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "../fasr_gen/ext3.cuh"

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c);

namespace ak3msc {

using fasr::ext3;

// Launch-log ids (T-SC1); ids 66..99 are free in `LOG_NAMES` of ak3.rs.
constexpr uint32_t K_MSC_ASM = 70;
constexpr uint32_t K_MSC_TAIL = 71;
constexpr uint32_t K_MSC_SUM = 72;

constexpr uint32_t MAX_K = 64;       // rounds of one masked instance
constexpr uint32_t DEG_MAX = 7;      // mask degree d' (MSC_DMAX)
constexpr uint32_t BASE_MAX = 6;     // plain round degree b of the raised rounds
constexpr uint32_t TAIL_L_MAX = 256; // table entries at the tail
constexpr uint32_t TAIL_THREADS = 128;
constexpr uint32_t TAIL_MONO_MAX = 48;
constexpr uint32_t TAIL_F_MAX = 6;   // factors per monomial = degree in the round variable
constexpr uint32_t BCAST_THREADS = 256;

enum SumMode : uint32_t { SUM_PREP = 0, SUM_FOLD = 1, SUM_BCAST = 2, SUM_ATOM = 3 };

__device__ __forceinline__ ext3 ld3(const uint64_t* p, uint64_t i) {
  return ext3{p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

__device__ __forceinline__ void st3(uint64_t* p, uint64_t i, ext3 v) {
  p[3 * i] = v.c0;
  p[3 * i + 1] = v.c1;
  p[3 * i + 2] = v.c2;
}

static bool valid_stream(void* st) {
  cudaStream_t s = (cudaStream_t)st;
  return s != 0 && s != cudaStreamLegacy && s != cudaStreamPerThread;
}

static bool canon3(const uint64_t* w) {
  return w[0] < fasr::GL_P && w[1] < fasr::GL_P && w[2] < fasr::GL_P;
}

static int launch_rc() {
  cudaError_t e = cudaGetLastError();
  return (e == cudaSuccess) ? 0 : (int)e;
}

// Host base-field helpers for the public constants (2^n, 2^-(j+1)).
static uint64_t h_mul(uint64_t a, uint64_t b) {
  const unsigned __int128 t = (unsigned __int128)a * b;
  const uint64_t lo = (uint64_t)t, hi = (uint64_t)(t >> 64);
  const uint64_t hh = hi >> 32, hl = hi & 0xFFFFFFFFull;
  uint64_t r = lo - hh;
  if (lo < hh) r -= 0xFFFFFFFFull;
  const uint64_t m = hl * 0xFFFFFFFFull;
  r += m;
  if (r < m) r += 0xFFFFFFFFull;
  if (r >= fasr::GL_P) r -= fasr::GL_P;
  return r;
}

static uint64_t h_pow2(uint32_t n) { return 1ull << n; }  // n <= 63 < p

static uint64_t h_inv_pow2(uint32_t n) {
  const uint64_t inv2 = (fasr::GL_P + 1ull) / 2ull;
  uint64_t r = 1ull;
  for (uint32_t i = 0; i < n; i++) r = h_mul(r, inv2);
  return r;
}

// C(n, i), 0 for i > n. Every call below has compile-time arguments after unrolling.
__host__ __device__ constexpr uint32_t binom(uint32_t n, uint32_t i) {
  if (i > n) return 0u;
  uint32_t r = 1u;
  for (uint32_t m = 1u; m <= i; m++) r = r * (n - i + m) / m;
  return r;
}

// ---------------------------------------------------------------------------------------
// K-ASM. 1 thread. Input g = g_j(0..b) (secret, b + 1 values), zeroed after the read.
//   g'(t)  = g(t) + off 2^-(j+1)                       (off: device scalar, null: none)
//   g'(t)  for t > b: the degree-b extension g'(t) = sum_{i=1..b+1} (-1)^(i+1) C(b+1, i) g'(t-i)
//   h(t)   = eps g'(t) + 2^(k-j-1) (sprev + s_j(t)) + 2^(k-j-2) tail_j        (t = 0..d')
// Registers only: every array index below is a compile-time constant after unrolling.
struct AsmP {
  ext3 eps;
  uint64_t inv2j;  // 2^-(j+1)
  uint64_t w1;     // 2^(k-j-1)
  uint64_t w2;     // 2^(k-j-2), 0 for the last round
  uint32_t j;
  uint32_t b;      // plain degree
  uint32_t deg;    // mask degree d'
  uint32_t eoff;   // first coefficient of round j in effs
  uint32_t has_off;
};

__global__ void k_msc_asm(uint64_t* g, const uint64_t* effs, const uint64_t* tail,
                          const uint64_t* sprev, const uint64_t* off, uint64_t* pub, AsmP p) {
  ext3 gv[DEG_MAX + 1];
  ext3 sh = fasr::e3_zero();
  if (p.has_off != 0u) sh = fasr::e3_scale(ld3(off, 0), p.inv2j);
#pragma unroll
  for (uint32_t t = 0; t <= DEG_MAX; t++) {
    // Unread slots stay zero: a load past b would leave the buffer.
    ext3 v = fasr::e3_zero();
    if (t <= p.b) v = fasr::e3_add(ld3(g, t), sh);
    gv[t] = v;
  }
  // Extension: the sign and binomial of term i for degree b are launch parameters.
#pragma unroll
  for (uint32_t t = 1; t <= DEG_MAX; t++) {
    ext3 a = fasr::e3_zero();
#pragma unroll
    for (uint32_t i = 1; i <= t; i++) {
      // Coefficient C(b+1, i) with sign (-1)^(i+1); zero for i > b + 1.
      uint64_t c = 0;
#pragma unroll
      for (uint32_t bb = 1; bb <= BASE_MAX; bb++) {
        if (p.b == bb) c = (uint64_t)binom(bb + 1u, i);
      }
      const ext3 term = fasr::e3_scale(gv[t - i], c);
      a = ((i & 1u) != 0u) ? fasr::e3_add(a, term) : fasr::e3_sub(a, term);
    }
    // Slots 0..b hold input; slots b+1..d' hold the extension; the rest are never read.
    if (t > p.b) gv[t] = a;
  }
  const ext3 sp = ld3(sprev, 0);
  const ext3 tl = ld3(tail, p.j);
#pragma unroll
  for (uint32_t t = 0; t <= DEG_MAX; t++) {
    if (t <= p.deg) {
      ext3 s = fasr::e3_zero();
      for (int e = (int)p.deg; e >= 0; --e) {
        s = fasr::e3_add(fasr::e3_scale(s, (uint64_t)t), ld3(effs, (uint64_t)p.eoff + (uint64_t)e));
      }
      ext3 hv = fasr::e3_mul(p.eps, gv[t]);
      hv = fasr::e3_add(hv, fasr::e3_scale(fasr::e3_add(sp, s), p.w1));
      hv = fasr::e3_add(hv, fasr::e3_scale(tl, p.w2));
      st3(pub, t, hv);
    }
  }
  // The plain round values are secret: zero them in place.
#pragma unroll
  for (uint32_t t = 0; t <= DEG_MAX; t++) {
    if (t <= p.b) st3(g, t, fasr::e3_zero());
  }
}

// ---------------------------------------------------------------------------------------
// K-TAIL. 1 CTA of 128 threads, tables of L <= 256 entries (variable 0 = adjacent pairs).
// Optional fold on variable 0 (tout = fold(tin, r), L/2 entries per table), then the round
// values g(0..D) of the program sum_m coef_m prod_{i < nf_m} table[idx_m,i] over the pairs.
// Each table value at X = t is lo + t (hi - lo). The reduction is a fixed pairwise tree.
struct TailProg {
  uint32_t nmono;
  uint32_t ntab;
  uint32_t L;       // entries per table of tin
  uint32_t D;       // evaluate g(0..D)
  uint32_t do_fold;
  uint32_t do_eval;
  uint8_t nf[TAIL_MONO_MAX];
  uint16_t idx[TAIL_MONO_MAX][TAIL_F_MAX];
  uint64_t coef[TAIL_MONO_MAX][3];
};

__global__ void __launch_bounds__(TAIL_THREADS) k_msc_tail(const uint64_t* tin, uint64_t* tout,
                                                          uint64_t* out, ext3 r, TailProg p) {
  __shared__ uint64_t sh[(BASE_MAX + 1) * TAIL_THREADS * 3];
  const uint32_t tid = threadIdx.x;
  const uint64_t* src = tin;
  uint64_t Lc = p.L;
  if (p.do_fold != 0u) {
    const uint64_t Lh = p.L >> 1;
    for (uint32_t k = 0; k < p.ntab; k++) {
      for (uint64_t i = tid; i < Lh; i += TAIL_THREADS) {
        const ext3 v0 = ld3(tin, (uint64_t)k * p.L + 2ull * i);
        const ext3 v1 = ld3(tin, (uint64_t)k * p.L + 2ull * i + 1ull);
        st3(tout, (uint64_t)k * Lh + i, fasr::e3_add(v0, fasr::e3_mul(r, fasr::e3_sub(v1, v0))));
      }
    }
    __syncthreads();
    src = tout;
    Lc = Lh;
  }
  if (p.do_eval == 0u) return;
  ext3 acc[BASE_MAX + 1];
#pragma unroll
  for (uint32_t t = 0; t <= BASE_MAX; t++) acc[t] = fasr::e3_zero();
  const uint64_t pairs = Lc >> 1;
  if ((uint64_t)tid < pairs) {
    for (uint32_t m = 0; m < p.nmono; m++) {
      ext3 lo[TAIL_F_MAX], df[TAIL_F_MAX];
#pragma unroll
      for (uint32_t f = 0; f < TAIL_F_MAX; f++) {
        lo[f] = fasr::e3_zero();
        df[f] = fasr::e3_zero();
        if (f < (uint32_t)p.nf[m]) {
          const uint64_t at = (uint64_t)p.idx[m][f] * Lc + 2ull * (uint64_t)tid;
          const ext3 a = ld3(src, at);
          const ext3 b = ld3(src, at + 1ull);
          lo[f] = a;
          df[f] = fasr::e3_sub(b, a);
        }
      }
      const ext3 cf = ext3{p.coef[m][0], p.coef[m][1], p.coef[m][2]};
#pragma unroll
      for (uint32_t t = 0; t <= BASE_MAX; t++) {
        if (t <= p.D) {
          ext3 prod = cf;
#pragma unroll
          for (uint32_t f = 0; f < TAIL_F_MAX; f++) {
            if (f < (uint32_t)p.nf[m]) {
              prod = fasr::e3_mul(prod, fasr::e3_add(lo[f], fasr::e3_scale(df[f], (uint64_t)t)));
            }
          }
          acc[t] = fasr::e3_add(acc[t], prod);
        }
      }
    }
  }
#pragma unroll
  for (uint32_t t = 0; t <= BASE_MAX; t++) st3(sh, (uint64_t)t * TAIL_THREADS + tid, acc[t]);
  __syncthreads();
  for (uint32_t s = TAIL_THREADS / 2u; s > 0u; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (uint32_t t = 0; t <= BASE_MAX; t++) {
        const ext3 a = ld3(sh, (uint64_t)t * TAIL_THREADS + tid);
        const ext3 b = ld3(sh, (uint64_t)t * TAIL_THREADS + tid + s);
        st3(sh, (uint64_t)t * TAIL_THREADS + tid, fasr::e3_add(a, b));
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
#pragma unroll
    for (uint32_t t = 0; t <= BASE_MAX; t++) {
      if (t <= p.D) st3(out, t, ld3(sh, (uint64_t)t * TAIL_THREADS));
    }
  }
}

struct SumP {
  uint32_t mode;
  uint32_t k;
  uint32_t j;
  uint32_t deg;
  uint32_t eoff;
  uint32_t n;
  uint64_t w_k1;  // 2^(k-1)
  ext3 r;
  uint8_t degs[MAX_K];
};

__global__ void k_msc_sum(const uint64_t* in0, const uint64_t* in1, uint64_t* out0, uint64_t* out1,
                          uint64_t* out2, SumP p) {
  if (p.mode == SUM_BCAST) {
    const ext3 v = ld3(in0, 0);
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < p.n;
         i += (uint64_t)gridDim.x * blockDim.x) {
      st3(out0, i, v);
    }
    return;
  }
  if (p.mode == SUM_ATOM) {
    const ext3 kap = fasr::e3_mul(p.r, fasr::e3_sub(fasr::e3_one(), p.r));
    st3(out0, 0, fasr::e3_add(ld3(in0, 0), fasr::e3_mul(ld3(in1, 0), kap)));
    return;
  }
  if (p.mode == SUM_FOLD) {
    ext3 s = fasr::e3_zero();
    for (int e = (int)p.deg; e >= 0; --e) {
      s = fasr::e3_add(fasr::e3_mul(s, p.r), ld3(in0, (uint64_t)p.eoff + (uint64_t)e));
    }
    st3(out1, 0, fasr::e3_add(ld3(out1, 0), s));
    return;
  }
  // SUM_PREP. Unrolled over the 64 possible rounds: every p.degs index is a compile-time constant
  // (a loop-variable index would copy the parameter struct to local memory).
  uint32_t end = 0;
#pragma unroll
  for (uint32_t q = 0; q < MAX_K; q++) {
    if (q < p.k) end += (uint32_t)p.degs[q] + 1u;
  }
  ext3 acc = fasr::e3_zero();
#pragma unroll
  for (uint32_t jj = 0; jj < MAX_K; jj++) {
    const uint32_t j = MAX_K - 1u - jj;
    if (j < p.k) {
      st3(out0, (uint64_t)j, acc);
      const uint32_t d = (uint32_t)p.degs[j];
      end -= d + 1u;
      ext3 s1 = fasr::e3_zero();
      for (uint32_t e = 0; e <= d; e++) s1 = fasr::e3_add(s1, ld3(in0, (uint64_t)end + e));
      acc = fasr::e3_add(acc, fasr::e3_add(ld3(in0, (uint64_t)end), s1));
    }
  }
  st3(out1, 0, fasr::e3_zero());
  st3(out2, 0, fasr::e3_scale(acc, p.w_k1));
}

}  // namespace ak3msc

// ---------------------------------------------------------------------------------------
// Entries. rc -10 stream, -11 params, -12 null pointer; else the CUDA error.

extern "C" int zkml_1to1_msc_asm(uint64_t* g, const uint64_t* effs, const uint64_t* tail,
                                 const uint64_t* sprev, const uint64_t* off, uint64_t* pub,
                                 const uint64_t* eps, uint32_t j, uint32_t k, uint32_t base,
                                 uint32_t deg, uint32_t eoff, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!g || !effs || !tail || !sprev || !pub || !eps) return -12;
  if (k < 1u || k > ak3msc::MAX_K || j >= k || base < 1u || base > ak3msc::BASE_MAX || deg < base ||
      deg > ak3msc::DEG_MAX || !ak3msc::canon3(eps) ||
      (uint64_t)eoff + deg + 1ull > (uint64_t)ak3msc::MAX_K * (ak3msc::DEG_MAX + 1u)) {
    return -11;
  }
  ak3msc::AsmP p{};
  p.eps = fasr::ext3{eps[0], eps[1], eps[2]};
  p.inv2j = ak3msc::h_inv_pow2(j + 1u);
  p.w1 = ak3msc::h_pow2(k - j - 1u);
  p.w2 = (k - j >= 2u) ? ak3msc::h_pow2(k - j - 2u) : 0ull;
  p.j = j;
  p.b = base;
  p.deg = deg;
  p.eoff = eoff;
  p.has_off = off ? 1u : 0u;
  zkml_1to1_ak3_log_ext(ak3msc::K_MSC_ASM, 1, 1, 0);
  ak3msc::k_msc_asm<<<1, 1, 0, (cudaStream_t)st>>>(g, effs, tail, sprev, off, pub, p);
  return ak3msc::launch_rc();
}

extern "C" int zkml_1to1_msc_tail(const uint64_t* tin, uint64_t* tout, uint64_t* out,
                                  const uint64_t* r, const uint8_t* nf, const uint16_t* idx,
                                  const uint64_t* coef, uint32_t nmono, uint32_t ntab, uint32_t L,
                                  uint32_t D, uint32_t do_fold, uint32_t do_eval, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!tin || (do_fold && !tout) || (do_eval && (!out || !nf || !idx || !coef)) || !r) return -12;
  if (ntab < 1u || ntab > 0xFFFFu || L < 2u || L > ak3msc::TAIL_L_MAX || (L & (L - 1u)) != 0u ||
      nmono > ak3msc::TAIL_MONO_MAX || D > ak3msc::BASE_MAX || (do_fold != 0u && do_fold != 1u) ||
      (do_eval != 0u && do_eval != 1u) || !ak3msc::canon3(r) || (!do_fold && !do_eval)) {
    return -11;
  }
  // Evaluation needs a pair: after a fold L/2 >= 2. A fold with no evaluation may end at 1.
  if (do_eval && do_fold && L < 4u) return -11;
  if (do_eval && !do_fold && L < 2u) return -11;
  if (do_fold) {
    const uint64_t a0 = (uint64_t)(uintptr_t)tin, a1 = a0 + 24ull * ntab * L;
    const uint64_t b0 = (uint64_t)(uintptr_t)tout, b1 = b0 + 24ull * ntab * (L / 2u);
    if (a0 < b1 && b0 < a1) return -11;  // ping-pong buffers must not overlap
  }
  ak3msc::TailProg p{};
  p.nmono = do_eval ? nmono : 0u;
  p.ntab = ntab;
  p.L = L;
  p.D = D;
  p.do_fold = do_fold;
  p.do_eval = do_eval;
  uint32_t maxf = 0;
  if (do_eval) {
    for (uint32_t m = 0; m < nmono; m++) {
      if (nf[m] > ak3msc::TAIL_F_MAX || !ak3msc::canon3(coef + 3u * m)) return -11;
      for (uint32_t f = 0; f < nf[m]; f++) {
        if (idx[m * ak3msc::TAIL_F_MAX + f] >= ntab) return -11;
        p.idx[m][f] = idx[m * ak3msc::TAIL_F_MAX + f];
      }
      p.nf[m] = nf[m];
      if (nf[m] > maxf) maxf = nf[m];
      p.coef[m][0] = coef[3u * m];
      p.coef[m][1] = coef[3u * m + 1u];
      p.coef[m][2] = coef[3u * m + 2u];
    }
    // The round polynomial has degree maxf: fewer values than maxf + 1 lose information.
    if (D < maxf) return -11;
  }
  zkml_1to1_ak3_log_ext(ak3msc::K_MSC_TAIL, 1, ak3msc::TAIL_THREADS, 0);
  ak3msc::k_msc_tail<<<1, ak3msc::TAIL_THREADS, 0, (cudaStream_t)st>>>(
      tin, tout, out, fasr::ext3{r[0], r[1], r[2]}, p);
  return ak3msc::launch_rc();
}

static int msc_sum_launch(const uint64_t* in0, const uint64_t* in1, uint64_t* out0, uint64_t* out1,
                          uint64_t* out2, const ak3msc::SumP& p, uint32_t grid, uint32_t block,
                          void* st) {
  zkml_1to1_ak3_log_ext(ak3msc::K_MSC_SUM, grid, block, p.mode);
  ak3msc::k_msc_sum<<<grid, block, 0, (cudaStream_t)st>>>(in0, in1, out0, out1, out2, p);
  return ak3msc::launch_rc();
}

// Tails (k values), sprev := 0, mu_t (3 words, public) from the masks. degs: k values.
extern "C" int zkml_1to1_msc_sum_prep(const uint64_t* effs, const uint32_t* degs, uint32_t k,
                                      uint64_t* tail, uint64_t* sprev, uint64_t* mu_t, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!effs || !degs || !tail || !sprev || !mu_t) return -12;
  if (k < 1u || k > ak3msc::MAX_K) return -11;
  ak3msc::SumP p{};
  p.mode = ak3msc::SUM_PREP;
  p.k = k;
  p.w_k1 = ak3msc::h_pow2(k - 1u);
  for (uint32_t q = 0; q < k; q++) {
    if (degs[q] < 2u || degs[q] > ak3msc::DEG_MAX) return -11;
    p.degs[q] = (uint8_t)degs[q];
  }
  return msc_sum_launch(effs, nullptr, tail, sprev, mu_t, p, 1, 1, st);
}

// sprev += s_j(r): the mask of round j bound at the public challenge r.
extern "C" int zkml_1to1_msc_sum_fold(const uint64_t* effs, uint64_t* sprev, const uint64_t* r,
                                      uint32_t deg, uint32_t eoff, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!effs || !sprev || !r) return -12;
  if (deg < 2u || deg > ak3msc::DEG_MAX || !ak3msc::canon3(r) ||
      (uint64_t)eoff + deg + 1ull > (uint64_t)ak3msc::MAX_K * (ak3msc::DEG_MAX + 1u)) {
    return -11;
  }
  ak3msc::SumP p{};
  p.mode = ak3msc::SUM_FOLD;
  p.deg = deg;
  p.eoff = eoff;
  p.r = fasr::ext3{r[0], r[1], r[2]};
  return msc_sum_launch(effs, nullptr, nullptr, sprev, nullptr, p, 1, 1, st);
}

// dst[0..n) := the device scalar at src (a table slot filled with M or an offset).
extern "C" int zkml_1to1_msc_sum_bcast(const uint64_t* src, uint64_t* dst, uint32_t n, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!src || !dst) return -12;
  if (n < 1u || n > ak3msc::TAIL_L_MAX) return -11;
  ak3msc::SumP p{};
  p.mode = ak3msc::SUM_BCAST;
  p.n = n;
  const uint32_t g = (n + ak3msc::BCAST_THREADS - 1u) / ak3msc::BCAST_THREADS;
  return msc_sum_launch(src, nullptr, dst, nullptr, nullptr, p, g, ak3msc::BCAST_THREADS, st);
}

// dst[0] := v[0] + m[0] kappa(r), kappa(r) = r (1 - r). The challenge r is public and must
// have kappa(r) != 0 (r not 0 or 1): a zero kappa leaves the final equal to the clear value.
extern "C" int zkml_1to1_msc_sum_atom(const uint64_t* v, const uint64_t* m, uint64_t* dst,
                                      const uint64_t* r, void* st) {
  (void)cudaGetLastError();
  if (!ak3msc::valid_stream(st)) return -10;
  if (!v || !m || !dst || !r) return -12;
  if (!ak3msc::canon3(r)) return -11;
  if (r[1] == 0ull && r[2] == 0ull && (r[0] == 0ull || r[0] == 1ull)) return -13;
  ak3msc::SumP p{};
  p.mode = ak3msc::SUM_ATOM;
  p.r = fasr::ext3{r[0], r[1], r[2]};
  return msc_sum_launch(v, m, dst, nullptr, nullptr, p, 1, 1, st);
}
