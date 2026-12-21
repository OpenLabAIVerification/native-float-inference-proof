// WX: device glue for the P2 exp witness. The witness kernel is the A3 twin
// (cuda/1to1/s2a3_exp.cu); these kernels feed and check it.
// Every kernel that reads a secret is constant flow (DEC-62: branch 0, index 0,
// guard 0, varlat 0; selects and masks only). TabExp[lo] at a secret lo is not a
// gather: the table is the digit chain (`chain(d)` of cast_exact_ref/exp.rs), so
// TabExp[lo] is rebuilt from the digit rows T_j[v] = TabExp[v << (j db)] by a
// constant-flow lookup per digit. The host checks the table is that chain.
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <vector>

#include "fasr/gl64.cuh"
#include "fasr/a8_imma_lut256.cuh"

namespace wx {

constexpr uint32_t E_NONCANON = 1u;
constexpr uint32_t E_PORT = 128u;  // the port's exp value differs from TabExp[lo]

__device__ __forceinline__ int64_t centred(uint64_t v) {
  const uint64_t half = (fasr::GL_P - 1) / 2;
  return v <= half ? int64_t(v) : -int64_t(fasr::GL_P - v);
}

constexpr uint32_t CF_GEN = 2048;  // u64 words of shared digit rows

struct CfP {
  uint32_t lb, db, outf, J;
  bool fast;
};

__device__ __forceinline__ CfP cf_params(uint32_t lbp) {
  CfP p;
  p.lb = lbp & 255u;
  p.db = (lbp >> 8) & 255u;
  p.outf = (lbp >> 16) & 255u;
  p.J = (p.lb + p.db - 1) / p.db;
  p.fast = p.db == 8u && p.outf <= 31u && p.J <= 4u;
  return p;
}

struct CfRegs {
  uint2 B0[4], B1[4], B2[4];
};

// Digit-row width of digit j (public).
__device__ __forceinline__ uint32_t cf_w(const CfP& p, uint32_t j) {
  const uint32_t rest = p.lb - j * p.db;
  return rest < p.db ? rest : p.db;
}

// All threads of the block call. Stages the public digit rows in shared memory.
// Fast path: u32 rows at sg + 256 j, B fragments of rows 0..2 into R.
__device__ __forceinline__ void cf_prepare(const CfP& p, const uint64_t* __restrict__ tab,
                                           uint64_t* sg, uint2 (*sb)[4][32], CfRegs& R) {
  if (p.fast) {
    uint32_t* st = reinterpret_cast<uint32_t*>(sg);
    for (uint32_t j = 0; j < p.J; ++j) {
      const uint32_t n = 1u << cf_w(p, j);
      for (uint32_t k = threadIdx.x; k < n; k += blockDim.x)
        st[j * 256u + k] = (uint32_t)tab[(uint64_t)k << (8u * j)];
    }
  } else {
    uint32_t off = 0;
    for (uint32_t j = 0; j < p.J; ++j) {
      const uint32_t n = 1u << cf_w(p, j);
      for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) sg[off + k] = tab[(uint64_t)k << (j * p.db)];
      off += n;
    }
  }
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (p.fast) {
    const uint32_t* st = reinterpret_cast<const uint32_t*>(sg);
    if (threadIdx.x < 32u) {
#pragma unroll
      for (uint32_t j = 0; j < 3u; ++j) {
        uint2 B[4];
        const uint32_t len = j < p.J ? (1u << cf_w(p, j < p.J ? j : 0u)) : 0u;
        a8_imma_load_b(st + j * 256u, len, B);
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) sb[j][s][threadIdx.x] = B[s];
      }
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
      R.B0[s] = sb[0][s][lane];
      R.B1[s] = sb[1][s][lane];
      R.B2[s] = sb[2][s][lane];
    }
  }
#endif
}

// Mask scan of a public u32 / u64 row at a secret digit d (all-ones mask on k == d).
__device__ __forceinline__ uint64_t cf_scan64(const uint64_t* r, uint32_t n, uint32_t d) {
  uint64_t e = 0;
  for (uint32_t k = 0; k < n; ++k) {
    const uint32_t x = k ^ d;
    const uint32_t m32 = ~(uint32_t)((int)(x | (0u - x)) >> 31);
    e |= r[k] & (((uint64_t)m32 << 32) | m32);
  }
  return e;
}

__device__ __forceinline__ uint32_t cf_scan32(const uint32_t* r, uint32_t n, uint32_t d) {
  uint32_t e = 0;
  for (uint32_t k = 0; k < n; ++k) {
    const uint32_t x = k ^ d;
    e |= r[k] & ~(uint32_t)((int)(x | (0u - x)) >> 31);
  }
  return e;
}

// TabExp[lm] for a secret lm < 2^lb (caller masks). All 32 lanes of a warp call.
__device__ __forceinline__ uint64_t cf_lookup(const CfP& p, const uint64_t* sg, const CfRegs& R,
                                              uint32_t lm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (p.fast) {
    const uint32_t gid = (threadIdx.x & 31u) >> 2;
    const uint32_t r0 = __shfl_sync(0xffffffffu, lm, gid);
    const uint32_t r1 = __shfl_sync(0xffffffffu, lm, gid + 8u);
    const uint32_t r2 = __shfl_sync(0xffffffffu, lm, 16u + gid);
    const uint32_t r3 = __shfl_sync(0xffffffffu, lm, 24u + gid);
    uint64_t acc = a8_imma_lut256_pre(R.B0, r0 & 255u, r1 & 255u, r2 & 255u, r3 & 255u, lm & 255u);
    if (p.J > 1u) {
      const uint64_t e = a8_imma_lut256_pre(R.B1, (r0 >> 8) & 255u, (r1 >> 8) & 255u, (r2 >> 8) & 255u,
                                            (r3 >> 8) & 255u, (lm >> 8) & 255u);
      acc = (acc * e) >> p.outf;
    }
    if (p.J > 2u) {
      const uint64_t e = a8_imma_lut256_pre(R.B2, (r0 >> 16) & 255u, (r1 >> 16) & 255u, (r2 >> 16) & 255u,
                                            (r3 >> 16) & 255u, (lm >> 16) & 255u);
      acc = (acc * e) >> p.outf;
    }
    if (p.J > 3u) {
      const uint32_t* st = reinterpret_cast<const uint32_t*>(sg);
      const uint64_t e = cf_scan32(st + 768u, 1u << cf_w(p, p.J > 3u ? 3u : 0u), (lm >> 24) & 255u);
      acc = (acc * e) >> p.outf;
    }
    return acc;
  }
#endif
  uint64_t acc = (uint64_t)1 << p.outf;
  uint32_t off = 0;
#pragma unroll 1
  for (uint32_t j = 0; j < p.J; ++j) {
    const uint32_t n = 1u << cf_w(p, j);
    const uint32_t d = (lm >> (j * p.db)) & ((1u << p.db) - 1u);
    const uint64_t e = cf_scan64(sg + off, n, d);
    acc = (uint64_t)(((unsigned __int128)acc * e) >> p.outf);
    off += n;
  }
  return acc;
}

// Warp-reduced refusal word: every lane calls, one lane writes.
__device__ __forceinline__ void cf_flush(uint32_t flags, uint32_t* err) {
  __syncwarp();
  const uint32_t r = __reduce_or_sync(0xffffffffu, flags);
  if ((threadIdx.x & 31u) == 0u) atomicOr(err, r);
}

// score = (x - mask) 2^f mod p: D1's lifted integer score, as a field word.
__global__ void k_score(const uint64_t* x, const uint64_t* mask, uint64_t two_f, uint64_t n,
                        uint64_t* out, uint32_t* err) {
  uint32_t flags = 0;
  for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x; base < n; base += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t t = base + threadIdx.x;
    const bool inb = t < n;
    uint64_t a = 0, m = 0;
    if (inb) {
      a = x[t];
      m = mask[t];
    }
    const bool ok = a < fasr::GL_P && m < fasr::GL_P;
    const uint64_t v = fasr::gl_mul(fasr::gl_sub(a, m), two_f) & (0 - uint64_t(ok));
    if (inb) out[t] = v;
    flags |= ok ? 0u : E_NONCANON;
  }
  cf_flush(flags, err);
}

// Every cell: the port's exp value is TabExp[lo] [hi == 0] if c <= i, else 0.
__global__ void __launch_bounds__(256, 3) k_ecmp(uint32_t ns, uint32_t lbp, const uint64_t* scores,
                                                 const uint64_t* smax, const uint64_t* tab,
                                                 const uint64_t* e_port, uint32_t* err) {
  __shared__ __align__(16) uint64_t s_g[CF_GEN];
  __shared__ __align__(16) uint2 s_b[3][4][32];
  const CfP p = cf_params(lbp);
  CfRegs R;
  cf_prepare(p, tab, s_g, s_b, R);
  const uint32_t i = blockIdx.x, S = 1u << ns;
  const uint64_t lmask = (uint64_t(1) << p.lb) - 1;
  const int64_t m = centred(smax[i]);
  uint32_t flags = 0;
  for (uint32_t c0 = 0; c0 < S; c0 += blockDim.x) {
    const uint32_t c = c0 + threadIdx.x;
    const bool inb = c < S;
    uint64_t u = 0, ep = 0;
    if (inb) {
      u = uint64_t(m) - uint64_t(centred(scores[uint64_t(i) * S + c]));
      ep = e_port[uint64_t(i) * S + c];
    }
    const uint64_t lo = u & lmask, hi = u >> p.lb;
    const uint64_t a = cf_lookup(p, s_g, R, (uint32_t)lo);
    const uint64_t e = a & (0 - (uint64_t(c <= i) & uint64_t(hi == 0)));
    flags |= (inb && ep != e) ? E_PORT : 0u;
  }
  cf_flush(flags, err);
}

constexpr uint32_t E_DEN = 256u;
__global__ void k_dcmp(const uint64_t* den, const uint64_t* exp, uint64_t n, uint32_t* err) {
  uint32_t flags = 0;
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t d = den[x], lo = exp[x], hi = exp[n + x];
    flags |= ((d ^ lo) | hi) != 0 ? E_DEN : 0u;
  }
  cf_flush(flags, err);
}

// Handoff kernels (WX s2): the consumers read the device stack, not host copies.
constexpr uint32_t E_INDEX = 2u;

// lo, hi, att (canonical words) to 5 lifted slots [v, 0, 0]: A = TabExp[lo], Bz = (hi == 0).
// TabExp[lo] at the secret lo is the constant-flow digit lookup (register row WX-3).
__global__ void __launch_bounds__(256, 3) k_slots(const uint64_t* tab, uint32_t lbp, const uint64_t* lo,
                                                  const uint64_t* hi, const uint64_t* att, uint64_t n,
                                                  uint64_t* oa, uint64_t* obz, uint64_t* oatt,
                                                  uint64_t* olo, uint64_t* ohi, uint32_t* err) {
  __shared__ __align__(16) uint64_t s_g[CF_GEN];
  __shared__ __align__(16) uint2 s_b[3][4][32];
  const CfP p = cf_params(lbp);
  CfRegs R;
  cf_prepare(p, tab, s_g, s_b, R);
  const uint64_t lmask = (uint64_t(1) << p.lb) - 1;
  uint32_t flags = 0;
  for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x; base < n; base += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t x = base + threadIdx.x;
    const bool inb = x < n;
    uint64_t l = 0, h = 0, t = 0;
    if (inb) {
      l = lo[x];
      h = hi[x];
      t = att[x];
    }
    const bool bad_i = l >= (uint64_t(1) << p.lb);
    const bool bad_w = l >= fasr::GL_P || h >= fasr::GL_P || t >= fasr::GL_P;
    const uint64_t a = cf_lookup(p, s_g, R, (uint32_t)(l & lmask)) & (0 - uint64_t(!bad_i));
    const uint64_t z = (h == 0) ? 1 : 0;
    flags |= (bad_i ? E_INDEX : 0u) | (bad_w ? E_NONCANON : 0u);
    if (inb) {
      oa[3 * x] = a; oa[3 * x + 1] = 0; oa[3 * x + 2] = 0;
      obz[3 * x] = z; obz[3 * x + 1] = 0; obz[3 * x + 2] = 0;
      oatt[3 * x] = t; oatt[3 * x + 1] = 0; oatt[3 * x + 2] = 0;
      olo[3 * x] = l; olo[3 * x + 1] = 0; olo[3 * x + 2] = 0;
      ohi[3 * x] = h; ohi[3 * x + 1] = 0; ohi[3 * x + 2] = 0;
    }
  }
  cf_flush(flags, err);
}

// e = (1 - mm) A Bz of a block as canonical words (register row WX-4).
__global__ void __launch_bounds__(256, 3) k_e(const uint64_t* tab, uint32_t lbp, const uint64_t* lo,
                                              const uint64_t* hi, uint32_t nc, uint64_t row_lo, uint64_t n,
                                              uint64_t* out, uint32_t* err) {
  __shared__ __align__(16) uint64_t s_g[CF_GEN];
  __shared__ __align__(16) uint2 s_b[3][4][32];
  const CfP p = cf_params(lbp);
  CfRegs R;
  cf_prepare(p, tab, s_g, s_b, R);
  const uint64_t lmask = (uint64_t(1) << p.lb) - 1;
  uint32_t flags = 0;
  for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x; base < n; base += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t x = base + threadIdx.x;
    const bool inb = x < n;
    uint64_t l = 0, h = 0;
    if (inb) {
      l = lo[x];
      h = hi[x];
    }
    const bool bad_i = l >= (uint64_t(1) << p.lb);
    flags |= bad_i ? E_INDEX : 0u;
    const uint64_t a = cf_lookup(p, s_g, R, (uint32_t)(l & lmask)) & (0 - uint64_t(!bad_i));
    const bool mm = (x & ((uint64_t(1) << nc) - 1)) > row_lo + (x >> nc);
    if (inb) out[x] = (!mm && h == 0) ? a : 0;
  }
  cf_flush(flags, err);
}

// Public mask columns of a block (1 - mm and mm) as lifted slots.
__global__ void k_mask(uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* omm1, uint64_t* omm) {
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t m = (x & ((uint64_t(1) << nc) - 1)) > row_lo + (x >> nc) ? 1 : 0;
    omm1[3 * x] = 1 - m; omm1[3 * x + 1] = 0; omm1[3 * x + 2] = 0;
    omm[3 * x] = m; omm[3 * x + 1] = 0; omm[3 * x + 2] = 0;
  }
}

// T-SC1 launch log: (id, grid, block, dynamic smem or bytes) in issue order.
static std::mutex g_m;
static std::vector<uint32_t> g_log;
static bool g_on = false;
static void wlog(uint32_t id, uint64_t a, uint32_t b, uint32_t c) {
  std::lock_guard<std::mutex> l(g_m);
  if (!g_on) return;
  g_log.push_back(id); g_log.push_back(uint32_t(a)); g_log.push_back(b); g_log.push_back(c);
}

}  // namespace wx

extern "C" int zkml_wx_score(const uint64_t* x, const uint64_t* mask, uint64_t two_f, uint64_t n,
                             uint64_t* out, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!x || !mask || !out || !err) return -12;
  wx::wlog(1, (n + 255) / 256, 256, 0);
  wx::k_score<<<unsigned((n + 255) / 256), 256, 0, st>>>(x, mask, two_f, n, out, err);
  return (int)cudaGetLastError();
}

// Packed `lbp` = lb | db << 8 | out << 16: names the digit chain the lookup rebuilds.
// -11: lb outside 1..25. -13: db outside 1..8, out outside 1..62, or the digit rows
// do not fit the shared memory of a block (2048 words).
static inline int wx_cf_check(uint32_t lbp) {
  const uint32_t lb = lbp & 255u, db = (lbp >> 8) & 255u, outf = (lbp >> 16) & 255u;
  if ((lbp >> 24) != 0 || lb < 1 || lb > 25) return -11;
  if (db < 1 || db > 8 || outf < 1 || outf > 62) return -13;
  uint32_t words = 0;
  for (uint32_t j = 0; j * db < lb; ++j) {
    const uint32_t rest = lb - j * db;
    words += 1u << (rest < db ? rest : db);
  }
  return words <= wx::CF_GEN ? 0 : -13;
}

extern "C" int zkml_wx_ecmp(uint32_t ns, uint32_t lb, const uint64_t* scores, const uint64_t* smax,
                            const uint64_t* tab, const uint64_t* e_port, uint32_t* err,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (ns < 1 || ns > 16) return -11;
  if (int rc = wx_cf_check(lb)) return rc;
  if (!scores || !smax || !tab || !e_port || !err) return -12;
  wx::wlog(2, 1u << ns, 256, 0);
  wx::k_ecmp<<<1u << ns, 256, 0, st>>>(ns, lb, scores, smax, tab, e_port, err);
  return (int)cudaGetLastError();
}

static inline unsigned wx_grid(uint64_t n) {
  uint64_t g = (n + 255) / 256;
  return unsigned(g > 65535 ? 65535 : (g ? g : 1));
}

extern "C" int zkml_wx_slots(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                             const uint64_t* att, uint64_t n, uint64_t* oa, uint64_t* obz, uint64_t* oatt,
                             uint64_t* olo, uint64_t* ohi, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (int rc = wx_cf_check(lb)) return rc;
  if (!tab || !lo || !hi || !att || !oa || !obz || !oatt || !olo || !ohi || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(3, wx_grid(n), 256, 0);
  wx::k_slots<<<wx_grid(n), 256, 0, st>>>(tab, lb, lo, hi, att, n, oa, obz, oatt, olo, ohi, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_e(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                         uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* out, uint32_t* err,
                         cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (int rc = wx_cf_check(lb)) return rc;
  if (!tab || !lo || !hi || !out || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(4, wx_grid(n), 256, 0);
  wx::k_e<<<wx_grid(n), 256, 0, st>>>(tab, lb, lo, hi, nc, row_lo, n, out, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_mask(uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* omm1, uint64_t* omm,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!omm1 || !omm) return -12;
  if (n == 0) return 0;
  wx::wlog(5, wx_grid(n), 256, 0);
  wx::k_mask<<<wx_grid(n), 256, 0, st>>>(nc, row_lo, n, omm1, omm);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_dcmp(const uint64_t* den, const uint64_t* exp, uint64_t n, uint32_t* err,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!den || !exp || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(7, wx_grid(n), 256, 0);
  wx::k_dcmp<<<wx_grid(n), 256, 0, st>>>(den, exp, n, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_copy(const uint64_t* src, uint64_t* dst, uint64_t n, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!src || !dst) return -12;
  if (n == 0) return 0;
  wx::wlog(6, uint32_t(8 * n), uint32_t((8 * n) >> 32), 0);
  return (int)cudaMemcpyAsync(dst, src, 8 * n, cudaMemcpyDeviceToDevice, st);
}

extern "C" void zkml_wx_log(int on) {
  std::lock_guard<std::mutex> l(wx::g_m);
  if (on) wx::g_log.clear();
  wx::g_on = on != 0;
}

// Words logged so far (4 per launch); copies min(cap, n) words to out.
extern "C" uint64_t zkml_wx_log_read(uint32_t* out, uint64_t cap) {
  std::lock_guard<std::mutex> l(wx::g_m);
  uint64_t n = wx::g_log.size();
  for (uint64_t i = 0; out && i < n && i < cap; i++) out[i] = wx::g_log[i];
  return n;
}
