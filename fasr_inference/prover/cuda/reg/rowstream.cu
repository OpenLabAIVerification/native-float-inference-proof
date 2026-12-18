#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/random.h>  // before the unnamed namespace: else getrandom is hidden
#endif

#include "../fasr/blake3.cuh"
#include "../fasr/gl64.cuh"
#include "../fasr_gen/ext3.cuh"

namespace {
#include "../c2p/c2p_ntt16.cuh"
#include "../c2p/c2p_leaf.cuh"
#include "../c2p/c2p_fused.cuh"
#include "../c2p/c2p_seed.cuh"
}  // namespace

namespace rs {

using c2p::NttArgs;
using c2p::Pass;

constexpr int MAX_M = 256;
constexpr uint32_t kDKM = fasr::B3_DERIVE_KEY_MATERIAL;
constexpr uint32_t kStart = fasr::B3_CHUNK_START, kEnd = fasr::B3_CHUNK_END;
constexpr uint32_t kParent = fasr::B3_PARENT, kRoot = fasr::B3_ROOT;
constexpr uint32_t PAD_TAG0 = 0x72736166u, PAD_TAG1 = 0x7032632eu, PAD_TAG2 = 0x6461702eu,
                   PAD_TAG3 = 0x0031762eu;
// Mutant bits (C2P_TEST_SEED builds only, public).
constexpr uint32_t MUT_NO_CHUNK_END = 1u, MUT_COUNTER = 2u, MUT_NO_MERGE = 4u;

template <int M>
struct Geo {
  static_assert(M % 8 == 0 && M >= 8 && M <= MAX_M, "M: multiple of 8, <= 256");
  static constexpr int NG = M / 8;                  // groups = full blocks
  static constexpr int NFULL = NG / 16;             // chunks closed in stream
  static constexpr bool STK = NFULL > 0;            // a stack CV is kept
  static constexpr int NW = STK ? 27 : 19;          // state words per leaf
  static constexpr int FPOS = NG & 15;              // block of the last chunk
};

struct RsRun {  // columns [col0, col0 + ncols) of every row
  uint64_t col0, ncols, w_off, mult;  // w_off: first cell of the run in w
  uint32_t kind, pad_;                // 0: i32 x mult, 1: u64 cells copy
};

// By-value launch words: public. Every pointer to Secret data is a named
// kernel parameter (rs_in, rs_io, rs_lst, rs_seed), so the SASS taint tool
// sees its provenance. NttArgs holds only public tables (twiddles, shifts).
struct GrpArgs {
  NttArgs a;
  Pass ps;
  int first;
  uint32_t tree_domain, layer, oracle;
  uint64_t SL;
  uint32_t g, b, mutant, rec_bytes;
};

struct FinArgs {
  uint32_t tree_domain, mutant;
  uint64_t SL;
  uint64_t gt0;
  uint32_t rec_bytes, pad_;
};

#if defined(__CUDACC__)

// ------------------------------------------------------------------ device

template <uint32_t ZM = 0u>
__device__ __forceinline__ void cmp8c(const uint32_t cv[8], const uint32_t m[16],
                                      uint32_t counter, uint32_t blen, uint32_t flags,
                                      uint32_t out[8]) {
  static constexpr uint8_t P[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
  };
  const uint32_t one = c2p::b3_uone();
  uint32_t v[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                    counter, 0u, blen, flags};
#pragma unroll
  for (int r = 0; r < 7; r++) {
    c2p::b3_g_fma<ZM>(v, 0, 4, 8, 12, m, P[r][0], P[r][1], one);
    c2p::b3_g_fma<ZM>(v, 1, 5, 9, 13, m, P[r][2], P[r][3], one);
    c2p::b3_g_fma<ZM>(v, 2, 6, 10, 14, m, P[r][4], P[r][5], one);
    c2p::b3_g_fma<ZM>(v, 3, 7, 11, 15, m, P[r][6], P[r][7], one);
    c2p::b3_g_fma<ZM>(v, 0, 5, 10, 15, m, P[r][8], P[r][9], one);
    c2p::b3_g_fma<ZM>(v, 1, 6, 11, 12, m, P[r][10], P[r][11], one);
    c2p::b3_g_fma<ZM>(v, 2, 7, 8, 13, m, P[r][12], P[r][13], one);
    c2p::b3_g_fma<ZM>(v, 3, 4, 9, 14, m, P[r][14], P[r][15], one);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

// BLAKE3 parent of 2 CVs under the leaf context key.
__device__ __forceinline__ void parent_cv(const uint32_t key[8], const uint32_t l[8],
                                          const uint32_t r[8], uint32_t flags,
                                          uint32_t out[8]) {
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; }
  cmp8c<0u>(key, m, 0u, 64u, flags, out);
}

// 1 random base cell (H1): keyed_hash(seed, PAD_TAG || layer || oracle || cell).
__device__ __forceinline__ uint64_t pad_value(const uint32_t seed[8], uint32_t layer,
                                              uint32_t oracle, uint64_t cell) {
  uint32_t m[16] = {PAD_TAG0, PAD_TAG1, PAD_TAG2, PAD_TAG3, layer, oracle,
                    (uint32_t)cell, (uint32_t)(cell >> 32), 0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t h[8];
  c2p::cmp8(seed, m, 32,
            fasr::B3_KEYED_HASH | fasr::B3_CHUNK_START | fasr::B3_CHUNK_END | fasr::B3_ROOT, h);
  uint64_t r = fasr::gl_canon(((uint64_t)h[7] << 32) | h[6]);
  for (int k = 2; k >= 0; k--) r = fasr::gl_reduce(r, ((uint64_t)h[2 * k + 1] << 32) | h[2 * k]);
  return r;
}

__device__ __forceinline__ void ld_pair(const uint32_t* lst, uint64_t SL, int w, size_t s,
                                        uint32_t& a, uint32_t& b) {
  const uint2 v = *reinterpret_cast<const uint2*>(lst + (size_t)w * SL + s);
  a = v.x;
  b = v.y;
}
__device__ __forceinline__ void st_pair(uint32_t* lst, uint64_t SL, int w, size_t s,
                                        uint32_t a, uint32_t b) {
  *reinterpret_cast<uint2*>(lst + (size_t)w * SL + s) = make_uint2(a, b);
}

__device__ __forceinline__ uint32_t rs_rank(const uint32_t* rs_qmask, const uint32_t* rs_qfirst,
                                            int t) {
  const int mw = (((int)blockDim.x << 1) + 31) >> 5;
  const uint32_t* mk = rs_qmask + (size_t)blockIdx.x * mw;
  if (!((mk[t >> 5] >> (t & 31)) & 1)) return ~0u;
  uint32_t r = rs_qfirst[blockIdx.x];
  for (int w = 0; w < (t >> 5); w++) r += __popc(mk[w]);
  return r + __popc(mk[t >> 5] & ((1u << (t & 31)) - 1));
}

// Rows 0..7 of the tile at t0 of block b into slots (t, r). Plain loads: the
// scan tool has no cp.async rows, and 1 group per launch hides nothing.
__device__ __forceinline__ void rs_load(uint64_t* tile, const c2p::NttArgs& a, int lp, int first, int b,
                                        size_t t0) {
  const size_t N = (size_t)1 << a.logn;
  const int P = 1 << lp;
  if (first) {
#pragma unroll 1
    for (int r = 0; r < 8; r++)
      for (int t = threadIdx.x; t < P; t += blockDim.x)
        tile[c2p::tslot<true>(t, r, 3)] = c2p::first_in(a, (size_t)r, b, t0 + t);
    return;
  }
  const int H = P >> 1, s0 = c2p::tslot<true>(threadIdx.x, 0, 3), s1 = c2p::tslot<true>(threadIdx.x + H, 0, 3);
  const uint64_t* src = a.io + (size_t)(b - a.b0) * N + t0 + threadIdx.x;
#pragma unroll
  for (int r = 0; r < 8; r++, src += a.rstride) {
    tile[s0 + r] = src[0];
    tile[s1 + r] = src[H];
  }
}

template <int M, bool OPEN>
__global__ void __launch_bounds__(256, 2)
k_rs_group(GrpArgs p, const uint64_t* rs_in, uint64_t* rs_io, uint32_t* rs_lst,
           const uint32_t* rs_seed, const uint32_t* rs_ctxkeys, const uint32_t* rs_tiles,
           const uint32_t* rs_qmask, const uint32_t* rs_qfirst, uint8_t* rs_rec) {
  using G = Geo<M>;
  extern __shared__ uint64_t sm[];
  const int lp = p.ps.lp, P = 1 << lp, tid = threadIdx.x, u0 = 2 * tid;
  Pass p8 = p.ps;
  p8.logc = 3;
  const int TW = c2p::tile_words(p8, true);
  uint64_t* W = sm + TW;
  NttArgs a = p.a;
  a.in = rs_in;
  a.io = rs_io;
  const int lt = a.logn - lp;
  const size_t gt = OPEN ? (size_t)rs_tiles[blockIdx.x] : ((size_t)p.b << lt) + blockIdx.x;
  const int b = (int)(gt >> lt);
  const size_t t0 = (gt & ((1ull << lt) - 1)) << lp;
  const size_t q = gt * (size_t)P + u0;
  const size_t s = (size_t)blockIdx.x * P + u0;
  uint32_t mut = 0;
#ifdef C2P_TEST_SEED
  mut = p.mutant;
#endif
  uint8_t* recA = nullptr;
  uint8_t* recB = nullptr;
  if (OPEN) {
    const uint32_t riA = rs_rank(rs_qmask, rs_qfirst, u0);
    const uint32_t riB = rs_rank(rs_qmask, rs_qfirst, u0 + 1);
    recA = riA != ~0u ? rs_rec + (size_t)riA * p.rec_bytes : nullptr;
    recB = riB != ~0u ? rs_rec + (size_t)riB * p.rec_bytes : nullptr;
  }
  for (int j = tid; j < P; j += blockDim.x) W[j] = __ldg(a.twp + j);
  rs_load(sm, a, lp, p.first, (int)b, t0);
  __syncthreads();
  if (lp == 9) c2p::last_steps<9>(sm, W, lp, p.ps.nsteps);
  else c2p::last_steps<0>(sm, W, lp, p.ps.nsteps);
  if (p.ps.tailr == 2) { c2p::tail_step<4, true>(sm, 8 * P, 3); __syncthreads(); }
  if (p.ps.tailr == 3) { c2p::tail_step<8, true>(sm, 8 * P, 3); __syncthreads(); }
  uint64_t v[2][8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    v[0][r] = sm[c2p::tslot<true>(u0, r, 3)];
    v[1][r] = sm[c2p::tslot<true>(u0 + 1, r, 3)];
  }
  if (p.ps.tailr == 1) {
#pragma unroll
    for (int r = 0; r < 8; r++) c2p::bfly_pow2_k<0>(v[0][r], v[1][r]);
  }
#ifdef RS_TAINT_MUT  // scan-tool mutants only: 1 branch, 2 index, 3 guard on a value word
#if RS_TAINT_MUT == 1
  while ((uint32_t)v[0][0] & 1u) v[0][0] = c2p::gl_mul(v[0][0], v[0][0]);
#elif RS_TAINT_MUT == 2
  rs_lst[(uint32_t)v[0][0] & 255u] = 1u;
#elif RS_TAINT_MUT == 3
  if ((uint32_t)v[0][0] & 1u) rs_lst[tid] = 1u;
#endif
#endif
  uint32_t key[8], cv[2][8], bf[2][16];
#pragma unroll
  for (int i = 0; i < 8; i++) key[i] = __ldg(rs_ctxkeys + i);
  const uint32_t g = p.g;
  if (g == 0) {
    uint32_t seed[8], salt[8];
#pragma unroll
    for (int i = 0; i < 8; i++) seed[i] = __ldg(rs_seed + i);
#pragma unroll
    for (int t = 0; t < 2; t++) {
      c2p::leaf_salt(seed, p.layer, p.oracle, q + t, salt);
      uint8_t* rec = t == 0 ? recA : recB;
      if (OPEN && rec != nullptr)
#pragma unroll
        for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(rec)[i] = salt[i];
      bf[t][0] = p.tree_domain;
      bf[t][1] = 8u * M;
      bf[t][2] = 0u;
#pragma unroll
      for (int i = 0; i < 8; i++) { bf[t][3 + i] = salt[i]; cv[t][i] = key[i]; }
    }
  } else {
#pragma unroll
    for (int w = 0; w < 8; w++) ld_pair(rs_lst, p.SL, w, s, cv[0][w], cv[1][w]);
#pragma unroll
    for (int w = 0; w < 11; w++) ld_pair(rs_lst, p.SL, 8 + w, s, bf[0][w], bf[1][w]);
  }
  const uint32_t pos = g & 15u;
  uint32_t fl = kDKM | (pos == 0u ? kStart : 0u) | (pos == 15u ? kEnd : 0u);
  uint32_t ctr = g >> 4;
  if (mut & MUT_NO_CHUNK_END) fl &= ~kEnd;
  if ((mut & MUT_COUNTER) && g >= 16u) ctr += 1u;
#pragma unroll
  for (int t = 0; t < 2; t++) {
    bf[t][11] = (uint32_t)v[t][0];
    bf[t][12] = (uint32_t)(v[t][0] >> 32);
    bf[t][13] = (uint32_t)v[t][1];
    bf[t][14] = (uint32_t)(v[t][1] >> 32);
    bf[t][15] = (uint32_t)v[t][2];
    cmp8c<0u>(cv[t], bf[t], ctr, 64u, fl, cv[t]);
    bf[t][0] = (uint32_t)(v[t][2] >> 32);
#pragma unroll
    for (int r = 3; r < 8; r++) {
      bf[t][2 * r - 5] = (uint32_t)v[t][r];
      bf[t][2 * r - 4] = (uint32_t)(v[t][r] >> 32);
    }
  }
  if (OPEN) {
#pragma unroll
    for (int t = 0; t < 2; t++) {
      uint8_t* rec = t == 0 ? recA : recB;
      if (rec != nullptr)
#pragma unroll
        for (int r = 0; r < 8; r++)
          reinterpret_cast<uint64_t*>(rec + 32)[8 * g + r] = v[t][r];
    }
  }
  if (G::STK && pos == 15u) {  // the chunk (g >> 4) closes: merge or push
    uint32_t sk[2][8];
    if (((g >> 4) & 1u) && !(mut & MUT_NO_MERGE)) {
#pragma unroll
      for (int w = 0; w < 8; w++) ld_pair(rs_lst, p.SL, 19 + w, s, sk[0][w], sk[1][w]);
#pragma unroll
      for (int t = 0; t < 2; t++) parent_cv(key, sk[t], cv[t], kDKM | kParent, cv[t]);
    }
#pragma unroll
    for (int w = 0; w < 8; w++) st_pair(rs_lst, p.SL, 19 + w, s, cv[0][w], cv[1][w]);
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) cv[t][i] = key[i];
  }
#pragma unroll
  for (int w = 0; w < 8; w++) st_pair(rs_lst, p.SL, w, s, cv[0][w], cv[1][w]);
#pragma unroll
  for (int w = 0; w < 11; w++) st_pair(rs_lst, p.SL, 8 + w, s, bf[0][w], bf[1][w]);
}

// Leaf end, node of the pair and the CTA subtree. COMMIT: subroots[gt].
// OPEN: the record path (partner leaf, in-tile siblings) and a self-check root.
template <int M, bool OPEN>
__global__ void __launch_bounds__(256)
k_rs_finish(FinArgs p, const uint32_t* rs_lst, const uint32_t* rs_ctxkeys,
            uint32_t* rs_sub, const uint32_t* rs_tiles, const uint32_t* rs_qmask,
            const uint32_t* rs_qfirst, uint8_t* rs_rec) {
  using G = Geo<M>;
  __shared__ uint32_t sd[256][9];
  __shared__ uint32_t nkey[8];
  const int tid = threadIdx.x, u0 = 2 * tid;
  const size_t P = (size_t)blockDim.x * 2;
  const size_t s = (size_t)blockIdx.x * P + u0;
  for (int i = tid; i < 8; i += blockDim.x) nkey[i] = __ldg(rs_ctxkeys + 8 + i);
  __syncthreads();  // node_hash below reads nkey from every warp
  uint32_t key[8], cv[2][8], bf[2][16], d[2][8];
#pragma unroll
  for (int i = 0; i < 8; i++) key[i] = __ldg(rs_ctxkeys + i);
#pragma unroll
  for (int w = 0; w < 8; w++) ld_pair(rs_lst, p.SL, w, s, cv[0][w], cv[1][w]);
#pragma unroll
  for (int w = 0; w < 11; w++) ld_pair(rs_lst, p.SL, 8 + w, s, bf[0][w], bf[1][w]);
  uint32_t fl = kDKM | (G::FPOS == 0 ? kStart : 0u) | kEnd | (G::STK ? 0u : kRoot);
  uint32_t mut = 0;
#ifdef C2P_TEST_SEED
  mut = p.mutant;
#endif
  uint32_t ctr = (uint32_t)(G::NG >> 4);
  if ((mut & MUT_COUNTER) && G::NG >= 16) ctr += 1u;
#pragma unroll
  for (int t = 0; t < 2; t++) {
#pragma unroll
    for (int i = 11; i < 16; i++) bf[t][i] = 0u;
    cmp8c<0xF800u>(cv[t], bf[t], ctr, 44u, fl, d[t]);
  }
  if (G::STK) {
    uint32_t sk[2][8];
#pragma unroll
    for (int w = 0; w < 8; w++) ld_pair(rs_lst, p.SL, 19 + w, s, sk[0][w], sk[1][w]);
#pragma unroll
    for (int t = 0; t < 2; t++) parent_cv(key, sk[t], d[t], kDKM | kParent | kRoot, d[t]);
  }
  uint32_t nd[8];
  c2p::node_hash(nkey, d[0], d[1], nd);
  uint8_t* recA = nullptr;
  uint8_t* recB = nullptr;
  if (OPEN) {
    const uint32_t riA = rs_rank(rs_qmask, rs_qfirst, u0);
    const uint32_t riB = rs_rank(rs_qmask, rs_qfirst, u0 + 1);
    recA = riA != ~0u ? rs_rec + (size_t)riA * p.rec_bytes : nullptr;
    recB = riB != ~0u ? rs_rec + (size_t)riB * p.rec_bytes : nullptr;
    const size_t o = 32 + 8 * (size_t)M;
    if (recA != nullptr)
#pragma unroll
      for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(recA + o)[i] = d[1][i];
    if (recB != nullptr)
#pragma unroll
      for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(recB + o)[i] = d[0][i];
  }
#pragma unroll
  for (int i = 0; i < 8; i++) sd[tid][i] = nd[i];
  __syncthreads();
  if (OPEN) {
    const size_t o = 32 + 8 * (size_t)M + 32;
    c2p::subtree_reduce(sd, nkey, rs_sub + (size_t)blockIdx.x * 8,
                        recA != nullptr ? reinterpret_cast<uint32_t*>(recA + o) : nullptr,
                        recB != nullptr ? reinterpret_cast<uint32_t*>(recB + o) : nullptr);
  } else {
    c2p::subtree_reduce(sd, nkey, rs_sub + (p.gt0 + blockIdx.x) * 8);
  }
}

// Rows of 1 group from i32 weights: row r, column c = cell c m + 8g + r.
// 1 thread per column; the 8 weights of a column are 32 contiguous bytes.
__global__ void __launch_bounds__(256)
k_rs_gen_run(uint64_t* rows8, uint64_t N, uint32_t log_m, uint32_t g, uint64_t col0,
             uint64_t ncols, uint64_t w_off, uint64_t mult, const int32_t* w) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= ncols) return;
  const uint64_t e = w_off + (k << log_m) + 8ull * g;
  const int4 lo = *reinterpret_cast<const int4*>(w + e);
  const int4 hi = *reinterpret_cast<const int4*>(w + e + 4);
  const int32_t x[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const uint64_t u = (uint64_t)(int64_t)x[r] + (x[r] < 0 ? fasr::GL_P : 0ull);
    rows8[(uint64_t)r * N + col0 + k] = c2p::gl_mul(u, mult);
  }
}

// Rows of 1 group from canonical u64 cells in cell order (tests, dense roots).
__global__ void __launch_bounds__(256)
k_rs_gen_cells(uint64_t* rows8, uint64_t N, uint32_t log_m, uint32_t g, uint64_t col0,
               uint64_t ncols, uint64_t w_off, const uint64_t* cells) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= ncols) return;
  const uint64_t e = w_off + (k << log_m) + 8ull * g;
#pragma unroll
  for (int r = 0; r < 8; r++) rows8[(uint64_t)r * N + col0 + k] = cells[e + r];
}

// The pad slot of 1 group: columns [col0, col0 + ncols), cell id absolute.
__global__ void __launch_bounds__(256)
k_rs_fill_pad(uint64_t* rows8, uint64_t N, uint32_t log_m, uint32_t g, uint64_t col0,
              uint64_t ncols, const uint32_t* seedp, uint32_t layer, uint32_t oracle) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= ncols * 8ull) return;
  const uint64_t r = k & 7ull, c = col0 + (k >> 3);
  uint32_t seed[8];
#pragma unroll
  for (int i = 0; i < 8; i++) seed[i] = __ldg(seedp + i);
  rows8[r * N + c] = pad_value(seed, layer, oracle, (c << log_m) + 8ull * g + r);
}

// Pad cells [start, start + n) in linear order: the single pad source.
__global__ void __launch_bounds__(256)
k_rs_pad_linear(uint64_t* dst, const uint32_t* seedp, uint32_t layer, uint32_t oracle,
                uint64_t start, uint64_t n) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  uint32_t seed[8];
#pragma unroll
  for (int i = 0; i < 8; i++) seed[i] = __ldg(seedp + i);
  dst[k] = pad_value(seed, layer, oracle, start + k);
}

// 1 tree level: 2 half digests into half.
__global__ void k_rs_level(const uint32_t* in, uint64_t half, const uint32_t* keys,
                           uint32_t* out) {
  const uint64_t j = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (j >= half) return;
  uint32_t l[8], r[8], o[8], nk[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    l[i] = in[2 * j * 8 + i];
    r[i] = in[(2 * j + 1) * 8 + i];
    nk[i] = __ldg(keys + 8 + i);
  }
  c2p::node_hash(nk, l, r, o);
#pragma unroll
  for (int i = 0; i < 8; i++) out[j * 8 + i] = o[i];
}

// Upper path of each record: siblings at levels lp .. dep - 1.
__global__ void k_rs_open_upper(const uint64_t* rs_leaf, uint8_t* rec, uint32_t rec_bytes,
                                uint32_t path_off, int lp, int dep,
                                const uint32_t* const* rs_lev, uint64_t nrec) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const int nl = dep - lp;
  if (k >= nrec * nl) return;
  const uint64_t r = k / nl;
  const int l = lp + (int)(k % nl);
  const uint64_t sib = (rs_leaf[r] >> l) ^ 1;
  uint32_t* dst = reinterpret_cast<uint32_t*>(rec + r * rec_bytes + path_off) + 8 * l;
  const uint32_t* src = rs_lev[l] + sib * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) dst[i] = src[i];
}

// Count of tiles whose recomputed root differs from the stored level.
__global__ void k_rs_cmp_roots(const uint32_t* lev, const uint32_t* rs_tl, const uint32_t* sr,
                               uint64_t n, unsigned* bad) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  unsigned d = 0;
  for (int i = 0; i < 8; i++) d |= lev[(size_t)rs_tl[k] * 8 + i] ^ sr[k * 8 + i];
  atomicAdd(bad, (unsigned)(d != 0u));
}

#ifdef C2P_TEST_SEED
__global__ void k_rs_any_nonzero(const uint64_t* pp, uint64_t nw, unsigned* flag) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < nw;
       i += (uint64_t)gridDim.x * blockDim.x)
    if (pp[i]) { atomicOr(flag, 1u); return; }
}

// Test only: dense cells (u64) from i32 weights x mult, for the trunk compare.
__global__ void k_rs_test_expand(const int32_t* w, uint64_t n, uint64_t mult, uint64_t* out) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int32_t x = w[k];
  out[k] = c2p::gl_mul((uint64_t)(int64_t)x + (x < 0 ? fasr::GL_P : 0ull), mult);
}
#endif

#endif  // __CUDACC__

// -------------------------------------------------------------------- host

struct RsErr : std::runtime_error {
  explicit RsErr(const std::string& m) : std::runtime_error(m) {}
};

thread_local std::string g_err;

#define RS_CK(x)                                                                 \
  do {                                                                           \
    cudaError_t e_ = (x);                                                        \
    if (e_ != cudaSuccess)                                                       \
      throw rs::RsErr(std::string("CUDA ") + cudaGetErrorString(e_) + " at line " +  \
                  std::to_string(__LINE__));                                     \
  } while (0)

std::mutex g_mu;
unsigned long long g_d2h_pub_calls = 0, g_d2h_pub_bytes = 0, g_d2h_sec_calls = 0;
unsigned long long g_scrub_checked = 0, g_scrub_bad = 0, g_scrub_fail = 0;
size_t g_peak_used = 0, g_peak_base = 0;
int g_scrub_audit = 0, g_scrub_skip = 0, g_plant_leak = 0;

// The only D2H of this file. PUBLIC: roots, levels, opened records (proof
// wire bytes). A Secret copy has no call site; the probe counts it.
void rs_d2h_public(void* dst, const void* src, size_t n) {
  RS_CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
  g_d2h_pub_calls++;
  g_d2h_pub_bytes += n;
}

#ifdef C2P_TEST_SEED
// Planted leak control of the D2H probe: a counted Secret copy.
void rs_d2h_secret_for_test(void* dst, const void* src, size_t n) {
  RS_CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
  g_d2h_sec_calls++;
}
#endif

void sample_mem() {
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
    const size_t used = tot - fr;
    if (used > g_peak_used) g_peak_used = used;
  }
}

void scrub_free(void* p, size_t n) {
  if (!p) return;
  cudaError_t e = cudaSuccess;
#ifdef C2P_TEST_SEED
  if (!g_scrub_skip)
#endif
    e = cudaMemsetAsync(p, 0, n, cudaStreamLegacy);
  if (e != cudaSuccess) { g_scrub_fail++; (void)cudaGetLastError(); }
#ifdef C2P_TEST_SEED
  if (g_scrub_audit) {
    unsigned* flag = nullptr;
    unsigned h = 1;
    if (cudaMalloc(&flag, 4) == cudaSuccess) {
      (void)cudaMemset(flag, 0, 4);
      k_rs_any_nonzero<<<(unsigned)std::min<size_t>(4096, (n / 8 + 255) / 256 + 1), 256>>>(
          static_cast<const uint64_t*>(p), n / 8, flag);
      if (cudaMemcpy(&h, flag, 4, cudaMemcpyDeviceToHost) != cudaSuccess) h = 1;
      cudaFree(flag);
    }
    g_scrub_checked++;
    if (h) g_scrub_bad++;
    (void)cudaGetLastError();
  }
#endif
#ifdef ZKML_DEVPOOL_H
  if (e == cudaSuccess) {
    (void)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, cudaStreamLegacy);
    return;
  }
#endif
  cudaFree(p);
}

// Owned device bytes of Secret class: zero-filled at free, also on a throw.
struct SecBuf {
  void* p = nullptr;
  size_t n = 0;
  explicit SecBuf(size_t bytes) : n(bytes) {
    if (!bytes) return;
    RS_CK(cudaMalloc(&p, bytes));
    sample_mem();
  }
  SecBuf(const SecBuf&) = delete;
  SecBuf& operator=(const SecBuf&) = delete;
  ~SecBuf() { scrub_free(p, n); }
  template <class T>
  T* as() const { return static_cast<T*>(p); }
};

// Public device bytes (tables, levels, subroots): plain free.
struct PubBuf {
  void* p = nullptr;
  size_t n = 0;
  explicit PubBuf(size_t bytes) : n(bytes) {
    if (!bytes) return;
    RS_CK(cudaMalloc(&p, bytes));
    sample_mem();
  }
  PubBuf(const PubBuf&) = delete;
  PubBuf& operator=(const PubBuf&) = delete;
  PubBuf(PubBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  ~PubBuf() { if (p) cudaFree(p); }
  template <class T>
  T* as() const { return static_cast<T*>(p); }
  void* release() { void* q = p; p = nullptr; n = 0; return q; }
};

template <class T>
PubBuf up_pub(const std::vector<T>& h) {
  PubBuf d(std::max<size_t>(1, h.size()) * sizeof(T));
  if (!h.empty()) RS_CK(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

const uint32_t* keys_dev() {
  static uint32_t* d = nullptr;
  if (!d) {
    uint32_t k[16];
    c2p::context_key(c2p::LEAF_CTX, k);
    c2p::context_key(c2p::NODE_CTX, k + 8);
    RS_CK(cudaMalloc(&d, 64));
    RS_CK(cudaMemcpy(d, k, 64, cudaMemcpyHostToDevice));
  }
  return d;
}

int logt_of_device() {
  int dev = 0, major = 0, optin = 0;
  RS_CK(cudaGetDevice(&dev));
  RS_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  RS_CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  const int lt = optin >= (1 << 17) + (1 << 13) + 15 * 64 * 8 ? 14 : 13;
#ifdef C2P_TEST_SEED  // test only: a smaller tile gives more NTT passes at small shapes
  if (const char* e = getenv("ZKML_RS_TEST_LOGT")) {
    const int v = atoi(e);
    if (v >= 8 && v <= 12) return v;
  }
#endif
  return (major == 9) ? std::min(12, lt) : lt;
}
int thr_of_device() {
  int dev = 0, major = 0;
  RS_CK(cudaGetDevice(&dev));
  RS_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  return major == 9 ? 128 : 512;
}

// Device NTT plan of 1 shape (tables of the trunk, freed with the object).
struct DevNtt {
  NttArgs a{};
  std::vector<Pass> plan;
  size_t N = 0;
  int E = 0;
  std::vector<PubBuf*> owned;
  ~DevNtt() { for (auto* b : owned) delete b; }
  DevNtt() = default;
  DevNtt(const DevNtt&) = delete;
  DevNtt& operator=(const DevNtt&) = delete;
  const uint64_t* hold(const std::vector<uint64_t>& v) {
    owned.push_back(new PubBuf(std::max<size_t>(1, v.size()) * 8));
    if (!v.empty())
      RS_CK(cudaMemcpy(owned.back()->p, v.data(), v.size() * 8, cudaMemcpyHostToDevice));
    return owned.back()->as<uint64_t>();
  }
};

void ntt_setup(DevNtt& d, int logn, int loge) {
  const std::vector<uint64_t> shifts = c2p::coset_shifts(logn, loge);
  c2p::NttTables tb = c2p::make_tables(logn, shifts);
  const uint64_t* twa = d.hold(tb.twa);
  const uint64_t* twb = d.hold(tb.twb);
  const uint64_t* sha = d.hold(tb.sha);
  const uint64_t* shb = d.hold(tb.shb);
  d.E = 1 << loge;
  d.N = (size_t)1 << logn;
  d.a = NttArgs{nullptr, nullptr, logn, loge, twa, twb, sha, shb, tb.shbs, 0, d.E,
                (size_t)d.E * d.N, nullptr, nullptr, nullptr};
  d.plan = c2p::plan_passes(logn, logt_of_device(), 3, 9);
  if (d.plan.size() > 1 && d.plan[0].lo > 0)
    d.a.sht = d.hold(c2p::fold_table(shifts, d.plan[0].lo, d.plan[0].lp));
  d.a.twp = d.hold(c2p::last_table(d.plan.back().lp));
}

template <bool PAD, bool LIST, bool FOLD>
void launch_pass_t(const NttArgs& a, const Pass& ps, int first, dim3 grid, int thr,
                   size_t smem) {
  RS_CK(cudaFuncSetAttribute(c2p::k_ntt16_pass<PAD, LIST, FOLD>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  c2p::k_ntt16_pass<PAD, LIST, FOLD><<<grid, thr, smem>>>(a, ps, first);
}

void launch_pass(const NttArgs& a, const Pass& ps, int first, dim3 grid, int thr) {
  const bool fold = first && a.sht && ps.lo > 0 && ps.lo + ps.lp == a.logn && ps.nsteps > 0;
  const bool pad = c2p::pass_pad(ps);
  const size_t smem = c2p::pass_smem(ps, pad);
  if (pad) {
    if (fold) launch_pass_t<true, false, true>(a, ps, first, grid, thr, smem);
    else launch_pass_t<true, false, false>(a, ps, first, grid, thr, smem);
  } else {
    if (fold) launch_pass_t<false, false, true>(a, ps, first, grid, thr, smem);
    else launch_pass_t<false, false, false>(a, ps, first, grid, thr, smem);
  }
  RS_CK(cudaGetLastError());
}

// The head passes (all but the last) for 8 rows of 1 coset block b.
void ntt_head(const DevNtt& d, const uint64_t* in, uint64_t* io, int b) {
  const size_t np = d.plan.size() - 1;
  NttArgs a = d.a;
  a.in = in;
  a.io = io;
  a.b0 = b;
  a.nb = 1;
  a.rstride = d.N;
  const int thr_cap = thr_of_device();
  for (size_t pi = 0; pi < np; pi++) {
    const Pass& ps = d.plan[pi];
    const int T = 1 << (ps.lp + ps.logc);
    const size_t tiles = d.N >> (ps.lp + ps.logc);
    int thr = T / 16;
    if (thr > thr_cap) thr = thr_cap;
    if (thr < 32) thr = 32;
    dim3 grid((unsigned)(pi == 0 ? tiles : tiles * a.nb), 8u);
    launch_pass(a, ps, pi == 0 ? 1 : 0, grid, thr);
  }
}

// What a call knows about the rows: shape, pad slot, generator.
struct Gen {
  uint32_t log_n, log_m, loge, layer, oracle, tree_domain;
  uint64_t pad_coeffs;
  const uint32_t* seed;
  const RsRun* runs;
  uint32_t nruns;
  const int32_t* w;
  const uint64_t* cells;
  int (*fill)(void*, uint32_t, uint64_t*, void*);
  void* fill_ctx;
  uint32_t mutant;
};

void check_gen(const Gen& c) {
  if (c.log_m < 3 || c.log_m > 8) throw RsErr("log_m: rows 8 to 256");
  if (c.log_n < c.log_m + 4) throw RsErr("row too short");
  if (c.loge < 1 || c.loge > 4) throw RsErr("rate");
  const uint32_t ell = c.log_n - c.log_m;
  if (ell + c.loge > 32) throw RsErr("round 0 over 2^32");
  if (!c.seed) throw RsErr("seed");
  const uint64_t N = 1ull << ell;
  if (c.pad_coeffs >= N) throw RsErr("row too short for the zk pads");
  const uint64_t pad_col0 = N - c.pad_coeffs, cc = ((uint64_t)1 << c.log_m);
  uint64_t prev_end = 0;
  for (uint32_t i = 0; i < c.nruns; i++) {
    const RsRun& r = c.runs[i];
    if (r.col0 < prev_end) throw RsErr("runs: sorted, no overlap");
    if (r.ncols == 0 || r.col0 + r.ncols > pad_col0) throw RsErr("data reaches the pad slot");
    if ((r.w_off & 7ull) != 0) throw RsErr("w_off: multiple of 8");
    if (r.kind > 1) throw RsErr("run kind");
    if (r.kind == 0 && (!c.w || r.mult >= fasr::GL_P)) throw RsErr("run i32: weights or mult");
    if (r.kind == 1 && !c.cells) throw RsErr("run cells");
    prev_end = r.col0 + r.ncols;
    (void)cc;
  }
  if (!c.fill && c.nruns == 0 && c.pad_coeffs == 0) throw RsErr("no generator");
}

unsigned blocks_of(uint64_t n, unsigned t = 256) {
  return (unsigned)std::max<uint64_t>(1, (n + t - 1) / t);
}

// Rows 8g .. 8g + 7 of the commitment into rows8 [8][N]: zeros, the data
// runs (or the callback), then the pad slot from the seed (1 pad source).
void fill_rows8(const Gen& c, uint32_t g, uint64_t* rows8) {
  const uint64_t N = 1ull << (c.log_n - c.log_m);
  RS_CK(cudaMemsetAsync(rows8, 0, 8 * N * 8, cudaStreamLegacy));
  if (c.fill) {
    if (c.fill(c.fill_ctx, g, rows8, nullptr) != 0) throw RsErr("row source failed");
  }
  for (uint32_t i = 0; i < c.nruns; i++) {
    const RsRun& r = c.runs[i];
    if (r.kind == 0)
      k_rs_gen_run<<<blocks_of(r.ncols), 256>>>(rows8, N, c.log_m, g, r.col0, r.ncols, r.w_off,
                                                r.mult, c.w);
    else
      k_rs_gen_cells<<<blocks_of(r.ncols), 256>>>(rows8, N, c.log_m, g, r.col0, r.ncols,
                                                  r.w_off, c.cells);
    RS_CK(cudaGetLastError());
  }
  if (c.pad_coeffs) {
    k_rs_fill_pad<<<blocks_of(c.pad_coeffs * 8), 256>>>(rows8, N, c.log_m, g, N - c.pad_coeffs,
                                                        c.pad_coeffs, c.seed, c.layer, c.oracle);
    RS_CK(cudaGetLastError());
  }
}

// Pointers a group kernel reads or writes (Secret ones are named in the kernel).
struct Bufs {
  const uint64_t* in;
  uint64_t* io;
  uint32_t* lst;
  const uint32_t* seed;
  const uint32_t* keys;
  const uint32_t* tiles;
  const uint32_t* qmask;
  const uint32_t* qfirst;
  uint8_t* rec;
  uint32_t* sub;
};

template <int M, bool OPEN>
void launch_group(const GrpArgs& p, const Bufs& b, const Pass& last, unsigned grid) {
  Pass p8 = last;
  p8.logc = 3;
  const size_t smem = ((size_t)c2p::tile_words(p8, true) + ((size_t)1 << last.lp)) * 8;
  RS_CK(cudaFuncSetAttribute(k_rs_group<M, OPEN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem));
  k_rs_group<M, OPEN><<<grid, (1u << last.lp) >> 1, smem>>>(p, b.in, b.io, b.lst, b.seed, b.keys,
                                                           b.tiles, b.qmask, b.qfirst, b.rec);
  RS_CK(cudaGetLastError());
}

template <int M, bool OPEN>
void launch_finish(const FinArgs& f, const Bufs& b, const Pass& last, unsigned grid) {
  k_rs_finish<M, OPEN><<<grid, (1u << last.lp) >> 1>>>(f, b.lst, b.keys, b.sub, b.tiles, b.qmask,
                                                      b.qfirst, b.rec);
  RS_CK(cudaGetLastError());
}

#define RS_M_SWITCH(M, CALL)                  \
  switch (M) {                                \
    case 8: { constexpr int MM = 8; CALL; } break;     \
    case 16: { constexpr int MM = 16; CALL; } break;   \
    case 24: { constexpr int MM = 24; CALL; } break;   \
    case 32: { constexpr int MM = 32; CALL; } break;   \
    case 48: { constexpr int MM = 48; CALL; } break;   \
    case 64: { constexpr int MM = 64; CALL; } break;   \
    case 128: { constexpr int MM = 128; CALL; } break; \
    case 256: { constexpr int MM = 256; CALL; } break; \
    default: throw rs::RsErr("M=" + std::to_string(M) + " not built"); \
  }

// A finished commitment: the stored levels lp .. depth (public).
struct RsCom {
  uint32_t log_n = 0, log_m = 0, loge = 0, layer = 0, oracle = 0, tree_domain = 0;
  uint64_t pad_coeffs = 0;
  int lp = 0, dep = 0;
  std::vector<uint32_t*> lev;  // lev[l] for l in [lp, dep]
  uint8_t root[32] = {0};
  size_t peak_used = 0, peak_base = 0, state_bytes = 0;
  uint32_t groups_run = 0;
  ~RsCom() { for (auto* p : lev) if (p) cudaFree(p); }
};

template <int M>
void commit_m(const Gen& c, RsCom& out) {
  using G = Geo<M>;
  const uint32_t ell = c.log_n - c.log_m;
  const uint64_t N = 1ull << ell;
  DevNtt d;
  ntt_setup(d, (int)ell, (int)c.loge);
  const Pass last = d.plan.back();
  const int np = (int)d.plan.size() - 1;
  const uint64_t tiles = N >> last.lp, nsub = (N << c.loge) >> last.lp;
  if (last.lp < 1 || last.lp > 9) throw RsErr("fused last pass needs 1 <= lp <= 9");
  SecBuf rows8(8 * N * 8), inter(np > 0 ? 8 * N * 8 : 0);
  SecBuf lst((size_t)G::NW * N * 4);
  PubBuf sub(nsub * 32);
  out.state_bytes = lst.n;
  GrpArgs p{};
  p.a = d.a;
  p.ps = last;
  p.tree_domain = c.tree_domain;
  p.layer = c.layer;
  p.oracle = c.oracle;
  p.SL = N;
  p.mutant = c.mutant;
  p.first = np == 0 ? 1 : 0;
  FinArgs f{};
  f.tree_domain = c.tree_domain;
  f.mutant = c.mutant;
  f.SL = N;
  Bufs bu{rows8.as<uint64_t>(), np > 0 ? inter.as<uint64_t>() : nullptr, lst.as<uint32_t>(),
          c.seed, keys_dev(), nullptr, nullptr, nullptr, nullptr, sub.as<uint32_t>()};
  for (uint32_t b = 0; b < (1u << c.loge); b++) {
    p.b = b;
    p.a.b0 = (int)b;
    p.a.nb = 1;
    p.a.rstride = N;
    for (uint32_t g = 0; g < (uint32_t)G::NG; g++) {
      p.g = g;
      fill_rows8(c, g, rows8.as<uint64_t>());
      if (np > 0) ntt_head(d, rows8.as<uint64_t>(), inter.as<uint64_t>(), (int)b);
      launch_group<M, false>(p, bu, last, (unsigned)tiles);
      out.groups_run++;
#ifdef C2P_TEST_SEED
      if ((c.mutant & 0x80000000u) && g == 0 && b == 0) throw RsErr("injected abort");
      if (g_plant_leak && g == 0 && b == 0) {
        uint64_t leak[1];
        RS_CK(cudaDeviceSynchronize());
        rs_d2h_secret_for_test(leak, rows8.p, 8);
      }
#endif
    }
    f.gt0 = (uint64_t)b * tiles;
    launch_finish<M, false>(f, bu, last, (unsigned)tiles);
    sample_mem();
  }
  RS_CK(cudaDeviceSynchronize());
  out.lp = last.lp;
  out.dep = (int)(ell + c.loge);
  out.lev.assign(out.dep + 1, nullptr);
  out.lev[last.lp] = static_cast<uint32_t*>(sub.release());
  for (int l = last.lp + 1; l <= out.dep; l++) {
    const uint64_t n = 1ull << (out.dep - l);
    RS_CK(cudaMalloc(&out.lev[l], n * 32));
    k_rs_level<<<blocks_of(n), 256>>>(out.lev[l - 1], n, keys_dev(), out.lev[l]);
    RS_CK(cudaGetLastError());
  }
  RS_CK(cudaDeviceSynchronize());
  rs_d2h_public(out.root, out.lev[out.dep], 32);
}

template <int M>
bool open_m(const RsCom& h, const Gen& c, const std::vector<uint64_t>& U, uint8_t* out,
            size_t rec_bytes) {
  using G = Geo<M>;
  const uint32_t ell = c.log_n - c.log_m;
  const uint64_t N = 1ull << ell;
  DevNtt d;
  ntt_setup(d, (int)ell, (int)c.loge);
  const Pass last = d.plan.back();
  const int np = (int)d.plan.size() - 1, lp = last.lp, P = 1 << lp, mw = (P + 31) / 32;
  const uint64_t tiles = N >> lp;
  if (lp != h.lp) throw RsErr("plan differs from the commit");
  std::vector<uint32_t> tl, mk, fi;
  for (size_t i = 0; i < U.size();) {
    const uint64_t gt = U[i] >> lp;
    tl.push_back((uint32_t)gt);
    fi.push_back((uint32_t)i);
    mk.resize(mk.size() + mw, 0);
    for (; i < U.size() && (U[i] >> lp) == gt; i++) {
      const int o = (int)(U[i] & (P - 1));
      mk[(tl.size() - 1) * mw + o / 32] |= 1u << (o & 31);
    }
  }
  size_t maxntl = 0;
  for (size_t s0 = 0, e = 0; s0 < tl.size(); s0 = e) {
    const uint64_t bb = tl[s0] / tiles;
    for (e = s0; e < tl.size() && tl[e] / tiles == bb; e++) {}
    maxntl = std::max(maxntl, e - s0);
  }
  SecBuf drec(U.size() * rec_bytes);
  RS_CK(cudaMemset(drec.p, 0, drec.n));
  PubBuf dtl = up_pub(tl), dmk = up_pub(mk), dfi = up_pub(fi), dleaf = up_pub(U);
  PubBuf dsr(tl.size() * 32);
  SecBuf rows8(8 * N * 8), inter(np > 0 ? 8 * N * 8 : 0);
  SecBuf lst((size_t)G::NW * maxntl * P * 4);
  GrpArgs p{};
  p.a = d.a;
  p.ps = last;
  p.tree_domain = c.tree_domain;
  p.layer = c.layer;
  p.oracle = c.oracle;
  p.SL = (uint64_t)maxntl * P;
  p.mutant = c.mutant;
  p.first = np == 0 ? 1 : 0;
  p.rec_bytes = (uint32_t)rec_bytes;
  FinArgs f{};
  f.tree_domain = c.tree_domain;
  f.mutant = c.mutant;
  f.SL = p.SL;
  f.rec_bytes = (uint32_t)rec_bytes;
  Bufs bu{rows8.as<uint64_t>(), np > 0 ? inter.as<uint64_t>() : nullptr, lst.as<uint32_t>(),
          c.seed, keys_dev(), nullptr, nullptr, nullptr, drec.as<uint8_t>(), nullptr};
  size_t s = 0;
  for (uint32_t b = 0; b < (1u << c.loge); b++) {
    size_t e = s;
    while (e < tl.size() && tl[e] / tiles < (size_t)(b + 1)) e++;
    if (e == s) continue;
    p.b = b;
    p.a.b0 = (int)b;
    p.a.nb = 1;
    p.a.rstride = N;
    const unsigned ntl = (unsigned)(e - s);
    bu.tiles = dtl.as<uint32_t>() + s;
    bu.qmask = dmk.as<uint32_t>() + s * mw;
    bu.qfirst = dfi.as<uint32_t>() + s;
    bu.sub = dsr.as<uint32_t>() + s * 8;
    for (uint32_t g = 0; g < (uint32_t)G::NG; g++) {
      p.g = g;
      fill_rows8(c, g, rows8.as<uint64_t>());
      if (np > 0) ntt_head(d, rows8.as<uint64_t>(), inter.as<uint64_t>(), (int)b);
      launch_group<M, true>(p, bu, last, ntl);
    }
    launch_finish<M, true>(f, bu, last, ntl);
    s = e;
    sample_mem();
  }
  if (s != tl.size()) throw RsErr("a tile is outside the commitment");
  if (h.dep > lp) {
    PubBuf dlev((h.dep + 1) * sizeof(uint32_t*));
    RS_CK(cudaMemcpy(dlev.p, h.lev.data(), (h.dep + 1) * sizeof(uint32_t*),
                     cudaMemcpyHostToDevice));
    const uint64_t n = U.size() * (uint64_t)(h.dep - lp);
    k_rs_open_upper<<<blocks_of(n), 256>>>(dleaf.as<uint64_t>(), drec.as<uint8_t>(),
                                           (uint32_t)rec_bytes, (uint32_t)(32 + 8 * M), lp, h.dep,
                                           static_cast<const uint32_t* const*>(dlev.p),
                                           U.size());
    RS_CK(cudaGetLastError());
    RS_CK(cudaDeviceSynchronize());
  }
  rs_d2h_public(out, drec.p, drec.n);
  PubBuf dbad(4);
  RS_CK(cudaMemset(dbad.p, 0, 4));
  k_rs_cmp_roots<<<blocks_of(tl.size()), 256>>>(h.lev[lp], dtl.as<uint32_t>(),
                                                dsr.as<uint32_t>(), tl.size(),
                                                dbad.as<unsigned>());
  RS_CK(cudaGetLastError());
  unsigned nbad = 1;
  rs_d2h_public(&nbad, dbad.p, 4);
  return nbad == 0;
}

template <class F>
int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const RsErr& e) {
    g_err = e.what();
    return 1;
  } catch (const std::exception& e) {
    g_err = e.what();
    return 2;
  }
}

}  // namespace rs

extern "C" {

struct RsCommitArgs {
  uint32_t log_n, log_m, loge, layer, oracle, tree_domain;
  uint64_t pad_coeffs;
  const uint32_t* seed;
  const rs::RsRun* runs;
  uint32_t nruns, mutant;
  const int32_t* w;
  const uint64_t* cells;
  int (*fill)(void*, uint32_t, uint64_t*, void*);
  void* fill_ctx;
};

}  // extern "C"

namespace rs {
void gen_of(const RsCommitArgs& a, Gen& g) {
  g = Gen{a.log_n, a.log_m, a.loge, a.layer, a.oracle, a.tree_domain, a.pad_coeffs, a.seed,
          a.runs, a.nruns, a.w, a.cells, a.fill, a.fill_ctx, a.mutant};
}
}  // namespace rs

extern "C" {

const char* zkml_rs_last_error() { return rs::g_err.c_str(); }

// Device seed of 32 bytes (the caller's buffer is zeroed).
int zkml_rs_seed_new(uint8_t* bytes32, void** out) {
  return rs::guard([&] { *out = new c2p::DevSeed(bytes32); });
}
int zkml_rs_seed_os(void** out) {
  return rs::guard([&] { *out = new c2p::DevSeed(c2p::DevSeed::from_os()); });
}
const uint32_t* zkml_rs_seed_dev(void* s) { return static_cast<c2p::DevSeed*>(s)->get(); }
// 0 ok, 1 a device call failed, 2 the read-back was not zero.
int zkml_rs_seed_free(void* s) {
  if (!s) return 0;
  auto* d = static_cast<c2p::DevSeed*>(s);
  const int rc = d->wipe_checked();
  delete d;
  return rc;
}

int zkml_rs_commit(const RsCommitArgs* a, uint8_t root[32], uint64_t* peak, void** out) {
  return rs::guard([&] {
    std::lock_guard<std::mutex> lk(rs::g_mu);
    rs::Gen c;
    rs::gen_of(*a, c);
    rs::check_gen(c);
    auto h = std::unique_ptr<rs::RsCom>(new rs::RsCom());
    h->log_n = c.log_n; h->log_m = c.log_m; h->loge = c.loge; h->layer = c.layer;
    h->oracle = c.oracle; h->tree_domain = c.tree_domain; h->pad_coeffs = c.pad_coeffs;
    rs::g_peak_used = 0;
    rs::sample_mem();
    h->peak_base = rs::g_peak_used;
    const int M = 1 << c.log_m;
    RS_M_SWITCH(M, rs::commit_m<MM>(c, *h));
    h->peak_used = rs::g_peak_used;
    std::memcpy(root, h->root, 32);
    if (peak) { peak[0] = h->peak_base; peak[1] = h->peak_used; peak[2] = h->state_bytes; }
    *out = h.release();
  });
}

// Records of the sorted distinct leaves U: salt || M x u64 || dep x 32 B.
// ok = 1 iff every recomputed tile root equals the stored level.
int zkml_rs_open(void* handle, const RsCommitArgs* a, const uint64_t* U, uint64_t nU,
                 uint8_t* out, uint64_t out_cap, uint64_t* rec_bytes_out, uint32_t* ok) {
  return rs::guard([&] {
    std::lock_guard<std::mutex> lk(rs::g_mu);
    auto* h = static_cast<rs::RsCom*>(handle);
    rs::Gen c;
    rs::gen_of(*a, c);
    rs::check_gen(c);
    if (c.log_n != h->log_n || c.log_m != h->log_m || c.loge != h->loge || c.layer != h->layer ||
        c.oracle != h->oracle || c.tree_domain != h->tree_domain || c.pad_coeffs != h->pad_coeffs)
      throw rs::RsErr("open: not the shape of the commitment");
    const int M = 1 << c.log_m;
    const size_t rb = 32 + 8 * (size_t)M + 32 * (size_t)h->dep;
    *rec_bytes_out = rb;
    if (nU == 0) throw rs::RsErr("open: no leaf");
    if (nU * rb > out_cap) throw rs::RsErr("open: out buffer");
    const uint64_t Q = (uint64_t)1 << h->dep;
    std::vector<uint64_t> u(U, U + nU);
    for (size_t i = 0; i < u.size(); i++)
      if (u[i] >= Q || (i && u[i] <= u[i - 1])) throw rs::RsErr("open: leaves sorted, distinct, < Q");
    bool good = false;
    RS_M_SWITCH(M, good = rs::open_m<MM>(*h, c, u, out, rb));
    *ok = good ? 1 : 0;
  });
}

int zkml_rs_level_len(void* handle, uint32_t l, uint64_t* n) {
  return rs::guard([&] {
    auto* h = static_cast<rs::RsCom*>(handle);
    if ((int)l < h->lp || (int)l > h->dep) throw rs::RsErr("level not stored");
    *n = 1ull << (h->dep - l);
  });
}
int zkml_rs_level_read(void* handle, uint32_t l, uint32_t* out) {
  return rs::guard([&] {
    auto* h = static_cast<rs::RsCom*>(handle);
    if ((int)l < h->lp || (int)l > h->dep) throw rs::RsErr("level not stored");
    rs::rs_d2h_public(out, h->lev[l], (size_t)32 << (h->dep - l));
  });
}
int zkml_rs_info(void* handle, uint32_t* lp, uint32_t* dep, uint64_t* groups_run) {
  auto* h = static_cast<rs::RsCom*>(handle);
  *lp = (uint32_t)h->lp;
  *dep = (uint32_t)h->dep;
  *groups_run = h->groups_run;
  return 0;
}
void zkml_rs_free(void* handle) { delete static_cast<rs::RsCom*>(handle); }

// Pad cells [start, start + n) in linear order into dst (device, n u64).
int zkml_rs_pad_linear(const uint32_t* seed, uint32_t layer, uint32_t oracle, uint64_t start,
                       uint64_t n, uint64_t* dst, void* stream) {
  return rs::guard([&] {
    (void)stream;
    rs::k_rs_pad_linear<<<rs::blocks_of(n), 256>>>(dst, seed, layer, oracle, start, n);
    RS_CK(cudaGetLastError());
  });
}

// Rows of group g as the built-in generator makes them (no pad slot), for
// the callback bridge and the single-pad-source check. rows8: [8][N] device.
int zkml_rs_fill_group(const RsCommitArgs* a, uint32_t g, uint64_t* rows8) {
  return rs::guard([&] {
    std::lock_guard<std::mutex> lk(rs::g_mu);
    rs::Gen c;
    rs::gen_of(*a, c);
    rs::check_gen(c);
    rs::fill_rows8(c, g, rows8);
    RS_CK(cudaDeviceSynchronize());
  });
}

// Counters of the D2H probe: public calls and bytes, Secret calls.
void zkml_rs_d2h_counts(uint64_t* v) {
  v[0] = rs::g_d2h_pub_calls;
  v[1] = rs::g_d2h_pub_bytes;
  v[2] = rs::g_d2h_sec_calls;
}
void zkml_rs_scrub_stats(uint64_t* v) {
  v[0] = rs::g_scrub_checked;
  v[1] = rs::g_scrub_bad;
  v[2] = rs::g_scrub_fail;
}

#ifdef C2P_TEST_SEED
// Test only: device bytes from the host (not Secret production data).
int zkml_rs_test_upload(const void* h, uint64_t n, void** d) {
  return rs::guard([&] {
    RS_CK(cudaMalloc(d, n ? n : 1));
    RS_CK(cudaMemcpy(*d, h, n, cudaMemcpyHostToDevice));
  });
}
int zkml_rs_test_download(const void* d, uint64_t n, void* h) {
  return rs::guard([&] { RS_CK(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost)); });
}
int zkml_rs_test_alloc(uint64_t n, void** d) {
  return rs::guard([&] {
    RS_CK(cudaMalloc(d, n ? n : 1));
    RS_CK(cudaMemset(*d, 0, n ? n : 1));
  });
}
int zkml_rs_test_free(void* d, uint64_t n) {
  return rs::guard([&] { rs::scrub_free(d, n); });
}
int zkml_rs_test_expand_cells(const int32_t* w, uint64_t n, uint64_t mult, uint64_t* out) {
  return rs::guard([&] {
    rs::k_rs_test_expand<<<rs::blocks_of(n), 256>>>(w, n, mult, out);
    RS_CK(cudaGetLastError());
    RS_CK(cudaDeviceSynchronize());
  });
}
void zkml_rs_test_switches(int audit, int skip_scrub, int plant_leak) {
  rs::g_scrub_audit = audit;
  rs::g_scrub_skip = skip_scrub;
  rs::g_plant_leak = plant_leak;
  rs::g_scrub_checked = rs::g_scrub_bad = rs::g_scrub_fail = 0;
}
#endif

}  // extern "C"
