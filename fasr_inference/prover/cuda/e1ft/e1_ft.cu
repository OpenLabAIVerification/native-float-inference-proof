// Engine entry of the streamed fraction tree (FASR lane E1): 1 FT batch of
// the k = 3 layer prover (spec v1.3.2 1.5.3). Kernels and host helpers are
// ft_gpu.cu (the gated harness; under FT_NO_MAIN its error paths throw, the
// rest is the lane copy); this file adds the batch driver with caller columns
// and a callback transcript.
// Build (build.rs): --default-stream per-thread, -DFASR_E3_PTX -DFT_ACC_S,
// ptxas -O1 for sm_120 under nvcc < 12.9.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define FT_NO_MAIN
namespace e1ft {
#include "ft_gpu.cu"
}  // namespace e1ft

extern "C" {
// 1 tree of the batch. kind: 0 R, 1 W, 3 Y, 4 T (ft_gpu.cu K_*).
typedef struct {
  uint32_t kind, nq;     // nq: W points (1..4)
  uint64_t c[3];         // R: gamma - b mu; W, Y, T: gamma
  uint64_t mu[3];        // T: mu
  const uint64_t* col;   // R, W: base column v; T: multiplicities m (device)
  const uint64_t* ycol;  // Y: the p column, 3 words per entry (device)
  const uint64_t* beta;  // W: nq E (host)
  const uint64_t* pts;   // W: nq points of n E each, coordinate 0 first (host)
  uint32_t rt, nw;       // T: RT (n = RT + 1), region-1 blocks
  uint32_t wb[32];       // T: block widths, descending
  uint64_t woff[32];     // T: block offsets inside region 1
} zkml_e1ft_tree;

// Transcript events. tag: 0 ft/roots, 2 sc/round, 4 ft/children (absorb, E
// values as 3 words each); 1 ft/batch, 3 sc/ch, 5 ft/layer (1 E challenge).
typedef struct {
  void* ctx;
  int32_t (*absorb)(void* ctx, uint32_t tag, const uint64_t* w, uint64_t nw);
  int32_t (*challenge)(void* ctx, uint32_t tag, uint64_t* out3);
} zkml_e1ft_tx;

typedef struct {
  uint64_t ft_alloc_peak_B, build_end_live_B, aux_B, used_before_B, used_peak_B, dev_total_B;
  uint64_t need_B, free_B, held_B;  // memory bound, device free at entry, unscrubbed bytes held
  int32_t ls, bad_tree, scrub_fail, scrubbed;  // scrubbed: blocks zeroed and freed on exit
  int32_t allocs, released;  // blocks taken, blocks given back before exit
} zkml_e1ft_stats;
}

namespace e1ft {

enum {
  TG_ROOTS = 0, TG_BATCH = 1, TG_ROUND = 2, TG_CH = 3, TG_CHILDREN = 4, TG_LAYER = 5,
  TG_STACK = 6, TG_STACK_LAM = 7, TG_UNSTACK = 8  // stacked mode (flags & 16)
};

// Per block (h, k): sum_l elo[l] col[(h << lb) + l] (col: base words, or E if EXT).
// When col is null, reads c_cols[blockIdx.y] and writes out[blockIdx.y * gridDim.x + h].
template <bool EXT>
__global__ void k_mle(const uint64_t* col, const ext3* elo, int lb, ext3* out) {
  __shared__ ext3 sh[FT_TPB];
  const uint64_t* __restrict__ p = col ? col : c_cols[blockIdx.y];
  const uint64_t h = blockIdx.x, L = 1ull << lb;
  ext3 acc = e3_zero();
  for (uint64_t l = threadIdx.x; l < L; l += FT_TPB) {
    const uint64_t x = (h << lb) + l;
    if constexpr (EXT) acc = e3_add(acc, e3_mul(elo[l], ((const ext3*)p)[x]));
    else acc = e3_add(acc, e3_scale(elo[l], p[x]));
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int w = FT_TPB / 2; w > 0; w >>= 1) {
    if ((int)threadIdx.x < w) sh[threadIdx.x] = e3_add(sh[threadIdx.x], sh[threadIdx.x + w]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[(uint64_t)blockIdx.y * (uint64_t)gridDim.x + h] = sh[0];
}

struct Fail {
  int rc;
};

#define CKE(x)                                                                         \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      fprintf(stderr, "E1FT_CUDA_ERROR %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
              __LINE__);                                                               \
      throw Fail{5};                                                                   \
    }                                                                                  \
  } while (0)

// Staged async H2D through g_mem.h_pin; syncs only on ring wrap.
static void h2d_async(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (g_mem.h_pin && a <= kFtPinRingCap) {
    if (g_mem.pin_off + a > kFtPinRingCap) {
      CKE(cudaStreamSynchronize(cudaStreamPerThread));
      g_mem.reset_pin();
    }
    uint8_t* slot = g_mem.h_pin + g_mem.pin_off;
    memcpy(slot, src, bytes);
    CKE(cudaMemcpyAsync(dst, slot, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
    g_mem.pin_off += a;
    if (g_mem.pin_off > g_mem.pin_hi) g_mem.pin_hi = g_mem.pin_off;
    return;
  }
  CKE(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

// Staged async H2D of public device column pointers into __constant__ c_cols.
static void h2d_cols_async(const uint64_t* const* cols, int cnt) {
  if (cnt <= 0) return;
  const size_t bytes = (size_t)cnt * sizeof(const uint64_t*);
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (g_mem.h_pin && a <= kFtPinRingCap) {
    if (g_mem.pin_off + a > kFtPinRingCap) {
      CKE(cudaStreamSynchronize(cudaStreamPerThread));
      g_mem.reset_pin();
    }
    uint8_t* slot = g_mem.h_pin + g_mem.pin_off;
    memcpy(slot, cols, bytes);
    CKE(cudaMemcpyToSymbolAsync(c_cols, slot, bytes, 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
    g_mem.pin_off += a;
    if (g_mem.pin_off > g_mem.pin_hi) g_mem.pin_hi = g_mem.pin_off;
    return;
  }
  CKE(cudaMemcpyToSymbolAsync(c_cols, cols, bytes, 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
}

// Staged D2H through g_mem.h_pin; scrubs staged bytes right after copy out.
static void d2h_sync(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (g_mem.h_pin && a <= kFtPinRingCap) {
    if (g_mem.pin_off + a > kFtPinRingCap) {
      CKE(cudaStreamSynchronize(cudaStreamPerThread));
      g_mem.reset_pin();
    }
    uint8_t* slot = g_mem.h_pin + g_mem.pin_off;
    CKE(cudaMemcpyAsync(slot, src, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CKE(cudaStreamSynchronize(cudaStreamPerThread));
    memcpy(dst, slot, bytes);
    ft_pin_wipe(slot, bytes);
    g_mem.reset_pin();
    return;
  }
  CKE(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

struct TxCb {
  const zkml_e1ft_tx* t;
  void absorb(int tag, const Bytes& pl) {
    std::vector<uint64_t> w(pl.size() / 8);
    memcpy(w.data(), pl.data(), 8 * w.size());
    // A nonzero rc is a failed callback: stop (Owned scrubs) and return 8.
    if (t->absorb(t->ctx, (uint32_t)tag, w.data(), (uint64_t)w.size()) != 0) throw Fail{8};
  }
  ext3 challenge(int tag) {
    uint64_t o[3] = {0, 0, 0};
    if (t->challenge(t->ctx, (uint32_t)tag, o) != 0) throw Fail{8};
    if (o[0] >= GL_P || o[1] >= GL_P || o[2] >= GL_P) throw Fail{6};
    return ext3{o[0], o[1], o[2]};
  }
};

// Every device buffer of the call: scrubbed (zeroed) before its free (R-SC3).
// A block whose zero-fill fails is held, not freed, and counted in st.
struct Owned {
  zkml_e1ft_stats* st;
  bool fail_scrub;
  std::vector<std::pair<void*, size_t>> v;
  explicit Owned(zkml_e1ft_stats* s, bool fail_s = false) : st(s), fail_scrub(fail_s) { g_mem.ensure_sum_pin(); }
  void* alloc(size_t b, bool input) {
    void* p = g_mem.alloc(b, input);
    st->allocs++;
    v.push_back({p, b});
    return p;
  }
  void rel(void* p) {
    for (size_t i = 0; i < v.size(); i++)
      if (v[i].first == p) {
        if (fail_scrub) throw Fail{5};
        CKE(cudaMemsetAsync(p, 0, v[i].second, cudaStreamPerThread));
        CKE(cudaStreamSynchronize(cudaStreamPerThread));
        g_mem.reset_pin();
        g_mem.release_scrubbed(p, v[i].second, cudaStreamPerThread);
        st->released++;
        v[i] = v.back();
        v.pop_back();
        return;
      }
    throw Fail{6};
  }
  std::vector<std::pair<void*, size_t>> pend;

  void rel_begin(const std::vector<void*>& ps) {
    // Queue async zero-scrub; blocks stay in `v` until sync completes so `~Owned()` holds on failure.
    std::vector<std::pair<void*, size_t>> found;
    found.reserve(ps.size());
    for (void* p : ps) {
      if (!p) continue;
      bool hit = false;
      for (size_t i = 0; i < v.size(); i++) {
        if (v[i].first == p) {
          found.push_back(v[i]);
          hit = true;
          break;
        }
      }
      if (!hit) throw Fail{6};
    }
    if (found.empty()) return;
    if (fail_scrub) throw Fail{5};
    for (auto& b : found) CKE(cudaMemsetAsync(b.first, 0, b.second, cudaStreamPerThread));
    pend.insert(pend.end(), found.begin(), found.end());
  }
  void rel_finish_synced() {
    if (pend.empty()) return;
    for (auto& b : pend) {
      for (size_t i = 0; i < v.size(); i++) {
        if (v[i].first == b.first) {
          v[i] = v.back();
          v.pop_back();
          break;
        }
      }
      g_mem.release_scrubbed(b.first, b.second, cudaStreamPerThread);
      st->released++;
    }
    pend.clear();
  }
  void rel_finish() {
    if (pend.empty()) return;
    CKE(cudaStreamSynchronize(cudaStreamPerThread));
    g_mem.reset_pin();
    rel_finish_synced();
  }
  void rel_many(const std::vector<void*>& ps) {
    rel_begin(ps);
    rel_finish();
  }
  ~Owned() {
    g_mem.release_sum_pin();
    if (v.empty()) return;
    std::vector<uint8_t> ok(v.size(), 0);
    for (size_t i = 0; i < v.size(); i++)
      ok[i] = (!fail_scrub && cudaMemsetAsync(v[i].first, 0, v[i].second, cudaStreamPerThread) == cudaSuccess) ? 1 : 0;
    const bool synced = (cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    for (size_t i = 0; i < v.size(); i++) {
#ifdef ZKML_DEVPOOL_H
      const bool freed = ok[i] && synced &&
                         (v[i].second > ((size_t)2 << 20)
                              ? zkml_pool_free_scrubbed_c(v[i].first, ZKML_POOL_SITE, cudaStreamPerThread) == 0
                              : cudaFree(v[i].first) == cudaSuccess);
#else
      const bool freed = ok[i] && synced && cudaFree(v[i].first) == cudaSuccess;
#endif
      if (freed) {
        st->scrubbed++;
        continue;
      }
      st->scrub_fail++;
      st->held_B += v[i].second;
    }
    (void)cudaGetLastError();
  }
};

// EQDEV (flags & 32): eq tables built on the device. Same values as the host
// eq_table: T[w] = sc prod_k (bit k of w ? z_k : 1 - z_k), in the same index
// order; the product of the same factors in another association is the same
// canonical element. lo covers z[0..a), hi covers z[a..m) and carries sc.
__device__ void eq_fac(const ext3* z, int m, ext3 sc, ext3* t) {
  if (threadIdx.x == 0) t[0] = sc;
  __syncthreads();
  for (int k = 0; k < m; k++) {
    const size_t sz = (size_t)1 << k;
    const ext3 zk = z[k], one_m = e3_sub(e3_one(), zk);
    for (size_t w = threadIdx.x; w < sz; w += blockDim.x) {
      const ext3 v = t[w];
      t[w] = e3_mul(v, one_m);
      t[w + sz] = e3_mul(v, zk);
    }
    __syncthreads();
  }
}

struct EqPt {  // the point, by value: no memcpy, no scratch word
  ext3 v[28];
};

__global__ void k_eq_fac(EqPt zz, int m, int a, ext3 sc, ext3* lo, ext3* hi) {
  eq_fac(zz.v, a, e3_one(), lo);
  eq_fac(zz.v + a, m - a, sc, hi);
}

__global__ void k_eq_comb(const ext3* lo, const ext3* hi, int a, uint64_t cnt, ext3* out) {
  const uint64_t mask = ((uint64_t)1 << a) - 1;
  for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < cnt; w += (uint64_t)gridDim.x * blockDim.x)
    out[w] = e3_mul(hi[w >> a], lo[w & mask]);
}

// One batched eq-table job descriptor (public metadata, 24 B, align 8).
struct EqJob {
  uint32_t zoff;
  uint32_t m;
  int32_t si;
  uint32_t pad;
  uint64_t outoff;
};
static_assert(sizeof(EqJob) == 24 && alignof(EqJob) == 8, "EqJob ABI");

// Batched eq-table builder: job = blockIdx.x, strip = blockIdx.y.
// Writes out[outoff + w] = s * prod_{k < m} eq(z[zoff + k], bit k of w).
// Constant flow: job metadata and w are public; z and sc use branchless PTX ops.
__global__ void k_eq_jobs(const ext3* __restrict__ z, const ext3* __restrict__ sc,
                          const EqJob* __restrict__ meta, int njob, ext3* __restrict__ out) {
  const int j = (int)blockIdx.x;
  if (j >= njob) return;
  const EqJob job = meta[j];
  const uint32_t m = job.m;
  const uint64_t cnt = 1ull << m;
  const ext3* zz = z + job.zoff;
  ext3* dst = out + job.outoff;
  const ext3 s = (job.si >= 0) ? sc[job.si] : e3_one();
  const uint64_t w0 = (uint64_t)blockIdx.y * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
  const uint64_t ws = (uint64_t)gridDim.y * (uint64_t)blockDim.x;
  for (uint64_t w = w0; w < cnt; w += ws) {
    ext3 v = s;
    for (uint32_t k = 0; k < m; k++) {
      const ext3 zk = zz[k];
      const ext3 f = ((w >> k) & 1ull) ? zk : e3_sub(e3_one(), zk);
      v = e3_mul(v, f);
    }
    dst[w] = v;
  }
}

static void launch_eq_jobs(const ext3* d_z, const ext3* d_sc, const EqJob* d_meta, int njob,
                           int max_m, ext3* d_out) {
  if (njob <= 0) return;
  if (max_m < 0 || max_m > 28) throw Fail{6};
  const uint64_t max_blk = ((1ull << max_m) + FT_TPB - 1) / FT_TPB;
  const uint64_t target = 2ull * (uint64_t)g_blocks_cap;
  uint64_t by = target / (uint64_t)njob;
  if (by < 1) by = 1;
  if (by > max_blk) by = max_blk;
  if (by > 65535ull) by = 65535ull;
  k_eq_jobs<<<dim3((unsigned)njob, (unsigned)by), FT_TPB>>>(d_z, d_sc, d_meta, njob, d_out);
  CKE(cudaGetLastError());
}

// lin(a, b, X) for X = 0, 1, 2 without a multiplication (exact field ops, same canonical value).
static inline ext3 lin012(ext3 a, ext3 b, int X) {
  if (X == 0) return a;
  if (X == 1) return b;
  const ext3 d = e3_sub(b, a);
  return e3_add(a, e3_add(d, d));
}

// Scratch (device): e_lo and e_hi hold cap >= 2^ceil(m/2) ext3 each; m <= 28.
static void eq_dev_into(ext3* e_lo, ext3* e_hi, size_t cap, const ext3* z, int m, ext3 sc, ext3* out) {
  if (m < 0 || m > 28 || ((size_t)1 << ((m + 1) / 2)) > cap) throw Fail{6};
  EqPt pt;
  for (int i = 0; i < 28; i++) pt.v[i] = i < m ? z[i] : e3_zero();
  const int a = m / 2;
  k_eq_fac<<<1, FT_TPB>>>(pt, m, a, sc, e_lo, e_hi);
  CKE(cudaGetLastError());
  const uint64_t cnt = (uint64_t)1 << m;
  k_eq_comb<<<(unsigned)nblocks(cnt), FT_TPB>>>(e_lo, e_hi, a, cnt, out);
  CKE(cudaGetLastError());
}

static bool table_kind(int k) { return k == K_M || k == K_Y || k == K_T; }

static int run(int n, int T, const zkml_e1ft_tree* in, const zkml_e1ft_tx* txp, int ls, int flags,
               cudaStream_t caller, zkml_e1ft_stats* st) {
  if (ls < FT_LS_MIN || ls > FT_LS_MAX || n < ls + 2 || n > 30 || T < 1 || T > FT_MAXT) return 2;
  bool table_seen = false;
  for (int t = 0; t < T; t++) {
    const zkml_e1ft_tree& a = in[t];
    const int k = (int)a.kind;
    if (k != K_R && k != K_W && k != K_Y && k != K_T) return 2;
    if (table_kind(k)) table_seen = true;
    else if (table_seen) return 2;  // witness trees before table trees
    if (k == K_Y ? !a.ycol : !a.col) return 2;
    if (k == K_W && (a.nq < 1 || a.nq > 4 || !a.beta || !a.pts)) return 2;
    if (k == K_T) {
      if (a.rt + 1 != (uint32_t)n || a.nw > FT_TWMAX) return 2;
      for (uint32_t i = 0; i < a.nw; i++) {
        if (a.wb[i] < 1 || a.wb[i] >= a.rt || (i > 0 && a.wb[i] >= a.wb[i - 1])) return 2;
        if ((a.woff[i] & ((1ull << a.wb[i]) - 1)) || a.woff[i] + (1ull << a.wb[i]) > (1ull << a.rt))
          return 2;
        if (i > 0 && a.woff[i] < a.woff[i - 1] + (1ull << a.wb[i - 1])) return 2;
      }
    }
  }
  g_ls = ls;
  const int LS = g_ls;
  g_all_r = true;
  for (int t = 0; t < T; t++) g_all_r = g_all_r && in[t].kind == K_R;
  g_all_w = true;
  for (int t = 0; t < T; t++) g_all_w = g_all_w && in[t].kind == K_W;
  const uint64_t N = 1ull << n;
  const bool selfcheck = flags & 2;
  const bool force_h1 = flags & 1;
  const bool stacked = flags & 16;  // B2 stacked batch (statement version 4)
  const bool eqdev = flags & 32;    // eq tables on the device (same bytes)
  int ks = 0;
  while (stacked && (1 << ks) < T) ks++;

  // The caller's columns come from its own stream.
  if (caller) CKE(cudaStreamSynchronize(caller));
  int dev = 0, sms = 0;
  CKE(cudaGetDevice(&dev));
  CKE(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  g_blocks_cap = 8 * sms;
  g_mem = Mem{};
  {
    size_t f, t;
    CKE(cudaMemGetInfo(&f, &t));
    g_mem.base_used = t - f;
  }
  const int lobits = n / 2;
  int elb[FT_MM] = {0}, eoff[FT_MM] = {0}, hoff[FT_MM] = {0};
  size_t elo_len = 0, ehi_len = 0;
  for (int m = 0; m < FT_MM && m <= n; m++) {
    elb[m] = lobits > m ? lobits - m : 0;
    eoff[m] = (int)elo_len;
    elo_len += (size_t)1 << elb[m];
    hoff[m] = (int)ehi_len;
    if (m > lobits) ehi_len += (size_t)1 << (n - m);
  }
  const uint64_t maxblk = (uint64_t)(g_blocks_cap > FT_RBLK ? g_blocks_cap : FT_RBLK);
  const size_t eqcap = (size_t)1 << ((n + 1) / 2);
  // C2c: total ext3 slots for all round eqA/eqB tables of the largest layer (j = n - 1).
  uint64_t eqall_cap = 0;
  for (int rem = 0; rem + 1 < n; rem++) {
    const int a = rem / 2;
    eqall_cap += (1ull << a) + (1ull << (rem - a));
  }
  {

    const uint64_t E = sizeof(ext3), MiB2 = 2ull << 20;
    uint64_t need = (uint64_t)T * sizeof(Node) * (1ull << (n - LS + 1));
    need += (3 * maxblk + 2 * eqcap + eqall_cap + (1u << FT_LS_MAX)) * E;
    need += (uint64_t)(2 * n) * sizeof(EqJob);
    need += 4 + T * (sizeof(TreeDev) + 10 * E + 4 * sizeof(Node*) + 4 * FT_WRS * E);
    uint64_t nal = 20 + 2 * (uint64_t)(n - LS + 1) + 3 * (uint64_t)n;
    for (int t = 0; t < T; t++) {
      if (in[t].kind != K_W) continue;
      const uint64_t q = in[t].nq;
      need += q * (((1ull << lobits) + (1ull << (n - lobits)) + elo_len + ehi_len) * E) + (2 + 16 * q) * E;
      nal += 4 * q + 1;
    }
    need += nal * MiB2;
    size_t f = 0, tot = 0;
    CKE(cudaMemGetInfo(&f, &tot));
    st->need_B = need;
    st->free_B = f;
    if (need > f || (flags & 4)) return 7;  // no fit (4: test): nothing allocated or absorbed
  }
  Owned own{st, (flags & 64) != 0};
  TxCb tx{txp};
  std::vector<TreeDev> hd(T);
  // EQDEV scratch: the call's own eqA/eqB blocks (allocated here, not later), so the
  // path makes no allocation of its own; the per-round table borrows d_part.
  ext3 *d_eqA = nullptr, *d_eqB = nullptr;
  ext3 *e_lo = nullptr, *e_hi = nullptr;
  size_t e_cap = 0;
  if (eqdev) {
    const size_t eqc = (size_t)1 << ((n + 1) / 2);
    d_eqA = (ext3*)own.alloc(eqc * sizeof(ext3), false);
    d_eqB = (ext3*)own.alloc(eqc * sizeof(ext3), false);
    e_lo = d_eqA;
    e_hi = d_eqB;
    e_cap = eqc;
  }
  auto eq_dev = [&](const ext3* z, int m, ext3 sc, ext3* out) { eq_dev_into(e_lo, e_hi, e_cap, z, m, sc, out); };
  std::vector<std::vector<ext3>> hpts(T);  // W points r_q, n coords each
  bool any_w = false;
  auto up = [&](const std::vector<ext3>& v) {
    ext3* d = (ext3*)own.alloc(v.size() * sizeof(ext3), true);
    h2d_async(d, v.data(), v.size() * sizeof(ext3));
    return d;
  };

  struct KwRec {
    int t, q;
    uint64_t off_lo, off_hi, off_el, off_eh;
  };
  std::vector<ext3> kw_z, kw_sc;
  std::vector<EqJob> kw_jobs;
  std::vector<KwRec> kw_recs;
  uint64_t kw_slab_elems = 0;
  int kw_max_m = 0;
  auto align32 = [](uint64_t x) -> uint64_t { return (x + 31ull) & ~31ull; };
  auto add_kw_job = [&](uint32_t zoff, int m, int32_t si, uint64_t outoff) {
    if (m < 0 || m > 28) throw Fail{6};
    if (m > kw_max_m) kw_max_m = m;
    kw_jobs.push_back(EqJob{zoff, (uint32_t)m, si, 0u, outoff});
  };
  for (int t = 0; t < T; t++) {
    const zkml_e1ft_tree& a = in[t];
    TreeDev& d = hd[t];
    memset(&d, 0, sizeof(d));
    d.kind = (int)a.kind;
    d.nq = d.kind == K_W ? (int)a.nq : 0;
    d.c = ext3{a.c[0], a.c[1], a.c[2]};
    const ext3 mu{a.mu[0], a.mu[1], a.mu[2]};
    if (!e3_canonical(d.c) || !e3_canonical(mu)) return 2;
    std::vector<ext3> beta, pts;
    if (d.kind == K_T) {
      d.rt = (int)a.rt;
      d.nw = (int)a.nw;
      d.ct[0] = e3_sub(d.c, e3_scale(mu, (uint64_t)d.rt));
      for (int k = 0; k < d.nw; k++) {
        d.wb[k] = (int)a.wb[k];
        d.woff[k] = a.woff[k];
        d.ct[k + 1] = e3_sub(d.c, e3_scale(mu, (uint64_t)a.wb[k]));
      }
    } else if (d.kind == K_W) {
      for (int q = 0; q < d.nq; q++) beta.push_back(ext3{a.beta[3 * q], a.beta[3 * q + 1], a.beta[3 * q + 2]});
      for (size_t i = 0; i < (size_t)d.nq * n; i++) pts.push_back(ext3{a.pts[3 * i], a.pts[3 * i + 1], a.pts[3 * i + 2]});
      for (const ext3& e : beta) if (!e3_canonical(e)) return 2;
      for (const ext3& e : pts) if (!e3_canonical(e)) return 2;
      hpts[t] = pts;
      any_w = true;
    }
    d.c2x = e3_add(d.c, d.c);
    d.csq = e3_mul(d.c, d.c);
    {  // pair2r: k2 = {2AB, -(Ac + B), A, B^2, -Bc, c^2, -c} with A = 2c, B = c^2
      const ext3 A = d.c2x, B = d.csq, AB = e3_mul(A, B);
      d.k2[0] = e3_add(AB, AB);
      d.k2[1] = e3_neg(e3_add(e3_mul(A, d.c), B));
      d.k2[2] = A;
      d.k2[3] = e3_mul(B, B);
      d.k2[4] = e3_neg(e3_mul(B, d.c));
      d.k2[5] = B;
      d.k2[6] = e3_neg(d.c);
      d.k2[7] = e3_zero();
    }
    if (d.kind == K_Y) d.ycol = (const ext3*)a.ycol;
    else d.col = a.col;
    for (int q = 0; q < d.nq; q++) {
      if (eqdev) {
        const uint32_t zbase = (uint32_t)kw_z.size();
        kw_z.insert(kw_z.end(), pts.begin() + (size_t)q * n, pts.begin() + (size_t)(q + 1) * n);
        const int32_t si = (int32_t)kw_sc.size();
        kw_sc.push_back(beta[q]);
        const uint64_t off_lo = kw_slab_elems;
        add_kw_job(zbase, lobits, -1, off_lo);
        kw_slab_elems = align32(kw_slab_elems + (1ull << lobits));
        const uint64_t off_hi = kw_slab_elems;
        add_kw_job(zbase + (uint32_t)lobits, n - lobits, si, off_hi);
        kw_slab_elems = align32(kw_slab_elems + (1ull << (n - lobits)));
        const uint64_t off_el = kw_slab_elems;
        for (int m = 0; m < FT_MM && m <= n; m++)
          add_kw_job(zbase + (uint32_t)m, elb[m], -1, off_el + (uint64_t)eoff[m]);
        kw_slab_elems = align32(kw_slab_elems + (uint64_t)elo_len);
        uint64_t off_eh = 0;
        if (ehi_len > 0) {
          off_eh = kw_slab_elems;
          for (int m = 0; m < FT_MM && m <= n; m++)
            if (m > lobits) add_kw_job(zbase + (uint32_t)m, n - m, si, off_eh + (uint64_t)hoff[m]);
          kw_slab_elems = align32(kw_slab_elems + (uint64_t)ehi_len);
        }
        kw_recs.push_back(KwRec{t, q, off_lo, off_hi, off_el, off_eh});
        continue;
      }
      d.eqlo[q] = up(eq_table(&pts[q * n], lobits, e3_one()));
      d.eqhi[q] = up(eq_table(&pts[q * n + lobits], n - lobits, beta[q]));
      std::vector<ext3> el, eh;
      for (int m = 0; m < FT_MM && m <= n; m++) {
        std::vector<ext3> x = eq_table(&pts[q * n + m], elb[m], e3_one());
        el.insert(el.end(), x.begin(), x.end());
        if (m > lobits) {
          std::vector<ext3> y = eq_table(&pts[q * n + m], n - m, beta[q]);
          eh.insert(eh.end(), y.begin(), y.end());
        }
      }
      d.elo[q] = up(el);
      if (!eh.empty()) d.ehi[q] = up(eh);
    }
    if (d.kind == K_W) {
      // wfix: c^3, -c^2; per point q at 2 + 16 q: c^2 w_x, c w_x, -w_x (x = 0..3),
      // then -(1 - r_q0), -r_q0. w_x = eq(r_q0, bit 0 of x) eq(r_q1, bit 1 of x).
      std::vector<ext3> wf(2 + 16 * d.nq, e3_zero());
      wf[0] = e3_mul(d.csq, d.c);
      wf[1] = e3_neg(d.csq);
      for (int q = 0; q < d.nq; q++) {
        const ext3 r0 = pts[q * n], r1 = pts[q * n + 1];
        for (int x = 0; x < 4; x++) {
          const ext3 w = e3_mul((x & 1) ? r0 : e3_sub(e3_one(), r0), (x & 2) ? r1 : e3_sub(e3_one(), r1));
          wf[2 + 16 * q + x] = e3_mul(d.csq, w);
          wf[2 + 16 * q + 4 + x] = e3_mul(d.c, w);
          wf[2 + 16 * q + 8 + x] = e3_neg(w);
        }
        wf[2 + 16 * q + 12] = e3_neg(e3_sub(e3_one(), r0));
        wf[2 + 16 * q + 13] = e3_neg(r0);
      }
      d.wfix = up(wf);
    }
  }
  if (eqdev && !kw_jobs.empty()) {
    ext3* d_kw_slab = (ext3*)own.alloc((size_t)kw_slab_elems * sizeof(ext3), true);
    ext3* d_kw_z = (ext3*)own.alloc(kw_z.size() * sizeof(ext3), true);
    ext3* d_kw_sc = (ext3*)own.alloc(kw_sc.size() * sizeof(ext3), true);
    EqJob* d_kw_jobs = (EqJob*)own.alloc(kw_jobs.size() * sizeof(EqJob), true);
    h2d_async(d_kw_z, kw_z.data(), kw_z.size() * sizeof(ext3));
    h2d_async(d_kw_sc, kw_sc.data(), kw_sc.size() * sizeof(ext3));
    h2d_async(d_kw_jobs, kw_jobs.data(), kw_jobs.size() * sizeof(EqJob));
    launch_eq_jobs(d_kw_z, d_kw_sc, d_kw_jobs, (int)kw_jobs.size(), kw_max_m, d_kw_slab);
    for (const KwRec& rec : kw_recs) {
      TreeDev& d = hd[rec.t];
      d.eqlo[rec.q] = d_kw_slab + rec.off_lo;
      d.eqhi[rec.q] = d_kw_slab + rec.off_hi;
      d.elo[rec.q] = d_kw_slab + rec.off_el;
      if (ehi_len > 0) d.ehi[rec.q] = d_kw_slab + rec.off_eh;
    }
  }
  auto dalloc = [&](size_t b) { return own.alloc(b, true); };
  // Pack 12 small per-call setup buffers into 1 256B-aligned slab (scrubbed on exit).
  auto align256 = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
  size_t s_off = 0;
  auto s_bump = [&](size_t b) {
    const size_t o = s_off;
    s_off += align256(b ? b : 1u);
    return o;
  };
  const size_t o_bad = s_bump(sizeof(int));
  const size_t o_tree = s_bump(sizeof(TreeDev) * (size_t)T);
  const size_t o_eta = s_bump(sizeof(ext3) * 2 * (size_t)T);
  const size_t o_kA = s_bump(sizeof(ext3) * (size_t)T);
  const size_t o_kS = s_bump(sizeof(ext3) * (size_t)T);
  const size_t o_kP = s_bump(sizeof(ext3) * (size_t)T);
  const size_t o_g1 = s_bump(sizeof(ext3) * 5 * (size_t)T);
  const size_t o_src = s_bump(sizeof(Node*) * (size_t)T);
  const size_t o_src2 = s_bump(sizeof(Node*) * (size_t)T);
  const size_t o_dst = s_bump(sizeof(Node*) * (size_t)T);
  const size_t o_dst2 = s_bump(sizeof(Node*) * (size_t)T);
  const size_t o_wr = s_bump(sizeof(ext3) * 4 * FT_WRS * (size_t)T);
  uint8_t* d_setup = (uint8_t*)dalloc(s_off);
  int* d_bad = (int*)(d_setup + o_bad);
  {
    const int none = T;
    h2d_async(d_bad, &none, sizeof(int));
    const uint64_t* h_cols[FT_MAX_BATCH_COLS];
    const uint64_t cap = (uint64_t)g_blocks_cap;
    for (int t0 = 0; t0 < T; ) {
      const bool is_y = (hd[t0].kind == K_Y);
      int cnt = 0;
      while (t0 + cnt < T && cnt < FT_MAX_BATCH_COLS && (hd[t0 + cnt].kind == K_Y) == is_y) {
        h_cols[cnt] = is_y ? (const uint64_t*)hd[t0 + cnt].ycol : hd[t0 + cnt].col;
        cnt++;
      }
      h2d_cols_async(h_cols, cnt);
      const uint64_t len = is_y ? 3 * N : N;
      const uint64_t raw_nb = (len + FT_TPB - 1) / FT_TPB;
      const uint64_t max_x = (cap + (uint64_t)cnt - 1) / (uint64_t)cnt;
      const unsigned nb = (unsigned)((raw_nb < max_x ? raw_nb : max_x) ? (raw_nb < max_x ? raw_nb : max_x) : 1ull);
      k_canon<<<dim3(nb, (unsigned)cnt), FT_TPB>>>(nullptr, len, t0, d_bad);
      t0 += cnt;
    }
    int bad = T;
    d2h_sync(&bad, d_bad, sizeof(int));
    if (bad < T) {
      st->bad_tree = bad;
      return 3;  // noncanonical column
    }
  }
  TreeDev* d_tree = (TreeDev*)(d_setup + o_tree);
  h2d_async(d_tree, hd.data(), sizeof(TreeDev) * T);
  ext3* d_eta = (ext3*)(d_setup + o_eta);
  ext3* d_kA = (ext3*)(d_setup + o_kA);
  ext3* d_kS = (ext3*)(d_setup + o_kS);
  ext3* d_kP = (ext3*)(d_setup + o_kP);
  ext3* d_g1 = (ext3*)(d_setup + o_g1);
  Node** d_src = (Node**)(d_setup + o_src);
  Node** d_src2 = (Node**)(d_setup + o_src2);
  Node** d_dst = (Node**)(d_setup + o_dst);
  Node** d_dst2 = (Node**)(d_setup + o_dst2);
  ext3* d_wr = (ext3*)(d_setup + o_wr);
  CKE(cudaMemcpyToSymbolAsync(c_wr, &d_wr, sizeof(d_wr), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_tree, &d_tree, sizeof(d_tree), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_eta, &d_eta, sizeof(d_eta), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kA, &d_kA, sizeof(d_kA), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kS, &d_kS, sizeof(d_kS), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kP, &d_kP, sizeof(d_kP), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_g1, &d_g1, sizeof(d_g1), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_src, &d_src, sizeof(d_src), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_src2, &d_src2, sizeof(d_src2), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_dst, &d_dst, sizeof(d_dst), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_dst2, &d_dst2, sizeof(d_dst2), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_lobits, &lobits, sizeof(int), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_elb, elb, sizeof(elb), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_eoff, eoff, sizeof(eoff), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_hoff, hoff, sizeof(hoff), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  g_mem.sample();
  st->used_before_B = g_mem.peak_used;
  g_mem.peak_used = 0;

  ext3* d_part = (ext3*)own.alloc(3 * maxblk * sizeof(ext3), false);
  if (!d_eqA) d_eqA = (ext3*)own.alloc(eqcap * sizeof(ext3), false);
  if (!d_eqB) d_eqB = (ext3*)own.alloc(eqcap * sizeof(ext3), false);
  ext3* d_W = (ext3*)own.alloc((1 << FT_LS_MAX) * sizeof(ext3), false);
  // C2c: non-aliasing per-layer eqA/eqB table buffer and job descriptor array (scrubbed by Owned).
  ext3* d_eqall = eqdev ? (ext3*)own.alloc((size_t)eqall_cap * sizeof(ext3), false) : nullptr;
  EqJob* d_eq_jobs = eqdev ? (EqJob*)own.alloc((size_t)(2 * n) * sizeof(EqJob), false) : nullptr;
  ext3* d_sum = d_part + 2 * maxblk;
  ext3* d_z = d_sum + 2;

  std::vector<Node*> lvlb(n + 1, nullptr);
  auto lvl_nodes = [&](int l) { return (size_t)(N >> l); };
  auto lvl_all = [&](int l) { return (size_t)T * lvl_nodes(l) * sizeof(Node); };
  lvlb[LS] = (Node*)own.alloc(lvl_all(LS), false);
  {
    const uint64_t nodes = lvl_nodes(LS);
    const uint64_t raw_nb = (nodes + FT_TPB - 1) / FT_TPB;
    const uint64_t cap = (uint64_t)g_blocks_cap;
    for (int t0 = 0; t0 < T; ) {
      const int kind = hd[t0].kind;
      int cnt = 1;
      while (t0 + cnt < T && hd[t0 + cnt].kind == kind && cnt < 65535) cnt++;
      const uint64_t max_x = (cap + (uint64_t)cnt - 1) / (uint64_t)cnt;
      const uint64_t nb0 = raw_nb < max_x ? raw_nb : max_x;
      const unsigned nb = (unsigned)(nb0 ? nb0 : 1ull);
      launch_build_batch(kind, t0, cnt, lvlb[LS] + (size_t)t0 * nodes, nodes, nb);
      CKE(cudaGetLastError());
      t0 += cnt;
    }
  }
  for (int l = LS + 1; l <= n; l++) {
    lvlb[l] = (Node*)own.alloc(lvl_all(l), false);
    const uint64_t m = (uint64_t)T * lvl_nodes(l);
    k_merge<<<nblocks(m), FT_TPB>>>(lvlb[l - 1], lvlb[l], m);
    CKE(cudaGetLastError());
  }
  CKE(cudaStreamSynchronize(cudaStreamPerThread));
  g_mem.reset_pin();
  g_mem.sample();
  st->build_end_live_B = g_mem.live;
  if (flags & 8) throw Fail{5};  // test: a fault with every buffer live, before any absorb

  std::vector<ext3> P(T), Q(T);
  {
    std::vector<Node> rt(T);
    d2h_sync(rt.data(), lvlb[n], T * sizeof(Node));
    Bytes pl;
    for (int t = 0; t < T; t++) {
      P[t] = rt[t].p;
      Q[t] = rt[t].q;
      put_e(pl, rt[t].p);
      put_e(pl, rt[t].q);
    }
    tx.absorb(TG_ROOTS, pl);
    for (int t = 0; t < T; t++)
      if (e3_eq(Q[t], e3_zero())) {
        st->bad_tree = t;
        return 4;  // zero root
      }
    own.rel(lvlb[n]);
    lvlb[n] = nullptr;
  }

  std::vector<ext3> z;
  ext3 Ps = e3_zero(), Qs = e3_zero();  // stacked running pair (P, Q)
  if (stacked) {
    for (int b = 0; b < ks; b++) z.push_back(tx.challenge(TG_STACK));
    const std::vector<ext3> tb = eq_table(z.data(), ks, e3_one());
    for (int t = 0; t < T; t++) {
      Ps = e3_add(Ps, e3_mul(tb[t], P[t]));
      Qs = e3_add(Qs, e3_mul(tb[t], Q[t]));
    }
    for (size_t t = T; t < tb.size(); t++) Qs = e3_add(Qs, tb[t]);
  }
  Node *tabb = nullptr, *tab2b = nullptr, *altb = nullptr;
  size_t tabn = 0, altcap = 0;
  int tab_split = 0;
  std::vector<Node*> lay_bufs;
  auto lay_alloc = [&](size_t per) {
    own.rel_finish();
    Node* p = (Node*)own.alloc((size_t)T * per * sizeof(Node), false);
    lay_bufs.push_back(p);
    return p;
  };
  auto upl = [&](Node** dst, Node* base, size_t per) {
    k_ptrs<<<(T + FT_TPB - 1) / FT_TPB, FT_TPB>>>(dst, base, per, T);
  };
  std::vector<ext3> eta(2 * T), g1(5 * T), kA(T), kS(T), kP(T);
  std::vector<ext3> wr(4 * FT_WRS * (size_t)T, e3_zero());
  auto upload_wr = [&](int i, const std::vector<ext3>& r) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      const ext3 e = eta[2 * t], ec = e3_mul(e, hd[t].c);
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        if (i == 0) {
          const ext3 n0 = e3_sub(e3_one(), rq[0]), n1 = e3_sub(e3_one(), rq[1]);
          ext3 al[3] = {e3_mul(n0, n1), e3_mul(n0, rq[1]), e3_zero()};
          ext3 be[3] = {e3_mul(rq[0], n1), e3_mul(rq[0], rq[1]), e3_zero()};
          al[2] = e3_sub(e3_add(al[1], al[1]), al[0]);
          be[2] = e3_sub(e3_add(be[1], be[1]), be[0]);
          for (int X = 0; X < 3; X++) {
            o[3 * X] = e3_mul(ec, e3_add(al[X], be[X]));
            o[3 * X + 1] = e3_neg(e3_mul(e, al[X]));
            o[3 * X + 2] = e3_neg(e3_mul(e, be[X]));
          }
        } else {
          ext3 ei = e3_one();
          for (int k = 0; k < i; k++) ei = e3_mul(ei, eq1(r[k], rq[k + 1]));
          for (int k = 0; k < 4; k++) {
            const ext3 fb = (k & 1) ? rq[0] : e3_sub(e3_one(), rq[0]);
            const ext3 fc = (k >> 1) ? rq[i + 1] : e3_sub(e3_one(), rq[i + 1]);
            o[k] = e3_mul(e3_mul(fb, ei), fc);
          }
        }
      }
    }
    h2d_async(d_wr, wr.data(), wr.size() * sizeof(ext3));
  };
  auto upload_wr1 = [&](int i, const std::vector<ext3>& r, const std::vector<ext3>& Wt) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        ext3 eps = e3_one();
        for (int k = 0; k < i; k++) eps = e3_mul(eps, eq1(r[k], rq[k + 2]));
        for (int k = 0; k < 4; k++) {
          const ext3 fb = (k & 1) ? rq[1] : e3_sub(e3_one(), rq[1]);
          const ext3 fc = (k >> 1) ? rq[i + 2] : e3_sub(e3_one(), rq[i + 2]);
          o[k] = e3_mul(fb, fc);
        }
        o[4] = e3_mul(hd[t].c, eps);
        const ext3 na = e3_neg(e3_sub(e3_one(), rq[0])), nb = e3_neg(rq[0]);
        for (int yl = 0; yl < (1 << i); yl++) {
          ext3 w = Wt[yl];
          for (int k = 0; k < i; k++) w = e3_mul(w, ((yl >> k) & 1) ? rq[k + 2] : e3_sub(e3_one(), rq[k + 2]));
          o[5 + 2 * yl] = e3_mul(w, na);
          o[6 + 2 * yl] = e3_mul(w, nb);
        }
      }
    }
    h2d_async(d_wr, wr.data(), wr.size() * sizeof(ext3));
  };
  for (int j = 0; j < n; j++) {
    const int L = n - 1 - j;
    const bool stored = L >= LS;
    const int s = stored ? 0 : LS - 1 - L;
    ext3 lam = e3_zero(), padc = e3_zero();
    if (stacked) {
      // eta_t = (w_t, lam w_t), w_t = eq(z[j..], t); pads add lam sum w_t to every t(X)
      lam = tx.challenge(TG_STACK_LAM);
      const std::vector<ext3> wt = eq_table(z.data() + j, ks, e3_one());
      ext3 pw = e3_zero();
      for (size_t t = T; t < wt.size(); t++) pw = e3_add(pw, wt[t]);
      padc = e3_mul(lam, pw);
      for (int t = 0; t < T; t++) {
        eta[2 * t] = wt[t];
        eta[2 * t + 1] = e3_mul(lam, wt[t]);
      }
    } else {
      for (int t = 0; t < 2 * T; t++) eta[t] = tx.challenge(TG_BATCH);
    }
    h2d_async(d_eta, eta.data(), sizeof(ext3) * 2 * T);
    if (L == 1) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c, A = hd[t].c2x, B = hd[t].csq;
        const ext3 eA = e3_mul(e, A), epB = e3_mul(ep, B);
        g1[5 * t] = e3_add(e3_mul(e3_add(eA, eA), B), e3_mul(epB, B));
        g1[5 * t + 1] = e3_neg(e3_add(e3_mul(e3_add(eA, epB), c), e3_mul(e, B)));
        g1[5 * t + 2] = e3_add(eA, epB);
        g1[5 * t + 3] = e3_add(e3_add(e3_mul(e, c), e3_mul(e, c)), e3_mul(ep, hd[t].csq));
        g1[5 * t + 4] = e3_neg(e3_add(e, e3_mul(ep, c)));
      }
      h2d_async(d_g1, g1.data(), sizeof(ext3) * 5 * T);
    }
    if (L == 0) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c;
        kA[t] = e3_mul(ep, hd[t].csq);
        kS[t] = e3_mul(ep, c);
        kP[t] = e3_mul(e, c);
        if (hd[t].kind == K_R) {
          kA[t] = e3_add(kA[t], e3_mul(e, hd[t].c2x));
          kS[t] = e3_add(kS[t], e);
        }
      }
      h2d_async(d_kA, kA.data(), sizeof(ext3) * T);
      h2d_async(d_kS, kS.data(), sizeof(ext3) * T);
      h2d_async(d_kP, kP.data(), sizeof(ext3) * T);
    }
    ext3 claim = e3_zero();
    if (stacked) claim = e3_add(Ps, e3_mul(lam, Qs));
    else
      for (int t = 0; t < T; t++)
        claim = e3_add(claim, e3_add(e3_mul(eta[2 * t], P[t]), e3_mul(eta[2 * t + 1], Q[t])));
    if (j > 0) h2d_async(d_z, z.data(), j * sizeof(ext3));
    std::vector<uint64_t> eqA_off(j, 0), eqB_off(j, 0);
    if (eqdev && j > 0) {
      std::vector<EqJob> ej;
      ej.reserve((size_t)(2 * j));
      uint64_t cur = 0;
      int max_m = 0;
      for (int i = 0; i < j; i++) {
        const int rem = j - i - 1;
        const int a = rem / 2;
        const int b = rem - a;
        if (a > 28 || b > 28) throw Fail{6};
        if (a > max_m) max_m = a;
        if (b > max_m) max_m = b;
        eqA_off[i] = cur;
        ej.push_back(EqJob{(uint32_t)(i + 1), (uint32_t)a, -1, 0u, cur});
        cur += 1ull << a;
        eqB_off[i] = cur;
        ej.push_back(EqJob{(uint32_t)(i + 1 + a), (uint32_t)b, -1, 0u, cur});
        cur += 1ull << b;
      }
      if (cur > eqall_cap || ej.size() > (size_t)(2 * n)) throw Fail{6};
      h2d_async(d_eq_jobs, ej.data(), ej.size() * sizeof(EqJob));
      launch_eq_jobs(d_z, nullptr, d_eq_jobs, (int)ej.size(), max_m, d_eqall);
    }

    std::vector<ext3> r;
    ext3 cpre = e3_one();  // prod_{k<i} eq(z_k, r_k)
    for (int i = 0; i < j; i++) {
      const int rem = j - i - 1;
      const uint64_t nY = 1ull << rem;
      const int abits = rem / 2;
      const ext3* r_eqA = nullptr;
      const ext3* r_eqB = nullptr;
      if (eqdev) {
        r_eqA = d_eqall + eqA_off[i];
        r_eqB = d_eqall + eqB_off[i];
      } else {
        const uint64_t neq = (1ull << abits) + (1ull << (rem - abits));
        k_eq2<<<(unsigned)((neq + FT_TPB - 1) / FT_TPB), FT_TPB>>>(d_z + i + 1, abits, rem - abits,
                                                                   d_eqA, d_eqB);
        r_eqA = d_eqA;
        r_eqB = d_eqB;
      }
      const bool streamed = !stored && i <= s;
      const RGrid rg = streamed ? rgrid(nY, T, abits) : rgrid_tab(nY, T, abits);
      if (streamed) {
        std::vector<ext3> W;
        if (eqdev && !(L == 1 && any_w && i >= 1)) {
          eq_dev_into(d_part, d_part + maxblk / 2, maxblk / 2, r.data(), i, e3_one(), d_W);  // d_sum starts at 2 maxblk
        } else {
          W = eq_table(r.data(), i, e3_one());
          h2d_async(d_W, W.data(), W.size() * sizeof(ext3));
        }
        if (L == 0 && any_w) upload_wr(i, r);
        if (L == 1 && any_w && i >= 1) upload_wr1(i, r, W);
        const bool write = i == s;
        if (write) {
          tab_split = nY >= 2;
          tabn = (tab_split ? 2 : 4) * nY;
          tabb = lay_alloc(tabn);
          tab2b = tab_split ? lay_alloc(tabn) : nullptr;
          upl(d_dst, tabb, tabn);
          upl(d_dst2, tab2b, tabn);
        }
        launch_stream(L, write, T, i, nY, d_W, r_eqA, r_eqB, abits, 2, write ? tab_split : 0,
                      d_part, rg);
      } else if (stored && i == 0) {
        tabb = lvlb[L];
        tabn = lvl_nodes(L);
        k_round_tab<false><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, e3_zero(), r_eqA, r_eqB, abits, 2, 0, L == 0, d_part,
            make_tab_stride(tabb, nullptr, nullptr, (uint64_t)tabn, 0));
      } else {
        const int sp = tab_split;
        if (!sp && !altb) {
          altb = lay_alloc(4 * nY);
          altcap = 4 * nY;
        }
        if (!sp && altcap < 4 * nY) {
          fprintf(stderr, "E1FT_PINGPONG_CAP %zu < %llu\n", altcap, (unsigned long long)(4 * nY));
          return 6;
        }
        Node* nxtb = sp ? tabb : altb;
        const uint64_t dper = sp ? (uint64_t)tabn : 4ull * nY;
        k_round_tab<true><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, r[i - 1], r_eqA, r_eqB, abits, 2, sp, L == 0, d_part,
            make_tab_stride(tabb, tab2b, nxtb, (uint64_t)tabn, dper));
        CKE(cudaGetLastError());
        if (sp) {
          altb = tab2b;
          altcap = tabn;
          tab2b = nullptr;
        } else {
          altb = tabb;
          altcap = tabn;
        }
        tabb = nxtb;
        tabn = 4 * nY;
        tab_split = 0;
      }
      ext3 h[4], hs[2];
      sum_parts(d_part, d_sum, rg.nb, hs);
      own.rel_finish_synced();
      h[0] = e3_add(hs[0], padc);
      h[2] = e3_add(hs[1], padc);
      ext3 msg[4];
      msg[0] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(0))), h[0]);
      const ext3 cz = e3_mul(cpre, z[i]);
      if (force_h1 || selfcheck || e3_eq(z[i], e3_zero())) {
        const RGrid rg1 = (streamed && i < s) ? rg : rgrid_tab(nY, T, abits);
        if (streamed && i < s) {
          launch_stream(L, false, T, i, nY, d_W, r_eqA, r_eqB, abits, 1, 0, d_part, rg1);
        } else {
          k_round_tab<false><<<rg1.g, FT_TPB>>>(
              T, rg1.tc, nY, e3_zero(), r_eqA, r_eqB, abits, 1, tab_split, L == 0, d_part,
              make_tab_stride(tabb, tab2b, nullptr, (uint64_t)tabn, 0));
        }
        sum_parts(d_part, d_sum, rg1.nb, hs);
        if (!e3_eq(e3_add(hs[0], padc), h[0])) {
          fprintf(stderr, "E1FT_H1_PASS_MISMATCH layer=%d round=%d\n", j, i);
          return 6;
        }
        h[1] = e3_add(hs[1], padc);
      } else if (e3_eq(cz, e3_zero())) {
        h[1] = e3_zero();  // cpre = 0: every message is 0
      } else {
        h[1] = e3_mul(e3_sub(claim, msg[0]), e3_inv(cz));
      }
      h[3] = e3_add(h[0], e3_scale(e3_sub(h[2], h[1]), 3));
      for (int X = 1; X < 4; X++) msg[X] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(X))), h[X]);
      if (selfcheck && !e3_eq(e3_add(msg[0], msg[1]), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL layer=%d round=%d\n", j, i);
        return 6;
      }
      Bytes pl;
      if (stacked) {  // form (a): t(0), t(2)
        put_e(pl, h[0]);
        put_e(pl, h[2]);
      } else {
        for (int X = 0; X < 4; X++) put_e(pl, msg[X]);
      }
      tx.absorb(TG_ROUND, pl);
      ext3 ri = tx.challenge(TG_CH);
      claim = lagrange4(msg, ri);
      cpre = e3_mul(cpre, eq1(z[i], ri));
      r.push_back(ri);
    }

    std::vector<Node> ch(2 * T);
    if (j == 0) {
      const size_t bytes = (size_t)2 * T * sizeof(Node);
      if (bytes <= 2 * maxblk * sizeof(ext3)) {
        k_gather_nodes<<<1, FT_TPB>>>(lvlb[L], lvl_nodes(L), T, 2, (Node*)d_part);
        CKE(cudaGetLastError());
        d2h_sync(ch.data(), d_part, bytes);
      } else {
        CKE(cudaMemcpy2D(ch.data(), 2 * sizeof(Node), lvlb[L], lvl_nodes(L) * sizeof(Node),
                         2 * sizeof(Node), T, cudaMemcpyDeviceToHost));
      }
    } else {
      std::vector<Node> h4(4 * T);
      const size_t bytes = (size_t)4 * T * sizeof(Node);
      if (bytes <= 2 * maxblk * sizeof(ext3)) {
        k_gather_nodes<<<1, FT_TPB>>>(tabb, tabn, T, 4, (Node*)d_part);
        CKE(cudaGetLastError());
        d2h_sync(h4.data(), d_part, bytes);
      } else {
        CKE(cudaMemcpy2D(h4.data(), 4 * sizeof(Node), tabb, tabn * sizeof(Node), 4 * sizeof(Node), T,
                         cudaMemcpyDeviceToHost));
      }
      const ext3 rl = r[j - 1];
      for (int t = 0; t < T; t++) {
        const Node* c4 = h4.data() + 4 * t;
        ch[2 * t] = fold(c4[0], c4[2], rl);
        ch[2 * t + 1] = fold(c4[1], c4[3], rl);
      }
    }
    ext3 fin[4];  // stacked: (a0, b0, a1, b1) of the stacked tree
    if (stacked) {
      // The top ks variables run over the trees: 4 vectors of 2^ks, pads (0, 1, 0, 1).
      const size_t S = (size_t)1 << ks;
      std::vector<ext3> v[4];
      for (int c = 0; c < 4; c++) v[c].assign(S, c & 1 ? e3_one() : e3_zero());
      for (int t = 0; t < T; t++) {
        v[0][t] = ch[2 * t].p;
        v[1][t] = ch[2 * t].q;
        v[2][t] = ch[2 * t + 1].p;
        v[3][t] = ch[2 * t + 1].q;
      }
      auto G = [&](const ext3* a) {
        return e3_add(e3_add(e3_mul(a[0], a[3]), e3_mul(a[2], a[1])), e3_mul(lam, e3_mul(a[1], a[3])));
      };
      size_t len = S;
      size_t active = (size_t)T;
      for (int u = 0; u < ks; u++) {
        const int i = j + u;
        const size_t s2 = len / 2;
        const size_t active_w = (active + 1) / 2;
        const std::vector<ext3> er = eq_table(z.data() + i + 1, ks - u - 1, e3_one());
        const bool need_h1 = selfcheck || e3_eq(z[i], e3_zero());
        ext3 acc0 = e3_zero(), acc1 = e3_zero(), acc2 = e3_zero();
        ext3 er_act = e3_zero();
        for (size_t w = 0; w < active_w; w++) {
          const ext3 ew = er[w];
          er_act = e3_add(er_act, ew);
          const ext3 a0[4] = {v[0][2 * w], v[1][2 * w], v[2][2 * w], v[3][2 * w]};
          const ext3 a1[4] = {v[0][2 * w + 1], v[1][2 * w + 1], v[2][2 * w + 1], v[3][2 * w + 1]};
          const ext3 a2[4] = {at2(a0[0], a1[0]), at2(a0[1], a1[1]), at2(a0[2], a1[2]), at2(a0[3], a1[3])};
          acc0 = e3_add(acc0, e3_mul(ew, G(a0)));
          if (need_h1) acc1 = e3_add(acc1, e3_mul(ew, G(a1)));
          acc2 = e3_add(acc2, e3_mul(ew, G(a2)));
        }
        const ext3 tail = (active_w < s2) ? e3_mul(lam, e3_sub(e3_one(), er_act)) : e3_zero();
        ext3 h[4];
        h[0] = e3_add(acc0, tail);
        h[2] = e3_add(acc2, tail);
        ext3 msg[4];
        msg[0] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(0))), h[0]);
        const ext3 cz = e3_mul(cpre, z[i]);
        if (need_h1) {
          h[1] = e3_add(acc1, tail);
        } else if (e3_eq(cz, e3_zero())) {
          h[1] = e3_zero();
        } else {
          h[1] = e3_mul(e3_sub(claim, msg[0]), e3_inv(cz));
        }
        h[3] = e3_add(h[0], e3_scale(e3_sub(h[2], h[1]), 3));
        for (int X = 1; X < 4; X++) msg[X] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(X))), h[X]);
        if (selfcheck && !e3_eq(e3_add(msg[0], msg[1]), claim)) {
          fprintf(stderr, "E1FT_SELFCHECK_FAIL layer=%d tree round=%d\n", j, u);
          return 6;
        }
        Bytes pl;
        put_e(pl, h[0]);
        put_e(pl, h[2]);
        tx.absorb(TG_ROUND, pl);
        const ext3 ri = tx.challenge(TG_CH);
        claim = lagrange4(msg, ri);
        cpre = e3_mul(cpre, eq1(z[i], ri));
        r.push_back(ri);
        for (int c = 0; c < 4; c++) {
          for (size_t w = 0; w < active_w; w++) v[c][w] = lin(v[c][2 * w], v[c][2 * w + 1], ri);
          if (active_w < s2) v[c][active_w] = (c & 1) ? e3_one() : e3_zero();
        }
        len = s2;
        active = active_w;
      }
      for (int c = 0; c < 4; c++) fin[c] = v[c][0];
    }
    Bytes cpl;
    if (stacked) {
      for (int c = 0; c < 4; c++) put_e(cpl, fin[c]);
    } else {
      for (int t = 0; t < T; t++) {
        put_e(cpl, ch[2 * t].p);
        put_e(cpl, ch[2 * t].q);
        put_e(cpl, ch[2 * t + 1].p);
        put_e(cpl, ch[2 * t + 1].q);
      }
    }
    if (selfcheck && stacked) {
      ext3 e = e3_one();
      for (size_t k = 0; k < r.size(); k++) e = e3_mul(e, eq1(z[k], r[k]));
      const ext3 g = e3_add(e3_add(e3_mul(fin[0], fin[3]), e3_mul(fin[2], fin[1])), e3_mul(lam, e3_mul(fin[1], fin[3])));
      if (!e3_eq(e3_mul(e, g), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL children layer=%d\n", j);
        return 6;
      }
    } else if (selfcheck) {
      ext3 g = e3_zero();
      for (int t = 0; t < T; t++) {
        const Node &a = ch[2 * t], &b = ch[2 * t + 1];
        ext3 num = e3_add(e3_mul(a.p, b.q), e3_mul(b.p, a.q));
        g = e3_add(g, e3_add(e3_mul(eta[2 * t], num), e3_mul(eta[2 * t + 1], e3_mul(a.q, b.q))));
      }
      ext3 e = e3_one();
      for (int k = 0; k < j; k++) e = e3_mul(e, eq1(z[k], r[k]));
      if (!e3_eq(e3_mul(e, g), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL children layer=%d\n", j);
        return 6;
      }
    }
    tx.absorb(TG_CHILDREN, cpl);
    ext3 xi = tx.challenge(TG_LAYER);
    if (stacked) {
      Ps = lin(fin[0], fin[2], xi);
      Qs = lin(fin[1], fin[3], xi);
    } else {
      for (int t = 0; t < T; t++) {
        P[t] = lin(ch[2 * t].p, ch[2 * t + 1].p, xi);
        Q[t] = lin(ch[2 * t].q, ch[2 * t + 1].q, xi);
      }
    }
    std::vector<ext3> nz;
    nz.push_back(xi);
    nz.insert(nz.end(), r.begin(), r.end());
    z.swap(nz);
    std::vector<void*> to_rel;
    to_rel.reserve(lay_bufs.size() + 1);
    for (Node* pb : lay_bufs) to_rel.push_back(pb);
    lay_bufs.clear();
    tabb = tab2b = altb = nullptr;
    altcap = 0;
    if (stored && lvlb[L]) {
      to_rel.push_back(lvlb[L]);
      lvlb[L] = nullptr;
    }
    own.rel_begin(to_rel);
  }
  own.rel_finish();
  if (stacked) {
    // ft/unstack: per tree the 1 leaf value at zeta_leaf the verifier cannot
    // compute: q~ for R, W (public p), p~ for Y, T (public q).
    const int lb = n / 2;
    const size_t H = (size_t)1 << (n - lb);
    const std::vector<ext3> ehi = eq_table(z.data() + lb, n - lb, e3_one());
    ext3* d_elo;
    if (eqdev) {
      d_elo = (ext3*)own.alloc(((size_t)1 << lb) * sizeof(ext3), true);
      eq_dev(z.data(), lb, e3_one(), d_elo);
    } else {
      d_elo = up(eq_table(z.data(), lb, e3_one()));
    }
    const size_t tree_bytes = H * sizeof(ext3);
    const size_t cap_bytes = (size_t)512 << 10;
    int chunk_T = (tree_bytes <= cap_bytes) ? (int)(cap_bytes / tree_bytes) : 1;
    if (chunk_T > 64) chunk_T = 64;
    if (chunk_T > T) chunk_T = T;
    if (chunk_T < 1) chunk_T = 1;
    ext3* d_o = (ext3*)own.alloc((size_t)chunk_T * tree_bytes, false);
    std::vector<ext3> ho((size_t)chunk_T * H);
    auto launch_mle_chunk = [&](int t0, int cnt) {
      const uint64_t* h_cols[FT_MAX_BATCH_COLS];
      for (int off = 0; off < cnt; ) {
        const bool ext = (hd[t0 + off].kind == K_Y);
        int rcnt = 0;
        while (off + rcnt < cnt && rcnt < FT_MAX_BATCH_COLS &&
               (hd[t0 + off + rcnt].kind == K_Y) == ext) {
          const int t = t0 + off + rcnt;
          h_cols[rcnt] = ext ? (const uint64_t*)hd[t].ycol : hd[t].col;
          rcnt++;
        }
        h2d_cols_async(h_cols, rcnt);
        ext3* dst = d_o + (size_t)off * H;
        if (ext) k_mle<true><<<dim3((unsigned)H, (unsigned)rcnt), FT_TPB>>>(nullptr, d_elo, lb, dst);
        else k_mle<false><<<dim3((unsigned)H, (unsigned)rcnt), FT_TPB>>>(nullptr, d_elo, lb, dst);
        off += rcnt;
      }
      CKE(cudaGetLastError());
    };
    Bytes pl;
    int t0 = 0;
    int cnt = (T - t0 < chunk_T) ? (T - t0) : chunk_T;
    if (cnt > 0) launch_mle_chunk(t0, cnt);
    while (t0 < T) {
      d2h_sync(ho.data(), d_o, (size_t)cnt * tree_bytes);
      const int nxt_t0 = t0 + cnt;
      const int nxt_cnt = (T - nxt_t0 < chunk_T) ? (T - nxt_t0) : chunk_T;
      if (nxt_cnt > 0) launch_mle_chunk(nxt_t0, nxt_cnt);
      for (int k = 0; k < cnt; k++) {
        const int t = t0 + k;
        const ext3* row = ho.data() + (size_t)k * H;
        ext3 m = e3_zero();
        for (size_t h = 0; h < H; h++) m = e3_add(m, e3_mul(ehi[h], row[h]));
        put_e(pl, (hd[t].kind == K_R || hd[t].kind == K_W) ? e3_sub(hd[t].c, m) : m);
      }
      t0 = nxt_t0;
      cnt = nxt_cnt;
    }
    ft_pin_wipe(ho.data(), ho.size() * sizeof(ext3));
    tx.absorb(TG_UNSTACK, pl);
  }
  CKE(cudaStreamSynchronize(cudaStreamPerThread));
  st->ft_alloc_peak_B = g_mem.peak;
  st->aux_B = g_mem.in_live;
  st->used_peak_B = g_mem.peak_used;
  st->dev_total_B = g_mem.total;
  return 0;
}

}  // namespace e1ft

extern "C" int32_t zkml_e1ft_prove(int32_t n, int32_t T, const zkml_e1ft_tree* trees,
                                   const zkml_e1ft_tx* tx, int32_t ls, int32_t flags, void* stream,
                                   zkml_e1ft_stats* st) {
  if (!trees || !tx || !tx->absorb || !tx->challenge || !st) return 2;
  memset(st, 0, sizeof(*st));
  st->ls = ls;
  st->bad_tree = -1;
  // Owned's destructor has scrubbed and freed (or held) every block here.
  try {
    return e1ft::run(n, T, trees, tx, ls, flags, (cudaStream_t)stream, st);
  } catch (const e1ft::Fail& f) {
    (void)cudaGetLastError();
    return f.rc;
  } catch (const e1ft::FtDie& f) {
    (void)cudaGetLastError();
    return f.rc;
  } catch (...) {
    (void)cudaGetLastError();
    return 6;
  }
}

#include "ft_ragged.cu"
