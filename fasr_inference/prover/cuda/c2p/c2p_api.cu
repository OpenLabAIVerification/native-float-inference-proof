// C2' GPU prover, C ABI for the Rust wrapper (src/c2p_gpu.rs). Return codes:
// 0 ok, 1 refused input (message in c2p_gpu_last_error), 2 device fault.
// The seed never leaves the device; the host copy is zeroed on upload. No
// call ends the process. 1 host thread at a time (lazy globals, knobs).
// C2P_TEST_SEED (cargo feature c2p_test_seed, test builds only) adds the
// given-seed and device-upload test entries.
#include <stdexcept>
#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#define C2P_LIB 1
#define C2P_CK_FAIL(msg) throw std::runtime_error(msg)
#include "c2p_driver.cuh"
#include "c2p_msc.cuh"
#include <atomic>

// Every device-to-host copy of this file goes through D2H (test builds count them).
#ifdef C2P_TEST_SEED
static std::atomic<uint64_t> g_d2h_count{0};
static thread_local uint64_t g_d2h_count_thread = 0;
#define D2H(dst, src, bytes) (g_d2h_count.fetch_add(1), g_d2h_count_thread++, cudaMemcpy((dst), (src), (bytes), cudaMemcpyDeviceToHost))
#else
#define D2H(dst, src, bytes) cudaMemcpy((dst), (src), (bytes), cudaMemcpyDeviceToHost)
#endif
#include "c2p_ftsc.cuh"

namespace {
thread_local std::string g_err;

// A scrub whose cudaMemset failed since the last report (also in a drop
// between calls): the call is refused (2).
unsigned long long g_scrub_reported = 0;
bool scrub_failed() {
  if (g_scrub_fail == g_scrub_reported) return false;
  g_err = "device: scrub failed: cudaMemset error " + std::to_string(g_scrub_fail_err) + " on " +
          std::to_string(g_scrub_fail - g_scrub_reported) + " secret buffer(s) freed unzeroed";
  g_scrub_reported = g_scrub_fail;
  return true;
}

template <class F>
int guard(F f, bool drain_cache = false) {
  int r = 0;
  try {
    f();
  } catch (const c2pd::Fail& e) {
    g_err = e.what();
    r = 1;
  } catch (const std::exception& e) {
    g_err = std::string("device: ") + e.what();
    r = 2;
  } catch (...) {
    g_err = "device: unknown fault";
    r = 2;
  }
  // G-1/G-2: keep c2p_pin_drain() explicit on every exit; drain dcache on error, scrub fault, or open exit.
  c2pd::c2p_pin_drain();
  const bool sf = scrub_failed();
  if (drain_cache || r != 0 || sf || !c2pd::dcache_retain_on()) c2pd::dcache_drain();
  else c2pd::dcache_trim_retain();
  return sf ? 2 : r;
}
// An explicit leaf domain: 0 is not a domain (the Rust side passes the legacy base domain).
void need_domain(uint32_t d) {
  if (!d) throw c2pd::Fail("tree domain: explicit value required");
}
// F-2 (S-K C6): the model key k_R seeds the base commit of oracle 5 only. The MSC, scalar and slot
// entries below take a per-proof seed: a model seed there is refused by name (host code only).
void need_fresh_seed(const c2pd::Seed* sd) {
  if (sd->model) throw c2pd::Fail("model seed: oracle 5 only");
}

// Non-throwing device u64 pointer guard for explicit-stream zero-alloc C entries.
int check_dev_u64(const void* ptr, const char* fn, const char* name) {
  if (!ptr) {
    g_err = std::string(fn) + ": null " + name;
    return 1;
  }
  if (((uintptr_t)ptr & 7u) != 0) {
    g_err = std::string(fn) + ": misaligned " + name;
    return 1;
  }
  cudaPointerAttributes at{};
  const cudaError_t ae = cudaPointerGetAttributes(&at, ptr);
  if (ae != cudaSuccess) {
    (void)cudaGetLastError();
    g_err = std::string(fn) + ": " + name + " pointer check: " + cudaGetErrorString(ae);
    return (ae == cudaErrorInvalidValue) ? 1 : 5;
  }
  if (at.type != cudaMemoryTypeDevice) {
    g_err = std::string(fn) + ": " + name + " is not device memory";
    return 1;
  }
  return 0;
}
}  // namespace

extern "C" {

struct C2pClaimC {
  uint32_t x, log_size;
  uint64_t offset;
  const uint64_t* point;  // npoint GF(p^3) values = 3 npoint canonical words
  uint64_t npoint;        // must equal log_size (checked before any read)
  uint64_t value[3];
};

// A linear-claim term (O_end, spec 11.6 (b)); x: commitment index.
struct C2pLinTermC {
  uint32_t x, log_size;
  uint64_t offset;
  const uint64_t* point;  // npoint GF(p^3) values
  uint64_t npoint;        // must equal log_size
  uint64_t coef[3];
};

struct C2pLinClaimC {
  const C2pLinTermC* terms;
  uint64_t nterms;
  uint64_t value[3];
};

struct C2pParamsC {
  uint32_t rate0, rate_tail, fold, final_log, sec_bits, ood, t0, t_tail;
  uint32_t keep_dup_leaves;  // 0 or 1: F-3 (LEN-1) 1 leaf record per FS draw (exact 0xF6)
};

const char* c2p_gpu_last_error() { return g_err.c_str(); }

int c2p_gpu_seed_os(void** out) {
  return guard([&] { *out = new c2pd::Seed(); });
}

#ifdef C2P_LEAK_SEED
// LEAK gate only (feature leak_gate_seed): the host derives the seed.
int c2p_gpu_seed_leak_gate(uint8_t* bytes32, void** out) {
  return guard([&] { *out = new c2pd::Seed(bytes32); });
}
#endif

#ifdef C2P_TEST_SEED
// Test and KAT use only: the caller's 32 bytes are zeroed after upload.
int c2p_gpu_seed_bytes(uint8_t* bytes32, void** out) {
  return guard([&] { *out = new c2pd::Seed(bytes32); });
}
#endif

int c2p_gpu_seed_from_bytes(uint8_t* bytes32, void** out) {
  const int rc = guard([&] {
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++) acc |= bytes32[i];
    if (!acc) throw c2pd::Fail("model key: all zero");
    *out = new c2pd::Seed(c2pd::Seed::ModelKey{}, bytes32);
  });
  c2p::secure_zero(bytes32, 32);  // a refusal before the upload leaves no copy of k_R here
  return rc;
}

// Checked wipe: 0 ok, 1 a device call failed, 2 the read-back was not zero.
// The seed is freed in every case.
int c2p_gpu_seed_wipe(void* s) {
  auto* p = static_cast<c2pd::Seed*>(s);
  int rc = p->s.wipe_checked();
  delete p;
  c2pd::dcache_drain();
  if (rc) g_err = "seed scrub failed";
  return rc;
}

// MSC mask values of instance `inst`, k rounds: out_host[9 j + 3 e + t]. The device
// buffer is scrubbed; the caller zeroes out_host after use (secret).
int c2p_gpu_msc_masks(const void* seed, uint32_t inst, uint32_t k, uint64_t* out_host) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    const size_t n = 9 * (size_t)k;
    uint64_t* d = nullptr;
    CK(cudaMalloc(&d, n * 8));
    c2p::k_msc_masks<<<(unsigned)((n + 255) / 256), 256>>>(d, sd->s.get(), inst, k);
    CK(cudaGetLastError());
    CK(D2H(out_host, d, n * 8));
    scrub_free(d, n * 8);
  });
}

// MSC mask values value(space, inst, c0 + u), u < n (d0 D7 flat counter). Same scrub and
// secret rule as c2p_gpu_msc_masks; the caller zeroes out_host after use.
int c2p_gpu_msc_masks_in(const void* seed, uint32_t space, uint32_t inst, uint64_t c0, uint64_t n,
                         uint64_t* out_host) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    if (n == 0) return;
    uint64_t* d = nullptr;
    CK(cudaMalloc(&d, n * 8));
    c2p::k_msc_masks_c<<<(unsigned)((n + 255) / 256), 256>>>(d, sd->s.get(), space, inst, c0, n);
    CK(cudaGetLastError());
    CK(D2H(out_host, d, n * 8));
    scrub_free(d, n * 8);
  });
}

// MSC-SJE-MASK-WORDS-HOST device form (C1b-2): the words value(space, inst, c0 + u), u < n, stay
// on the device (no D2H). *out is a device pointer the caller frees with c2p_gpu_secdev_free
// (zero fill, then free). SECRET: never copy it to the host outside a test entry.
int c2p_gpu_msc_masks_dev(const void* seed, uint32_t space, uint32_t inst, uint64_t c0, uint64_t n,
                          uint64_t** out) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    *out = nullptr;
    if (n == 0) throw c2pd::Fail("msc masks dev: 0 words");
    uint64_t* d = nullptr;
    CK(cudaMalloc(&d, n * 8));
    c2p::k_msc_masks_c<<<(unsigned)((n + 255) / 256), 256>>>(d, sd->s.get(), space, inst, c0, n);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
      scrub_free(d, n * 8);
      CK(e);
    }
    *out = d;
  });
}

// Zero fill and free of a secret device buffer of n words (c2p_gpu_msc_masks_dev).
void c2p_gpu_secdev_free(uint64_t* p, uint64_t n) { scrub_free(p, n * 8); }

// C1a host form PORT-HOME-SCALAR-HOSTFORM (removal C1b): scal.v1 groups q0 .. q0 + nq - 1 of
// `space` as 4 words each (cell 3 = 0) to the host through D2H. SECRET: the caller zeroes out_host.
int c2p_gpu_scal_words(const void* seed, uint32_t space, uint32_t q0, uint32_t nq, uint64_t* out_host) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    if (nq == 0) return;
    const uint64_t cells = 4ull * ((uint64_t)q0 + nq);
    uint64_t* d = nullptr;
    CK(cudaMalloc(&d, cells * 8));
    // every exit below scrubs and frees d: no secret word stays on the device after an error
    cudaError_t e = cudaMemset(d, 0, cells * 8);
    if (e == cudaSuccess) {
      const char tg[16] = {'f', 'a', 's', 'r', '.', 'z', 'f', '.', 's', 'c', 'a', 'l', '.', 'v', '1', 0};
      uint32_t w[4];
      memcpy(w, tg, 16);
      const uint64_t n = 4ull * nq;
      c2p::k_scal_scatter<<<(unsigned)((n + 255) / 256), 256>>>(d, sd->s.get(), w[0], w[1], w[2], w[3], space, q0, nq, 0);
      e = cudaGetLastError();
      if (e == cudaSuccess) e = D2H(out_host, d + 4ull * q0, n * 8);
    }
    scrub_free(d, cells * 8);
    CK(e);
  });
}

// SECRET: dst[u] = mask word (space, inst, c0 + u), u < n. Reuses existing k_msc_masks_c on `stream`.
// Zero allocation, zero free, zero memset of dst, zero D2H, zero host sync, zero new kernels.
// Return codes: 0 ok, 1 bad shape, 3 dst_words < n, 4 cudaStreamPerThread, 5 CUDA error.
int c2p_gpu_msc_masks_on(const void* seed, uint32_t space, uint32_t inst, uint64_t c0, uint64_t n, uint64_t* dst,
                         uint64_t dst_words, void* stream) {
  if (scrub_failed()) return 5;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (s == cudaStreamPerThread) {
    g_err = "c2p_gpu_msc_masks_on: cudaStreamPerThread refused";
    return 4;
  }
  if (!seed || !dst || n == 0) {
    g_err = "c2p_gpu_msc_masks_on: null pointer or n == 0";
    return 1;
  }
  const auto* sd = static_cast<const c2pd::Seed*>(seed);
  if (sd->model) {
    g_err = "c2p_gpu_msc_masks_on: model key is oracle 5 only";
    return 1;
  }
  if (c0 > UINT64_MAX - n || n > UINT64_MAX / 8ull) {
    g_err = "c2p_gpu_msc_masks_on: counter or byte size overflow";
    return 1;
  }
  if (dst_words < n) {
    g_err = "c2p_gpu_msc_masks_on: dst_words < n";
    return 3;
  }
  if (int prc = check_dev_u64(dst, "c2p_gpu_msc_masks_on", "dst")) return prc;
  if (s != nullptr && s != cudaStreamLegacy) {
    try {
      c2pd::dbuf_assert_not(dst, (size_t)(n * 8ull), "c2p_gpu_msc_masks_on dst");
    } catch (const c2pd::Fail& e) {
      g_err = e.what();
      return 1;
    }
  }
  const uint64_t grid = (n - 1ull) / 256ull + 1ull;
  if (grid > 0xFFFFFFFFull) {
    g_err = "c2p_gpu_msc_masks_on: grid overflow";
    return 1;
  }
  c2p::k_msc_masks_c<<<(unsigned)grid, 256, 0, s>>>(dst, sd->s.get(), space, inst, c0, n);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    g_err = std::string("c2p_gpu_msc_masks_on launch: ") + cudaGetErrorString(e);
    return 5;
  }
  return 0;
}

int c2p_gpu_scal_pack_on(const void* seed, uint32_t space, uint32_t n, const uint32_t* qs, uint64_t* tmp,
                         uint64_t tmp_words, uint64_t* dst, uint64_t dst_words, void* stream) {
  if (scrub_failed()) return 5;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (s == cudaStreamPerThread) {
    g_err = "c2p_gpu_scal_pack_on: cudaStreamPerThread refused";
    return 4;
  }
  if (!seed || !qs || !tmp || !dst || n == 0) {
    g_err = "c2p_gpu_scal_pack_on: null pointer or n == 0";
    return 1;
  }
  const auto* sd = static_cast<const c2pd::Seed*>(seed);
  if (sd->model) {
    g_err = "c2p_gpu_scal_pack_on: model key is oracle 5 only";
    return 1;
  }
  uint32_t qmin = qs[0], qmax = qs[0];
  for (uint32_t i = 1; i < n; i++) {
    if (qs[i] < qmin) qmin = qs[i];
    if (qs[i] > qmax) qmax = qs[i];
  }
  const uint64_t need_tmp = 4ull * ((uint64_t)qmax + 1ull);
  const uint64_t need_dst = 3ull * (uint64_t)n;
  if (tmp_words < need_tmp) {
    g_err = "c2p_gpu_scal_pack_on: tmp_words < 4*(qmax+1)";
    return 2;
  }
  if (dst_words < need_dst) {
    g_err = "c2p_gpu_scal_pack_on: dst_words < 3*n";
    return 3;
  }
  const uint64_t nq64 = (uint64_t)qmax - (uint64_t)qmin + 1ull;
  if (nq64 > 0xFFFFFFFFull) {
    g_err = "c2p_gpu_scal_pack_on: q span overflow";
    return 1;
  }
  if (int prc = check_dev_u64(tmp, "c2p_gpu_scal_pack_on", "tmp")) return prc;
  if (int prc = check_dev_u64(dst, "c2p_gpu_scal_pack_on", "dst")) return prc;
  const uintptr_t t0 = reinterpret_cast<uintptr_t>(tmp);
  const uintptr_t t1 = t0 + (uintptr_t)(need_tmp * 8ull);
  const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t d1 = d0 + (uintptr_t)(need_dst * 8ull);
  if (t1 < t0 || d1 < d0 || (t0 < d1 && d0 < t1)) {
    g_err = "c2p_gpu_scal_pack_on: tmp and dst overlap";
    return 1;
  }
  if (s != nullptr && s != cudaStreamLegacy) {
    try {
      c2pd::dbuf_assert_not(tmp, (size_t)(need_tmp * 8ull), "c2p_gpu_scal_pack_on tmp");
      c2pd::dbuf_assert_not(dst, (size_t)(need_dst * 8ull), "c2p_gpu_scal_pack_on dst");
    } catch (const c2pd::Fail& e) {
      g_err = e.what();
      return 1;
    }
  }
  const char tg[16] = {'f', 'a', 's', 'r', '.', 'z', 'f', '.', 's', 'c', 'a', 'l', '.', 'v', '1', 0};
  uint32_t w[4];
  memcpy(w, tg, 16);
  const uint64_t nthreads = 4ull * nq64;
  const uint64_t grid = (nthreads - 1ull) / 256ull + 1ull;
  if (grid > 0xFFFFFFFFull) {
    g_err = "c2p_gpu_scal_pack_on: grid overflow";
    return 1;
  }
  c2p::k_scal_scatter<<<(unsigned)grid, 256, 0, s>>>(
      tmp, sd->s.get(), w[0], w[1], w[2], w[3], space, qmin, (uint32_t)nq64, 0u);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    g_err = std::string("c2p_gpu_scal_pack_on launch: ") + cudaGetErrorString(e);
    return 5;
  }
  for (uint32_t i = 0; i < n; i++) {
    e = cudaMemcpyAsync(dst + 3ull * i, tmp + 4ull * (uint64_t)qs[i], 24, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) {
      g_err = std::string("c2p_gpu_scal_pack_on copy: ") + cudaGetErrorString(e);
      return 5;
    }
  }
  return 0;
}

// Device mask slot (d0 D17): `cells` u64 cells, zero at birth, scrubbed at free. The masks are
// written here by kernel from the seed; no host copy of a mask word exists.
// A borrowed slot (a window of the main cells) is never freed, zeroed at birth or scrubbed here.
struct MscSlot {
  DevBuf b;
  uint64_t* p;
  uint64_t cells;
  explicit MscSlot(uint64_t n) : b(n * 8), p(static_cast<uint64_t*>(b.p)), cells(n) { CK(cudaMemset(b.p, 0, n * 8)); }
  MscSlot(uint64_t* ptr, uint64_t n) : p(ptr), cells(n) {}
};

int c2p_gpu_slot_borrow(uint64_t* ptr, uint64_t cells, void** out) {
  return guard([&] {
    cudaPointerAttributes at;
    CK(cudaPointerGetAttributes(&at, ptr));
    if (at.type != cudaMemoryTypeDevice || ((uintptr_t)ptr & 7)) throw std::runtime_error("slot borrow: not an aligned device pointer");
    *out = new MscSlot(ptr, cells);
  });
}

int c2p_gpu_slot_new(uint64_t cells, void** out) {
  return guard([&] { *out = new MscSlot(cells); });
}

// Unit `inst` of space `space`: n_rounds rounds with degrees deg[] and block offsets base[] (cells
// inside the slot). Refused: a degree off 2..7, a block past the slot.
int c2p_gpu_slot_msc_scatter(const void* seed, void* slot, uint32_t space, uint32_t inst, uint32_t n_rounds,
                             const uint32_t* deg, const uint32_t* base) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    auto* sl = static_cast<MscSlot*>(slot);
    if (n_rounds == 0) return;
    std::vector<uint32_t> tab(3 * (size_t)n_rounds);
    uint64_t acc = 0;
    for (uint32_t j = 0; j < n_rounds; j++) {
      if (deg[j] < 2 || deg[j] > 7) throw std::runtime_error("slot scatter: degree off the table");
      if ((uint64_t)base[j] + (deg[j] <= 3 ? 16 : 32) > sl->cells) throw std::runtime_error("slot scatter: block past the slot");
      tab[j] = deg[j];
      tab[n_rounds + j] = base[j];
      tab[2 * n_rounds + j] = (uint32_t)acc;
      acc += 3 * (uint64_t)(deg[j] + 1);
    }
    // Stream-ordered pool buffer for the shape table: no device sync (public data only).
    void* t = nullptr;
    CK(cudaMallocAsync(&t, tab.size() * 4, 0));
    CK(cudaMemcpyAsync(t, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, 0));
    c2p::k_msc_scatter<<<(unsigned)((acc + 255) / 256), 256>>>(sl->p, sd->s.get(), space, inst,
                                                              static_cast<const uint32_t*>(t), n_rounds, acc);
    CK(cudaGetLastError());
    CK(cudaFreeAsync(t, 0));
  });
}

// FT blinding cells c, d of stack `f` with 2^k entries into the frame at `frame` (R-C), by kernel
// from the seed: label kind fasr.zf.ftbl.v1 (d0 D6). Refused: k over 20, a frame past the slot.
int c2p_gpu_slot_ftbl_scatter(const void* seed, void* slot, uint32_t space, uint32_t f, uint32_t k, uint32_t frame) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    auto* sl = static_cast<MscSlot*>(slot);
    if (k > 20) throw std::runtime_error("ftbl scatter: stack over 2^20 entries");
    if ((uint64_t)frame + (8ull << k) > sl->cells) throw std::runtime_error("ftbl scatter: frame past the slot");
    // "fasr.zf.ftbl.v1\0" as LE words
    const char tg[16] = {'f', 'a', 's', 'r', '.', 'z', 'f', '.', 'f', 't', 'b', 'l', '.', 'v', '1', 0};
    uint32_t w[4];
    memcpy(w, tg, 16);
    const uint64_t n = 6ull << k;
    c2p::k_ftbl_scatter<<<(unsigned)((n + 255) / 256), 256>>>(sl->p, sd->s.get(), w[0], w[1], w[2], w[3],
                                                              space, f, k, frame);
    CK(cudaGetLastError());
  });
}

// Scalar masks of the home opening (d0 v7 D6 fasr.zf.scal.v1, D8, D14, D17 R-S): groups q0 ..
// q0 + nq - 1 at slot offset base + 4 q, cells 0..2 from the seed, cell 3 = 0. Refused: a group
// past the slot, an index that does not fit the u32 label field. nq = 0 writes nothing.
int c2p_gpu_slot_scal_scatter(const void* seed, void* slot, uint32_t space, uint32_t q0, uint32_t nq, uint32_t base) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    auto* sl = static_cast<MscSlot*>(slot);
    if ((uint64_t)base + 4ull * ((uint64_t)q0 + nq) > sl->cells) throw std::runtime_error("scal scatter: group past the slot");
    if (nq == 0) return;
    // "fasr.zf.scal.v1\0" as LE words
    const char tg[16] = {'f', 'a', 's', 'r', '.', 'z', 'f', '.', 's', 'c', 'a', 'l', '.', 'v', '1', 0};
    uint32_t w[4];
    memcpy(w, tg, 16);
    const uint64_t n = 4ull * nq;
    c2p::k_scal_scatter<<<(unsigned)((n + 255) / 256), 256>>>(sl->p, sd->s.get(), w[0], w[1], w[2], w[3], space, q0, nq,
                                                              base);
    CK(cudaGetLastError());
  });
}

int c2p_gpu_slot_scal_masked_final(const void* slot, uint32_t base, uint32_t q0, uint32_t nq, const uint64_t* v,
                                   const uint64_t* r_t, uint64_t* a) {
  return guard([&] {
    const auto* sl = static_cast<const MscSlot*>(slot);
    if ((uint64_t)base + 4ull * ((uint64_t)q0 + nq) > sl->cells) throw std::runtime_error("masked final: group past the slot");
    if (nq == 0) return;
    for (const void* ptr : {(const void*)v, (const void*)r_t, (const void*)a}) {
      cudaPointerAttributes at;
      CK(cudaPointerGetAttributes(&at, ptr));
      if (at.type != cudaMemoryTypeDevice || ((uintptr_t)ptr & 7)) throw std::runtime_error("masked final: not an aligned device pointer");
    }
    c2p::k_scal_masked_final<<<(unsigned)(((uint64_t)nq + 255) / 256), 256>>>(sl->p, base, q0, nq, v, r_t, a);
    CK(cudaGetLastError());
  });
}

// FT child scalars of stack `f` (n_lev levels, the first n_rag ragged) into the groups at `frame`
// (R-F: frame = R-F start + 16 V_f), by kernel from the seed: label kind fasr.zf.ftsc.v1 (d0 D6).
// Refused: n_rag over n_lev, n_lev over 2048, a frame past the slot.
int c2p_gpu_slot_ftsc_scatter(const void* seed, void* slot, uint32_t space, uint32_t f, uint32_t frame,
                              uint32_t n_lev, uint32_t n_rag) {
  return guard([&] {
    const auto* sd = static_cast<const c2pd::Seed*>(seed);
    need_fresh_seed(sd);
    auto* sl = static_cast<MscSlot*>(slot);
    if (n_rag > n_lev) throw c2pd::Fail("ftsc scatter: more ragged levels than levels");
    if (n_lev > 2048) throw c2pd::Fail("ftsc scatter: over 2048 levels");
    if ((uint64_t)frame + 16ull * n_lev > sl->cells) throw c2pd::Fail("ftsc scatter: frame past the slot");
    if (n_lev == 0) return;
    // "fasr.zf.ftsc.v1\0" as LE words
    const char tg[16] = {'f', 'a', 's', 'r', '.', 'z', 'f', '.', 'f', 't', 's', 'c', '.', 'v', '1', 0};
    uint32_t w[4];
    memcpy(w, tg, 16);
    const uint64_t n = 12ull * n_lev;
    c2p::k_ftsc_scatter<<<(unsigned)((n + 255) / 256), 256>>>(sl->p, sd->s.get(), w[0], w[1], w[2], w[3],
                                                              space, f, frame, n_lev, n_rag);
    CK(cudaGetLastError());
  });
}

// Zero the slot on the device (after the commitment).
int c2p_gpu_slot_zero(void* slot) {
  return guard([&] {
    auto* sl = static_cast<MscSlot*>(slot);
    CK(cudaMemsetAsync(sl->p, 0, sl->cells * 8, 0));
  });
}

#ifdef C2P_TEST_SEED
// Test read-back only (secret on the host): out_host of `cells` words.
int c2p_gpu_slot_write_for_test(void* slot, uint64_t off, const uint64_t* in_host, uint64_t n) {
  return guard([&] {
    auto* sl = static_cast<MscSlot*>(slot);
    if (off + n > sl->cells) throw std::runtime_error("slot write: past the slot");
    CK(cudaMemcpy(sl->p + off, in_host, n * 8, cudaMemcpyHostToDevice));
  });
}

// Test only: copy n words of a secret device buffer to the host (the KAT reads it by value).
int c2p_gpu_secdev_read_for_test(const uint64_t* p, uint64_t n, uint64_t* out_host) {
  return guard([&] { CK(D2H(out_host, p, n * 8)); });
}
// Test only: xor x into word idx of a device buffer (the mask-flip control of the Dev-vs-Host gate).
__global__ void k_xor_word(uint64_t* p, uint64_t idx, uint64_t x) { p[idx] ^= x; }
int c2p_gpu_secdev_xor_word_for_test(uint64_t* p, uint64_t n, uint64_t idx, uint64_t x) {
  return guard([&] {
    if (idx >= n) throw std::runtime_error("xor word: past the buffer");
    k_xor_word<<<1, 1>>>(p, idx, x);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
  });
}
// Test only: 1 if any word of a device buffer is nonzero; only the flag leaves the device.
int c2p_gpu_secdev_nz_for_test(const uint64_t* p, uint64_t n, uint64_t* out_count) {
  return guard([&] {
    *out_count = 0;
    if (n == 0) return;
    unsigned* flag = nullptr;
    CK(cudaMalloc(&flag, sizeof(unsigned)));
    CK(cudaMemset(flag, 0, sizeof(unsigned)));
    k_any_nonzero<<<(unsigned)std::min<uint64_t>(4096, (n + 255) / 256), 256>>>(p, (size_t)n, flag);
    unsigned h = 0;
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(&h, flag, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(flag);
    CK(e);
    *out_count = h;
  });
}

int c2p_gpu_slot_read_for_test(void* slot, uint64_t* out_host) {
  return guard([&] {
    auto* sl = static_cast<MscSlot*>(slot);
    CK(D2H(out_host, sl->p, sl->cells * 8));
  });
}
// Test only: device-to-host copies made through this file so far.
uint64_t c2p_gpu_d2h_count() { return g_d2h_count.load(); }
// Test only: device-to-host copies made by the calling thread.
uint64_t c2p_gpu_d2h_count_thread() { return g_d2h_count_thread; }
// Test only: the device pointer of the slot (to place a borrowed window).
uint64_t* c2p_gpu_slot_dev_ptr(void* slot) { return static_cast<MscSlot*>(slot)->p; }
#endif

void c2p_gpu_slot_free(void* slot) { delete static_cast<MscSlot*>(slot); }

void c2p_gpu_seed_free(void* s) {
  delete static_cast<c2pd::Seed*>(s);
  c2pd::dcache_drain();
}

// zk_e: mode 7 (H1-K3E: 512 pads per row); needs zk.
int c2p_gpu_commit(const void* seed, const uint64_t* cells, uint32_t log_n, uint32_t log_m, uint32_t layer,
                   uint32_t oracle, uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e, uint32_t rate0,
                   uint8_t root[32], void** out) {
  return guard([&] {
    need_domain(tree_domain);
    auto* g = c2pd::commit_cells_any(static_cast<const c2pd::Seed*>(seed), cells, false, log_n, log_m, layer, oracle,
                                     salted != 0, zk != 0, zk_e != 0, rate0, nullptr, nullptr, tree_domain);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

// As c2p_gpu_commit, with the cells in device memory (read only, cell order).
int c2p_gpu_commit_dev(const void* seed, const uint64_t* dcells, uint32_t log_n, uint32_t log_m, uint32_t layer,
                       uint32_t oracle, uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e,
                       uint32_t rate0, uint8_t root[32], void** out) {
  return guard([&] {
    need_domain(tree_domain);
    auto* g = c2pd::commit_cells_any(static_cast<const c2pd::Seed*>(seed), dcells, true, log_n, log_m, layer, oracle,
                                     salted != 0, zk != 0, zk_e != 0, rate0, nullptr, nullptr, tree_domain);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

// As c2p_gpu_commit, with the cells given as nslots host slices of arkworks
// Montgomery words (slice j to cells off[j]..off[j] + len[j]; sorted, no
// overlap; other cells 0): staged through pinned chunks, no cell array on
// the host or the device. Root and commitment equal the canonical-cell commit.
int c2p_gpu_commit_slots(const void* seed, uint64_t nslots, const uint64_t* const* ptr, const uint64_t* off,
                         const uint64_t* len, uint32_t log_n, uint32_t log_m, uint32_t layer, uint32_t oracle,
                         uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e, uint32_t rate0,
                         uint8_t root[32], void** out) {
  return guard([&] {
    need_domain(tree_domain);
    c2pd::SlotSrc s{(size_t)nslots, ptr, off, len, true};
    auto* g = c2pd::commit_cells_any(static_cast<const c2pd::Seed*>(seed), nullptr, false, log_n, log_m, layer,
                                     oracle, salted != 0, zk != 0, zk_e != 0, rate0, &s, nullptr, tree_domain);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

// As c2p_gpu_commit_slots, with the slices in device memory of the current
// device (resident weights; mont: arkworks Montgomery words, else canonical).
// No staging: device-to-device copies into the transposed rows.
int c2p_gpu_commit_dev_slots(const void* seed, uint64_t nslots, const uint64_t* const* dptr, const uint64_t* off,
                             const uint64_t* len, uint32_t mont, uint32_t log_n, uint32_t log_m, uint32_t layer,
                             uint32_t oracle, uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e,
                             uint32_t rate0, uint8_t root[32], void** out) {
  return guard([&] {
    need_domain(tree_domain);
    c2pd::SlotSrc s{(size_t)nslots, dptr, off, len, mont != 0, true};
    auto* g = c2pd::commit_cells_any(static_cast<const c2pd::Seed*>(seed), nullptr, false, log_n, log_m, layer,
                                     oracle, salted != 0, zk != 0, zk_e != 0, rate0, &s, nullptr, tree_domain);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

// L6: free the rows of a commitment (scrubbed) and keep its tree levels and root, for the
// opening to restore them (no second commit). The rows digest is kept for the check.
int c2p_gpu_commit_drop_rows(void* h) {
  return guard([&] { c2pd::drop_rows(*static_cast<c2pd::GCommit*>(h)); });
}

// Restore the rows of a dropped commitment from the same cells (device, cell order): refused
// unless the rows equal the dropped ones (digest) and the shape and ids match.
int c2p_gpu_commit_restore_dev(void* h, const uint64_t* dcells, uint32_t log_n, uint32_t log_m, uint32_t layer,
                               uint32_t oracle, uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e,
                               uint32_t rate0) {
  return guard([&] {
    need_domain(tree_domain);
    auto* g = static_cast<c2pd::GCommit*>(h);
    c2pd::commit_cells_any(g->seed, dcells, true, log_n, log_m, layer, oracle, salted != 0, zk != 0, zk_e != 0, rate0,
                           nullptr, g, tree_domain);
  });
}

// As c2p_gpu_commit_restore_dev, from canonical host cells (as c2p_gpu_commit).
int c2p_gpu_commit_restore(void* h, const uint64_t* cells, uint32_t log_n, uint32_t log_m, uint32_t layer,
                           uint32_t oracle, uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e,
                           uint32_t rate0) {
  return guard([&] {
    need_domain(tree_domain);
    auto* g = static_cast<c2pd::GCommit*>(h);
    c2pd::commit_cells_any(g->seed, cells, false, log_n, log_m, layer, oracle, salted != 0, zk != 0, zk_e != 0, rate0,
                           nullptr, g, tree_domain);
  });
}

// As c2p_gpu_commit_restore_dev, from host slots (as c2p_gpu_commit_slots).
int c2p_gpu_commit_restore_slots(void* h, uint64_t nslots, const uint64_t* const* ptr, const uint64_t* off,
                                 const uint64_t* len, uint32_t log_n, uint32_t log_m, uint32_t layer, uint32_t oracle,
                                 uint32_t tree_domain, uint32_t salted, uint32_t zk, uint32_t zk_e, uint32_t rate0) {
  return guard([&] {
    need_domain(tree_domain);
    auto* g = static_cast<c2pd::GCommit*>(h);
    c2pd::SlotSrc s{(size_t)nslots, ptr, off, len, true};
    c2pd::commit_cells_any(g->seed, nullptr, false, log_n, log_m, layer, oracle, salted != 0, zk != 0, zk_e != 0,
                           rate0, &s, g, tree_domain);
  });
}

// Frees the pinned staging of c2p_gpu_commit_slots (wiped first) and drains dcache.
void c2p_gpu_staging_free() {
  c2pd::pin_ring_free();
  c2pd::dcache_drain();
}

// Wipes the pinned staging ring without unpinning (used at p_begin, G-10).
void c2p_gpu_staging_wipe() { c2pd::pin_ring_wipe(); }

// Explicit dcache + DevNtt + OpenScratch drain (G-2: called before trim_headroom and on unwind).
void c2p_gpu_dcache_drain() { c2pd::dcache_drain(); }

// Zero-state counters checked at ProofGuard drop and T-SEED aborts (G-3/G-10).
size_t c2p_gpu_dcache_bytes() { return c2pd::dcache_bytes(); }
size_t c2p_gpu_pin_ring_live() { return c2pd::pin_ring_live_bytes(); }

#ifdef C2P_TEST_SEED
// Test helpers for the device entry: a device copy of host words, and free.
int c2p_gpu_test_upload(const uint64_t* h, size_t n, uint64_t** d) {
  return guard([&] {
    CK(cudaMalloc(d, std::max<size_t>(1, n) * 8));
    CK(cudaMemcpy(*d, h, n * 8, cudaMemcpyHostToDevice));
  });
}
void c2p_gpu_test_free(uint64_t* d) { cudaFree(d); }
// Test helper for G-3/G-10 positive control: plant a retained dcache block or PinRing allocation.
int c2p_gpu_test_dcache_plant(size_t bytes) {
  const int prev = c2pd::g_dcache_retain_override;
  c2pd::g_dcache_retain_override = 1;
  const int rc = guard([&] {
    const size_t k = std::max<size_t>(1, (bytes + sizeof(c2p::ext3) - 1) / sizeof(c2p::ext3));
    c2pd::DBuf tmp(k, true);
  });
  c2pd::g_dcache_retain_override = prev;
  return rc;
}
int c2p_gpu_test_pin_ring_alloc(size_t bytes) {
  return guard([&] {
    std::lock_guard<std::mutex> l(c2pd::pin_mu());
    c2pd::pin_ring_ensure(bytes);
  });
}
#endif

int c2p_gpu_commit_zk_mask(const void* seed, uint32_t ell_max, uint32_t layer, uint32_t rate0, uint8_t root[32],
                           void** out) {
  return guard([&] {
    auto* g = c2pd::commit_zk_mask(static_cast<const c2pd::Seed*>(seed), ell_max, layer, rate0);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

// The H1-K3E mask (mode 7): shape (ell_max + 1, 1) in E cells.
int c2p_gpu_commit_zk_mask_e(const void* seed, uint32_t ell_max, uint32_t layer, uint32_t rate0, uint8_t root[32],
                             void** out) {
  return guard([&] {
    auto* g = c2pd::commit_zk_mask_e(static_cast<const c2pd::Seed*>(seed), ell_max, layer, rate0);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

void c2p_gpu_commit_free(void* h) {
  delete static_cast<c2pd::GCommit*>(h);
  c2pd::dcache_drain();
}

static std::vector<c2p::ext3> point_of(const uint64_t* pt, uint64_t n) {
  std::vector<c2p::ext3> v(n);
  for (uint64_t b = 0; b < n; b++) v[b] = c2p::ext3{pt[3 * b], pt[3 * b + 1], pt[3 * b + 2]};
  return v;
}

static std::vector<c2pd::Claim> to_claims(const C2pClaimC* claims, size_t nclaims) {
  std::vector<c2pd::Claim> cl(nclaims);
  for (size_t i = 0; i < nclaims; i++) {
    const C2pClaimC& c = claims[i];
    if (c.npoint != c.log_size || (c.npoint && !c.point)) throw c2pd::Fail("slot size or point length");
    cl[i] = c2pd::Claim{c.x, c.offset, c.log_size, point_of(c.point, c.npoint), c2p::ext3{c.value[0], c.value[1], c.value[2]}};
  }
  return cl;
}

static std::vector<c2pd::LinClaim> to_lin(const C2pLinClaimC* lin, size_t nlin) {
  std::vector<c2pd::LinClaim> lc(nlin);
  for (size_t i = 0; i < nlin; i++) {
    const C2pLinClaimC& c = lin[i];
    if (c.nterms && !c.terms) throw c2pd::Fail("linear claim terms");
    for (uint64_t j = 0; j < c.nterms; j++) {
      const C2pLinTermC& t = c.terms[j];
      if (t.npoint != t.log_size || (t.npoint && !t.point)) throw c2pd::Fail("slot size or point length");
      lc[i].terms.push_back(c2pd::LinTerm{t.x, t.offset, t.log_size, point_of(t.point, t.npoint),
                                          c2p::ext3{t.coef[0], t.coef[1], t.coef[2]}});
    }
    lc[i].value = c2p::ext3{c.value[0], c.value[1], c.value[2]};
  }
  return lc;
}

static std::vector<c2pd::GCommit*> to_coms(void* const* coms, size_t k) {
  std::vector<c2pd::GCommit*> v(k);
  for (size_t i = 0; i < k; i++) v[i] = static_cast<c2pd::GCommit*>(coms[i]);
  return v;
}

static c2pd::Params to_params(const C2pParamsC* pc) {
  if (pc->keep_dup_leaves > 1) throw c2pd::Fail("keep_dup_leaves is 0 or 1");
  return c2pd::Params{pc->rate0, pc->rate_tail, pc->fold, pc->final_log, pc->sec_bits, pc->ood, pc->t0, pc->t_tail,
                      pc->keep_dup_leaves};
}

static void bytes_out(const std::vector<uint8_t>& b, uint8_t** out, size_t* out_len) {
  *out_len = b.size();
  *out = static_cast<uint8_t*>(malloc(std::max<size_t>(1, b.size())));
  if (!*out) throw std::runtime_error("host alloc");
  memcpy(*out, b.data(), b.size());
}

// O_end (commitments at label field 0x00010000): singles, then nlin linear
// claims in T2 (u32 n_lin always present there). Layer openings: nlin = 0.
int c2p_gpu_open_lin(void* const* coms, size_t k, const C2pClaimC* claims, size_t nclaims, const C2pLinClaimC* lin,
                     size_t nlin, const C2pParamsC* pc, c2pd::C2pTr tr, uint8_t** out, size_t* out_len) {
  c2pd::dcache_drain();
  return guard([&] {
    bytes_out(c2pd::open(to_coms(coms, k), to_claims(claims, nclaims), to_params(pc), tr, to_lin(lin, nlin)), out,
              out_len);
  }, true);
}

// Deferred layer opening (spec v1.4.3 11.7 (d)): the prefix T1-T6 of 1
// layer on its chain; wire items 0-2 out; h kept (on the host if spill).
int c2p_gpu_prefix(void* const* coms, size_t k, const C2pClaimC* claims, size_t nclaims, const C2pParamsC* pc,
                   c2pd::C2pTr tr, uint32_t spill, void** out_prefix, uint8_t** wire, size_t* wire_len) {
  return guard([&] {
    std::unique_ptr<c2pd::DeferPrefix> d(new c2pd::DeferPrefix());
    c2pd::Chain ch{tr};
    c2pd::Phase ph;
    c2pd::prefix_open(to_coms(coms, k), to_claims(claims, nclaims), to_params(pc), ch, {}, d->pf, ph);
    d->pf.coms.clear();
    bytes_out(d->pf.wire, wire, wire_len);
    if (spill) c2pd::prefix_spill(*d);
    *out_prefix = d.release();
  });
}

// n_g = 1 from a prefix: T7-T11 on its own h (wire items 3-8).
int c2p_gpu_prefix_rest(void* prefix, void* const* coms, size_t k, c2pd::C2pTr tr, uint8_t** out, size_t* out_len) {
  c2pd::dcache_drain();
  return guard([&] {
    c2pd::Chain ch{tr};
    bytes_out(c2pd::prefix_rest(*static_cast<c2pd::DeferPrefix*>(prefix), ch, to_coms(coms, k)), out, out_len);
  }, true);
}

void c2p_gpu_prefix_free(void* prefix) {
  delete static_cast<c2pd::DeferPrefix*>(prefix);
  c2pd::dcache_drain();
}

// Group end of n prefixes (ascending l; l_b first) on the chain of l_b.
int c2p_gpu_group_end_begin(void* const* prefixes, size_t n, c2pd::C2pTr tr, void** out_ge) {
  return guard([&] {
    std::unique_ptr<c2pd::GroupEnd> g(new c2pd::GroupEnd());
    std::vector<const c2pd::DeferPrefix*> v(n);
    for (size_t i = 0; i < n; i++) v[i] = static_cast<const c2pd::DeferPrefix*>(prefixes[i]);
    g->tr = c2pd::Chain{tr};
    c2pd::group_end_begin(*g, v);
    *out_ge = g.release();
  });
}

// Base openings of layer s of the group (its commitments, rebuilt).
int c2p_gpu_group_end_base(void* ge, size_t s, void* const* coms, size_t k) {
  return guard([&] { c2pd::group_end_base(*static_cast<c2pd::GroupEnd*>(ge), s, to_coms(coms, k)); });
}

int c2p_gpu_group_end_finish(void* ge, c2pd::C2pTr tr, uint8_t** out, size_t* out_len) {
  c2pd::dcache_drain();
  return guard([&] {
    auto* g = static_cast<c2pd::GroupEnd*>(ge);
    g->tr = c2pd::Chain{tr};
    bytes_out(c2pd::group_end_finish(*g), out, out_len);
  }, true);
}

void c2p_gpu_group_end_free(void* ge) {
  delete static_cast<c2pd::GroupEnd*>(ge);
  c2pd::dcache_drain();
}

int c2p_gpu_open(void* const* coms, size_t k, const C2pClaimC* claims, size_t nclaims, const C2pParamsC* pc,
                 c2pd::C2pTr tr, uint8_t** out, size_t* out_len) {
  c2pd::dcache_drain();
  return guard([&] {
    std::vector<c2pd::GCommit*> v(k);
    for (size_t i = 0; i < k; i++) v[i] = static_cast<c2pd::GCommit*>(coms[i]);
    std::vector<c2pd::Claim> cl(nclaims);
    for (size_t i = 0; i < nclaims; i++) {
      const C2pClaimC& c = claims[i];
      if (c.npoint != c.log_size || (c.npoint && !c.point)) throw c2pd::Fail("slot size or point length");
      cl[i].x = c.x;
      cl[i].offset = c.offset;
      cl[i].log_size = c.log_size;
      cl[i].point.resize(c.log_size);
      for (uint32_t b = 0; b < c.log_size; b++)
        cl[i].point[b] = c2p::ext3{c.point[3 * b], c.point[3 * b + 1], c.point[3 * b + 2]};
      cl[i].value = c2p::ext3{c.value[0], c.value[1], c.value[2]};
    }
    c2pd::Params p = to_params(pc);
    std::vector<uint8_t> b = c2pd::open(v, std::move(cl), p, tr);
    *out_len = b.size();
    *out = static_cast<uint8_t*>(malloc(std::max<size_t>(1, b.size())));
    if (!*out) throw std::runtime_error("host alloc");
    memcpy(*out, b.data(), b.size());
  }, true);
}

void c2p_gpu_bytes_free(uint8_t* p) { free(p); }

// Virtual first rounds: -1 auto, 0 never, 2 always (byte gates). No byte change.
void c2p_gpu_set_virtual_rounds(int v) { c2pd::g_vr = v; }

void c2p_gpu_set_phase_log(int on) { c2pd::g_phase = on; }

// Registration joint-opening helpers (Phase 2 F-2, host C++ only, zero new kernels).
int c2p_gpu_commit_reg_mask_e(const void* seed, uint32_t ell_max, uint32_t oracle, uint32_t rate0,
                              uint8_t root[32], void** out) {
  return guard([&] {
    auto* g = c2pd::commit_reg_mask_e(static_cast<const c2pd::Seed*>(seed), ell_max, oracle, rate0);
    memcpy(root, g->root, 32);
    *out = g;
  });
}

int c2p_gpu_reg_mask_claims(const void* g_mask, uint64_t out_vals[9]) {
  return guard([&] {
    c2p::ext3 v[3];
    c2pd::reg_mask_claims(*static_cast<const c2pd::GCommit*>(g_mask), v);
    for (int k = 0; k < 3; k++) {
      out_vals[3 * k + 0] = v[k].c0;
      out_vals[3 * k + 1] = v[k].c1;
      out_vals[3 * k + 2] = v[k].c2;
    }
  });
}

int c2p_gpu_reg_mask_tab_new(const void* g_mask, const uint64_t g3_u64[9], void** out) {
  return guard([&] {
    c2p::ext3 g3[3];
    for (int k = 0; k < 3; k++) g3[k] = c2p::ext3{g3_u64[3 * k], g3_u64[3 * k + 1], g3_u64[3 * k + 2]};
    *out = c2pd::reg_mask_tab_new(*static_cast<const c2pd::GCommit*>(g_mask), g3);
  });
}

int c2p_gpu_reg_mask_tab_round(void* tab, uint64_t out_s[9]) {
  return guard([&] {
    auto* rt = static_cast<c2pd::RegMaskTab*>(tab);
    c2p::ext3 s[3];
    c2pd::tab_round(rt->tb, rt->part, s);
    for (int k = 0; k < 3; k++) {
      out_s[3 * k + 0] = s[k].c0;
      out_s[3 * k + 1] = s[k].c1;
      out_s[3 * k + 2] = s[k].c2;
    }
  });
}

int c2p_gpu_reg_mask_tab_fold(void* tab, const uint64_t r3[3], uint32_t poly_next) {
  return guard([&] {
    auto* rt = static_cast<c2pd::RegMaskTab*>(tab);
    c2pd::tab_fold(rt->tb, c2p::ext3{r3[0], r3[1], r3[2]}, poly_next != 0, rt->part);
  });
}

int c2p_gpu_reg_mask_tab_host(void* tab, uint64_t out2[6]) {
  return guard([&] {
    auto* rt = static_cast<c2pd::RegMaskTab*>(tab);
    std::vector<c2p::ext3> v = c2pd::tab_host(rt->tb);
    if (v.size() != 2) throw c2pd::Fail("mask tab_host len != 2");
    for (int k = 0; k < 2; k++) {
      out2[3 * k + 0] = v[k].c0;
      out2[3 * k + 1] = v[k].c1;
      out2[3 * k + 2] = v[k].c2;
    }
  });
}

void c2p_gpu_reg_mask_tab_free(void* tab) {
  delete static_cast<c2pd::RegMaskTab*>(tab);
  c2pd::dcache_drain();
}

int c2p_gpu_reg_mask_hbuild(const void* g_mask, const uint64_t ap2_u64[6], uint32_t stretch, uint64_t* d_h) {
  return guard([&] {
    c2p::ext3 ap2[2] = {
        c2p::ext3{ap2_u64[0], ap2_u64[1], ap2_u64[2]},
        c2p::ext3{ap2_u64[3], ap2_u64[4], ap2_u64[5]},
    };
    c2pd::reg_mask_hbuild(*static_cast<const c2pd::GCommit*>(g_mask), ap2, stretch,
                          reinterpret_cast<c2p::ext3*>(d_h));
  });
}

int c2p_gpu_e3_eq_table(const uint64_t* r_u64, uint32_t nv, const uint64_t scale3[3], uint64_t* d_out) {
  return guard([&] {
    std::vector<c2p::ext3> r(nv);
    for (uint32_t i = 0; i < nv; i++) r[i] = c2p::ext3{r_u64[3 * i], r_u64[3 * i + 1], r_u64[3 * i + 2]};
    c2pd::eq_table(r, c2p::ext3{scale3[0], scale3[1], scale3[2]}, reinterpret_cast<c2p::ext3*>(d_out));
    CK(cudaDeviceSynchronize());
  });
}

int c2p_gpu_e3_round_poly(const uint64_t* d_f, const uint64_t* d_w, size_t n, uint64_t out_s[9]) {
  return guard([&] {
    if (n < 2 || (n & 1)) throw c2pd::Fail("e3_round_poly n");
    c2pd::DBuf part(3 * 1024, true);
    const unsigned nb = c2pd::red_blocks(n / 2);
    c2p::k_round<<<nb, c2p::RED_THREADS>>>(reinterpret_cast<const c2p::ext3*>(d_f),
                                           reinterpret_cast<const c2p::ext3*>(d_w), n / 2, part.p);
    CK(cudaGetLastError());
    c2p::ext3 s[3];
    c2pd::host_sum3(part, nb, s);
    for (int k = 0; k < 3; k++) {
      out_s[3 * k + 0] = s[k].c0;
      out_s[3 * k + 1] = s[k].c1;
      out_s[3 * k + 2] = s[k].c2;
    }
  });
}

int c2p_gpu_e3_fold_one(const uint64_t* d_in, size_t n, const uint64_t r3[3], uint64_t* d_out) {
  return guard([&] {
    if (n < 2 || (n & 1)) throw c2pd::Fail("e3_fold_one n");
    const c2p::ext3 r{r3[0], r3[1], r3[2]};
    c2p::k_fold<<<c2pd::blocks(n / 2), 256>>>(reinterpret_cast<const c2p::ext3*>(d_in), n / 2, r,
                                              reinterpret_cast<c2p::ext3*>(d_out));
    CK(cudaGetLastError());
  });
}

int c2p_gpu_e3_dot(const uint64_t* d_a, const uint64_t* d_b, size_t n, uint64_t out3[3]) {
  return guard([&] {
    c2pd::DBuf part(3 * 1024, true);
    const unsigned nb = c2pd::red_blocks(n);
    c2p::k_dot<<<nb, c2p::RED_THREADS>>>(reinterpret_cast<const c2p::ext3*>(d_a),
                                         reinterpret_cast<const c2p::ext3*>(d_b), n, part.p);
    CK(cudaGetLastError());
    const c2p::ext3 v = c2pd::host_sum(part, nb, 0);
    out3[0] = v.c0; out3[1] = v.c1; out3[2] = v.c2;
  });
}

int c2p_gpu_tail_begin(const void* seed, const C2pParamsC* pc, uint32_t ell_max, uint32_t layer, uint32_t salted,
                       const uint64_t* d_h_src, const uint64_t* r_red_u64, c2pd::C2pTr tr, uint64_t* q0_out,
                       void** tail_out) {
  return guard([&] {
    c2pd::Params p = to_params(pc);
    std::vector<c2p::ext3> r_red(ell_max);
    for (uint32_t i = 0; i < ell_max; i++)
      r_red[i] = c2p::ext3{r_red_u64[3 * i], r_red_u64[3 * i + 1], r_red_u64[3 * i + 2]};
    std::vector<uint64_t> q0;
    auto* rt = c2pd::reg_tail_begin(static_cast<const c2pd::Seed*>(seed), p, ell_max, layer, salted != 0,
                                    reinterpret_cast<const c2p::ext3*>(d_h_src), r_red, tr, q0);
    if (q0.size() != p.t0) {
      delete rt;
      throw c2pd::Fail("q0 len mismatch");
    }
    memcpy(q0_out, q0.data(), q0.size() * sizeof(uint64_t));
    *tail_out = rt;
  });
}

int c2p_gpu_tail_push_base_raw(void* tail, uint32_t stretch, const uint8_t* raw, size_t raw_len) {
  return guard([&] {
    c2pd::reg_tail_push_base_raw(*static_cast<c2pd::RegTailHandle*>(tail), stretch, raw, raw_len);
  });
}

int c2p_gpu_tail_push_base_gcommit(void* tail, void* g_mask, uint32_t stretch) {
  return guard([&] {
    c2pd::reg_tail_push_base_gcommit(*static_cast<c2pd::RegTailHandle*>(tail),
                                     static_cast<c2pd::GCommit*>(g_mask), stretch);
  });
}

int c2p_gpu_tail_finish(void* tail, c2pd::C2pTr tr, uint8_t** out, size_t* out_len) {
  c2pd::dcache_drain();
  return guard([&] {
    bytes_out(c2pd::reg_tail_finish(*static_cast<c2pd::RegTailHandle*>(tail), tr), out, out_len);
  }, true);
}

void c2p_gpu_tail_free(void* tail) {
  delete static_cast<c2pd::RegTailHandle*>(tail);
  c2pd::dcache_drain();
}

#ifdef C2P_TEST_SEED
// Test entries (c2p_test_seed builds only; a proof build exports none).
// Gate tabfree: the level-release threshold in ext3 cells (0: default), the
// scrub read-back audit, and the counters (reset sets them to 0).
void c2p_gpu_set_tab_free_min(uint64_t cells) { c2pd::g_tab_free_min = cells ? (size_t)cells : c2pd::TAB_FREE_MIN; }
void c2p_gpu_set_scrub_audit(int on) { g_scrub_audit = on; }

void c2p_gpu_set_open_rows(int rows, uint64_t cap_bytes) {
  g_orows = rows;
  g_obuf_cap = cap_bytes ? (size_t)cap_bytes : ((size_t)2 << 30);
}
// Test knob: every scrub reports a cudaMemset failure.
void c2p_gpu_set_scrub_inject(int on) { g_scrub_inject = on; }
#endif
// out: tab_rel, tab_rel_f_bytes, tab_scrub_miss, scrub_checked, scrub_bad,
// dbuf_peak_bytes, dbuf_live_bytes, dbuf_sec_scrubbed_bytes, dcache_hits,
// dcache_zero_checked (reused secret blocks read back zero, audit on).
void c2p_gpu_mem_stats(uint64_t out[10], int reset) {
  out[0] = c2pd::g_tab_rel; out[1] = c2pd::g_tab_rel_f_bytes; out[2] = c2pd::g_tab_scrub_miss;
  out[3] = g_scrub_checked; out[4] = g_scrub_bad;
  out[5] = c2pd::g_dbuf_peak; out[6] = c2pd::g_dbuf_live; out[7] = c2pd::g_dbuf_sec_scrubbed;
  out[8] = c2pd::g_dcache_hits; out[9] = c2pd::g_dcache_zero_checked;
  if (!reset) return;
  c2pd::g_tab_rel = c2pd::g_tab_rel_f_bytes = c2pd::g_tab_scrub_miss = 0;
  g_scrub_checked = g_scrub_bad = 0;
  c2pd::g_dbuf_peak = c2pd::g_dbuf_live;
  c2pd::g_dbuf_sec_scrubbed = 0;
  c2pd::g_dcache_hits = c2pd::g_dcache_zero_checked = 0;
}

}  // extern "C"
