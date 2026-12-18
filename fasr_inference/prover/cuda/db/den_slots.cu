#include <cuda_runtime.h>
#include <stdint.h>

#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "../fasr_gen/ext3.cuh"

namespace den_db {

constexpr uint32_t TPB = 256u;
constexpr uint32_t MAX_HEADS = 4096u;
constexpr uint32_t MAX_NDEN = 30u;
constexpr uint32_t MIN_BLOCKS = 2u;
constexpr uint32_t MAX_BLOCKS = 8u;

constexpr uint64_t UL_MASK = (1ULL << 24) - 1ULL;
constexpr uint64_t TAG_UL = 24ULL;
constexpr uint64_t TAG_UTOP = 7ULL;
constexpr uint64_t TAG_C = 1ULL;

constexpr uint32_t ERR_DEN_RANGE = 1u << 0;
constexpr uint32_t ERR_SLOT_INVALID = 1u << 1;
constexpr uint32_t ERR_NONCANON = 1u << 2;

static inline bool is_pow2_u64(uint64_t n) {
  return n != 0ULL && (n & (n - 1ULL)) == 0ULL;
}

static inline bool canon_gl(uint64_t x) {
  return x < fasr::GL_P;
}

static inline uint32_t grid_for(uint64_t n) {
  return (uint32_t)((n + (uint64_t)TPB - 1ULL) / (uint64_t)TPB);
}

static inline int launch_rc() {
  cudaError_t e = cudaGetLastError();
  return (e == cudaSuccess) ? 0 : (int)e;
}

// Constant-flow non-zero indicator: returns 1 iff x != 0, else 0.
__device__ __forceinline__ uint64_t nz_bit64(uint64_t x) {
  return (x | (0ULL - x)) >> 63;
}

// Unconditional warp-OR into *err; every lane executes the shuffle and lane 0
// always atomically ORs (public lane predicate, zero secret branch or guard).
__device__ __forceinline__ void warp_or_err(uint32_t bad, uint32_t* err) {
  unsigned w = (unsigned)bad;
  w |= __shfl_xor_sync(0xffffffffu, w, 16);
  w |= __shfl_xor_sync(0xffffffffu, w, 8);
  w |= __shfl_xor_sync(0xffffffffu, w, 4);
  w |= __shfl_xor_sync(0xffffffffu, w, 2);
  w |= __shfl_xor_sync(0xffffffffu, w, 1);
  if ((threadIdx.x & 31u) == 0u) atomicOr(err, w);
}

__device__ __forceinline__ uint64_t dev_gl_canon(uint64_t x) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_canon(x);
#else
  return (x >= fasr::GL_P) ? (x - fasr::GL_P) : x;
#endif
}

__device__ __forceinline__ uint64_t dev_gl_sub(uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  return fasr::e3_ptx::gl_sub(a, b);
#else
  return fasr::gl_sub(a, b);
#endif
}

__device__ __forceinline__ fasr::ext3 load_canon_e3(
    const uint64_t* base, uint64_t idx, uint64_t& noncanon_acc) {
  const uint64_t off = idx * 3ULL;
  const uint64_t r0 = base[off + 0ULL];
  const uint64_t r1 = base[off + 1ULL];
  const uint64_t r2 = base[off + 2ULL];
  const uint64_t c0 = dev_gl_canon(r0);
  const uint64_t c1 = dev_gl_canon(r1);
  const uint64_t c2 = dev_gl_canon(r2);
  noncanon_acc |= (c0 ^ r0) | (c1 ^ r1) | (c2 ^ r2);
  return fasr::ext3{c0, c1, c2};
}

__device__ __forceinline__ void store_e3(uint64_t* base, uint64_t idx, const fasr::ext3& v) {
  const uint64_t off = idx * 3ULL;
  base[off + 0ULL] = v.c0;
  base[off + 1ULL] = v.c1;
  base[off + 2ULL] = v.c2;
}

__global__ void k_den_pack(
    const uint64_t* __restrict__ d_in,
    uint64_t active_cells,
    uint64_t cells_per_slot,
    uint64_t* __restrict__ out_packed,
    uint32_t* __restrict__ err) {
  const uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
  uint32_t bad = 0u;
  if (idx < cells_per_slot) {
    uint64_t u = 0ULL;
    uint64_t ul = 0ULL;
    uint64_t c = 0ULL;
    if (idx < active_cells) {
      const uint64_t dv = d_in[idx];
      // Unsigned dv in [1, 2^32] iff ((dv - 1) >> 32) == 0.
      const uint64_t dm1 = dv - 1ULL;
      const uint64_t bad_nz = nz_bit64(dm1 >> 32);
      const uint64_t ok_mask = bad_nz - 1ULL;
      const uint64_t dm1_ok = dm1 & ok_mask;
      u = dm1_ok >> 1;
      ul = u & UL_MASK;
      c = dm1_ok & 1ULL;
      bad = (uint32_t)bad_nz * ERR_DEN_RANGE;
    }
    out_packed[idx] = u;
    out_packed[cells_per_slot + idx] = ul;
    out_packed[2ULL * cells_per_slot + idx] = c;
  }
  warp_or_err(bad, err);
}

// Builds the 3 zero-extended Den prologue range-tree leaf tables in GF(p^3):
//   q_t[idx]     = (gamma - mu * tag_t) - embed(l_t[idx])   for idx < N
//   q_t[N + idx] = (gamma - mu * tag_t)                     for idx < N
// for tags (24: ul, 7: u_top = (u - ul) >> 24, 1: c).
__global__ void k_den_tree_leaves(
    const uint64_t* __restrict__ packed_in,
    uint64_t cells_per_slot,
    uint64_t mu0,
    uint64_t mu1,
    uint64_t mu2,
    uint64_t g0,
    uint64_t g1,
    uint64_t g2,
    uint64_t* __restrict__ out_q_ul,
    uint64_t* __restrict__ out_q_utop,
    uint64_t* __restrict__ out_q_c,
    uint32_t* __restrict__ err) {
  const uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
  uint32_t bad = 0u;
  if (idx < cells_per_slot) {
    const fasr::ext3 mu{mu0, mu1, mu2};
    const fasr::ext3 gam{g0, g1, g2};
    const fasr::ext3 g_ul = fasr::e3_sub(gam, fasr::e3_scale(mu, TAG_UL));
    const fasr::ext3 g_ut = fasr::e3_sub(gam, fasr::e3_scale(mu, TAG_UTOP));
    const fasr::ext3 g_c = fasr::e3_sub(gam, fasr::e3_scale(mu, TAG_C));

    const uint64_t u_v = packed_in[idx];
    const uint64_t ul_v = packed_in[cells_per_slot + idx];
    const uint64_t c_v = packed_in[2ULL * cells_per_slot + idx];

    // Constant-flow range and consistency check:
    //   u < 2^31, ul < 2^24, c < 2, and (u & (2^24 - 1)) == ul.
    const uint64_t any_bad = (u_v >> 31) | (ul_v >> 24) | (c_v >> 1) | ((u_v & UL_MASK) ^ ul_v);
    const uint64_t bad_nz = nz_bit64(any_bad);
    const uint64_t ok_mask = bad_nz - 1ULL;
    bad = (uint32_t)bad_nz * ERR_SLOT_INVALID;

    const uint64_t l_ul = ul_v & ok_mask;
    const uint64_t l_ut = ((u_v - ul_v) >> 24) & ok_mask;
    const uint64_t l_c = c_v & ok_mask;

    const fasr::ext3 q_ul{dev_gl_sub(g_ul.c0, l_ul), g_ul.c1, g_ul.c2};
    const fasr::ext3 q_ut{dev_gl_sub(g_ut.c0, l_ut), g_ut.c1, g_ut.c2};
    const fasr::ext3 q_c{dev_gl_sub(g_c.c0, l_c), g_c.c1, g_c.c2};

    store_e3(out_q_ul, idx, q_ul);
    store_e3(out_q_ul, cells_per_slot + idx, g_ul);
    store_e3(out_q_utop, idx, q_ut);
    store_e3(out_q_utop, cells_per_slot + idx, g_ut);
    store_e3(out_q_c, idx, q_c);
    store_e3(out_q_c, cells_per_slot + idx, g_c);
  }
  warp_or_err(bad, err);
}

// Constant-flow D29 r2 padded exp-split arithmetic in GF(p^3):
//   o_d = kappa * m_av - sum_{b < d} m_b        (stays device-resident Secret)
//   u_b = v_b + m_b   (b < d),  u_d = v_d + o_d (wire padded splits)
//   a   = sum_{b <= d} v_b + kappa * m_av       (wire masked total)
__global__ void k_d29_pad_split(
    const uint64_t* __restrict__ v_in,
    const uint64_t* __restrict__ pads_in,
    const uint64_t* __restrict__ mav_in,
    uint32_t heads,
    uint32_t n_blocks,
    uint64_t k0,
    uint64_t k1,
    uint64_t k2,
    uint64_t* __restrict__ u_out,
    uint64_t* __restrict__ a_out,
    uint64_t* __restrict__ od_out,
    uint32_t* __restrict__ err) {
  const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;
  if (h < heads) {
    const uint32_t d = n_blocks - 1u;
    const fasr::ext3 kappa{k0, k1, k2};
    uint64_t noncanon = 0ULL;

    fasr::ext3 pad_sum{0ULL, 0ULL, 0ULL};
    fasr::ext3 v_sum{0ULL, 0ULL, 0ULL};
    const uint64_t v_base = (uint64_t)h * (uint64_t)n_blocks;
    const uint64_t p_base = (uint64_t)h * (uint64_t)d;

    for (uint32_t b = 0u; b < d; ++b) {
      const fasr::ext3 vb = load_canon_e3(v_in, v_base + (uint64_t)b, noncanon);
      const fasr::ext3 mb = load_canon_e3(pads_in, p_base + (uint64_t)b, noncanon);
      const fasr::ext3 ub = fasr::e3_add(vb, mb);
      store_e3(u_out, v_base + (uint64_t)b, ub);
      pad_sum = fasr::e3_add(pad_sum, mb);
      v_sum = fasr::e3_add(v_sum, vb);
    }

    const fasr::ext3 vd = load_canon_e3(v_in, v_base + (uint64_t)d, noncanon);
    const fasr::ext3 mav = load_canon_e3(mav_in, (uint64_t)h, noncanon);
    const fasr::ext3 km = fasr::e3_mul(kappa, mav);
    const fasr::ext3 od = fasr::e3_sub(km, pad_sum);
    const fasr::ext3 ud = fasr::e3_add(vd, od);
    const fasr::ext3 v_tot = fasr::e3_add(v_sum, vd);
    const fasr::ext3 a = fasr::e3_add(v_tot, km);

    store_e3(od_out, (uint64_t)h, od);
    store_e3(u_out, v_base + (uint64_t)d, ud);
    store_e3(a_out, (uint64_t)h, a);
    bad = (uint32_t)nz_bit64(noncanon) * ERR_NONCANON;
  }
  warp_or_err(bad, err);
}

}  // namespace den_db

extern "C" int zkml_1to1_db_den_pack(
    const uint64_t* d_in,
    uint64_t active_cells,
    uint64_t cells_per_slot,
    uint64_t* out_packed,
    uint32_t* err,
    void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!den_db::is_pow2_u64(cells_per_slot) ||
      cells_per_slot > (1ULL << den_db::MAX_NDEN) ||
      active_cells == 0ULL ||
      active_cells > cells_per_slot) {
    return -11;
  }
  if (!d_in || !out_packed || !err) return -12;
  const uint32_t g = den_db::grid_for(cells_per_slot);
  den_db::k_den_pack<<<g, den_db::TPB, 0, (cudaStream_t)st>>>(
      d_in, active_cells, cells_per_slot, out_packed, err);
  return den_db::launch_rc();
}

extern "C" int zkml_1to1_db_den_tree_leaves(
    const uint64_t* packed_in,
    uint64_t cells_per_slot,
    uint64_t mu0,
    uint64_t mu1,
    uint64_t mu2,
    uint64_t g0,
    uint64_t g1,
    uint64_t g2,
    uint64_t* out_q_ul,
    uint64_t* out_q_utop,
    uint64_t* out_q_c,
    uint32_t* err,
    void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!den_db::is_pow2_u64(cells_per_slot) ||
      cells_per_slot > (1ULL << den_db::MAX_NDEN) ||
      !den_db::canon_gl(mu0) || !den_db::canon_gl(mu1) || !den_db::canon_gl(mu2) ||
      !den_db::canon_gl(g0) || !den_db::canon_gl(g1) || !den_db::canon_gl(g2)) {
    return -11;
  }
  if (!packed_in || !out_q_ul || !out_q_utop || !out_q_c || !err) return -12;
  const uint32_t g = den_db::grid_for(cells_per_slot);
  den_db::k_den_tree_leaves<<<g, den_db::TPB, 0, (cudaStream_t)st>>>(
      packed_in, cells_per_slot, mu0, mu1, mu2, g0, g1, g2,
      out_q_ul, out_q_utop, out_q_c, err);
  return den_db::launch_rc();
}

extern "C" int zkml_1to1_db_d29_pad_split(
    const uint64_t* v_in,
    const uint64_t* pads_in,
    const uint64_t* mav_in,
    uint32_t heads,
    uint32_t n_blocks,
    uint64_t k0,
    uint64_t k1,
    uint64_t k2,
    uint64_t* u_out,
    uint64_t* a_out,
    uint64_t* od_out,
    uint32_t* err,
    void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (heads == 0u || heads > den_db::MAX_HEADS ||
      n_blocks < den_db::MIN_BLOCKS || n_blocks > den_db::MAX_BLOCKS ||
      !den_db::canon_gl(k0) || !den_db::canon_gl(k1) || !den_db::canon_gl(k2)) {
    return -11;
  }
  if (!v_in || !pads_in || !mav_in || !u_out || !a_out || !od_out || !err) return -12;
  const uint32_t g = den_db::grid_for((uint64_t)heads);
  den_db::k_d29_pad_split<<<g, den_db::TPB, 0, (cudaStream_t)st>>>(
      v_in, pads_in, mav_in, heads, n_blocks, k0, k1, k2, u_out, a_out, od_out, err);
  return den_db::launch_rc();
}
