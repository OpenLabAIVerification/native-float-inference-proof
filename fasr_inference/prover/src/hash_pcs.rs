use crate::goldilocks::{Goldilocks, Ext};
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsParams};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{BigInteger, FftField, PrimeField, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use rayon::prelude::*;

pub use zkml_reduction::hash_pcs::*;
// Keccak-256 (Ethereum-style padding) matches the GPU Merkle kernel
// (cuda/keccak_merkle.cu), so CPU-built and GPU-built roots are identical.
use sha3::{Digest, Keccak256};

pub trait MultilinearPcs<F: PrimeField> {
    type Prover;
    type Commitment: Clone;
    type Proof;

    fn commit(&self, evals: &[F], n_vars: usize) -> (Self::Prover, Self::Commitment);

    fn commit_with_pad(
        &self,
        evals: &[F],
        n_vars: usize,
        _pad_cols: usize,
    ) -> (Self::Prover, Self::Commitment) {
        self.commit(evals, n_vars)
    }

    fn commit_owned(&self, evals: Vec<F>, n_vars: usize) -> (Self::Prover, Self::Commitment) {
        self.commit(&evals, n_vars)
    }
    /// [`Self::commit_owned`] with the pad width supplied rather than read: the
    /// by-value half of [`Self::commit_with_pad`], and the one place the Ligero
    /// implementation actually lives. `None` means "read it here", which is
    /// correct for every caller that is on its own thread.
    fn commit_owned_with_pad(
        &self,
        evals: Vec<F>,
        n_vars: usize,
        _pad_override: Option<usize>,
    ) -> (Self::Prover, Self::Commitment) {
        self.commit_owned(evals, n_vars)
    }
    /// Absorb the commitment into the transcript. MUST be called (by both prover
    /// and verifier) BEFORE any Fiat-Shamir challenge that should bind it -- e.g.
    /// before the sumcheck whose final point the commitment is later opened at.
    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript);
    fn open(&self, prover: &Self::Prover, point: &[F], transcript: &mut Transcript) -> (F, Self::Proof);
    fn verify(
        &self,
        commitment: &Self::Commitment,
        point: &[F],
        value: F,
        proof: &Self::Proof,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool;
}

// ---------------------------------------------------------------------------
// Ligero-style hash PCS (no elliptic curve). PROVER HALF.
//
// `eq_weights`, `dot` and `rs_encode` are the `S` leaves and now live in
// `zkml_reduction::hash_pcs`; they are glob-re-exported above, so the spellings
// below are unchanged.
// ---------------------------------------------------------------------------

pub(crate) struct RsEncoder<F: FftField> {
    m: usize,
    /// `ω^i` for `i < m`, `ω` the size-`2m` domain generator: the coset twist
    /// that turns the ODD outputs into a plain size-`m` transform.
    twist: Vec<F>,
    /// `(ω²)^k` for `k < m/2`: the size-`m` transform's twiddles, computed once.
    tw: Vec<F>,
}

impl<F: FftField> RsEncoder<F> {
    /// Build the tables for messages of length `m` (a power of two).
    pub(crate) fn new(m: usize) -> Self {
        assert!(m.is_power_of_two(), "RS encoder needs a power-of-two message length, got {m}");
        // The SAME domain `rs_encode` uses, so `ω`: and therefore every output ,
        // is the same element.
        let domain = Radix2EvaluationDomain::<F>::new(m * 2)
            .expect("the size-2m evaluation domain rs_encode also requires");
        let w = domain.group_gen;
        let wm = w.square();
        let pow = |g: F, n: usize| -> Vec<F> {
            let mut v = Vec::with_capacity(n);
            let mut c = F::one();
            for _ in 0..n {
                v.push(c);
                c *= g;
            }
            v
        };
        Self { m, twist: pow(w, m), tw: pow(wm, m / 2) }
    }

    #[cfg(test)]
    pub(crate) fn m(&self) -> usize {
        self.m
    }

    /// Scratch length [`Self::encode_into`] wants: `2m`, one buffer reusable for
    /// every row a thread handles.
    pub(crate) fn scratch_len(&self) -> usize {
        2 * self.m
    }

    /// In-place iterative Cooley–Tukey, bit-reversed input, NATURAL-order output ,
    /// the order `rs_encode` returns. Deliberately serial: the caller's row loop is
    /// already parallel, and nesting a second pool inside it is what this replaces.
    fn ntt(&self, a: &mut [F]) {
        let n = a.len();
        debug_assert_eq!(n, self.m);
        if n <= 1 {
            return;
        }
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                a.swap(i, j);
            }
        }
        // Iterator-driven so the inner loop carries no bounds checks: `chunks_exact_mut`
        // + `split_at_mut` prove the two halves disjoint, and `step_by` walks the
        // twiddles without an index multiply per butterfly.
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for chunk in a.chunks_exact_mut(len) {
                let (lo, hi) = chunk.split_at_mut(half);
                for ((x, y), &w) in
                    lo.iter_mut().zip(hi.iter_mut()).zip(self.tw.iter().step_by(step))
                {
                    let v = *y * w;
                    let u = *x;
                    *x = u + v;
                    *y = u - v;
                }
            }
            len <<= 1;
        }
    }

    /// Encode `msg` (length `m`) into `out` (length `2m`), using `scratch`
    /// ([`Self::scratch_len`]). Bit-identical to `rs_encode(msg)`.
    pub(crate) fn encode_into(&self, msg: &[F], out: &mut [F], scratch: &mut [F]) {
        self.encode_into_padded(msg, &[], out, scratch)
    }

    /// [`Self::encode_into`] for a message that continues past `m`: the HIDING
    /// PAD (`zkml_reduction::hash_pcs::pad_len`). `msg` is the first `m`
    /// coefficients, `pad` the next `pad.len() <= m`; the codeword is still `2m`
    /// long over the same domain.
    ///
    /// **The transform does not grow, and that is the whole reason the channel-C
    /// mitigation is cheap.** Splitting the size-`2m` DFT of `c = [a ‖ b]` by
    /// parity, with `ω^m = −1` and `ω² = ω_m`:
    ///
    /// ```text
    ///   P(ω^{2t})   = Σ_i (a_i + b_i)·ω_m^{ti}          = DFT_m(a + b)[t]
    ///   P(ω^{2t+1}) = Σ_i (a_i − b_i)·ω^i·ω_m^{ti}      = DFT_m((a − b)·twist)[t]
    /// ```
    ///
    /// so the pad costs one add and one subtract per coefficient and NOT a second
    /// pair of NTTs. At `b = 0` both lines collapse to `even = a`,
    /// `odd = a·twist`, which is [`Self::encode_into`] verbatim: the reason that
    /// method is now a delegation rather than a copy, and the reason a zero pad is
    /// bit-identical to no pad. Gated against the reference
    /// `zkml_reduction::hash_pcs::rs_encode_to` by
    /// `the_padded_encoder_is_the_reference_dft_of_the_padded_message`.
    pub(crate) fn encode_into_padded(
        &self,
        msg: &[F],
        pad: &[F],
        out: &mut [F],
        scratch: &mut [F],
    ) {
        assert_eq!(msg.len(), self.m);
        assert!(pad.len() <= self.m, "pad longer than the message block");
        assert_eq!(out.len(), 2 * self.m);
        let (even, odd) = scratch[..2 * self.m].split_at_mut(self.m);
        even.copy_from_slice(msg);
        for (e, &b) in even.iter_mut().zip(pad) {
            *e += b;
        }
        for (i, ((o, &a), &w)) in odd.iter_mut().zip(msg).zip(&self.twist).enumerate() {
            let d = if i < pad.len() { a - pad[i] } else { a };
            *o = d * w;
        }
        self.ntt(even);
        self.ntt(odd);
        for (pair, (&e, &o)) in out.chunks_exact_mut(2).zip(even.iter().zip(odd.iter())) {
            pair[0] = e;
            pair[1] = o;
        }
    }
}
/// [`hash_col`] over column `j` of a ROW-MAJOR `m_rows × n_enc` codeword, without
/// materializing the column. Byte-for-byte the same preimage as `hash_col`, so
/// roots are unchanged.
///
/// **No longer on the commit path**: `commit` transposes first and hashes
/// contiguous columns, which is the same preimage with far better locality (see
/// the comment there). Kept as the REFERENCE that reordering is gated against
/// (`the_transposed_leaf_hash_is_the_strided_one`), and because it is the shape
/// the CUDA `column_hash_kernel` implements.
#[cfg_attr(not(any(test, feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
fn hash_col_strided<F: PrimeField>(enc: &[F], j: usize, m_rows: usize, n_enc: usize) -> [u8; 32] {
    let mut h = Keccak256::new();
    for i in 0..m_rows {
        h.update(enc[i * n_enc + j].into_bigint().to_bytes_le());
    }
    h.finalize().into()
}
/// [`hash_col_strided`] on the raw canonical-u64 codeword the GPU commit returns.
/// A Goldilocks `into_bigint().to_bytes_le()` IS the canonical u64 in LE, so this
/// feeds Keccak the identical preimage: the roots stay bit-exact with both the
/// CPU `hash_col` and the CUDA `column_hash_kernel`.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn hash_col_strided_u64(enc: &[u64], j: usize, m_rows: usize, n_enc: usize) -> [u8; 32] {
    let mut h = Keccak256::new();
    for i in 0..m_rows {
        h.update(enc[i * n_enc + j].to_le_bytes());
    }
    h.finalize().into()
}
/// Build the Merkle levels bottom-up. Each level is data-parallel in its
/// children, so the sibling pairs are hashed with rayon above a size where the
/// fork cost is amortized (small levels stay serial). Identical output to the
/// serial build.
pub(crate) fn build_tree(leaves: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    const PAR_MIN: usize = 1024;
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let next: Vec<[u8; 32]> = if cur.len() >= PAR_MIN {
            cur.par_chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect()
        } else {
            cur.chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect()
        };
        levels.push(next);
    }
    levels
}
/// Leaf layer of a Ligero commitment: one Keccak per codeword COLUMN, in
/// parallel. `col(j)` must be pure (it is called once per index).
pub(crate) fn hash_leaves<C: Fn(usize) -> [u8; 32] + Sync + Send>(n_enc: usize, col: C) -> Vec<[u8; 32]> {
    (0..n_enc).into_par_iter().map(col).collect()
}
pub(crate) fn merkle_path(levels: &[Vec<[u8; 32]>], mut idx: usize) -> Vec<[u8; 32]> {
    let mut p = Vec::new();
    for lvl in &levels[..levels.len() - 1] {
        p.push(lvl[idx ^ 1]);
        idx >>= 1;
    }
    p
}
// 1:1 port, spec R-12 (b0): the secret vectors of a prover state live in the
// host Secret store (pinned, scrubbed on drop) under `ZKML_1TO1_SLAB`.
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::k2::host_store::{Held, Kind as HeldKind};
#[cfg(not(feature = "cuda_kernels"))]
type Held<F> = Vec<F>;
#[cfg(not(feature = "cuda_kernels"))]
#[derive(Clone, Copy)]
enum HeldKind {
    Message,
    Encoding,
    Pad,
}
#[cfg(feature = "cuda_kernels")]
fn hold<F: Copy + 'static>(v: Vec<F>, k: HeldKind) -> Held<F> {
    Held::store(v, k)
}
#[cfg(not(feature = "cuda_kernels"))]
fn hold<F>(v: Vec<F>, _k: HeldKind) -> Held<F> {
    v
}

/// R-12 (b0): no registered device message while the host store is on.
#[cfg(feature = "cuda_kernels")]
fn keep_device_msg() -> bool {
    crate::gpu1to1::k2::host_store::device_msg()
}
#[cfg(not(feature = "cuda_kernels"))]
#[allow(dead_code)]
fn keep_device_msg() -> bool {
    true
}

pub struct LigeroProverState<F: FftField> {
    levels: Vec<Vec<[u8; 32]>>,

    encoded_col: Held<F>,
    msg: Held<F>, // original evals, row-major m_rows x m_cols
    /// **THE HIDING PAD**, row-major `m_rows × pad_cols`, FRESH per commitment.
    /// Empty (`pad_cols == 0`) unless `zkml_reduction::hash_pcs::pcs_hiding`.
    /// These coefficients are committed and served exactly like the message ones;
    /// what they are not is part of the multilinear the opening evaluates.
    pad: Held<F>,
    pad_cols: usize,

    registered: bool,
    /// **THE `k = 1` RULE, AS A COUNTER.** How many times this commitment has been
    /// opened. See [`LigeroProverState::charge_open`].
    opens: std::sync::atomic::AtomicUsize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    /// The message resident on the GPU (Goldilocks only, `commit_gpu`), so the
    /// per-token open row-combine runs as a `gl2_restrict` against it. `None` for
    /// the CPU commit / non-Goldilocks fields.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub(crate) gpu_msg: Option<crate::gpu_ntt::GpuMatrix>,
}

// 1:1 port (K2): the owner end of the message's mirror entry.
#[cfg(feature = "cuda_kernels")]
impl<F: FftField> Drop for LigeroProverState<F> {
    fn drop(&mut self) {
        crate::gpu1to1::mirror::forget_any(&self.msg[..]);
    }
}

impl<F: FftField> LigeroProverState<F> {
    /// The state of a commitment that was never made (statement version 4: the
    /// port opens no Ligero commitment). Opening it panics.
    pub fn unmade() -> Self {
        LigeroProverState {
            levels: Vec::new(),
            encoded_col: hold(Vec::new(), HeldKind::Encoding),
            msg: hold(Vec::new(), HeldKind::Message),
            pad: hold(Vec::new(), HeldKind::Pad),
            pad_cols: 0,
            registered: false,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows: 0,
            m_cols: 0,
            n_enc: 0,
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            gpu_msg: None,
        }
    }

    /// The committed message, row-major: the SAME buffer the caller handed to
    /// `commit_owned`, not a copy of it.
    ///
    /// This exists so a caller that owns a large message can stop keeping its
    /// own copy: give the vector to `commit_owned` and read it back through
    /// here. `Master` (`resident::model::train_sound`) does exactly that, which is
    /// what turns four simultaneous residencies of every master weight into
    /// three.
    pub fn msg(&self) -> &[F] {
        &self.msg
    }

    /// **OPT THIS COMMITMENT OUT OF THE `k <= K` RULE.** For harnesses: the
    /// extraction attack deliberately models a REUSED commitment, and several
    /// gates open one state twice to compare two code paths against each other.
    ///
    /// Public rather than `#[cfg(test)]` because the integration tests in
    /// `tests/` are a separate crate and cannot see a test-only item.
    ///
    /// **TWO PROVING PATHS CALL IT, and both are named:**
    /// `committed_cast_lean::exempt_the_unpaddable_cast_family` and
    /// `stark::train::ext::exempt_the_parked_training_family`. The cast family's
    /// `T` is 40, so `pad_len` returns 0 at every width and there is no pad to
    /// spend: and its per-element opening count is `|exceptions| + 2 +
    /// |out_claims|`, data-dependent and therefore not boundable by a constant.
    /// The exemption asserts `pad_len(.., true) == 0` before it applies, so it
    /// cannot survive the day that `T` moves. The training one is the parked
    /// backward composition, whose fused weight commitment is opened ONCE PER
    /// HEAD (32 at the reference shape) because: unlike the inference path's
    /// `resident::attn::sound::fused_head_open`: it never batches those claims;
    /// it applies only while the commitment is OPEN, so a hiding training
    /// commitment still gets the refusal. See `stark::train::ext::EXEMPT_FROM_K_RULE`.
    /// **Nothing else on a proving path
    /// may call it**: a second opening of a PADDED commitment spends the pad
    /// twice and re-opens the channel, which is the whole subject of
    /// [`zkml_reduction::hash_pcs::pad_len`].
    pub fn exempt_from_k_rule(&self) {
        self.opens.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    }

    /// Is this commitment OPEN: i.e. did it buy no hiding pad?
    ///
    /// The one caller is `stark::train::ext::exempt_the_parked_training_family`,
    /// whose exemption is valid only on a commitment that has no pad to spend.
    pub fn is_open(&self) -> bool {
        self.pad_cols == 0
    }

    fn charge_open(&self) {
        #[cfg(test)]
        census::record(false, self.m_rows, self.m_cols, self.pad_cols);
        if self.opens.load(std::sync::atomic::Ordering::Relaxed) == usize::MAX {
            return;
        }
        // THE LIFETIME BUDGET, and only for a commitment that HAS one: a
        // registered root is reused by every proof, a fresh one is this
        // process's alone.
        if self.registered {
            crate::hide_seed::charge_persisted_open(&self.levels.last().unwrap()[0]);
        }
        let n = self.opens.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        assert!(
            n < zkml_reduction::hash_pcs::K_MAX_OPENINGS,
            "A LIGERO COMMITMENT ({} x {}, pad {}, {}) WAS OPENED {} TIMES, past the {} \
             `K_MAX_OPENINGS` allows. The pad is `K_MAX_OPENINGS * T` coefficients wide, so \
             it masks exactly that many openings' queried positions; one more re-opens the \
             model-extraction channel the pad exists to close, and the whole committed \
             tensor falls to an observer who collects honest proofs. An OPEN commitment is \
             metered by the same constant and for the same reason: it has no budget at all, \
             which is not an exemption. Either commit again — `fresh_pad` draws new OS \
             entropy per commitment, which is what makes the attacker's system \
             underdetermined for ever — batch the claims into one opening \
             (`resident::reduce::verify_batch_claims`, the row-scale precedent), or raise \
             `K_MAX_OPENINGS`, which costs a larger `T` and is priced there.",
            self.m_rows,
            self.m_cols,
            self.pad_cols,
            if self.pad_cols > 0 { "HIDING" } else { "OPEN" },
            n + 1,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS
        );
    }

    pub fn host_bytes(&self) -> (usize, usize, usize) {
        let merkle: usize = self.levels.iter().map(|l| l.len() * 32).sum();
        (
            merkle,
            self.encoded_col.len() * std::mem::size_of::<F>(),
            self.msg.len() * std::mem::size_of::<F>(),
        )
    }
}

fn fresh_pad<F: PrimeField>(m_rows: usize, pad: usize) -> Vec<F> {
    if pad == 0 {
        return Vec::new();
    }
    let mut rng = os_rng();
    (0..m_rows * pad).map(|_| F::rand(&mut rng)).collect()
}

/// `getrandom` straight from the OS. `ark_std`'s `rand` is compiled without the
/// `getrandom` feature, so `StdRng::from_entropy` does not exist here; seeding
/// ChaCha from 32 OS bytes is the same construction by hand.
fn os_rng() -> ark_std::rand::rngs::StdRng {
    zkml_reduction::skel::refuse_legacy_seed("hash_pcs os_rng");
    crate::gpu1to1::trace::count_draw(crate::gpu1to1::trace::Draw::OsRng);
    use ark_std::rand::SeedableRng;
    #[cfg(feature = "leak_gate_seed")]
    let seed = crate::leak_gate_seed::next_seed("hash_pcs_os_rng");
    #[cfg(not(feature = "leak_gate_seed"))]
    let seed = {
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).expect("OS entropy for the Ligero hiding pad / mask row");
        seed
    };
    ark_std::rand::rngs::StdRng::from_seed(seed)
}

/// **THE MASK ROW** (channel B): `r ∈ GF(p²)^len` uniform on the hyperplane
/// `⟨eq_col, r[..m_cols]⟩ = 0`, its RS encoding over the commitment's `n_enc`
/// domain, and the Merkle levels over the `n_enc` symbols. Fresh OS entropy per
/// OPENING: the construction, privacy and soundness arguments are on
/// `zkml_reduction::hash_pcs::absorb_mask_root_and_claim`.
struct MaskRow {
    r: Vec<Ext>,
    enc: Vec<Ext>,
    levels: Vec<Vec<[u8; 32]>>,
}

impl MaskRow {
    fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }
}

fn pad_row_combine(p: &LigeroProverState<Goldilocks>, eq_row: &[Ext]) -> Vec<Ext> {
    if let Some(v) = crate::gpu1to1_hook!(
        A7,
        "H13:a7.padcomb",
        crate::gpu1to1::a7::hook_pad_combine(&p.pad, p.m_rows, p.pad_cols, eq_row)
    ) {
        return v;
    }
    if p.pad_cols == 0 {
        return Vec::new();
    }
    crate::profile::timed("open.pad", || {
        (0..p.m_rows)
            .into_par_iter()
            .fold(
                || vec![Ext::zero(); p.pad_cols],
                |mut acc, i| {
                    let e = eq_row[i];
                    let row = &p.pad[i * p.pad_cols..(i + 1) * p.pad_cols];
                    for (a, &m) in acc.iter_mut().zip(row) {
                        *a += e * lift2(m);
                    }
                    acc
                },
            )
            .reduce(
                || vec![Ext::zero(); p.pad_cols],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    })
}

fn fresh_mask_row(eq_col: &[Ext], len: usize, n_enc: usize) -> MaskRow {
    use ark_ff::{Field, UniformRand};
    let mut rng = os_rng();
    let mut r: Vec<Ext> = (0..len).map(|_| Ext::rand(&mut rng)).collect();
    // Uniform on the hyperplane: every coordinate but one is free (the pad block
    // entirely so: `eq_col` is `m_cols` long) and the last is what the
    // constraint says. That is a bijection from the free coordinates, so uniform
    // in is uniform out. `eq_col` sums to one, so a nonzero coordinate exists.
    let i0 = eq_col.iter().position(|e| !e.is_zero()).expect("eq_col sums to one");
    let s = eq_col
        .iter()
        .zip(&r)
        .enumerate()
        .filter(|(i, _)| *i != i0)
        .fold(Ext::zero(), |acc, (_, (e, x))| acc + *e * *x);
    r[i0] = -s * eq_col[i0].inverse().expect("nonzero");
    debug_assert!(eq_col.iter().zip(&r).fold(Ext::zero(), |a, (e, x)| a + *e * *x).is_zero());
    // THE MASK IS A PROVER-SIDE PROMISE. A zero row is a legal point of the
    // hyperplane, verifies, and hands `ρ⁻¹·v' = eq_rowᵀM` back: channel B at
    // ⌈m_rows/2⌉ proofs again (`a_zero_mask_verifies_and_gives_the_bare_row_back`).
    // The verifier cannot attest the distribution without proving it; what can be
    // done is to make a regression here (seeded RNG, zeroed buffer) LOUD rather
    // than invisible: the pad block must carry entropy, on every path.
    assert!(
        r[eq_col.len()..].iter().any(|x| !x.is_zero()) || r.len() == eq_col.len(),
        "fresh_mask_row drew an all-zero pad block: the mask would not mask"
    );
    assert!(r.iter().any(|x| !x.is_zero()), "fresh_mask_row drew the zero row: the mask would not mask");
    if let Some((enc, levels)) =
        crate::gpu1to1_hook!(A7, "H14:a7.mask", crate::gpu1to1::a7::hook_mask_encode(&r, eq_col.len(), n_enc))
    {
        return MaskRow { r, enc, levels };
    }
    // RS encoding is base-linear with base twiddles, so `Enc(c0 + X·c1) =
    // Enc(c0) + X·Enc(c1)`: two base encodes, no extension NTT: the same fact
    // `horner_ext` rests on.
    // The row has the padded message's shape (`m_cols` real, `≤ m_cols/2` pad),
    // so the commit's encoder serves it as is: bit-identical to `rs_encode_to`
    // (`the_padded_encoder_is_the_reference_dft_of_the_padded_message`).
    use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
    let m = eq_col.len();
    let enc_ref = RsEncoder::<Goldilocks>::new(m);
    let mut scratch = vec![Goldilocks::zero(); enc_ref.scratch_len()];
    let mut e = vec![vec![Goldilocks::zero(); n_enc]; EXT_DEGREE];
    for (i, ei) in e.iter_mut().enumerate() {
        let c: Vec<Goldilocks> = r.iter().map(|x| ext_coords(x)[i]).collect();
        enc_ref.encode_into_padded(&c[..m], &c[m..], ei, &mut scratch);
    }
    let enc: Vec<Ext> = (0..n_enc).map(|j| ext_from_coords(core::array::from_fn(|i| e[i][j]))).collect();
    let levels = build_tree(hash_leaves(n_enc, |j| hash_mask_leaf(&enc[j])));
    MaskRow { r, enc, levels }
}

pub(crate) fn colmajor_par<F, S>(m_rows: usize, n_enc: usize, src: S) -> Vec<F>
where
    F: FftField,
    S: Fn(usize, usize) -> F + Sync,
{
    const TB: usize = 64;
    let tb = TB.min(n_enc);
    let total = n_enc * m_rows;
    let mut col: Vec<F> = Vec::with_capacity(total);
    col.spare_capacity_mut()[..total].par_chunks_mut(tb * m_rows).enumerate().for_each(|(blk, out)| {
        let j0 = blk * tb;
        for i in 0..m_rows {
            for t in 0..tb {
                out[t * m_rows + i].write(src(i, j0 + t));
            }
        }
    });
    // SAFETY: `tb` divides `n_enc` (both powers of two, `tb <= n_enc`), so the
    // chunks partition `[0, total)` exactly and the loop above writes every slot
    // of every chunk exactly once before `set_len` makes them readable.
    unsafe { col.set_len(total) };
    col
}
/// The pad half of [`MultilinearPcs::commit_owned_with_pad`] for `LigeroPcs`:
/// `seeded_pad`, else `fresh_pad`. The `bool` is `registered`.
pub(crate) fn draw_pad<F: PrimeField>(m_rows: usize, pad_cols: usize, evals: &[F]) -> (Vec<F>, bool) {

    let derived: Option<Vec<F>> = crate::profile::timed("commit.pad.rand", || {
        // …UNLESS the pad is DERIVED from `ZKML_HIDE_SEEDS`, in which case the
        // same tensor gets the same root in every process: Route 2's
        // registered commitment (`crate::hide_seed`). Unset (the default) and
        // this is `fresh_pad` exactly as before.
        crate::hide_seed::seeded_pad(m_rows, pad_cols, evals)
    });
    // A DERIVED pad is what makes a root registered: see
    // `LigeroProverState::registered`. `pad_cols == 0` is an OPEN commitment,
    // which is nobody's registration however the seed is set.
    let registered = pad_cols > 0 && derived.is_some();
    let pad: Vec<F> = derived.unwrap_or_else(|| fresh_pad(m_rows, pad_cols));
    (pad, registered)
}

/// The commit half of [`MultilinearPcs::commit_owned_with_pad`] for
/// `LigeroPcs`, on a pad the caller drew with [`draw_pad`].
pub(crate) fn commit_owned_given_pad<F: FftField + PrimeField>(
    pcs: &LigeroPcs,
    evals: Vec<F>,
    n_vars: usize,
    pad: Vec<F>,
    pad_cols: usize,
    registered: bool,
) -> (LigeroProverState<F>, LigeroCommitment) {
    assert_eq!(evals.len(), 1usize << n_vars);
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let n_enc = 2 * m_cols;

    let mut _dp_enc = crate::gpu_dispatch::Probe::new("commit.cpu.encode");
    let mut _dp_leaf = crate::gpu_dispatch::Probe::new("sub.commit.cpu.leafhash");
    #[cfg(test)]
    census::record(true, m_rows, m_cols, pad_cols);
    let encoded: Vec<F> = crate::profile::timed("commit.cpu.encode", || {
        let enc = RsEncoder::<F>::new(m_cols);
        let mut encoded: Vec<F> = vec![F::zero(); m_rows * n_enc];
        encoded.par_chunks_mut(n_enc).enumerate().for_each_init(
            || vec![F::zero(); enc.scratch_len()],
            |scratch, (i, out)| {
                enc.encode_into_padded(
                    &evals[i * m_cols..(i + 1) * m_cols],
                    &pad[i * pad_cols..(i + 1) * pad_cols],
                    out,
                    scratch,
                );
            },
        );
        encoded
    });

    let encoded_col = crate::profile::timed("commit.cpu.colmajor", || {
        colmajor_par(m_rows, n_enc, |i, j| encoded[i * n_enc + j])
    });
    drop(encoded);
    // SPLIT, because the two halves have DIFFERENT device stories and
    // crediting the whole leaf to either bucket would be wrong:
    //
    //   * the COLUMN HASH has a kernel: `zkml_ligero_commit` returns
    //     device-computed `leaves` (`cuda/keccak_merkle.cu`), which is what
    //     `commit_gpu` passes straight into `finish_commit_gpu`;
    //   * the MERKLE FOLD above them does not: `finish_commit_gpu` calls
    //     this same host `build_tree`.
    //
    // `sub.commit.cpu.leafhash` is a `sub.` key, deliberately NOT in
    // `TRAIN_LEAF_PREFIXES`, so the keyed/residue accounting is unchanged;
    // `gpu_dispatch::SITES` names it as PART coverage of `commit.cpu.tree`
    // and the apportionment credits exactly that part to A.
    let levels = crate::profile::timed("commit.cpu.tree", || {
        let leaves = crate::profile::timed("sub.commit.cpu.leafhash", || {
            hash_leaves(n_enc, |j| hash_col(&encoded_col[j * m_rows..(j + 1) * m_rows]))
        });
        build_tree(leaves)
    });
    let root = *levels.last().unwrap().first().unwrap();

    (
        LigeroProverState {
            levels,
            encoded_col: hold(encoded_col, HeldKind::Encoding),
            msg: hold(evals, HeldKind::Message),
            pad: hold(pad, HeldKind::Pad),
            pad_cols,
            registered,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows,
            m_cols,
            n_enc,
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            gpu_msg: None,
        },
        // **THE COMMITMENT REPORTS THE PAD IT ACTUALLY GOT**, not the pad its
        // caller intended. That is what lets `verifier_boundary::statement_of`
        // read the published `HidingPolicy` off these objects instead of off a
        // parameter that could drift from them.
        LigeroCommitment { root, hide: pad_cols > 0 },
    )
}

impl<F: FftField + PrimeField> MultilinearPcs<F> for LigeroPcs {
    type Prover = LigeroProverState<F>;
    type Commitment = LigeroCommitment;
    type Proof = LigeroProof<F>;

    fn commit(&self, evals: &[F], n_vars: usize) -> (Self::Prover, Self::Commitment) {
        let msg = crate::profile::timed("sub.commit.msgcopy", || {
            crate::backend::par_to_vec(evals)
        });
        <Self as MultilinearPcs<F>>::commit_owned(self, msg, n_vars)
    }

    fn commit_with_pad(
        &self,
        evals: &[F],
        n_vars: usize,
        pad_cols: usize,
    ) -> (Self::Prover, Self::Commitment) {
        let msg = crate::profile::timed("sub.commit.msgcopy", || {
            crate::backend::par_to_vec(evals)
        });
        <Self as MultilinearPcs<F>>::commit_owned_with_pad(self, msg, n_vars, Some(pad_cols))
    }

    fn commit_owned(&self, evals: Vec<F>, n_vars: usize) -> (Self::Prover, Self::Commitment) {
        <Self as MultilinearPcs<F>>::commit_owned_with_pad(self, evals, n_vars, None)
    }

    fn commit_owned_with_pad(
        &self,
        evals: Vec<F>,
        n_vars: usize,
        pad_override: Option<usize>,
    ) -> (Self::Prover, Self::Commitment) {
        assert_eq!(evals.len(), 1usize << n_vars);
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let m_rows = 1usize << (n_vars - lc);
        // 1:1 port: draw and commit are two functions, so a twin that drew a
        // pad and then fails commits with that pad and never draws twice.
        let pad_cols = pad_override.unwrap_or(0);
        let (pad, registered) = draw_pad(m_rows, pad_cols, &evals);
        commit_owned_given_pad(self, evals, n_vars, pad, pad_cols, registered)
    }

    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        self.absorb_commitment_root(commitment, transcript);
    }

    fn open(&self, p: &Self::Prover, point: &[F], transcript: &mut Transcript) -> (F, Self::Proof) {
        // NO BASE-FIELD OPENING OF A HIDING COMMITMENT. The channel-B mask row is
        // built on `open_ext`: the only path a production hiding commitment
        // takes: and `verify_base` refuses the twin. A prover-side invariant
        // like `charge_open`, so a panic and not a `Result`.
        assert_eq!(
            p.pad_cols, 0,
            "a HIDING Ligero commitment has no base-field opening: the channel-B mask row \
             lives on `open_ext` only, and `verify_base` refuses a hiding commitment. Open \
             it at a GF(p²) point."
        );
        p.charge_open();
        let lc = zkml_reduction::hash_pcs::lc_split(point.len(), self.queries);
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        // Row-combine the original MESSAGE (RS encode is linear, so the verifier
        // checks encode(v) against the eq-combined committed CODEWORD columns).
        let mut v: Vec<F> = (0..p.m_cols)
            .map(|j| (0..p.m_rows).fold(F::zero(), |s, i| s + eq_row[i] * p.msg[i * p.m_cols + j]))
            .collect();
        // The claimed evaluation is the combination of the REAL block only: the
        // pad is not part of the multilinear. Taken before `v` grows.
        let value = dot(&v, &eq_col);
        // The pad block gets the SAME eq_row combination, appended: the verifier's
        // codeword-consistency check is against `encode(v)` over the whole padded
        // message, and RS encoding is linear, so it must see the pad's combination
        // too or nothing matches.
        v.extend((0..p.pad_cols).map(|j| {
            (0..p.m_rows).fold(F::zero(), |s, i| s + eq_row[i] * p.pad[i * p.pad_cols + j])
        }));
        transcript.absorb_bytes(&p.levels.last().unwrap()[0]);
        absorb_opening(transcript, &v);
        let cols = (0..self.queries)
            .map(|_| {
                let jq = challenge_index::<F>(transcript, p.n_enc);
                let col: Vec<F> = p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec();
                (jq, col, merkle_path(&p.levels, jq))
            })
            .collect();
        (value, LigeroProof::from_parts(v, cols))
    }

    /// **Delegates verbatim** to [`LigeroPcs::verify_base`] in
    /// `zkml_reduction::hash_pcs`, which is the whole body. The in-process caller
    /// and the out-of-process auditor therefore run the same code, and the
    /// prover crate contributes nothing to the decision.
    fn verify(
        &self,
        c: &Self::Commitment,
        point: &[F],
        value: F,
        proof: &Self::Proof,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        self.verify_base(c, point, value, proof, n_vars, transcript)
    }
}

/// **THE PROVER HALF OF THE PCS SEAM: the production path.**
///
/// Together with [`MultilinearPcs`] (base-field commit) and
/// [`MultilinearPcsExt`] (the GF(p²) verify, declared in `zkml-reduction`
/// because the auditor's crates cannot name anything here), this is the whole
/// commitment-bound surface the production prover touches. Every signature below
/// is written in ASSOCIATED TYPES, so the concrete `LigeroProverState` /
/// `LigeroCommitment` / `LigeroProofExt` appear only in the impl.
///
/// **Why it is a trait and not inherent methods.** `LigeroPcs` is defined in
/// `zkml_reduction::hash_pcs`: it is a public parameter (`T = queries`) and the
/// receiver of the two `verify_*` entry points, so it belongs on the auditor's
/// side. Rust only allows inherent impls in the crate that defines the type, so
/// everything that BUILDS a proof arrives here as a trait instead. That is the
/// honest shape: the prover is an extension of the object the auditor holds, and
/// the arrow that makes `zkml-reduction` unable to name `LigeroProverState`
/// (`tcb_scan::banned_prover_names`) is what enforces it.
///
/// Call sites need `use crate::hash_pcs::MultilinearPcsProve;` in scope, exactly
/// as they already need [`MultilinearPcs`] for `commit`.
pub trait MultilinearPcsProve: MultilinearPcsExt + MultilinearPcs<Goldilocks> {
    /// Commit `polys` (all of the same `n_vars`) as N independent commitments.
    ///
    /// Bit-exactly equal, root for root and state for state, to calling
    /// [`MultilinearPcs::commit`] once per polynomial; only the scheduling
    /// differs. Small polynomials have little internal parallelism, so the
    /// batch is parallelized ACROSS polynomials.
    fn commit_many<F: FftField + PrimeField>(
        &self,
        polys: &[&[F]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(<Self as MultilinearPcs<F>>::Prover, <Self as MultilinearPcs<F>>::Commitment)>
    where
        Self: MultilinearPcs<F>,
        // "parallelized ACROSS polynomials" is the whole point of the method, so
        // the bound is part of the contract, not an implementation leak: an impl
        // whose prover state could not cross a thread could not batch at all.
        <Self as MultilinearPcs<F>>::Prover: Send,
        <Self as MultilinearPcs<F>>::Commitment: Send;

    /// Open a base-committed multilinear (via [`MultilinearPcs::commit`] over
    /// Goldilocks) at an extension point. Returns the GF(p²) value + proof.
    ///
    /// The `ProofExt` is [`MultilinearPcsExt`]'s, so this and
    /// [`MultilinearPcsExt::verify_ext`] cannot drift apart.
    fn open_ext(
        &self,
        p: &<Self as MultilinearPcs<Goldilocks>>::Prover,
        point: &[Ext],
        transcript: &mut Transcript,
    ) -> (Ext, <Self as MultilinearPcsExt>::ProofExt);

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_gpu(
        &self,
        evals: &[Goldilocks],
        n_vars: usize,
        hide: bool,
    ) -> (
        <Self as MultilinearPcs<Goldilocks>>::Prover,
        <Self as MultilinearPcs<Goldilocks>>::Commitment,
    );

    /// GPU [`MultilinearPcsProve::commit_many`]: N same-shape polynomials, ONE launch.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_many_gpu(
        &self,
        polys: &[&[Goldilocks]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(
        <Self as MultilinearPcs<Goldilocks>>::Prover,
        <Self as MultilinearPcs<Goldilocks>>::Commitment,
    )>;
}

impl MultilinearPcsProve for LigeroPcs {
    fn commit_many<F: FftField + PrimeField>(
        &self,
        polys: &[&[F]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(<Self as MultilinearPcs<F>>::Prover, <Self as MultilinearPcs<F>>::Commitment)>
    where
        Self: MultilinearPcs<F>,
        <Self as MultilinearPcs<F>>::Prover: Send,
        <Self as MultilinearPcs<F>>::Commitment: Send,
    {
        // **THE PAD WIDTH IS DECIDED ON THIS THREAD, NOT INSIDE THE `par_iter`.**
        // It is a plain argument now, so the old hazard: `pad_len` reading a
        // THREAD-LOCAL that rayon does not propagate, leaving every batched weight
        // commit silently UNPADDED while the caller believed it had asked for
        // hiding: cannot recur. The hoist stays anyway: one `pad_len` call for the
        // batch is one answer for the batch, and two halves of one commit must not
        // be able to disagree about the matrix shape for any reason. Gated by
        // `the_batched_commit_pads_exactly_like_the_single_one`.
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        polys
            .par_iter()
            .map(|p| MultilinearPcs::<F>::commit_with_pad(self, p, n_vars, pad_cols))
            .collect()
    }

    fn open_ext(
        &self,
        p: &LigeroProverState<Goldilocks>,
        point: &[Ext],
        transcript: &mut Transcript,
    ) -> (Ext, LigeroProofExt) {
        p.charge_open();
        #[cfg(test)]
        census::record_point(&p.levels.last().unwrap()[0], point);
        let lc = zkml_reduction::hash_pcs::lc_split(point.len(), self.queries);

        let (eq_col, eq_row) = crate::profile::timed("open.eq", || {
            (eq_weights_gl2(&point[..lc]), eq_weights_gl2(&point[lc..]))
        });

        let cpu_v_body = || {
            (0..p.m_rows)
                .into_par_iter()
                .fold(
                    || vec![Ext::zero(); p.m_cols],
                    |mut acc, i| {
                        let e = eq_row[i];
                        let row = &p.msg[i * p.m_cols..(i + 1) * p.m_cols];
                        for (a, &m) in acc.iter_mut().zip(row) {
                            *a += e * lift2(m);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![Ext::zero(); p.m_cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                )
        };
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        let cpu_v = || crate::profile::timed("open.v", cpu_v_body);
        // GPU: restrict the RESIDENT message by eq_row (the row-combine = open.v),
        // transferring only the small eq-vector. CPU fold-reduce otherwise.
        // CENSUS: the open's row-combine is a dispatch site like any other and
        // was not registered: `open.v` sat in bucket C beside the commit family.
        let mut _dp_open = crate::gpu_dispatch::Probe::new("open.v");
        // H11b (1:1 port, K5) may also return the opened value `eq_col . v`.
        #[allow(unused_mut)]
        let mut v_value: Option<Ext> = None;
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        let v: Vec<Ext> = match &p.gpu_msg {
            Some(h) => {
                let mut _dp_gpu = crate::gpu_dispatch::Probe::new("open.v.gpu");
                _dp_gpu.hit();
                _dp_open.hit();
                crate::profile::timed("open.v.gpu", || {
                    match crate::gpu1to1_hook!(
                        K5,
                        "H11:k5.open_v",
                        crate::gpu1to1::k5::hook_open_v(h, &p.msg, &eq_row, p.m_rows, p.m_cols)
                    ) {
                        Some(v) => v,
                        None => h.restrict(&eq_row, p.m_rows, p.m_cols, true).expect("gpu open.v"),
                    }
                })
            }
            None => crate::profile::timed("open.v", || {
                let dev: Option<(Vec<Ext>, Option<Ext>)> = crate::gpu1to1_hook!(
                    K5,
                    "H11b:k5.open_v_host",
                    crate::gpu1to1::k5::hook_open_v_host(&p.msg, &eq_row, &eq_col, p.m_rows, p.m_cols)
                );
                match dev {
                    Some((v, val)) => {
                        _dp_open.hit();
                        v_value = val;
                        v
                    }
                    None => {
                        _dp_open.not_resident();
                        cpu_v_body()
                    }
                }
            }),
        };
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        let v: Vec<Ext> = cpu_v();
        let mut v = v;
        let value = match v_value {
            Some(x) => x,
            None => crate::profile::timed("open.value", || {
                eq_col.iter().zip(&v).fold(Ext::zero(), |s, (a, b)| s + *a * *b)
            }),
        };
        // THE HIDING PAD's row-combination, appended. See the twin in `open`: the
        // value above is the REAL block alone, the codeword consistency below is
        // over the whole padded message. `pad_cols == 0` unless `ZKML_PCS_HIDE`,
        // and then this is a no-op.
        v.extend(pad_row_combine(p, &eq_row));
        transcript.absorb_bytes(&p.levels.last().unwrap()[0]);
        // THE MASK ROW (channel B): hiding commitments only. Drawn AFTER the
        // point (it must be ⊥ `eq_col`), bound BEFORE `ρ`, `v'` and the queries;
        // then `v' = ρ·v + r`. The argument is on `absorb_mask_root_and_claim`.
        // `pad_cols == 0` (an open commitment) skips every line of it.
        let mask = (p.pad_cols > 0)
            .then(|| crate::profile::timed("open.mask", || fresh_mask_row(&eq_col, v.len(), p.n_enc)));
        if let Some(m) = &mask {
            let rho = absorb_mask_root_and_claim(transcript, &m.root(), value);
            // SERIAL over `m_cols + pad` GF(p²) elements: 2^17 of them at the
            // unembedding. Named before it is judged; `serial-loop-in-parallel-
            // code` is a repeat offender in this file and this is one of the two
            // remaining serial passes over `v`.
            crate::profile::timed("open.blend", || {
                for (x, r) in v.iter_mut().zip(&m.r) {
                    *x = rho * *x + *r;
                }
            });
        }
        crate::profile::timed("open.absorb", || absorb_opening_ext(transcript, &v));
        let (cols, mask_cols) = crate::profile::timed("open.query", || {
            // Draw all query indices sequentially (transcript order), then gather
            // the T columns + Merkle paths in parallel (independent per query).
            let jqs: Vec<usize> =
                (0..self.queries).map(|_| challenge_index::<Goldilocks>(transcript, p.n_enc)).collect();
            let cols: Vec<_> = jqs
                .par_iter()
                .map(|&jq| {
                    // contiguous column slice (column-major storage)
                    let col: Vec<Goldilocks> = p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec();
                    (jq, col, merkle_path(&p.levels, jq))
                })
                .collect();
            // The mask symbol at the SAME index, with its path in the mask tree.
            let mask_cols: Vec<_> = match &mask {
                None => Vec::new(),
                Some(m) => jqs.par_iter().map(|&jq| (m.enc[jq], merkle_path(&m.levels, jq))).collect(),
            };
            (cols, mask_cols)
        });
        let proof = crate::profile::timed("open.wire", || {
            LigeroProofExt::from_wire_parts_masked(v, cols, mask.map(|m| m.root()), mask_cols)
        });
        (value, proof)
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_gpu(
        &self,
        evals: &[Goldilocks],
        n_vars: usize,
        hide: bool,
    ) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
        use crate::gpu_ntt::ligero_commit_or_host;
        assert_eq!(evals.len(), 1usize << n_vars);
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        // Same two-step as the CPU commit: a DERIVED pad is what makes the root
        // registered, and the state records it (`LigeroProverState::registered`)
        // so the lifetime ledger is charged for registered roots ONLY.
        let derived = crate::profile::timed("commit.pad.rand", || {
            crate::hide_seed::seeded_pad(m_rows, pad_cols, evals)
        });
        let registered = pad_cols > 0 && derived.is_some();
        let pad: Vec<Goldilocks> = derived.unwrap_or_else(|| fresh_pad(m_rows, pad_cols));
        #[cfg(feature = "cuda_kernels")]
        if let Some(parts) = crate::gpu1to1_hook!(
            K5,
            "H8:k5.commit",
            crate::gpu1to1::k5::hook_commit(evals, &pad, pad_cols, m_rows, m_cols, n_enc, true, registered)
        ) {
            return crate::profile::timed("commit.finish", || {
                state_from_parts(evals.to_vec(), pad, pad_cols, registered, parts, m_rows, m_cols, n_enc)
            });
        }
        let mut padded = vec![0u64; m_rows * n_enc];
        crate::profile::timed("commit.pad", || {
            fill_padded(
                &mut padded,
                n_enc,
                m_cols,
                |i| &evals[i * m_cols..(i + 1) * m_cols],
                |i| &pad[i * pad_cols..(i + 1) * pad_cols],
            )
        });
        let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
        let (encoded_u64, leaves) = crate::profile::timed("commit.gpu.encode", || {
            ligero_commit_or_host(&padded, m_rows, n_enc).expect("gpu ligero commit")
        });
        _dp.hit();
        crate::profile::timed("commit.finish", || {
            finish_commit_gpu(
                evals.to_vec(), pad, pad_cols, registered, &encoded_u64, leaves, m_rows,
                m_cols, n_enc, true,
            )
        })
    }

    /// GPU [`MultilinearPcsProve::commit_many`]: N same-shape polynomials, ONE
    /// device launch for all N Reed-Solomon encodes.
    ///
    /// Every root is bit-identical to [`MultilinearPcsProve::commit_gpu`] (and to the CPU `commit`) ,
    /// see the module-level note: this batches WORK, not COMMITMENTS. The device
    /// side collapses `N × (3 cudaMalloc + H2D + NTT + column-hash + 2 D2H +
    /// 3 cudaFree + a full-device sync)` into one `ntt_batch_u64` over
    /// `N · m_rows` rows, which is also the only way the encode saturates the GPU
    /// at weight shapes this small (`n_vars = 17` is 512 rows of 512). The column
    /// hash moves to the host, where it is parallel over `N · n_enc` columns and
    /// reads a buffer that had to come back to the host anyway (the prover state
    /// needs the column-major codeword for every later open).
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_many_gpu(
        &self,
        polys: &[&[Goldilocks]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(LigeroProverState<Goldilocks>, LigeroCommitment)> {
        if polys.is_empty() {
            return Vec::new();
        }
        if polys.len() == 1 {
            return vec![self.commit_gpu(polys[0], n_vars, hide)];
        }
        let n = 1usize << n_vars;
        assert!(polys.iter().all(|p| p.len() == n), "commit_many_gpu: all polys must share n_vars");
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        // Cap the transient padded/codeword buffer (host AND device) so a caller
        // that hands over a whole model's worth of weights cannot blow up memory.
        // `ZKML_COMMIT_BATCH_MB` overrides; 0 disables batching entirely, which is
        // the no-rebuild A/B against the one-launch-per-commit path.
        let budget_mb: usize = std::env::var("ZKML_COMMIT_BATCH_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        let per_poly_bytes = m_rows * n_enc * 8;
        let max_b = (budget_mb * 1024 * 1024) / per_poly_bytes.max(1);
        if max_b < polys.len() {
            return polys
                .chunks(max_b.max(1))
                .flat_map(|c| self.commit_many_gpu(c, n_vars, hide))
                .collect();
        }
        let b = polys.len();

        // ONE fresh pad per POLYNOMIAL, not one per batch: each commitment must be
        // an independent random object or the batch shares a mask.
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        let derived: Vec<Option<Vec<Goldilocks>>> = crate::profile::timed("commit.pad.rand", || {
            (0..b).map(|p| crate::hide_seed::seeded_pad(m_rows, pad_cols, polys[p])).collect()
        });
        // ONE answer for the batch: every poly in it saw the same scope and the
        // same seed, so a split would mean a commit disagreeing with itself.
        let registered = pad_cols > 0 && derived.iter().all(|d| d.is_some());
        let pads: Vec<Vec<Goldilocks>> =
            derived.into_iter().map(|d| d.unwrap_or_else(|| fresh_pad(m_rows, pad_cols))).collect();
        #[cfg(feature = "cuda_kernels")]
        if let Some(parts) = crate::gpu1to1_hook!(
            K5,
            "H9:k5.commit_many",
            crate::gpu1to1::k5::hook_commit_many(polys, &pads, pad_cols, m_rows, m_cols, n_enc, registered)
        ) {
            return crate::profile::timed("commit.finish", || {
                parts
                    .into_iter()
                    .zip(polys)
                    .zip(pads)
                    .map(|((pt, p), pd)| {
                        state_from_parts(p.to_vec(), pd, pad_cols, registered, pt, m_rows, m_cols, n_enc)
                    })
                    .collect()
            });
        }
        let mut padded = crate::backend::d2h_dest::<u64>(b * m_rows * n_enc);
        crate::profile::timed("commit.pad", || {
            fill_padded(
                &mut padded,
                n_enc,
                m_cols,
                |r| {
                    let (p, i) = (r / m_rows, r % m_rows);
                    &polys[p][i * m_cols..(i + 1) * m_cols]
                },
                |r| {
                    let (p, i) = (r / m_rows, r % m_rows);
                    &pads[p][i * pad_cols..(i + 1) * pad_cols]
                },
            )
        });
        let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
        crate::profile::timed("commit.gpu.encode", || {
            crate::gpu_ntt::ntt_batch_u64(&mut padded, b * m_rows, n_enc).expect("gpu batched RS encode")
        });
        _dp.hit();

        let stride = m_rows * n_enc;
        let mut out: Vec<(LigeroProverState<Goldilocks>, LigeroCommitment)> =
            crate::profile::timed("commit.finish", || {
                padded
                    .par_chunks(stride)
                    .zip(polys.par_iter())
                    .zip(pads.into_par_iter())
                    .map(|((enc, p), pd)| {
                        finish_commit_gpu(
                            p.to_vec(), pd, pad_cols, registered, enc, None, m_rows, m_cols, n_enc,
                            false,
                        )
                    })
                    .collect()
            });
        crate::profile::timed("commit.register", || {
            for (st, p) in out.iter_mut().zip(polys) {
                if !keep_device_msg() {
                    continue;
                }
                let msg_u64: Vec<u64> = p.par_iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
                st.0.gpu_msg = crate::gpu_ntt::GpuMatrix::register(&msg_u64);
            }
        });
        out
    }
}

/// Rows laid out for the size-`n_enc` batched NTT, filled in parallel over rows.
/// `dst` is `n_rows_total × n_enc`, `row(r)` yields the `m_cols` message
/// coefficients of global row `r`, and `pad(r)` its HIDING PAD coefficients
/// (empty unless `zkml_reduction::hash_pcs::pcs_hiding`). Everything past
/// `m_cols + pad` is zero.
///
/// The GPU path needs no analogue of `RsEncoder::encode_into_padded`: it runs a
/// full size-`n_enc` transform over the laid-out row, so the pad is just more
/// coefficients.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn fill_padded<'a, R, P>(dst: &mut [u64], n_enc: usize, m_cols: usize, row: R, pad: P)
where
    R: Fn(usize) -> &'a [Goldilocks] + Sync,
    P: Fn(usize) -> &'a [Goldilocks] + Sync,
{
        use crate::gpu_ntt::to_u64;
        dst.par_chunks_mut(n_enc).enumerate().for_each(|(r, out)| {
            out[m_cols..].fill(0);
            for (slot, &m) in out[..m_cols].iter_mut().zip(row(r)) {
                *slot = to_u64(m);
            }
            for (slot, &m) in out[m_cols..].iter_mut().zip(pad(r)) {
                *slot = to_u64(m);
            }
        });
    }

    /// Finish one commit from its row-major canonical-u64 codeword: leaves ->
    /// Merkle levels -> column-major codeword -> resident message.
    ///
    /// `leaves` is `Some` when the device already produced them (`ligero_commit`
    /// hashes the columns on the GPU); the batched path hashes them here instead,
    /// from the codeword it already has on the host, which is byte-identical.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn finish_commit_gpu(
        evals: Vec<Goldilocks>,
        pad: Vec<Goldilocks>,
        pad_cols: usize,
        registered: bool,
        enc: &[u64],
        leaves: Option<Vec<[u8; 32]>>,
        m_rows: usize,
        m_cols: usize,
        n_enc: usize,
        register: bool,
    ) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
        let leaves =
            leaves.unwrap_or_else(|| hash_leaves(n_enc, |j| hash_col_strided_u64(enc, j, m_rows, n_enc)));
        let levels = build_tree(leaves);
        let root = *levels.last().unwrap().first().unwrap();

        let encoded_col = colmajor_par(m_rows, n_enc, |i, j| Goldilocks::from(enc[i * n_enc + j]));
        // Register the message resident on the GPU (once), so per-token opens
        // restrict it via gl2_restrict without re-uploading the weight.
        let gpu_msg = if register && keep_device_msg() {
            let msg_u64: Vec<u64> = evals.par_iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
            crate::gpu_ntt::GpuMatrix::register(&msg_u64)
        } else {
            None
        };
        (
            LigeroProverState {
                levels,
                encoded_col: hold(encoded_col, HeldKind::Encoding),
                msg: hold(evals, HeldKind::Message),
                pad: hold(pad, HeldKind::Pad),
                pad_cols,
                registered,
                opens: std::sync::atomic::AtomicUsize::new(0),
                m_rows,
                m_cols,
                n_enc,
                gpu_msg,
            },
            // THE COMMITMENT REPORTS THE PAD IT ACTUALLY GOT: the CPU
            // sibling's rule at `:992`, and `pad_cols` is this function's own
            // argument, so the two cannot drift.
            LigeroCommitment { root, hide: pad_cols > 0 },
        )
    }

/// Build the prover state from the parts a 1:1 K5 twin returns: the
/// struct literal of [`finish_commit_gpu`], root = last level.
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_from_parts(
    evals: Vec<Goldilocks>,
    pad: Vec<Goldilocks>,
    pad_cols: usize,
    registered: bool,
    parts: crate::gpu1to1::k5::CommitParts,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
    let crate::gpu1to1::k5::CommitParts { levels, encoded_col, gpu_msg } = parts;
    let root = *levels.last().unwrap().first().unwrap();
    (
        LigeroProverState {
            levels,
            encoded_col,
            msg: hold(evals, HeldKind::Message),
            pad: hold(pad, HeldKind::Pad),
            pad_cols,
            registered,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows,
            m_cols,
            n_enc,
            gpu_msg,
        },
        LigeroCommitment { root, hide: pad_cols > 0 },
    )
}

/// Commit an owned message on the device if `gpu`, else or on error on the CPU.
pub fn commit_owned_maybe_gpu(
    pcs: &LigeroPcs,
    msg: Vec<Goldilocks>,
    n_vars: usize,
    hide: bool,
    gpu: bool,
) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    if gpu {
        return match try_commit_gpu_owned(pcs, msg, n_vars, hide) {
            Ok(out) => out,
            // The fallback commits on the pad already drawn: one draw per commit.
            Err((msg, pad, pad_cols, registered)) => {
                commit_owned_given_pad(pcs, msg, n_vars, pad, pad_cols, registered)
            }
        };
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let _ = gpu;
    MultilinearPcs::<Goldilocks>::commit_owned_with_pad(
        pcs,
        msg,
        n_vars,
        Some(zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide)),
    )
}

/// The device arm of [`commit_owned_maybe_gpu`]: on a device error, `Err` with
/// the message and the drawn pad `(msg, pad, pad_cols, registered)`.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[allow(clippy::type_complexity)]
fn try_commit_gpu_owned(
    pcs: &LigeroPcs,
    msg: Vec<Goldilocks>,
    n_vars: usize,
    hide: bool,
) -> Result<(LigeroProverState<Goldilocks>, LigeroCommitment), (Vec<Goldilocks>, Vec<Goldilocks>, usize, bool)> {
    assert_eq!(msg.len(), 1usize << n_vars);
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let n_enc = 2 * m_cols;
    let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide);
    let (pad, registered) = draw_pad(m_rows, pad_cols, &msg);
    #[cfg(feature = "cuda_kernels")]
    if let Some(parts) = crate::gpu1to1_hook!(
        K5,
        "H10:k5.commit",
        crate::gpu1to1::k5::hook_commit(&msg, &pad, pad_cols, m_rows, m_cols, n_enc, false, registered)
    ) {
        return Ok(crate::profile::timed("commit.finish", || {
            state_from_parts(msg, pad, pad_cols, registered, parts, m_rows, m_cols, n_enc)
        }));
    }
    let mut buf = vec![0u64; m_rows * n_enc];
    crate::profile::timed("commit.pad", || {
        fill_padded(
            &mut buf,
            n_enc,
            m_cols,
            |i| &msg[i * m_cols..(i + 1) * m_cols],
            |i| &pad[i * pad_cols..(i + 1) * pad_cols],
        )
    });
    let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
    let leaves = match crate::profile::timed("commit.gpu.encode", || {
        #[cfg(test)]
        if census::device_err_forced() {
            return Err(-1);
        }
        crate::gpu_ntt::ligero_commit_in_place(&mut buf, m_rows, n_enc)
    }) {
        Ok(leaves) => leaves,
        Err(rc) => {
            _dp.launch_failed_rc(rc);
            return Err((msg, pad, pad_cols, registered));
        }
    };
    _dp.hit();
    #[cfg(test)]
    census::record(true, m_rows, m_cols, pad_cols);
    Ok(crate::profile::timed("commit.finish", || {
        finish_commit_gpu(msg, pad, pad_cols, registered, &buf, Some(leaves), m_rows, m_cols, n_enc, false)
    }))
}

// ---------------------------------------------------------------------------
// Hyrax/Pedersen adapter over the existing pcs module.
// ---------------------------------------------------------------------------

pub struct HyraxPcs<G: CurveGroup> {
    pub params: PcsParams<G>,
}
pub struct HyraxProverState<F: PrimeField> {
    evals: Vec<F>,
    n_row: usize,
    n_col: usize,
}

impl<G: CurveGroup> MultilinearPcs<G::ScalarField> for HyraxPcs<G> {
    type Prover = HyraxProverState<G::ScalarField>;
    type Commitment = MatrixCommitment<G>;
    type Proof = EvalProof<G::ScalarField>;

    fn commit(&self, evals: &[G::ScalarField], n_vars: usize) -> (Self::Prover, Self::Commitment) {
        // n_col is fixed by the params' generator count (2^n_col); rows take the
        // rest. The opened MLE value is split-independent, so any n_col works.
        let n_col = self.params.col_generators.len().trailing_zeros() as usize;
        assert!(n_col <= n_vars, "params too wide for this poly");
        let n_row = n_vars - n_col;
        let commitment = pcs::commit(&self.params, evals, n_row, n_col);
        (HyraxProverState { evals: evals.to_vec(), n_row, n_col }, commitment)
    }
    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        pcs::absorb_commitment(transcript, commitment);
    }
    fn open(&self, p: &Self::Prover, point: &[G::ScalarField], _t: &mut Transcript) -> (G::ScalarField, Self::Proof) {
        pcs::open(&p.evals, p.n_row, p.n_col, point)
    }
    fn verify(
        &self,
        c: &Self::Commitment,
        point: &[G::ScalarField],
        value: G::ScalarField,
        proof: &Self::Proof,
        _n_vars: usize,
        _t: &mut Transcript,
    ) -> bool {
        pcs::verify(&self.params, c, point, value, proof).is_ok()
    }
}

/// **TEST-ONLY COMMIT/OPEN CENSUS**: which code path commits and opens which
/// Ligero shape, with or without a pad. Off unless a test arms it
/// ([`census::arm`]); the site is the first `zkml` frame of a backtrace that is
/// not this file, so it names the FAMILY without threading a label through
/// every call site. Process-global, so the one test that reads it
/// (`redteam_acthide::activation_opening_census`) is `#[ignore]` and run alone.
#[cfg(test)]
pub(crate) mod census {
    use std::sync::{atomic::AtomicBool, atomic::Ordering, Mutex};
    static ON: AtomicBool = AtomicBool::new(false);
    /// `(is_commit, site, m_rows, m_cols, pad_cols)`.
    pub(crate) static LOG: Mutex<Vec<(bool, String, usize, usize, usize)>> = Mutex::new(Vec::new());
    pub(crate) fn arm(on: bool) {
        ON.store(on, Ordering::SeqCst);
    }

    thread_local! {
        static POINTS_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(crate) static POINTS: Mutex<Vec<([u8; 32], Vec<crate::goldilocks::Ext>)>> =
        Mutex::new(Vec::new());
    pub(crate) fn arm_points(on: bool) {
        POINTS_ON.with(|c| c.set(on));
    }
    thread_local! {
        static DEVICE_ERR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    /// Force device data-column commits on this thread to fail.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn force_device_err(on: bool) {
        DEVICE_ERR.with(|c| c.set(on));
    }
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn device_err_forced() -> bool {
        DEVICE_ERR.with(|c| c.get())
    }
    pub(crate) fn record_point(root: &[u8; 32], point: &[crate::goldilocks::Ext]) {
        if POINTS_ON.with(|c| c.get()) {
            POINTS.lock().unwrap().push((*root, point.to_vec()));
        }
    }
    pub(crate) fn record(commit: bool, m_rows: usize, m_cols: usize, pad: usize) {
        if !ON.load(Ordering::Relaxed) {
            return;
        }
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let site = bt
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("zkml_proto::") || l.contains("zkml_reduction::"))
            .filter(|l| !l.contains("hash_pcs") && !l.contains("census") && !l.contains("::profile::"))
            .take(2)
            .map(|l| {
                let s = l.split_once(": ").map_or(l, |x| x.1);
                // keep `module::fn`, drop the hash suffix and the crate prefix
                let s = s.rsplit_once("::h").map_or(s, |x| x.0);
                s.trim_start_matches("zkml_proto::").trim_start_matches("zkml_reduction::").to_string()
            })
            .collect::<Vec<_>>()
            .join(" < ");
        LOG.lock().unwrap().push((commit, site, m_rows, m_cols, pad));
    }
}

/// Tests: the hiding pad and the commit's `registered` answer.
#[cfg(test)]
impl<F: FftField> LigeroProverState<F> {
    pub(crate) fn pad_for_test(&self) -> (&[F], bool) {
        (&self.pad, self.registered)
    }

    /// Which of (message, pad, codeword) are pinned store entries (R-12 (b0)).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn held_for_test(&self) -> [bool; 3] {
        [self.msg.is_pinned(), self.pad.is_pinned(), self.encoded_col.is_pinned()]
    }

    /// True if the state keeps a device copy of its message (`gpu_msg`).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn has_gpu_msg_for_test(&self) -> bool {
        self.gpu_msg.is_some()
    }
}
