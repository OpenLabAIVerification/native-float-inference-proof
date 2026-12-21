use crate::goldilocks::{challenge_goldilocks2, eq_eval as eq_point, lift, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::sumcheck_ext::{verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

/// Chunk size for [`batch_inverse`]. Large enough that the one inversion per
/// chunk is amortised to nothing, small enough that rayon has work to spread.
pub const INV_CHUNK: usize = 8192;

#[inline]
pub fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
}

/// **NOT big-endian, and now NOT a separate body (#109 P1).** TCB_SPLIT_MAP
/// §10.6.2 refused to merge this copy as "BIG-ENDIAN". It was not: iterating
/// `z.iter().rev()` while pushing `(1−zi, zi)` interleaved makes each newly
/// consumed coordinate the NEW LOW BIT, so after the last one (`z[0]`) index
/// bit `j` ↔ `z[j]`: little-endian, the same tensor as
/// [`crate::goldilocks::eq_weights`], element for element (the product order
/// differs, which in a field changes nothing).
/// `goldilocks::tests::the_parallel_eq_weights_is_the_serial_body_element_for_element`
/// compares this old body, verbatim, against the shared one positionally. It
/// was serial and sat inside `cwexp.zc_build` and `arg.ccast_lean`; delegating
/// gives it the parallel arm.
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// A field element viewed as a hash key: its raw limbs, which are a bijection
/// with the value (arkworks keeps `Fp` canonical in Montgomery form).
pub trait LimbKey: Copy + PartialEq {
    fn mix(self) -> u64;
}

impl LimbKey for u64 {
    #[inline]
    fn mix(self) -> u64 {
        self.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32
    }
}

impl LimbKey for u128 {
    #[inline]
    fn mix(self) -> u64 {
        ((self as u64) ^ ((self >> 64) as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32
    }
}

#[cfg(feature = "field_k3")]
impl LimbKey for [u64; 3] {
    #[inline]
    fn mix(self) -> u64 {
        (self[0] ^ self[1].rotate_left(21) ^ self[2].rotate_left(42)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            >> 32
    }
}

/// `EMPTY` in the index half of a slot. Table lengths are asserted below it.
const IDX_EMPTY: u32 = u32::MAX;

struct LimbIndex {
    mask: usize,
    slots: Vec<u32>,
}

impl LimbIndex {
    fn build<T: Copy, K: LimbKey>(src: &[T], key: &impl Fn(T) -> K) -> Self {
        let n = src.len();
        assert!(n < IDX_EMPTY as usize, "lookup table longer than u32::MAX-1 entries");
        let cap = (2 * n.max(1)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![IDX_EMPTY; cap];
        for (j, &v) in src.iter().enumerate() {
            let k = key(v);
            let mut p = (k.mix() as usize) & mask;
            // Last duplicate wins: `HashMap::from_iter`'s overwrite, kept
            // because the resulting counts are absorbed into the transcript.
            while slots[p] != IDX_EMPTY && key(src[slots[p] as usize]) != k {
                p = (p + 1) & mask;
            }
            slots[p] = j as u32;
        }
        Self { mask, slots }
    }

    #[inline]
    fn get<T: Copy, K: LimbKey>(&self, src: &[T], key: &impl Fn(T) -> K, k: K) -> Option<u32> {
        let mut p = (k.mix() as usize) & self.mask;
        loop {
            let s = self.slots[p];
            if s == IDX_EMPTY {
                return None;
            }
            if key(src[s as usize]) == k {
                return Some(s);
            }
            p = (p + 1) & self.mask;
        }
    }
}

const HIST_MAX_ENTRIES: usize = 1 << 18;

fn count_by_witness_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: &(impl Fn(T) -> K + Sync),
    m: &mut [u64],
) -> Option<()> {
    use std::sync::atomic::{AtomicU32, Ordering};
    assert!(table.len() < u32::MAX as usize, "table longer than u32::MAX-1 entries");
    assert_eq!(m.len(), table.len(), "accumulator must be table-length");
    // Canonical id of a value = the LAST position in `w` that carries it.
    let idx = LimbIndex::build(w, key);
    let mut cnt = vec![0u64; w.len()];
    for &v in w {
        cnt[idx.get(w, key, key(v)).expect("w is indexed by itself") as usize] += 1;
    }
    // `0` = not present; otherwise the table position PLUS ONE, so that
    // `fetch_max` can use zero as the sentinel.
    let last: Vec<AtomicU32> = (0..w.len()).map(|_| AtomicU32::new(0)).collect();
    table.par_iter().enumerate().for_each(|(j, &t)| {
        if let Some(c) = idx.get(w, key, key(t)) {
            last[c as usize].fetch_max(j as u32 + 1, Ordering::Relaxed);
        }
    });
    for (c, &n) in cnt.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let j = last[c].load(Ordering::Relaxed);
        if j == 0 {
            return None; // a witness value that is in no table position
        }
        m[j as usize - 1] += n;
    }
    Some(())
}

/// Probe a TABLE-indexed `idx` once per witness element and add the hits into
/// `m`. `O(|w|)`: the table is never scanned.
///
/// The parallel part collects positions only; the accumulation is SERIAL and in
/// witness order, so the vector does not depend on rayon's split. It would not
/// anyway: the counts are integers: but the counts are absorbed into the
/// transcript and a thread-count-dependent `m` is not worth the argument.
/// `w` is read through `at(i)`, `i < n`, so a caller can hand a VIRTUAL witness
/// (#109 P5): same values, same order, same counts as a slice.
fn probe_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    idx: &LimbIndex,
    n: usize,
    at: impl Fn(usize) -> T + Sync,
    table: &[T],
    key: &(impl Fn(T) -> K + Sync),
    m: &mut [u64],
) -> Option<()> {
    let js: Vec<u32> =
        (0..n).into_par_iter().map(|i| idx.get(table, key, key(at(i)))).collect::<Option<_>>()?;
    for &j in &js {
        m[j as usize] += 1;
    }
    Some(())
}

/// [`count`], accumulating into a caller-supplied table-length `m`. Same branch
/// choice, same counts; `m` is unspecified when this returns `None`.
fn count_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: impl Fn(T) -> K + Sync,
    m: &mut [u64],
) -> Option<()> {
    let _g = crate::profile::scope("ccl.logup.mult");
    assert_eq!(m.len(), table.len(), "accumulator must be table-length");
    if table.len() > HIST_MAX_ENTRIES && table.len() > w.len() {
        return count_by_witness_into(w, table, &key, m);
    }
    let idx = LimbIndex::build(table, &key);

    if table.len() > HIST_MAX_ENTRIES {
        return probe_into(&idx, w.len(), |i| w[i], table, &key, m);
    }

    let chunk = w.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let parts: Vec<Vec<u64>> = w
        .par_chunks(chunk)
        .map(|c| {
            let mut part = vec![0u64; table.len()];
            for &v in c {
                part[idx.get(table, &key, key(v))? as usize] += 1;
            }
            Some(part)
        })
        .collect::<Option<_>>()?;
    for p in parts {
        for (a, b) in m.iter_mut().zip(&p) {
            *a += b;
        }
    }
    Some(())
}

/// Count `table` hits among `w`. `None` if any witness value is out of table.
fn count<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: impl Fn(T) -> K + Sync,
) -> Option<Vec<u64>> {
    let mut m = vec![0u64; table.len()];
    count_into(w, table, key, &mut m)?;
    Some(m)
}

#[inline]
fn base_key(x: B) -> u64 {
    x.0 .0[0]
}

/// Multiplicity of each `table` entry among the witness values `w`, or `None` if
/// any witness value is out of table. See the block comment above.
pub fn multiplicities(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    #[cfg(any(test, feature = "test-support"))]
    if forging() {
        return Some(count_skip_off_table(w, table, base_key));
    }
    count(w, table, base_key)
}

/// [`multiplicities`] over GF(p²): `logup_float_cast`'s RLC'd valid-pair table.
pub fn multiplicities_ext(w: &[E], table: &[E]) -> Option<Vec<u64>> {
    #[cfg(any(test, feature = "test-support"))]
    if forging() {
        return Some(count_skip_off_table(w, table, ext_key));
    }
    count(w, table, ext_key)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// TEST-ONLY cheating prover: drop out-of-table witness values from `m`.
    pub static FORGE_SKIP_OFF_TABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True while a test runs the cheating prover; always false in a release build.
#[inline]
pub fn forging() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        FORGE_SKIP_OFF_TABLE.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Serial count, last table position wins, out-of-table values skipped.
#[cfg(any(test, feature = "test-support"))]
fn count_skip_off_table<T: Copy, K: std::hash::Hash + Eq>(w: &[T], table: &[T], key: impl Fn(T) -> K) -> Vec<u64> {
    let pos: std::collections::HashMap<K, usize> = table.iter().enumerate().map(|(j, &t)| (key(t), j)).collect();
    let mut m = vec![0u64; table.len()];
    for &v in w {
        if let Some(&j) = pos.get(&key(v)) {
            m[j] += 1;
        }
    }
    m
}

/// [`multiplicities_ext`] ADDED INTO `m`: the shape for a caller that sums one
/// vector per block over a table it holds for the whole layer
/// (`committed_wide_exp::prove_wexp_shared_lookup`). Bit-identical to summing
/// the returned vectors; `m` is unspecified when this returns `None`.
pub fn multiplicities_ext_into(w: &[E], table: &[E], m: &mut [u64]) -> Option<()> {
    count_into(w, table, ext_key, m)
}

pub struct ExtTableIndex<'a> {
    table: &'a [E],
    idx: LimbIndex,
}

impl<'a> ExtTableIndex<'a> {
    pub fn new(table: &'a [E]) -> Self {
        let _g = crate::profile::scope("ccl.logup.table_index");
        Self { table, idx: LimbIndex::build(table, &ext_key) }
    }

    /// Bytes the index holds for as long as it is alive: `2·|table|` rounded up
    /// to a power of two, four bytes a slot. Transient, and paid once per layer.
    pub fn index_bytes(&self) -> usize {
        std::mem::size_of_val(&self.idx.slots[..])
    }

    /// [`multiplicities_ext_into`] against the prebuilt index. `m` must be
    /// table-length and is unspecified when this returns `None`.
    pub fn multiplicities_into(&self, w: &[E], m: &mut [u64]) -> Option<()> {
        self.multiplicities_into_at(w.len(), |i| w[i], m)
    }

    /// [`Self::multiplicities_into`] over a witness read through `at(i)`,
    /// `i < n`: never materialised (#109 P5).
    pub fn multiplicities_into_at(
        &self,
        n: usize,
        at: impl Fn(usize) -> E + Sync,
        m: &mut [u64],
    ) -> Option<()> {
        let _g = crate::profile::scope("ccl.logup.mult");
        assert_eq!(m.len(), self.table.len(), "accumulator must be table-length");
        probe_into(&self.idx, n, at, self.table, &ext_key, m)
    }
}

#[cfg(not(feature = "field_k3"))]
#[inline]
fn ext_key(x: E) -> u128 {
    (base_key(x.c0) as u128) | ((base_key(x.c1) as u128) << 64)
}

/// All 3 limbs: a 2-limb key would equate elements that differ only in `c2`.
#[cfg(feature = "field_k3")]
#[inline]
fn ext_key(x: E) -> [u64; 3] {
    [base_key(x.c0), base_key(x.c1), base_key(x.c2)]
}

pub fn rhs_sum(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    let _g = crate::profile::scope("ccl.logup.rhs_sum");
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    let dens: Vec<E> = hits.iter().map(|&j| alpha - lift(table[j])).collect();
    let invs = batch_inverse(&dens)?;
    let mut s = E::zero();
    for (&j, &iv) in hits.iter().zip(&invs) {
        s += lift(B::from(m[j])) * iv;
    }
    Some(s)
}

pub fn rhs_sum_ext(alpha: E, table: &[E], m: &[u64]) -> Option<E> {
    let _g = crate::profile::scope("ccl.logup.rhs_sum");
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    let dens: Vec<E> = hits.iter().map(|&j| alpha - table[j]).collect();
    let invs = batch_inverse(&dens)?;
    let mut s = E::zero();
    for (&j, &iv) in hits.iter().zip(&invs) {
        s += lift(B::from(m[j])) * iv;
    }
    Some(s)
}

pub fn absorb_logup_public(transcript: &mut Transcript, table: &[B], m: &[u64]) {
    absorb_logup_shape(transcript, table.len(), m);
}

pub fn absorb_logup_public_ext(transcript: &mut Transcript, table: &[E], m: &[u64]) {
    absorb_logup_shape(transcript, table.len(), m);
}

/// The shared body of [`absorb_logup_public`] and [`absorb_logup_public_ext`]:
/// the two lengths, the nonzero count, then the nonzero `(index, count)` pairs.
fn absorb_logup_shape(transcript: &mut Transcript, table_len: usize, m: &[u64]) {
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    transcript.absorb_u64s(&[table_len as u64, m.len() as u64, hits.len() as u64]);
    let mut pairs = Vec::with_capacity(hits.len() * 2);
    for &j in &hits {
        pairs.push(j as u64);
        pairs.push(m[j]);
    }
    transcript.absorb_u64s(&pairs);
}

static BATCH_INV_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_batch_inverse(on: bool) {
    BATCH_INV_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn batch_inverse(v: &[E]) -> Option<Vec<E>> {
    if !BATCH_INV_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return v.iter().map(|x| x.inverse()).collect();
    }
    let out: Option<Vec<Vec<E>>> = v
        .par_chunks(INV_CHUNK)
        .map(|chunk| {

            let mut prefix = Vec::with_capacity(chunk.len());
            let mut acc = E::one();
            for &x in chunk {
                acc *= x;
                prefix.push(acc);
            }
            let mut inv = acc.inverse()?;
            let mut res = vec![E::zero(); chunk.len()];
            for i in (0..chunk.len()).rev() {
                let pre = if i == 0 { E::one() } else { prefix[i - 1] };
                res[i] = inv * pre;
                inv *= chunk[i];
            }
            Some(res)
        })
        .collect();
    Some(out?.concat())
}

/// A [`LogupInst`] with the witness column's commitment and opening removed.
pub struct LogupInstVirtual {
    pub multiplicities: Vec<u64>,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    pub h0_b: E,
    pub h1_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h` (`h = h0 + X h1 + X^2 h2`).
    #[cfg(feature = "field_k3")]
    pub h2: HelperCol2,
}

/// The `c2` helper column of a `field_k3` [`LogupInstVirtual`].
#[cfg(feature = "field_k3")]
pub struct HelperCol2 {
    pub comm: LigeroCommitment,
    pub a: E,
    pub a_proof: LigeroProofExt,
    pub b: E,
    pub b_proof: LigeroProofExt,
}

/// `h(pt_a)` and `h(pt_b)` from the opened helper columns, `sum_i X^i h_i`.
fn helper_values(inst: &LogupInstVirtual) -> (E, E) {
    let a = inst.h0_a + ext_unit() * inst.h1_a;
    let b = inst.h0_b + ext_unit() * inst.h1_b;
    #[cfg(feature = "field_k3")]
    let (a, b) = {
        let x2 = crate::goldilocks::ext_basis(2);
        (a + x2 * inst.h2.a, b + x2 * inst.h2.b)
    };
    (a, b)
}

/// Verifier mirror for [`prove_logup_virtual`]. Returns `(pt_b, w(pt_b))`: the
/// value the witness MLE **must** take, solved from the well-formedness identity
/// `prod_b = eq(τ, pt_b)·h(pt_b)·(α − w(pt_b))`. The caller is what binds it: it
/// must equal the caller's own reconstruction from the committed constituents,
/// or the lookup was about a different column.
pub fn verify_logup_virtual(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &inst.multiplicities)?;
    pcs.absorb_commitment_root(&inst.h0_comm, transcript);
    pcs.absorb_commitment_root(&inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    pcs.absorb_commitment_root(&inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    if !pcs.verify_ext(&inst.h0_comm, &pt_a, inst.h0_a, &inst.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_a, inst.h1_a, &inst.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_a, inst.h2.a, &inst.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h0_comm, &pt_b, inst.h0_b, &inst.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_b, inst.h1_b, &inst.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_b, inst.h2.b, &inst.h2.b_proof, n_vars, transcript) {
        return None;
    }
    let (ha_open, h_b) = helper_values(inst);
    if ha_open != h_a {
        return None;
    }
    let denom = eq_point(&tau, &pt_b) * h_b;
    // `eq(τ, pt_b) = 0` or `h(pt_b) = 0` would leave `w(pt_b)` undetermined and
    // the lookup unbound. Both are negligible for an honest prover, and neither
    // is something to accept: refuse rather than guess.
    let inv = denom.inverse()?;
    let w_b = alpha - prod_b * inv;
    Some((pt_b, w_b))
}

/// Verifier mirror for `prove_logup_virtual_ext`: [`verify_logup_virtual`] over a
/// GF(p²)-valued table. Returns `(pt_b, w(pt_b))`; the caller must still tie
/// `w(pt_b)` to its own reconstruction from the committed constituents.
pub fn verify_logup_virtual_ext(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    verify_logup_virtual_ext_hiding(table, n_vars, pcs, transcript, inst, false)
}

/// The `h0`/`h1` helper columns are committed at `n_vars +` this many zero
/// coordinates, so a hiding pad is a promise even below `lc_split`'s floor
/// (`committed_rowscale::n_pad_vars`'s idiom). Zero when `hide` is false: the
/// open arm commits the unextended column, byte-identical to before.
pub fn helper_pad_vars(n_vars: usize, queries: usize, hide: bool) -> usize {
    crate::committed_rowscale::n_pad_vars(n_vars, queries, hide)
}

/// `p ‖ 0^e`: a claim on a column is the same claim on its zero-extension.
pub fn zero_extended(p: &[E], e: usize) -> Vec<E> {
    let mut q = p.to_vec();
    q.resize(p.len() + e, E::zero());
    q
}

pub fn verify_logup_virtual_ext_hiding(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
    hide: bool,
) -> Option<(Vec<E>, E)> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public_ext(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum_ext(alpha, table, &inst.multiplicities)?;
    pcs.absorb_commitment_root(&inst.h0_comm, transcript);
    pcs.absorb_commitment_root(&inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    pcs.absorb_commitment_root(&inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    let h0c = LigeroCommitment::with_hiding(inst.h0_comm.root, hide);
    let h1c = LigeroCommitment::with_hiding(inst.h1_comm.root, hide);
    #[cfg(feature = "field_k3")]
    let h2c = LigeroCommitment::with_hiding(inst.h2.comm.root, hide);
    let (xa, xb, nv) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e), n_vars + e);
    if !pcs.verify_ext(&h0c, &xa, inst.h0_a, &inst.h0_a_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h1c, &xa, inst.h1_a, &inst.h1_a_proof, nv, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&h2c, &xa, inst.h2.a, &inst.h2.a_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h0c, &xb, inst.h0_b, &inst.h0_b_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h1c, &xb, inst.h1_b, &inst.h1_b_proof, nv, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&h2c, &xb, inst.h2.b, &inst.h2.b_proof, nv, transcript) {
        return None;
    }
    let (ha_open, h_b) = helper_values(inst);
    if ha_open != h_a {
        return None;
    }
    let denom = eq_point(&tau, &pt_b) * h_b;
    let inv = denom.inverse()?;
    let w_b = alpha - prod_b * inv;
    Some((pt_b, w_b))
}
