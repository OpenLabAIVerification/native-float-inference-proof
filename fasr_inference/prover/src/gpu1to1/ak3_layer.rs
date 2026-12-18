//! Staged k = 3 device prover of the new arguments on the AK3 engine.

use crate::gpu1to1::ak3::{Class, DevBuf, E3, Eng, MONO_WORDS, ONE, Sc, ScrubBuf, Tab, ZERO};
use crate::gpu1to1::ak3_b1 as b1d;
use zkml_reduction::fasr_next::b1 as b1r;
use std::collections::BTreeMap;
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::cast_table::{CodeTable, code_bits_of};
use zkml_reduction::fasr_next::exp::{self as xp, ExpBlockProof, ExpEpiProof, ExpHeadProof, ExpLayer, ExpProof};
use zkml_reduction::fasr_next::field::{B, ChallengeField, canon, embed, embed_i128};
use zkml_reduction::fasr_next::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use zkml_reduction::fasr_next::ft::{FtBatchProof, FtLayer};
use zkml_reduction::fasr_next::ft_stack::StackProof;
use zkml_reduction::fasr_next::harness::exp_prove;
use zkml_reduction::fasr_next::harness::{
    self as hz, CastWitness, Cheat, ExpHeadWit, ExpOrder, ExpWitness, Phase1, ReqWitness,
};
use zkml_reduction::fasr_next::range;
use zkml_reduction::fasr_next::requant::{self as rq, ReqInst};
use zkml_reduction::fasr_next::tags::*;
use zkml_reduction::matmul::EvalClaim;
use zkml_verifier::fasr_next::*;
/// A named refusal: the proof is not made.
pub(crate) type Res<T> = Result<T, String>;

/// A failed step becomes a named error for the caller.
pub(crate) trait Named<T> {
    fn named(self, what: &str) -> Res<T>;
}

impl<T, E: std::fmt::Debug> Named<T> for Result<T, E> {
    fn named(self, what: &str) -> Res<T> {
        self.map_err(|e| format!("ak3 layer: {what}: {e:?}"))
    }
}

impl<T> Named<T> for Option<T> {
    fn named(self, what: &str) -> Res<T> {
        self.ok_or_else(|| format!("ak3 layer: {what}: missing"))
    }
}

/// A checked index: a miss is a named error, not a panic.
fn chk_at<'a, T>(s: &'a [T], i: usize, what: &str) -> Res<&'a T> {
    s.get(i).ok_or_else(|| format!("e1 ft: {what} index {i} past {}", s.len()))
}

/// A leaf that does not fit falls back; a bad index is an error.
enum LeafErr {
    Fall(&'static str),
    Bad(String),
}
impl From<&'static str> for LeafErr {
    fn from(w: &'static str) -> Self {
        LeafErr::Fall(w)
    }
}
impl From<String> for LeafErr {
    fn from(e: String) -> Self {
        LeafErr::Bad(e)
    }
}

/// The engine is GF(p^3) only: `of_c` and `to_c` need it.
pub(crate) fn deg3<C: ChallengeField>() -> Res<()> {
    if C::DEGREE != 3 {
        return Err(format!("ak3 layer: the engine is GF(p^3) only, got degree {}", C::DEGREE));
    }
    Ok(())
}

/// Epilogue `M_R` host fallback must match the range table length `want`.
pub(crate) fn check_mr_len(len: usize, want: usize) -> Res<()> {
    if len != want {
        return Err(format!("ak3 layer: epilogue M_R length {len} != {want}"));
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static EPI_DROP_DEV_MR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXPF_SKIP_FINAL_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_epilogue_drop_dev_mr_for_test(drop_mr: bool) -> bool {
    EPI_DROP_DEV_MR.with(|c| c.replace(drop_mr))
}

#[cfg(test)]
pub(crate) fn set_expf_skip_final_check_for_test(skip: bool) -> bool {
    EXPF_SKIP_FINAL_CHECK.with(|c| c.replace(skip))
}

pub(crate) fn to_c<C: ChallengeField>(e: E3) -> Res<C> {
    C::from_coords(&[B::from(e[0]), B::from(e[1]), B::from(e[2])]).named("3 coordinates")
}

pub(crate) fn of_c<C: ChallengeField>(c: C) -> E3 {
    let v = c.coords();
    [canon(v[0]), canon(v[1]), canon(v[2])]
}

/// `sum_m c_m prod_{k in S_m} v[k]`, table indices per monomial.
#[derive(Clone, Debug)]
pub(crate) struct Poly<C>(pub(crate) Vec<(Vec<u16>, C)>);

impl<C: ChallengeField> Poly<C> {
    pub(crate) fn k(c: C) -> Self {
        Poly(vec![(Vec::new(), c)])
    }
    pub(crate) fn v(i: usize) -> Self {
        Poly(vec![(vec![u16::try_from(i).unwrap_or(u16::MAX)], C::one())])
    }
    pub(crate) fn add(&self, o: &Poly<C>) -> Self {
        let mut t = self.0.clone();
        t.extend(o.0.iter().cloned());
        Poly(t).merged()
    }
    pub(crate) fn scale(&self, s: C) -> Self {
        Poly(self.0.iter().map(|(m, c)| (m.clone(), *c * s)).collect()).merged()
    }
    pub(crate) fn sub(&self, o: &Poly<C>) -> Self {
        self.add(&o.scale(-C::one()))
    }
    pub(crate) fn mul(&self, o: &Poly<C>) -> Self {
        let mut t = Vec::new();
        for (ma, ca) in &self.0 {
            for (mb, cb) in &o.0 {
                let mut m = ma.clone();
                m.extend_from_slice(mb);
                t.push((m, *ca * *cb));
            }
        }
        Poly(t).merged()
    }
    pub(crate) fn merged(self) -> Self {
        let mut acc: BTreeMap<Vec<u16>, C> = BTreeMap::new();
        for (mut m, c) in self.0 {
            m.sort_unstable();
            *acc.entry(m).or_insert(C::zero()) += c;
        }
        Poly(acc.into_iter().filter(|(_, c)| !c.is_zero()).collect())
    }
    /// An index of `u16::MAX` marks a table index that did not fit: refused.
    pub(crate) fn encode(&self) -> Res<Vec<u64>> {
        let mut w = Vec::with_capacity(MONO_WORDS * self.0.len());
        for (m, c) in &self.0 {
            if m.len() > 4 {
                return Err("ak3 layer: monomial degree above 4".to_string());
            }
            if m.contains(&u16::MAX) {
                return Err("ak3 layer: table index above u16".to_string());
            }
            let e = of_c(*c);
            let mut pack = 0u64;
            for (j, &i) in m.iter().enumerate() {
                pack |= u64::from(i) << (16 * j);
            }
            w.extend_from_slice(&[e[0], e[1], e[2], m.len() as u64, pack]);
        }
        Ok(w)
    }
}

// ---------------------------------------------------------------------------
// Device sum-check (spec 1.5.2) and fraction trees (1.5.3).
// ---------------------------------------------------------------------------

pub(crate) fn dev_rounds<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    mut sc: Sc,
    f: &Poly<C>,
    d: usize,
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    deg3::<C>()?;
    let _r = crate::nvtx::range("ak3.rounds");
    let prog_host = f.encode()?;
    let prog = eng.upload(&prog_host).named("program upload")?;
    if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
        return dev_rounds_tx(eng, sc, &prog, f.0.len(), d, ch);
    }
    let (mut rounds, mut point) = (Vec::new(), Vec::new());
    if sc.len > 1 {
        let mut s: Vec<C> = sc
            .round_host(eng, &prog, &prog_host, f.0.len(), d)
            .named("round")?
            .into_iter()
            .map(to_c)
            .collect::<Res<_>>()?;
        loop {
            absorb_ext(ch, SC_ROUND, &s);
            let r = C::challenge(ch, SC_CH);
            rounds.push(s);
            point.push(r);
            if sc.len > 2 {
                s = sc
                    .fold_and_round(eng, of_c(r), &prog, &prog_host, f.0.len(), d)
                    .named("fold_round")?
                    .into_iter()
                    .map(to_c)
                    .collect::<Res<_>>()?;
            } else {
                sc.fold(eng, of_c(r)).named("fold")?;
                break;
            }
        }
    }
    let finals = sc.finals(eng).named("finals")?.into_iter().map(to_c).collect::<Res<_>>()?;
    Ok((rounds, point, finals))
}

/// Which values of a round polynomial the frame carries: form (a) all `d + 1`
/// (every caller of this tree), form (b) 3 of 4 (the version-4 port FT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum RoundForm {
    A,
    B,
}

/// [`dev_rounds`] for a stated frame form. Form (b) has no AK3 loop in this
/// tree; under `ZKML_AK3_DEVTX` it is refused by name, so a later change cannot
/// route one through the device loop (its frame would not be the verifier's).
#[allow(dead_code)]
pub(crate) fn dev_rounds_form<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    f: &Poly<C>,
    d: usize,
    ch: &mut F,
    form: RoundForm,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    if form == RoundForm::B {
        return Err(if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
            crate::gpu1to1::ak3::tx::FORM_B_REFUSED.to_string()
        } else {
            "ak3 layer: form (b) rounds have no AK3 loop in this tree".to_string()
        });
    }
    dev_rounds(eng, sc, f, d, ch)
}

/// [`dev_rounds`] with the device transcript twin (`ZKML_AK3_DEVTX` 1 or 2): the
/// device runs every round and its challenge; the host chain replays each round
/// from the downloaded polynomials (the reference) and refuses the proof if one
/// device challenge differs. Mode 2 also compares both chain states after every
/// round. A chain with no device state is refused, never run on the host.
fn dev_rounds_tx<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    prog: &crate::gpu1to1::ak3::DevBuf<u64>,
    nmono: usize,
    d: usize,
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    use crate::gpu1to1::ak3::tx;
    let mode = tx::devtx_mode()?;
    let prof = zkml_reduction::privacy_profile::active();
    if prof != zkml_verifier::profile::Profile::Open {
        return Err(format!("{} ({})", tx::PROFILE_REFUSED, prof.name()));
    }
    let st0 = ch.tx_state().ok_or_else(|| {
        tx::count_fallback();
        tx::NO_STATE.to_string()
    })?;
    let n = sc.len.trailing_zeros() as usize;
    let (mut rounds, mut point): (Vec<Vec<C>>, Vec<C>) = (Vec::new(), Vec::new());
    let mut replay = |ch: &mut F, k: usize, poly: &[u64], dev: E3| -> Res<()> {
        let s: Vec<C> = poly.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &s);
        let r = C::challenge(ch, SC_CH);
        if of_c(r) != dev {
            return Err(format!("{} at round {k} of {n}", tx::FS_DEVICE_MISMATCH));
        }
        rounds.push(s);
        point.push(r);
        Ok(())
    };
    let tags = (SC_ROUND.bytes(), SC_CH.bytes());
    let out = if mode == 2 {
        let mut step = |k: usize, poly: &[u64], dev: E3, dst: ([u8; 32], u64)| -> Res<()> {
            replay(&mut *ch, k, poly, dev)?;
            if ch.tx_state() != Some(dst) {
                return Err(format!("{} after round {k} of {n}: chain state", tx::FS_DEVICE_MISMATCH));
            }
            Ok(())
        };
        sc.rounds_dev(eng, prog, nmono, d, tags, st0, Some(&mut step))?
    } else {
        let o = sc.rounds_dev(eng, prog, nmono, d, tags, st0, None)?;
        for (k, (p, c)) in o.polys.iter().zip(&o.chals).enumerate() {
            replay(&mut *ch, k, p, *c)?;
        }
        o
    };
    let finals = out.finals.into_iter().map(to_c).collect::<Res<_>>()?;
    Ok((rounds, point, finals))
}

/// Word pointer of entry `e` of a table.
pub(crate) fn at(t: &mut Tab, e: usize) -> Res<*mut u64> {
    if e > t.n {
        return Err(format!("ak3 layer: table entry {e} above {}", t.n));
    }
    // SAFETY: inside the table's `3 n` words.
    Ok(unsafe { t.buf.ptr_mut().add(3 * e) })
}

/// FT batch from leaves `[t][p | q][2^depth]`; `lie` replaces a root.
pub(crate) fn dev_ft<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    leaves: Tab,
    nt: usize,
    depth: usize,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    deg3::<C>()?;
    // Each level is freed once its GKR layer has read it (peak about 2x the leaves).
    let levels = eng.ft_levels(leaves, nt, depth).named("ft levels")?;
    #[cfg(feature = "field_k3")]
    if depth >= 16 {
        crate::gpu1to1::ak3_mem::report(&format!("ft batch levels nt={nt} depth={depth}"));
    }
    let mut levels: Vec<Option<Tab>> = levels.into_iter().map(Some).collect();
    let top = eng.download(&levels[0].take().named("roots level")?).named("roots")?;
    let mut roots: Vec<[C; 2]> =
        (0..nt).map(|t| Ok([to_c(top[2 * t])?, to_c(top[2 * t + 1])?])).collect::<Res<_>>()?;
    if let Some((t, r)) = lie {
        roots[t] = r;
    }
    absorb_ext(ch, FT_ROOTS, &roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    let mut z: Vec<C> = Vec::new();
    let mut layers = Vec::new();
    for j in 0..depth {
        let eta: Vec<[C; 2]> = (0..nt).map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)]).collect();
        let mut sc = Sc::new_uninit(eng, 1 + 4 * nt, 1 << j).named("sc")?;
        let ze: Vec<E3> = z.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&ze, s0).named("eq")?;
        let lv = levels[j + 1].take().named("ft level")?;
        eng.ft_split(&lv, nt, j, &mut sc).named("split")?;
        drop(lv);
        // eq * sum_t [eta_t (p0 q1 + p1 q0) + eta'_t q0 q1]
        let mut f = Poly::k(C::zero());
        for (t, e) in eta.iter().enumerate() {
            let (p0, q0, p1, q1) = (Poly::v(1 + 4 * t), Poly::v(2 + 4 * t), Poly::v(3 + 4 * t), Poly::v(4 + 4 * t));
            let cross = p0.mul(&q1).add(&p1.mul(&q0)).scale(e[0]);
            f = f.add(&cross.add(&q0.mul(&q1).scale(e[1])));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let (rounds, y, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
        let children: Vec<[C; 4]> =
            (0..nt).map(|t| [fin[1 + 4 * t], fin[2 + 4 * t], fin[3 + 4 * t], fin[4 + 4 * t]]).collect();
        absorb_ext(ch, FT_CHILDREN, &children.iter().flat_map(|c| c.iter().copied()).collect::<Vec<_>>());
        let xi = C::challenge(ch, FT_LAYER);
        let mut zn = vec![xi];
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(FtLayer { rounds, children });
    }
    Ok((FtBatchProof { roots, layers }, z))
}

/// Levels a lazy FT batch does not store: its lowest `LAZY_CUT` levels.
const LAZY_CUT: usize = 3;

/// The range table of a layer, built on first use. It is a pure function of
/// `rt` and the widths of the statement (public values), and only the
/// non-stacked epilogue reads it; the stacked path of statement version 4
/// does not.
struct LazyRangeTab<'a> {
    rt: u32,
    widths: &'a [u32],
    cell: std::sync::OnceLock<Vec<(u64, u32)>>,
}

impl<'a> LazyRangeTab<'a> {
    fn new(rt: u32, widths: &'a [u32]) -> Self {
        Self { rt, widths, cell: std::sync::OnceLock::new() }
    }
    fn get(&self) -> &[(u64, u32)] {
        self.cell.get_or_init(|| range::table_entries(self.rt, self.widths))
    }
}

/// Tree leaves of an FT batch: `fill(t, p, q)` writes tree `t`'s `p` and `q`
/// leaf tables (`2^depth` entries each) at the 2 device pointers.
pub(crate) type Fill<'f> = dyn FnMut(usize, *mut u64, *mut u64) -> Res<()> + 'f;

/// An FT batch from per-tree leaves. Leaves of at least `lazy_min` bytes go
/// to [`dev_ft_lazy`] (about 1x their bytes on the device), else [`dev_ft`].
pub(crate) fn dev_ft_by<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    let n = 1usize << depth;
    let _r = crate::nvtx::range("ak3.ft");
    if 48 * nt * n < crate::gpu1to1::ak3::lazy_min() || depth <= LAZY_CUT {
        let mut leaves = eng.tab(nt * 2 * n).named("leaves")?;
        let rl = crate::nvtx::range("ak3.ft.leaves");
        for t in 0..nt {
            let (pp, qp) = (at(&mut leaves, 2 * t * n)?, at(&mut leaves, (2 * t + 1) * n)?);
            fill(t, pp, qp)?;
        }
        drop(rl);
        return dev_ft(eng, leaves, nt, depth, lie, ch);
    }
    dev_ft_lazy(eng, nt, depth, fill, lie, ch)
}

/// 2 tables reused by every [`tree_level`] call of 1 lazy batch: `a` holds
/// the leaves (`2 n`), levels alternate between `b` (`n`) and `a`.
struct TreeScratch {
    a: Tab,
    b: Tab,
}

impl TreeScratch {
    fn new(eng: &Eng, depth: usize) -> Res<TreeScratch> {
        let n = 1usize << depth;
        Ok(TreeScratch { a: eng.tab(2 * n).named("tree leaves")?, b: eng.tab(n).named("tree level")? })
    }
}

/// Tree `t`'s level `j` (`[p | q][2^j]`): its leaves from `fill`, then up to
/// `j`; the last level goes to `out` if given, else stays in `scr` and its
/// pointer is returned (valid until the next call on `scr`).
fn tree_level(
    eng: &Eng,
    depth: usize,
    t: usize,
    j: usize,
    fill: &mut Fill<'_>,
    scr: &mut TreeScratch,
    out: Option<*mut u64>,
) -> Res<*const u64> {
    let n = 1usize << depth;
    let (pp, qp) = (at(&mut scr.a, 0)?, at(&mut scr.a, n)?);
    fill(t, pp, qp)?;
    let mut cur: *const u64 = scr.a.ptr();
    let mut in_a = true;
    for k in (j..depth).rev() {
        let hk = 1usize << k;
        let dst = match out {
            Some(o) if k == j => o,
            _ if in_a => at(&mut scr.b, 0)?,
            _ => at(&mut scr.a, 0)?,
        };
        eng.ft_up_raw(cur, 1, hk, dst).named("tree up")?;
        cur = dst;
        in_a = !in_a;
    }
    Ok(cur)
}

/// [`dev_ft`] with the same bytes and about 1x the leaf bytes on the device:
/// levels `0 ..= depth - LAZY_CUT` are stored (built tree by tree), each
/// lower level is rebuilt tree by tree from `fill` straight into its round's
/// slots, and large rounds fold in place ([`Sc::fold`]).
pub(crate) fn dev_ft_lazy<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    deg3::<C>()?;
    let js = depth - LAZY_CUT;
    let hs = 1usize << js;
    let mut low = eng.tab(nt * 2 * hs).named("stored level")?;
    let mut scr = TreeScratch::new(eng, depth)?;
    let rl = crate::nvtx::range("ak3.ft.leaves");
    for t in 0..nt {
        let o = at(&mut low, 2 * t * hs)?;
        tree_level(eng, depth, t, js, fill, &mut scr, Some(o))?;
    }
    drop(rl);
    let mut levels: Vec<Option<Tab>> = (0..=js).map(|_| None).collect();
    levels[js] = Some(low);
    for j in (0..js).rev() {
        let hj = 1usize << j;
        let mut t = eng.tab(nt * 2 * hj).named("ft level")?;
        let src = levels[j + 1].as_ref().named("level")?.ptr();
        eng.ft_up_raw(src, nt, hj, at(&mut t, 0)?).named("ft up")?;
        levels[j] = Some(t);
    }
    #[cfg(feature = "field_k3")]
    crate::gpu1to1::ak3_mem::report(&format!("ft lazy batch stored nt={nt} depth={depth}"));
    let top = eng.download(&levels[0].take().named("roots level")?).named("roots")?;
    let mut roots: Vec<[C; 2]> =
        (0..nt).map(|t| Ok([to_c(top[2 * t])?, to_c(top[2 * t + 1])?])).collect::<Res<_>>()?;
    if let Some((t, r)) = lie {
        roots[t] = r;
    }
    absorb_ext(ch, FT_ROOTS, &roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    let mut z: Vec<C> = Vec::new();
    let mut layers = Vec::new();
    for j in 0..depth {
        let eta: Vec<[C; 2]> = (0..nt).map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)]).collect();
        let mut sc = Sc::new_uninit(eng, 1 + 4 * nt, 1 << j).named("sc")?;
        let ze: Vec<E3> = z.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&ze, s0).named("eq")?;
        if j < js {
            let lv = levels[j + 1].take().named("ft level")?;
            eng.ft_split(&lv, nt, j, &mut sc).named("split")?;
        } else {
            let _rl = crate::nvtx::range("ak3.ft.leaves");
            for t in 0..nt {
                let tl = tree_level(eng, depth, t, j + 1, fill, &mut scr, None)?;
                eng.ft_split_tree(tl, t, &mut sc).named("split tree")?;
            }
        }
        if j + 1 == depth {
            #[cfg(feature = "field_k3")]
            crate::gpu1to1::ak3_mem::report(&format!("ft lazy batch last round nt={nt} depth={depth}"));
        }
        let mut f = Poly::k(C::zero());
        for (t, e) in eta.iter().enumerate() {
            let (p0, q0, p1, q1) = (Poly::v(1 + 4 * t), Poly::v(2 + 4 * t), Poly::v(3 + 4 * t), Poly::v(4 + 4 * t));
            let cross = p0.mul(&q1).add(&p1.mul(&q0)).scale(e[0]);
            f = f.add(&cross.add(&q0.mul(&q1).scale(e[1])));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let (rounds, y, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
        let children: Vec<[C; 4]> =
            (0..nt).map(|t| [fin[1 + 4 * t], fin[2 + 4 * t], fin[3 + 4 * t], fin[4 + 4 * t]]).collect();
        absorb_ext(ch, FT_CHILDREN, &children.iter().flat_map(|c| c.iter().copied()).collect::<Vec<_>>());
        let xi = C::challenge(ch, FT_LAYER);
        let mut zn = vec![xi];
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(FtLayer { rounds, children });
    }
    Ok((FtBatchProof { roots, layers }, z))
}

// ---------------------------------------------------------------------------
// The k = 3 layer prover (spec 1.5.5, 1.6.3-1.6.4, 1.7.2, 1.8.2-1.8.3).
// ---------------------------------------------------------------------------

/// Staging of witness-derived words on the host: one buffer, never resized,
/// and the whole capacity is zeroed when the guard drops (also on an early
/// return or an unwind).
pub(crate) struct WipeGuard<'a>(&'a mut Vec<u64>);

impl<'a> WipeGuard<'a> {
    pub(crate) fn new(v: &'a mut Vec<u64>) -> Self {
        WipeGuard(v)
    }

    /// The canonical words of `v` in the first `v.len()` cells.
    pub(crate) fn canon_from(&mut self, v: &[B]) -> Res<&[u64]> {
        use rayon::prelude::*;
        if v.len() > self.0.len() {
            return Err("ak3 layer: a staged column is longer than its scratch".to_string());
        }
        let out = &mut self.0[..v.len()];
        out.par_chunks_mut(1 << 16).zip(v.par_chunks(1 << 16)).for_each(|(o, c)| {
            for (x, b) in o.iter_mut().zip(c) {
                *x = canon(*b);
            }
        });
        Ok(&self.0[..v.len()])
    }
}

impl Drop for WipeGuard<'_> {
    fn drop(&mut self) {
        let p = self.0.as_mut_ptr() as *mut u8;
        // SAFETY: `capacity() * 8` bytes inside the owned `Vec<u64>` allocation.
        unsafe { crate::gpu1to1::k2::scrub_raw_bytes(p, self.0.capacity() * 8) };
    }
}

pub(crate) fn inv_pow2(k: u32) -> Res<B> {
    use ark_ff::Field;
    B::from(2u64).pow([u64::from(k)]).inverse().named("2^k != 0")
}

pub(crate) trait PowU64 {
    fn pow_u64(self, e: u64) -> Self;
}
impl PowU64 for B {
    fn pow_u64(self, e: u64) -> Self {
        use ark_ff::Field;
        self.pow([e])
    }
}

/// MLEs at `z` of the `Y` slots `(instance, Y1 or Y2, coordinate)`.
pub(crate) fn y_mles<C: ChallengeField>(eng: &Eng, ys: &[(Tab, Tab)], slots: &[(usize, usize, usize)], z: &[C]) -> Res<Vec<C>> {
    y_mles_with_extra(eng, ys, slots, None, z)
}

/// MLEs at `z` of the `Y` slots plus an optional trailing `Y_rho` table (`3` base coordinates,
/// zero Secret D2H, used by the layer `L-1` `0xF6` N3 sink `B3`).
pub(crate) fn y_mles_with_extra<C: ChallengeField>(
    eng: &Eng,
    ys: &[(Tab, Tab)],
    slots: &[(usize, usize, usize)],
    extra: Option<&Tab>,
    z: &[C],
) -> Res<Vec<C>> {
    deg3::<C>()?;
    let e = eng.eq(&z.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("eq")?;
    let mut ptrs: Vec<*const u64> = Vec::with_capacity(slots.len() + if extra.is_some() { 3 } else { 0 });
    for &(i, q, k) in slots {
        let y = if q == 0 { &ys[i].0 } else { &ys[i].1 };
        // SAFETY: coordinate k of every entry of a 3-word table.
        ptrs.push(unsafe { y.ptr().add(k) });
    }
    if let Some(ex_tab) = extra {
        for k in 0..3 {
            // SAFETY: coordinate k of every entry of a 3-word table.
            ptrs.push(unsafe { ex_tab.ptr().add(k) });
        }
    }
    eng.dot_batch(&e, &ptrs, 3).named("dot")?.into_iter().map(to_c).collect()
}

/// Chunked GPU pushforward `Y_rho[j] = sum_{x : dcodes[x] = j} eq(rho_n3, x)` (`B3` amended)
/// using `eng.push_acc_at` in `2^chunk_bits` chunks (`16 x 2^19` at record `d = 23`, `m = 65,536`).
/// All intermediate buffers (`e_lo`, `acc`, returned `Tab`) stay in `ScrubBuf` (`Class::Secret`,
/// zero Secret D2H).
#[cfg(feature = "field_k3")]
pub fn compute_y_rho_chunked_dev(
    eng: &Eng,
    dcodes: &crate::gpu1to1::ak3_mem::DevBuf<u64>,
    rho_n3: &[E3],
    chunk_bits: usize,
) -> Res<Tab> {
    let d = rho_n3.len();
    if d == 0 || d > 28 {
        return Err(format!("ak3 layer: bad y_rho dimension {d}"));
    }
    let n = 1usize << d;
    if dcodes.len() != n {
        return Err(format!(
            "ak3 layer: y_rho dcodes len {} != 2^{d} ({n})",
            dcodes.len()
        ));
    }
    let m = 1usize << 16;
    let lo_bits = d.min(chunk_bits.max(1));
    let chunk_n = 1usize << lo_bits;
    let hi_bits = d - lo_bits;
    let n_chunks = 1usize << hi_bits;

    // `eng.eq` uses `z[0]` as LSB, so low `lo_bits` match `lo = x & (chunk_n - 1)` and
    // high `hi_bits` match `c = x >> lo_bits`.
    let e_lo = eng.eq(&rho_n3[..lo_bits]).named("y_rho e_lo")?;
    let mut w_hi: Vec<zkml_reduction::goldilocks::Goldilocks3> =
        vec![zkml_reduction::goldilocks::Goldilocks3::from(1u64); n_chunks];
    let mut cur_len = 1usize;
    let one = zkml_reduction::goldilocks::Goldilocks3::from(1u64);
    for &rw in &rho_n3[lo_bits..] {
        let r: zkml_reduction::goldilocks::Goldilocks3 = to_c(rw)?;
        let omr = one - r;
        for i in (0..cur_len).rev() {
            let v = w_hi[i];
            w_hi[cur_len + i] = v * r;
            w_hi[i] = v * omr;
        }
        cur_len *= 2;
    }

    let mut acc = eng.zeroed(6 * m).named("y_rho acc")?;
    for (c, &w) in w_hi.iter().enumerate() {
        eng.push_acc_at(e_lo.ptr(), chunk_n, dcodes, c * chunk_n, m, of_c(w), &mut acc)
            .named("y_rho push_acc_at")?;
    }
    let mut out = eng.tab_uninit(m).named("y_rho out")?;
    eng.push_fin(&acc, m, &mut out).named("y_rho push_fin")?;
    Ok(out)
}

/// The GF(p^2) (`gk_test`) build has no `Y_rho` sink: the 0xF6 N3 sink is `field_k3` only.
#[cfg(not(feature = "field_k3"))]
pub fn compute_y_rho_chunked_dev<D>(_eng: &Eng, _dcodes: &D, _rho_n3: &[E3], _chunk_bits: usize) -> Res<Tab> {
    Err("ak3 layer: the Y_rho sink needs field_k3".to_string())
}

#[cfg(any(test, feature = "c2p_test_seed"))]
static TEST_N3_SINK_RHO_GPU: std::sync::Mutex<Option<(Vec<E3>, usize)>> = std::sync::Mutex::new(None);

/// Install or clear a synthetic `rho_n3` (Track A MSB order) with its `nd` for GPU `Y_rho` sink
/// tests (`B3`). The prover maps it with `rho_n3_to_cast_lsb`, exactly like the live path.
#[cfg(any(test, feature = "c2p_test_seed"))]
pub fn set_test_n3_sink_rho_gpu(rho: Option<(Vec<E3>, usize)>) {
    *TEST_N3_SINK_RHO_GPU.lock().unwrap_or_else(|e| e.into_inner()) = rho;
}

/// The sink point of `(layer, site)` in the LSB order of the row-major BF16 cast.
fn fetch_n3_sink_rho_site_gpu(
    layer: u32,
    site: zkml_reduction::fasr_next::n3_iface::N3LayerSite,
) -> Res<Vec<E3>> {
    #[cfg(any(test, feature = "c2p_test_seed"))]
    if site == zkml_reduction::fasr_next::n3_iface::N3LayerSite::X3 {
        if let Some((rho, nd)) = TEST_N3_SINK_RHO_GPU.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return zkml_reduction::fasr_next::n3_iface::rho_n3_to_cast_lsb(&rho, nd);
        }
    }
    crate::gpu1to1::n3_iface_gpu::sink_rho_cast_lsb_site_e3(layer, site)
}

/// The sink point in the LSB order of the row-major `X3` cast (canonical `rho_n3_to_cast_lsb`).
fn fetch_n3_sink_rho_gpu(layer: u32) -> Res<Vec<E3>> {
    fetch_n3_sink_rho_site_gpu(layer, zkml_reduction::fasr_next::n3_iface::N3LayerSite::X3)
}

pub(crate) fn base_words(v: &[B]) -> Vec<u64> {
    v.iter().map(|&b| canon(b)).collect()
}

pub(crate) fn e3s<C: ChallengeField>(v: &[C]) -> Vec<E3> {
    v.iter().map(|&c| of_c(c)).collect()
}

/// `base_words` in parallel.
fn par_words(v: &[B]) -> Vec<u64> {
    use rayon::prelude::*;
    v.par_iter().map(|&b| canon(b)).collect()
}

/// Public `TabExp` canonical words cache keyed by `Arc<[B]>` identity (0 secrets).
fn tab_exp_canon_cached(tab: &std::sync::Arc<[B]>) -> std::sync::Arc<Vec<u64>> {
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    type Entry = (Weak<[B]>, Arc<Vec<u64>>);
    static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    let m = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(g) = m.lock() {
        for (w, v) in g.iter() {
            if w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, tab)) {
                return Arc::clone(v);
            }
        }
    }
    let built = Arc::new(par_words(tab));
    if let Ok(mut g) = m.lock() {
        g.retain(|(w, _)| w.strong_count() > 0);
        for (w, v) in g.iter() {
            if w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, tab)) {
                return Arc::clone(v);
            }
        }
        g.push((Arc::downgrade(tab), Arc::clone(&built)));
    }
    built
}

/// Mask bit of entry `x` of a block, as `exp_prove::mask_col`.
#[inline]
fn mask_bit(blk: (usize, usize, usize), x: usize) -> u64 {
    let (_, nc, row_lo) = blk;
    ((x & ((1 << nc) - 1)) > row_lo + (x >> nc)) as u64
}

/// `base_words(&exp_prove::block_e(blk, bw))` in parallel (same values).
fn block_e_words(blk: (usize, usize, usize), bw: &exp_prove::ExpBlockWit) -> Vec<u64> {
    use rayon::prelude::*;
    let (nr, nc, _) = blk;
    let one = B::from(1u64);
    (0..1usize << (nr + nc))
        .into_par_iter()
        .map(|x| canon((one - B::from(mask_bit(blk, x))) * bw.a[x] * bw.bz[x]))
        .collect()
}

/// MLE at `z` of a base column on the device.
pub(crate) fn dev_mle_base<C: ChallengeField>(eng: &Eng, col: &[u64], z: &[C]) -> Res<C> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    let d = eng.upload(col).named("col")?;
    to_c(eng.dot(&e, d.ptr(), 1).named("dot")?)
}

/// MLE at `z` of a base column already on the device.
pub(crate) fn dev_mle_ptr<C: ChallengeField>(eng: &Eng, col: *const u64, z: &[C]) -> Res<C> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    to_c(eng.dot(&e, col, 1).named("dot")?)
}

/// The `DEGREE` coordinate MLEs of an E table at `z` (a stack's slot values).
pub(crate) fn dev_coord_mles<C: ChallengeField>(eng: &Eng, y: &Tab, z: &[C]) -> Res<Vec<C>> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    // SAFETY: coordinates 0..3 of every entry of a 3-word table.
    let ptrs = [unsafe { y.ptr().add(0) }, unsafe { y.ptr().add(1) }, unsafe { y.ptr().add(2) }];
    eng.dot_batch(&e, &ptrs, 3).named("dot")?.into_iter().map(to_c).collect()
}

/// Pinned host staging buffer for tiny public exp-sumcheck downloads; scrubbed on every copy and on drop.
struct ExpPin {
    ptr: *mut u64,
    words: usize,
}

// SAFETY: `ExpPin` uniquely owns its cudaHostAlloc buffer and requires `&mut self` for access.
unsafe impl Send for ExpPin {}

impl ExpPin {
    fn new(words: usize) -> Res<Self> {
        let mut ptr: *mut u64 = std::ptr::null_mut();
        // SAFETY: allocates `words * 8` bytes of page-locked host memory.
        let rc = unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_expf_pin_alloc(words as u32, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("expf pin_alloc({words}): rc {rc}"));
        }
        Ok(ExpPin { ptr, words })
    }

    fn dl(&mut self, d_src: *const u64, words: usize, st: *mut std::ffi::c_void) -> Res<Vec<u64>> {
        let mut out = vec![0u64; words];
        self.dl_into(d_src, &mut out, st)?;
        Ok(out)
    }

    fn dl_into(&mut self, d_src: *const u64, out: &mut [u64], st: *mut std::ffi::c_void) -> Res<()> {
        let words = out.len();
        if words > self.words {
            return Err(format!("expf pin dl: {words} > {}", self.words));
        }

        let rc = unsafe {
            crate::gpu1to1::ak3_ffi::zkml_1to1_expf_d2h_sync(d_src, out.as_mut_ptr(), self.ptr, words as u32, st)
        };
        if rc != 0 {
            return Err(format!("expf pin d2h: rc {rc}"));
        }
        crate::gpu1to1::ak3_mem::note_d2h(words * 8);
        Ok(())
    }
}

impl Drop for ExpPin {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `zkml_1to1_expf_pin_alloc`.
            unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_expf_pin_free(self.ptr, self.words as u32) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Reusable per-layer device workspace for specialized constant-flow exp sumcheck.
/// Scrubbed and dropped at the start of `LayerPDev::finish_err` (before `c3.finish`).
pub(crate) struct ExpFastWs {
    max_r: usize,
    max_c: usize,
    max_len: usize,
    buf_a: ScrubBuf,
    buf_b: ScrubBuf,
    partials: ScrubBuf,
    d_out: DevBuf<u64>,
    pin: ExpPin,
    pub_buf: ScrubBuf,
    o_th_r: usize,
    o_tau_r: usize,
    o_sub_c0: usize,
    o_sub_c1: usize,
    o_tau_c0: usize,
    o_tau_c1: usize,
    o_mm0: usize,
    o_mm1: usize,
    o_row0: usize,
    o_row1: usize,
}

impl ExpFastWs {
    fn new(eng: &Eng, blocks: &[(usize, usize, usize)]) -> Res<Self> {
        let max_nr = blocks.iter().map(|b| b.0).max().unwrap_or(1);
        let max_nc = blocks.iter().map(|b| b.1).max().unwrap_or(2);
        let max_len = blocks.iter().map(|b| 1usize << (b.0 + b.1)).max().unwrap_or(4);
        let max_r = 1usize << max_nr;
        let max_c = 1usize << max_nc;
        let ch = (max_c / 2).max(1);
        let o_th_r = 3 * max_r;
        let o_tau_r = o_th_r + 3 * max_r;
        let o_sub_c0 = o_tau_r + 3 * max_r;
        let o_sub_c1 = o_sub_c0 + 3 * max_c;
        let o_tau_c0 = o_sub_c1 + 3 * ch;
        let o_tau_c1 = o_tau_c0 + 3 * ch;
        let o_mm0 = o_tau_c1 + 3 * ch;
        let o_mm1 = o_mm0 + 3 * max_c;
        let o_row0 = o_mm1 + 3 * max_c;
        let o_row1 = o_row0 + 12 * max_r;
        let pub_words = o_row1 + 12 * max_r;
        let out_slots = blocks.len().max(6);
        let buf_a = eng.uninit(5 * 3 * max_len).named("expf buf_a")?;
        let buf_b = eng.uninit(5 * 3 * (max_len / 2)).named("expf buf_b")?;
        let partials = eng.uninit(1024 * 5 * 3).named("expf partials")?;
        let d_out = DevBuf::<u64>::zeroed_on(3 * out_slots, Class::Work, eng.stream()).named("expf out")?;
        let pin = ExpPin::new((3 * out_slots).max(18))?;
        let pub_buf = eng.uninit(pub_words).named("expf pub")?;
        Ok(ExpFastWs {
            max_r,
            max_c,
            max_len,
            buf_a,
            buf_b,
            partials,
            d_out,
            pin,
            pub_buf,
            o_th_r,
            o_tau_r,
            o_sub_c0,
            o_sub_c1,
            o_tau_c0,
            o_tau_c1,
            o_mm0,
            o_mm1,
            o_row0,
            o_row1,
        })
    }

    fn dl_out(&mut self, words: usize, st: *mut std::ffi::c_void) -> Res<Vec<u64>> {
        self.pin.dl(self.d_out.ptr(), words, st)
    }

    fn dl_out_into(&mut self, out: &mut [u64], st: *mut std::ffi::c_void) -> Res<()> {
        self.pin.dl_into(self.d_out.ptr(), out, st)
    }

    fn ptr_sub_r(&mut self) -> *mut u64 { self.pub_buf.ptr_mut() }
    fn ptr_th_r(&mut self) -> *mut u64 { unsafe { self.pub_buf.ptr_mut().add(self.o_th_r) } }
    fn ptr_tau_r(&mut self) -> *mut u64 { unsafe { self.pub_buf.ptr_mut().add(self.o_tau_r) } }
    fn ptr_sub_c(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_sub_c0 } else { self.o_sub_c1 }) }
    }
    fn ptr_tau_c(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_tau_c0 } else { self.o_tau_c1 }) }
    }
    fn ptr_mm(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_mm0 } else { self.o_mm1 }) }
    }
    fn ptr_row(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_row0 } else { self.o_row1 }) }
    }
}

#[inline]
fn eq1_c<C: ChallengeField>(z: C, r: C) -> C {
    let one = C::one();
    (one - z) * (one - r) + z * r
}

#[inline]
fn decode_c5<C: ChallengeField>(raw: &[u64; 15]) -> Res<Vec<C>> {
    let mut v = Vec::with_capacity(5);
    for i in 0..5 {
        v.push(to_c([raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]])?);
    }
    Ok(v)
}

#[inline]
fn pack_e3_stack<C: ChallengeField, const N: usize>(xs: &[C], buf: &mut [u64; N]) -> Res<*const u64> {
    if xs.len() * 3 > N {
        return Err(format!("expf pack_e3_stack: {}*3 > {N}", xs.len()));
    }
    for (i, &x) in xs.iter().enumerate() {
        let w = of_c(x);
        buf[3 * i] = w[0];
        buf[3 * i + 1] = w[1];
        buf[3 * i + 2] = w[2];
    }
    Ok(buf.as_ptr())
}

fn expf_rc(rc: i32, at: &'static str) -> Res<()> {
    if rc == 0 { Ok(()) } else { Err(format!("expf {at}: cuda rc {rc}")) }
}

#[cfg(test)]
static EXPF_FORCE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn set_expf_force_off_for_test(off: bool) -> bool {
    EXPF_FORCE_OFF.swap(off, std::sync::atomic::Ordering::SeqCst)
}

fn expf_eligible(blocks: &[(usize, usize, usize)]) -> Res<bool> {
    #[cfg(test)]
    if EXPF_FORCE_OFF.load(std::sync::atomic::Ordering::SeqCst) {
        return Ok(false);
    }
    if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
        return Ok(false);
    }
    Ok(!blocks.is_empty()
        && blocks.iter().all(|&(nr, nc, row_lo)| {
            nr >= 1
                && nc >= 2
                && nr <= 14
                && nc <= 14
                && row_lo % (1usize << nr) == 0
                && (1usize << nc) == row_lo + (1usize << nr)
        }))
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_fast<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ws: &mut ExpFastWs,
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    use crate::gpu1to1::ak3_ffi as effi;
    let blocks = ex.blocks();
    let nb = blocks.len();
    let st = eng.stream().raw();

    // E1: v_b = W_b-weighted MLE of the block's e = (1 - mm) A Bz.
    let r_split = crate::nvtx::range("ak3.exp.split");
    let mut split: Vec<C> = if hw.blocks.iter().all(|bw| bw.lo.is_empty()) {
        crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
            let mut sub_buf = [0u64; 96];
            for (b, &blk) in blocks.iter().enumerate() {
                let (nr, nc, _) = blk;
                let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).ok_or("subpoint")?;
                let sub_ptr = pack_e3_stack(&sub, &mut sub_buf)?;
                let w_w = of_c(w);
                // SAFETY: `ws.buf_a` holds >= `max_len` words; `ws.d_out` holds >= `3 * nb` words.
                unsafe {
                    let n_blk = d.e_into_on(h, b, ws.buf_a.ptr_mut(), eng.stream())?;
                    if n_blk > ws.max_len {
                        return Err("expf split: block exceeds workspace".to_string());
                    }
                    expf_rc(
                        effi::zkml_1to1_expf_split_dot(
                            sub_ptr,
                            nr as u32,
                            nc as u32,
                            w_w.as_ptr(),
                            ws.buf_a.ptr(),
                            ws.ptr_sub_r(),
                            ws.ptr_sub_c(0),
                            ws.partials.ptr_mut(),
                            ws.d_out.ptr_mut().add(3 * b),
                            st,
                        ),
                        "split_dot",
                    )?;
                }
            }
            let raw = ws.dl_out(3 * nb, st)?;
            // `d.err` is sticky (`atomicOr`); checked once at head end below.
            raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<Vec<C>>>()
        })?
    } else {
        blocks
            .iter()
            .zip(&hw.blocks)
            .map(|(&blk, bw)| {
                let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
                Ok(w * dev_mle_base(eng, &block_e_words(blk, bw), &sub)?)
            })
            .collect::<Res<_>>()?
    };
    drop(r_split);
    if let Some((hh, b, add)) = cheat.exp_split_add {
        if hh == h {
            split[b] += C::from(add);
            if cheat.exp_split_balance {
                split[(b + 1) % nb] -= C::from(add);
            }
        }
    }
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(EXP_CLAIM, &cb);
    let mut early =
        (cheat.exp_order == ExpOrder::RowPointBeforeSplit).then(|| challenges::<C, F>(ch, SC_ROW_POINT, blocks[0].0));
    absorb_ext(ch, EXP_SPLIT, &split);
    let two_lb_u64 = 1u64 << ex.lb;
    let mut out = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        let len = 1usize << n;
        let theta: Vec<C> = early.take().unwrap_or_else(|| challenges(ch, SC_ROW_POINT, nr));
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, xp::N_EXP_BATCH);
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;

        let r_load = crate::nvtx::range("ak3.exp.load");
        // SAFETY: `ws.buf_a` holds `5 * 3 * max_len` words and `len <= max_len`.
        let o = [0usize, 1, 2, 3, 4].map(|k| unsafe { ws.buf_a.ptr_mut().add(3 * len * k) });
        let (d_lo, d_hi, d_att) = if bw.lo.is_empty() {
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                d.fill_5_slots_on(h, b, o, eng.stream())
            })?
        } else {
            let (wa, wbz) = (par_words(&bw.a), par_words(&bw.bz));
            let cols: [&[u64]; 5] = [&wa, &wbz, &bw.att, &bw.lo, &bw.hi];
            for (k, c) in cols.iter().enumerate() {
                let d = eng.upload(c).named("col")?;
                eng.lift_into(&d, len, o[k]).named("lift")?;
            }
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };
        let mut sub_w = [0u64; 96];
        let mut th_w = [0u64; 96];
        let mut tau_w = [0u64; 96];
        let mut bt_w = [0u64; 32];
        let sub_ptr = pack_e3_stack(&sub, &mut sub_w)?;
        let th_ptr = pack_e3_stack(&theta, &mut th_w)?;
        let tau_ptr = pack_e3_stack(&tau, &mut tau_w)?;
        let w_w = of_c(w);
        let bt_ptr = pack_e3_stack(&bt, &mut bt_w)?;
        // SAFETY: workspace tables are sized for `max_r >= 2^nr` and `max_c >= 2^nc`.
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_init_pub(
                    sub_ptr,
                    th_ptr,
                    tau_ptr,
                    w_w.as_ptr(),
                    nr as u32,
                    nc as u32,
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(0),
                    ws.ptr_tau_c(0),
                    ws.ptr_mm(0),
                    st,
                ),
                "init_pub",
            )?;
        }
        drop(r_load);

        let r_rounds = crate::nvtx::range("ak3.rounds");
        let mut rounds: Vec<Vec<C>> = Vec::with_capacity(n);
        let mut rho: Vec<C> = Vec::with_capacity(n);
        let mut sub_scale = C::one();
        let mut tau_scale = C::one();
        let mut mm_bank = 0usize;
        let mut col_bank = 0usize;
        let mut row_bank = 0usize;
        let mut cur_is_a = true;
        let mut raw15 = [0u64; 15];

        // Round 0: base-field secret ops on `buf_a` (or direct `d_lo/d_hi/d_att` on held path).
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_r0(
                    ws.buf_a.ptr(),
                    d_lo,
                    d_hi,
                    d_att,
                    nr as u32,
                    nc as u32,
                    row_lo as u64,
                    two_lb_u64,
                    bt_ptr,
                    sub_ptr,
                    tau_ptr,
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(col_bank),
                    ws.ptr_tau_c(col_bank),
                    ws.partials.ptr_mut(),
                    ws.d_out.ptr_mut(),
                    st,
                ),
                "r0",
            )?;
        }
        ws.dl_out_into(&mut raw15, st)?;
        // `d.err` is sticky (`atomicOr`); checked once at head end below.
        let s0 = decode_c5(&raw15)?;
        absorb_ext(ch, SC_ROUND, &s0);
        let mut r_prev = C::challenge(ch, SC_CH);
        rounds.push(s0);
        rho.push(r_prev);
        sub_scale *= eq1_c(sub[0], r_prev);
        tau_scale *= eq1_c(tau[0], r_prev);
        {
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_pub_step(
                        0,
                        nr as u32,
                        nc as u32,
                        row_lo as u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        ws.ptr_mm(mm_bank),
                        ws.ptr_mm(mm_bank ^ 1),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_sub_c(col_bank ^ 1),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_tau_c(col_bank ^ 1),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        st,
                    ),
                    "pub_step0",
                )?;
            }
            mm_bank ^= 1;
            col_bank ^= 1;
        }

        // Column rounds j = 1 .. nc - 1.
        for j in 1..nc {
            let (src, dst) = if cur_is_a {
                (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
            } else {
                (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
            };
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_round(
                        src,
                        dst,
                        if j == 1 { d_lo } else { std::ptr::null() },
                        if j == 1 { d_hi } else { std::ptr::null() },
                        if j == 1 { d_att } else { std::ptr::null() },
                        nr as u32,
                        nc as u32,
                        j as u32,
                        row_lo as u64,
                        two_lb_u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        bt_w.as_ptr(),
                        sub_w.as_ptr().add(3 * j),
                        tau_w.as_ptr().add(3 * j),
                        ws.ptr_sub_r(),
                        ws.ptr_th_r(),
                        ws.ptr_tau_r(),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_mm(mm_bank),
                        ws.partials.ptr_mut(),
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "col_round",
                )?;
            }
            cur_is_a = !cur_is_a;
            ws.dl_out_into(&mut raw15, st)?;
            let sj = decode_c5(&raw15)?;
            absorb_ext(ch, SC_ROUND, &sj);
            r_prev = C::challenge(ch, SC_CH);
            rounds.push(sj);
            rho.push(r_prev);
            sub_scale *= eq1_c(sub[j], r_prev);
            tau_scale *= eq1_c(tau[j], r_prev);
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            let last_col = j + 1 == nc;
            let row0 = ws.ptr_row(0);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_pub_step(
                        j as u32,
                        nr as u32,
                        nc as u32,
                        row_lo as u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        ws.ptr_mm(mm_bank),
                        ws.ptr_mm(mm_bank ^ 1),
                        if last_col { std::ptr::null() } else { ws.ptr_sub_c(col_bank) },
                        if last_col { std::ptr::null_mut() } else { ws.ptr_sub_c(col_bank ^ 1) },
                        if last_col { std::ptr::null() } else { ws.ptr_tau_c(col_bank) },
                        if last_col { std::ptr::null_mut() } else { ws.ptr_tau_c(col_bank ^ 1) },
                        if last_col { ws.ptr_sub_r() } else { std::ptr::null() },
                        if last_col { ws.ptr_th_r() } else { std::ptr::null() },
                        if last_col { ws.ptr_tau_r() } else { std::ptr::null() },
                        if last_col { row0 } else { std::ptr::null_mut() },
                        if last_col { row0.add(3 * ws.max_r) } else { std::ptr::null_mut() },
                        if last_col { row0.add(6 * ws.max_r) } else { std::ptr::null_mut() },
                        if last_col { row0.add(9 * ws.max_r) } else { std::ptr::null_mut() },
                        st,
                    ),
                    "pub_step",
                )?;
            }
            mm_bank ^= 1;
            if !last_col {
                col_bank ^= 1;
            } else {
                row_bank = 0;
            }
        }

        // Row rounds j = nc .. n - 1 (single-CTA fused fold + eval).
        for j in nc..n {
            let (src, dst) = if cur_is_a {
                (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
            } else {
                (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
            };
            let len_j = 1usize << (n - j);
            let fold_pub = if j == nc { 0u32 } else { 1u32 };
            let pub_src = ws.ptr_row(row_bank);
            let pub_dst = ws.ptr_row(row_bank ^ 1);
            let rp_w = of_c(r_prev);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_row_round(
                        src,
                        dst,
                        pub_src,
                        pub_dst,
                        len_j as u32,
                        ws.max_r as u32,
                        fold_pub,
                        two_lb_u64,
                        rp_w.as_ptr(),
                        bt_w.as_ptr(),
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "row_round",
                )?;
            }
            cur_is_a = !cur_is_a;
            if fold_pub != 0 {
                row_bank ^= 1;
            }
            ws.dl_out_into(&mut raw15, st)?;
            let sj = decode_c5(&raw15)?;
            absorb_ext(ch, SC_ROUND, &sj);
            r_prev = C::challenge(ch, SC_CH);
            rounds.push(sj);
            rho.push(r_prev);
        }
        drop(r_rounds);

        // Final fold of T0..T4 + piggybacked smax MLE in 1 sync.
        let r_sm = crate::nvtx::range("ak3.exp.smax");
        let src = if cur_is_a { ws.buf_a.ptr() } else { ws.buf_b.ptr() };
        let rp_w = of_c(r_prev);
        let (fin_a, fin_bz, fin_att, fin_lo, fin_hi, sm) = if hw.smax.is_empty() {
            let off = h * (1usize << ex.log_s) + row_lo;
            let smax_ptr = crate::gpu1to1::wit_dev::with_held_keyed(
                crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0),
                |d| d.smax_ptr_at(off, 1 << nr),
            )?;
            let mut rho_r_w = [0u64; 64];
            let rho_r_ptr = pack_e3_stack(&rho[nc..], &mut rho_r_w)?;
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_finals_smax(
                        src,
                        rp_w.as_ptr(),
                        smax_ptr,
                        rho_r_ptr,
                        nr as u32,
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "finals_smax",
                )?;
            }
            let mut raw18 = [0u64; 18];
            ws.dl_out_into(&mut raw18, st)?;
            (
                to_c([raw18[0], raw18[1], raw18[2]])?,
                to_c([raw18[3], raw18[4], raw18[5]])?,
                to_c([raw18[6], raw18[7], raw18[8]])?,
                to_c([raw18[9], raw18[10], raw18[11]])?,
                to_c([raw18[12], raw18[13], raw18[14]])?,
                to_c([raw18[15], raw18[16], raw18[17]])?,
            )
        } else {
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_finals_smax(
                        src,
                        rp_w.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "finals",
                )?;
            }
            ws.dl_out_into(&mut raw15, st)?;
            let sm = dev_mle_base(eng, &base_words(&hw.smax[row_lo..row_lo + (1 << nr)]), &rho[nc..])?;
            (
                to_c([raw15[0], raw15[1], raw15[2]])?,
                to_c([raw15[3], raw15[4], raw15[5]])?,
                to_c([raw15[6], raw15[7], raw15[8]])?,
                to_c([raw15[9], raw15[10], raw15[11]])?,
                to_c([raw15[12], raw15[13], raw15[14]])?,
                sm,
            )
        };
        drop(r_sm);
        let finals = vec![fin_lo, fin_hi, fin_att, fin_a, fin_bz, sm];
        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 2);
        let e5 = EvalClaim { point: rho.clone(), value: exp_prove::v5_of(ex, blk, &rho, &finals) };
        after(b, &e5, ch);
        out.push(ExpBlockProof { rounds, finals });
        rhos.push(rho);
    }
    #[cfg(test)]
    let skip_final_check = EXPF_SKIP_FINAL_CHECK.with(|c| c.get());
    #[cfg(not(test))]
    let skip_final_check = false;
    if !skip_final_check && hw.blocks.iter().any(|bw| bw.lo.is_empty()) {
        crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
            d.check_on(eng.stream())
        })?;
    }
    Ok((ExpHeadProof { split, blocks: out }, rhos))
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_with_ws<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ws: &mut Option<ExpFastWs>,
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    if expf_eligible(&blocks)? {
        let fast_ws = match ws {
            Some(w) => w,
            None => ws.insert(ExpFastWs::new(eng, &blocks)?),
        };
        return dev_exp_head_fast(eng, ex, layer, h, hw, cl, cheat, ch, after, fast_ws);
    }
    dev_exp_head_generic(eng, ex, layer, h, hw, cl, cheat, ch, after)
}

/// E1-E4 of head `h` with `after(b, E5)` per block; the proof and `rho_b`.
pub(crate) fn dev_exp_head<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    let mut local_ws = None;
    dev_exp_head_with_ws(eng, ex, layer, h, hw, cl, cheat, ch, after, &mut local_ws)
}

// ---------------------------------------------------------------------------
// Live 0xF6 masked E3 prover (Part 10 ExpSplit + Part 6 m_av + F-5 Den commit)
// wired directly to ak3_exp_fast.cu (unchanged) + ak3_msc.cu + den_slots.cu.
// ---------------------------------------------------------------------------

#[cfg(feature = "field_k3")]
fn d2d_copy_words(dst: *mut u64, src: *const u64, words: usize, st: crate::gpu1to1::ak3_mem::Stream) -> Res<()> {
    // SAFETY: caller ensures `dst` and `src` hold `words` device words on `st`.
    let rc = unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, words, st.raw()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("ak3 layer v6: d2d copy rc={rc}"))
    }
}

#[cfg(feature = "field_k3")]
fn sec_from_dev_ptr(
    src: *const u64,
    words: usize,
    st: crate::gpu1to1::ak3_mem::Stream,
) -> Res<crate::gpu1to1::ak3_msc::SecSlice> {
    let mut dst = crate::gpu1to1::ak3_msc::SecSlice::zeroed_on(words, st).named("v6 sec_from_dev_ptr")?;
    d2d_copy_words(dst.as_mut_ptr(), src, words, st)?;
    Ok(dst)
}

#[cfg(feature = "field_k3")]
fn decode_e3_slice<C: ChallengeField>(xs: &[E3]) -> Res<Vec<C>> {
    xs.iter().map(|&e| to_c(e)).collect()
}

/// Compute plain E1 block totals `v_b = w_b * MLE_e(sub_b)` for all `(heads, blocks)` directly
/// into a device-resident `Class::Secret` buffer (`SecretDevU64`) using `zkml_1to1_expf_split_dot`.
/// Zero host copy of `v_b` ever occurs (D29 2.7).
#[cfg(feature = "field_k3")]
pub(crate) fn dev_exp_v_blocks_into_secret<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    ew: &ExpWitness,
    head_r_outs: &[Vec<C>],
    ws: &mut Option<ExpFastWs>,
) -> Res<crate::den_slots::SecretDevU64> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    let nb = blocks.len();
    let nh = ew.heads.len();
    if nh == 0 || head_r_outs.len() != nh {
        return Err("ak3 layer v6: head count mismatch for v_b split".to_string());
    }
    let fast_ws = match ws {
        Some(w) => w,
        None => ws.insert(ExpFastWs::new(eng, &blocks)?),
    };
    let st_obj = eng.stream();
    let mut v_sec = crate::den_slots::SecretDevU64::alloc_uninit(nh * nb * 3, st_obj).named("v_b secret")?;
    for h in 0..nh {
        // SAFETY: `v_sec` holds `nh * nb * 3` words.
        let dst = unsafe { v_sec.as_mut_ptr().add(h * nb * 3) };
        exp_v_blocks_head_into(eng, ex, layer, h, &blocks, &ew.heads[h], &head_r_outs[h], fast_ws, dst)?;
    }
    Ok(v_sec)
}

/// Refusal name: the D29 split wire `a_wire[h]` differs from the `av_mm` value `a[h]`.
pub(crate) const NAME_AV_A_WIRE: &str = "0xF6 D29 split: a_wire[h] != av_mm a[h]";

/// [`dev_exp_v_blocks_into_secret`] for head `h` alone: `nb * 3` words, `Class::Secret`.
#[cfg(feature = "field_k3")]
pub(crate) fn dev_exp_v_blocks_head_into_secret<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    r_out: &[C],
    ws: &mut Option<ExpFastWs>,
) -> Res<crate::den_slots::SecretDevU64> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    let fast_ws = match ws {
        Some(w) => w,
        None => ws.insert(ExpFastWs::new(eng, &blocks)?),
    };
    let mut v_sec = crate::den_slots::SecretDevU64::alloc_uninit(blocks.len() * 3, eng.stream()).named("v_b secret")?;
    exp_v_blocks_head_into(eng, ex, layer, h, &blocks, hw, r_out, fast_ws, v_sec.as_mut_ptr())?;
    Ok(v_sec)
}

/// `v_b = w_b * MLE_e(sub_b)` of 1 head into `dst` (`nb * 3` device words). A device-held
/// witness (no host columns) builds `e` on the device, as [`dev_exp_head_fast`] does.
#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
fn exp_v_blocks_head_into<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    blocks: &[(usize, usize, usize)],
    hw: &ExpHeadWit,
    r_out: &[C],
    fast_ws: &mut ExpFastWs,
    dst: *mut u64,
) -> Res<()> {
    use crate::gpu1to1::ak3_ffi as effi;
    let st = eng.stream().raw();
    let mut sub_buf = [0u64; 96];
    if hw.blocks.iter().all(|bw| bw.lo.is_empty()) {
        return crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
            for (b, &blk) in blocks.iter().enumerate() {
                let (nr, nc, _) = blk;
                let (sub, w) = xp::block_subpoint(ex.log_s, blk, r_out).ok_or("subpoint")?;
                let sub_ptr = pack_e3_stack(&sub, &mut sub_buf)?;
                let w_w = of_c(w);
                // SAFETY: `fast_ws.buf_a` holds `max_len` words (checked); `dst` holds `nb * 3` words.
                unsafe {
                    let n_blk = d.e_into_on(h, b, fast_ws.buf_a.ptr_mut(), eng.stream())?;
                    if n_blk > fast_ws.max_len {
                        return Err("v6 split_dot: block exceeds workspace".to_string());
                    }
                    expf_rc(
                        effi::zkml_1to1_expf_split_dot(
                            sub_ptr,
                            nr as u32,
                            nc as u32,
                            w_w.as_ptr(),
                            fast_ws.buf_a.ptr(),
                            fast_ws.ptr_sub_r(),
                            fast_ws.ptr_sub_c(0),
                            fast_ws.partials.ptr_mut(),
                            dst.add(b * 3),
                            st,
                        ),
                        "v6 split_dot",
                    )?;
                }
            }
            d.check_on(eng.stream())
        });
    }
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, _) = blk;
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, r_out).named("subpoint")?;
        let sub_ptr = pack_e3_stack(&sub, &mut sub_buf)?;
        let w_w = of_c(w);
        let e_words = block_e_words(blk, bw);
        let e_dev = eng.upload(&e_words).named("v6 e_words")?;
        // SAFETY: `dst` holds `nb * 3` words; workspace buffers match `blocks`.
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_split_dot(
                    sub_ptr,
                    nr as u32,
                    nc as u32,
                    w_w.as_ptr(),
                    e_dev.ptr(),
                    fast_ws.ptr_sub_r(),
                    fast_ws.ptr_sub_c(0),
                    fast_ws.partials.ptr_mut(),
                    dst.add(b * 3),
                    st,
                ),
                "v6 split_dot",
            )?;
        }
    }
    Ok(())
}

/// Compute `c_b = ba * o_b + (2 * bd) * p_u + bd * p_c` purely on GPU via `ak3_msc::TailTables`
/// (`DEC-62` 0/0/0/0) into `Class::Secret` `SecSlice` (zero host copy of `c_b`, `o_b`, `p_u`, `p_c`).
#[cfg(feature = "field_k3")]
fn compute_cb_on_gpu<C: ChallengeField>(
    ba: C,
    bd: C,
    ob_ptr: *const u64,
    pu_ptr: *const u64,
    pc_ptr: *const u64,
    st: crate::gpu1to1::ak3_mem::Stream,
) -> Res<crate::gpu1to1::ak3_msc::SecSlice> {
    use crate::gpu1to1::ak3_msc::{SecSlice, TailProg, TailTables};
    let ob = sec_from_dev_ptr(ob_ptr, 3, st)?;
    let pu = sec_from_dev_ptr(pu_ptr, 3, st)?;
    let pc = sec_from_dev_ptr(pc_ptr, 3, st)?;
    let mut tt = TailTables::new(3, 2, st).named("cb tt")?;
    tt.bcast_slot(0, &ob).named("cb bcast ob")?;
    tt.bcast_slot(1, &pu).named("cb bcast pu")?;
    tt.bcast_slot(2, &pc).named("cb bcast pc")?;
    let two = C::one() + C::one();
    let prog = TailProg::new(3, &[(of_c(ba), vec![0]), (of_c(two * bd), vec![1]), (of_c(bd), vec![2])])
        .named("cb prog")?;
    let mut out = SecSlice::zeroed_on(6, st).named("cb out")?;
    tt.eval(&prog, 1, &mut out).named("cb eval")?;
    tt.finish().named("cb finish")?;
    Ok(out)
}

/// Compute `M^2` purely on GPU via `ak3_msc::TailTables` (`DEC-62` 0/0/0/0) into `Class::Secret`.
#[cfg(feature = "field_k3")]
fn compute_square_on_gpu(
    m_sec: &crate::gpu1to1::ak3_msc::SecSlice,
    st: crate::gpu1to1::ak3_mem::Stream,
) -> Res<crate::gpu1to1::ak3_msc::SecSlice> {
    use crate::gpu1to1::ak3_msc::{SecSlice, TailProg, TailTables};
    let mut tt = TailTables::new(1, 2, st).named("sq tt")?;
    tt.bcast_slot(0, m_sec).named("sq bcast")?;
    let prog = TailProg::new(1, &[(ONE, vec![0, 0])]).named("sq prog")?;
    let mut out = SecSlice::zeroed_on(9, st).named("sq out")?;
    tt.eval(&prog, 2, &mut out).named("sq eval")?;
    tt.finish().named("sq finish")?;
    Ok(out)
}

/// Build the exact `ak3_msc::TailProg` for raised round `k in 0..5` on the 25-slot `TailTables`:
/// slots `0..5` = `[A, Bz, att, lo, hi]`, `5..9` = `[W_b, eq_theta, eq_tau, mm]`,
/// `9..14` = `[M_A, M_Bz, M_att, M_lo, M_hi]`, `14` = `M_att_sq`,
/// `15..20` = `SX_0..4`, `20..25` = `S1X_0..4`.
#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
fn build_e3_tail_prog<C: ChallengeField>(
    k: usize,
    kap_bound: &[C],
    ba: C,
    bd: C,
    batt: C,
    n1: C,
    n2: C,
    n3: C,
    two_lb: C,
) -> Res<crate::gpu1to1::ak3_msc::TailProg> {
    use crate::gpu1to1::ak3_msc::TailProg;
    let one = C::one();
    let two = one + one;
    let atom_terms = |idx: usize, slot: u16, m_slot: u16| -> Vec<(C, Vec<u16>)> {
        if idx < k {
            vec![(one, vec![slot]), (kap_bound[idx], vec![m_slot])]
        } else if idx == k {
            vec![(one, vec![slot]), (one, vec![m_slot, 15 + idx as u16, 20 + idx as u16])]
        } else {
            vec![(one, vec![slot])]
        }
    };
    let hat_a = atom_terms(0, 0, 9);
    let hat_bz = atom_terms(1, 1, 10);
    let hat_att = atom_terms(2, 2, 11);
    let hat_lo = atom_terms(3, 3, 12);
    let hat_hi = atom_terms(4, 4, 13);
    let hat_att_sq: Vec<(C, Vec<u16>)> = if k < 2 {
        vec![(one, vec![2, 2])]
    } else if k == 2 {
        vec![(one, vec![2, 2]), (two, vec![2, 11, 17, 22]), (one, vec![14, 17, 22, 17, 22])]
    } else {
        let k2 = kap_bound[2];
        vec![(one, vec![2, 2]), (two * k2, vec![2, 11]), (k2 * k2, vec![14])]
    };

    let mut monos: Vec<(E3, Vec<u16>)> = Vec::with_capacity(36);
    let mut push_term = |c: C, mut ix: Vec<u16>| {
        if !c.is_zero() {
            ix.sort_unstable();
            monos.push((of_c(c), ix));
        }
    };
    // Term 1: (ba * W_b + bd * eq_theta) * (1 - mm) * hat_A * hat_Bz.
    let pub_lin = [(ba, vec![5u16]), (-ba, vec![5, 8]), (bd, vec![6]), (-bd, vec![6, 8])];
    for (cp, ip) in &pub_lin {
        for (ca, ia) in &hat_a {
            for (cb, ib) in &hat_bz {
                let mut ix = Vec::with_capacity(ip.len() + ia.len() + ib.len());
                ix.extend_from_slice(ip);
                ix.extend_from_slice(ia);
                ix.extend_from_slice(ib);
                push_term(*cp * *ca * *cb, ix);
            }
        }
    }
    // Term 2: batt * eq_theta * hat_att.
    for (ct, it) in &hat_att {
        let mut ix = vec![6u16];
        ix.extend_from_slice(it);
        push_term(batt * *ct, ix);
    }
    // Term 3a: n1 * eq_tau * hat_att * (hat_lo + 2^lb * hat_hi).
    for (ct, it) in &hat_att {
        for (cl, il) in &hat_lo {
            let mut ix = Vec::with_capacity(1 + it.len() + il.len());
            ix.push(7u16);
            ix.extend_from_slice(it);
            ix.extend_from_slice(il);
            push_term(n1 * *ct * *cl, ix);
        }
        for (ch_c, ih) in &hat_hi {
            let mut ix = Vec::with_capacity(1 + it.len() + ih.len());
            ix.push(7u16);
            ix.extend_from_slice(it);
            ix.extend_from_slice(ih);
            push_term(n1 * two_lb * *ct * *ch_c, ix);
        }
    }
    // Term 3b: n2 * eq_tau * hat_att * mm.
    for (ct, it) in &hat_att {
        let mut ix = Vec::with_capacity(2 + it.len());
        ix.push(7u16);
        ix.push(8u16);
        ix.extend_from_slice(it);
        push_term(n2 * *ct, ix);
    }
    // Term 3c: n3 * eq_tau * (hat_att^2 - hat_att).
    for (cs, is) in &hat_att_sq {
        let mut ix = Vec::with_capacity(1 + is.len());
        ix.push(7u16);
        ix.extend_from_slice(is);
        push_term(n3 * *cs, ix);
    }
    for (ct, it) in &hat_att {
        let mut ix = Vec::with_capacity(1 + it.len());
        ix.push(7u16);
        ix.extend_from_slice(it);
        push_term(-n3 * *ct, ix);
    }
    TailProg::new(25, &monos).named("e3 tail prog")
}

/// Build the 4 small (`len = 32`) public tables `[W_b, eq_theta, eq_tau, mm]` after fixing
/// prefix challenges `rho_prefix` (used only when `nr < 5` on small test blocks; for `nr >= 5`
/// including all `1x4096x16` blocks, the 4 tables are copied D2D from `ws.ptr_row`).
#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
fn build_pub_tail_tables_small<C: ChallengeField>(
    blk: (usize, usize, usize),
    sub: &[C],
    w: C,
    theta: &[C],
    tau: &[C],
    rho_prefix: &[C],
    tail_len: usize,
) -> Res<[Vec<u64>; 4]> {
    let (_nr, nc, _) = blk;
    let tail_bits = tail_len.trailing_zeros() as usize;
    let mut out = [
        Vec::with_capacity(3 * tail_len),
        Vec::with_capacity(3 * tail_len),
        Vec::with_capacity(3 * tail_len),
        Vec::with_capacity(3 * tail_len),
    ];
    let mut pt = Vec::with_capacity(rho_prefix.len() + tail_bits);
    for x in 0..tail_len {
        pt.clear();
        pt.extend_from_slice(rho_prefix);
        for bit in 0..tail_bits {
            pt.push(if ((x >> bit) & 1) != 0 { C::one() } else { C::zero() });
        }
        let wb = w * zkml_reduction::fasr_next::field::eq_eval(sub, &pt).named("tail wb")?;
        let eqr = zkml_reduction::fasr_next::field::eq_eval(theta, &pt[nc..]).named("tail eqr")?;
        let eqt = zkml_reduction::fasr_next::field::eq_eval(tau, &pt).named("tail eqt")?;
        let mm = xp::mask_mle(blk, &pt);
        for (slot, val) in [wb, eqr, eqt, mm].into_iter().enumerate() {
            out[slot].extend_from_slice(&of_c(val));
        }
    }
    Ok(out)
}

/// Compute masked `smax` final `hat_sm = smax~(rho_r) + M_sm * kappa(r_last)` purely on GPU:
/// clear `smax~(rho_r)` stays inside `Class::Secret` `SecSlice` (zero Secret D2H).
#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
fn mask_smax_on_gpu<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    blk: (usize, usize, usize),
    hw: &ExpHeadWit,
    rho_r: &[C],
    r_last: C,
    m_sm_sec: &crate::gpu1to1::ak3_msc::SecSlice,
) -> Res<C> {
    use crate::gpu1to1::ak3_ffi as effi;
    use crate::gpu1to1::ak3_msc::{PubBuf, SecSlice, TailTables};
    let (nr, _, row_lo) = blk;
    let st_obj = eng.stream();
    let st = st_obj.raw();
    let dummy_src = SecSlice::zeroed_on(30, st_obj).named("smax dummy_src")?;
    let mut fin_sec = SecSlice::zeroed_on(18, st_obj).named("smax fin_sec")?;
    let mut rho_r_w = [0u64; 64];
    let rho_r_ptr = pack_e3_stack(rho_r, &mut rho_r_w)?;
    let r_last_w = of_c(r_last);

    let smax_dev_guard = if hw.smax.is_empty() {
        None
    } else {
        let slice = &hw.smax[row_lo..row_lo + (1 << nr)];
        let bw = base_words(slice);
        Some(SecSlice::from_host(&bw, st_obj).named("smax upload")?)
    };
    let smax_ptr = match &smax_dev_guard {
        Some(b) => b.as_ptr(),
        None => {
            let off = h * (1usize << ex.log_s) + row_lo;
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                d.smax_ptr_at(off, 1 << nr)
            })?
        }
    };
    // SAFETY: `dummy_src` holds 5*6 words, `fin_sec` holds 6*3 words, `smax_ptr` holds `2^nr` words.
    unsafe {
        expf_rc(
            effi::zkml_1to1_expf_finals_smax(
                dummy_src.as_ptr(),
                r_last_w.as_ptr(),
                smax_ptr,
                rho_r_ptr,
                nr as u32,
                fin_sec.as_mut_ptr(),
                st,
            ),
            "v6 smax_mle",
        )?;
    }
    // Extract clear smax MLE (words 15..18) D2D into a 3-word SecSlice and apply K-SUM atom mask.
    let sm_val = sec_from_dev_ptr(unsafe { fin_sec.as_ptr().add(15) }, 3, st_obj)?;
    let mut tt_sm = TailTables::new(1, 2, st_obj).named("smax tt")?;
    tt_sm.bcast_slot(0, &sm_val).named("smax bcast")?;
    tt_sm.fold(ZERO).named("smax fold")?;
    let mut pub_sm = PubBuf::zeroed_on(3, st_obj).named("smax pub")?;
    tt_sm.atom_final(0, m_sm_sec, r_last_w, &mut pub_sm).named("smax atom")?;
    let w = pub_sm.download(3).named("smax dl")?;
    tt_sm.finish().named("smax tt finish")?;
    drop(smax_dev_guard);
    to_c([w[0], w[1], w[2]])
}

/// Live `0xF6` GPU masked E3 head prover:
/// - Runs unchanged `ak3_exp_fast.cu` for early rounds `0..n-5` writing plain `g_j` into `SecSlice`
///   and assembling masked `h_j` with GPU offset `c_b = ba * o_b + bd * (2*p_u + p_c)` via
///   `ak3_msc.cu` (`k_msc_asm`, `k_msc_sum`).
/// - Transitions D2D to `ak3_msc.cu` (`k_msc_tail`) for the last 5 raised atom rounds (`[6,6,6,5,5]`).
/// - Produces all 6 masked finals (`hat_lo..hat_sm`) purely on GPU via `k_msc_sum` (`SUM_ATOM`).
/// - Zero host copies of Secret `c_b`, `m_b`, `m_av`, `o_d`, `p_u`, `p_c`, `smax`, or plain `g_j`.
#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_exp_head_masked_v6<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    r_out: &[C],
    den_state: &crate::den_slots::LayerDenState,
    e3_round_effs: &[crate::gpu1to1::ak3_msc::SecSlice],
    atom_masks_dev: &[[crate::gpu1to1::ak3_msc::SecSlice; 6]],
    mut eval_dclaim: Option<&mut dyn FnMut(usize, &[C]) -> Res<[C; 2]>>,
    ws_opt: &mut Option<ExpFastWs>,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> Res<(zkml_reduction::fasr_next::exp::ExpHeadMaskedProof<C>, Vec<Vec<C>>, Vec<Vec<C>>)> {
    use crate::gpu1to1::ak3_ffi as effi;
    use crate::gpu1to1::ak3_msc::{MaskedLoop, PubBuf, SecSlice, TailTables};
    use zkml_reduction::fasr_next::exp::{ExpBlockMaskedProof, ExpHeadMaskedProof};
    use zkml_reduction::skel::v4v::den_p10_c1b::{DenShape, EXP_DCLAIM};

    deg3::<C>()?;
    if layer >= crate::den_slots::MAX_LAYERS_V6 {
        return Err(format!("ak3 layer v6: layer {layer} >= {}", crate::den_slots::MAX_LAYERS_V6));
    }
    let blocks = ex.blocks();
    let nb = blocks.len();
    if e3_round_effs.len() != nb || atom_masks_dev.len() != nb {
        return Err("ak3 layer v6: mask slice length != e3 blocks".to_string());
    }
    if !expf_eligible(&blocks)? {
        return Err("ak3 layer v6: exp block geometry not eligible for ak3_exp_fast".to_string());
    }
    let ws = match ws_opt {
        Some(w) => w,
        None => ws_opt.insert(ExpFastWs::new(eng, &blocks)?),
    };
    let st_obj = eng.stream();
    let st = st_obj.raw();
    let den_shape = DenShape::new(ex.log_s as u32, den_state.shape().heads, nb).named("den shape")?;

    // Public wire values from den_slots.cu (k_d29_pad_split): ONLY a_wire and u_wire crossed D2H.
    let a_wire: C = to_c(*den_state.wire_a().get(h).named("wire_a head")?)?;
    let mut split = Vec::with_capacity(nb);
    for b in 0..nb {
        split.push(to_c(*den_state.wire_u().get(h * nb + b).named("wire_u block")?)?);
    }

    let mut cb_bytes = ext_bytes(r_out);
    cb_bytes.extend_from_slice(&ext_bytes(&[a_wire]));
    ch.absorb(EXP_CLAIM, &cb_bytes);
    absorb_ext(ch, EXP_SPLIT, &split);

    let two_lb_u64 = 1u64 << ex.lb;
    let two_lb_c = C::from(two_lb_u64);
    let off_c = zkml_reduction::fasr_next::requant::pow2::<C>(ex.span as i64);
    let inv2f_c = zkml_reduction::fasr_next::requant::pow2::<C>(-(ex.frac as i64));
    let m26_c = zkml_reduction::fasr_next::requant::pow2::<C>(xp::MASK_LOG2 as i64);
    let mut out_blocks = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    let mut thetas = Vec::with_capacity(nb);

    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        if n < 6 {
            return Err(format!("ak3 layer v6: block vars {n} < 6"));
        }
        let len = 1usize << n;
        let degs = xp::e3_masked_round_degs(n);
        let tail_start = n - 5;

        // Spec E-20 (9) order on the single layer transcript: theta -> EXP_DCLAIM -> tau -> EXP_BATCH.
        let theta: Vec<C> = challenges(ch, SC_ROW_POINT, nr);
        let ia = den_shape.e3_claim_index(h, b, 0).named("e3 claim ia")?;
        let ib = den_shape.e3_claim_index(h, b, 1).named("e3 claim ib")?;
        let dclaim = match eval_dclaim.as_deref_mut() {
            Some(cb) => cb(b, &theta)?,
            None => {
                let pt = zkml_reduction::den_stack::e3_point(&den_shape, blk, h, &theta)
                    .named("e3 den point")?;
                let pt_w: Vec<[u64; 3]> = pt.iter().map(|&c| of_c(c)).collect();
                let dc_w = den_state
                    .eval_e3_dclaim_dev(eng, &pt_w, ia, ib)
                    .named("eval_e3_dclaim_dev")?;
                [to_c(dc_w[0])?, to_c(dc_w[1])?]
            }
        };
        absorb_ext(ch, EXP_DCLAIM, &dclaim);
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, xp::N_EXP_BATCH);
        let (ba, bd, batt, n1, n2, n3) = (bt[0], bt[1], bt[2], bt[3], bt[4], bt[5]);
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, r_out).named("subpoint")?;

        // Build secret offset c_b = ba * o_b + bd * (2*p_u + p_c) purely on GPU (ZERO host copy).
        let ob_ptr = den_state.secret_ob_ptr(h, b).named("secret_ob_ptr")?;
        let pu_ptr = den_state.secret_den_pad_ptr(ia).named("secret_den_pad pu")?;
        let pc_ptr = den_state.secret_den_pad_ptr(ib).named("secret_den_pad pc")?;
        let cb_sec = compute_cb_on_gpu(ba, bd, ob_ptr, pu_ptr, pc_ptr, st_obj)?;

        // Prepare ak3_msc::MaskedLoop (D2D copy of effs so caller slice stays reusable if needed).
        let effs_b = sec_from_dev_ptr(e3_round_effs[b].as_ptr(), e3_round_effs[b].len(), st_obj)?;
        let mut mloop = MaskedLoop::new(&degs, effs_b, st_obj).named("mloop new")?;
        let mu_t_w = mloop.prep().named("mloop prep")?;
        let mu_t = to_c(mu_t_w)?;
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = C::challenge(ch, MSC_EPS);
        mloop.set_eps(of_c(eps)).named("mloop eps")?;

        // Load block witness + public tables into ExpFastWs (identical to dev_exp_head_fast).
        // SAFETY: `ws.buf_a` holds `5 * 3 * max_len` words and `len <= max_len`.
        let o = [0usize, 1, 2, 3, 4].map(|k| unsafe { ws.buf_a.ptr_mut().add(3 * len * k) });
        let (d_lo, d_hi, d_att) = if bw.lo.is_empty() {
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                d.fill_5_slots_on(h, b, o, st_obj)
            })?
        } else {
            let (wa, wbz) = (par_words(&bw.a), par_words(&bw.bz));
            let cols: [&[u64]; 5] = [&wa, &wbz, &bw.att, &bw.lo, &bw.hi];
            for (k, c) in cols.iter().enumerate() {
                let d = eng.upload(c).named("v6 col")?;
                eng.lift_into(&d, len, o[k]).named("v6 lift")?;
            }
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };

        let mut sub_w = [0u64; 96];
        let mut th_w = [0u64; 96];
        let mut tau_w = [0u64; 96];
        let mut bt_w = [0u64; 32];
        let sub_ptr = pack_e3_stack(&sub, &mut sub_w)?;
        let th_ptr = pack_e3_stack(&theta, &mut th_w)?;
        let tau_ptr = pack_e3_stack(&tau, &mut tau_w)?;
        let w_w = of_c(w);
        let bt_ptr = pack_e3_stack(&bt, &mut bt_w)?;
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_init_pub(
                    sub_ptr,
                    th_ptr,
                    tau_ptr,
                    w_w.as_ptr(),
                    nr as u32,
                    nc as u32,
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(0),
                    ws.ptr_tau_c(0),
                    ws.ptr_mm(0),
                    st,
                ),
                "v6 init_pub",
            )?;
        }

        let mut g_sec = SecSlice::zeroed_on(3 * 7, st_obj).named("v6 g_sec")?;
        let mut rounds: Vec<Vec<C>> = Vec::with_capacity(n);
        let mut rho: Vec<C> = Vec::with_capacity(n);
        let mut sub_scale = C::one();
        let mut tau_scale = C::one();
        let mut mm_bank = 0usize;
        let mut col_bank = 0usize;
        let mut row_bank = 0usize;
        let mut cur_is_a = true;

        // Early round j = 0 on unchanged ak3_exp_fast.cu -> g_sec (Class::Secret) -> K-ASM.
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_r0(
                    ws.buf_a.ptr(),
                    d_lo,
                    d_hi,
                    d_att,
                    nr as u32,
                    nc as u32,
                    row_lo as u64,
                    two_lb_u64,
                    bt_ptr,
                    sub_ptr,
                    tau_ptr,
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(col_bank),
                    ws.ptr_tau_c(col_bank),
                    ws.partials.ptr_mut(),
                    g_sec.as_mut_ptr(),
                    st,
                ),
                "v6 r0",
            )?;
        }
        let h0_w = mloop.round(&mut g_sec, 4, Some(&cb_sec)).named("v6 round 0")?;
        let h0 = decode_e3_slice(&h0_w)?;
        absorb_ext(ch, SC_ROUND, &h0);
        let mut r_prev = C::challenge(ch, SC_CH);
        mloop.fold(of_c(r_prev)).named("v6 fold 0")?;
        rounds.push(h0);
        rho.push(r_prev);
        sub_scale *= eq1_c(sub[0], r_prev);
        tau_scale *= eq1_c(tau[0], r_prev);
        if tail_start > 1 {
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_pub_step(
                        0,
                        nr as u32,
                        nc as u32,
                        row_lo as u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        ws.ptr_mm(mm_bank),
                        ws.ptr_mm(mm_bank ^ 1),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_sub_c(col_bank ^ 1),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_tau_c(col_bank ^ 1),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        st,
                    ),
                    "v6 pub_step0",
                )?;
            }
            mm_bank ^= 1;
            col_bank ^= 1;
        }

        // Remaining early column rounds j = 1 .. min(nc, tail_start).
        let col_end = nc.min(tail_start);
        for j in 1..col_end {
            let (src, dst) = if cur_is_a {
                (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
            } else {
                (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
            };
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_round(
                        src,
                        dst,
                        if j == 1 { d_lo } else { std::ptr::null() },
                        if j == 1 { d_hi } else { std::ptr::null() },
                        if j == 1 { d_att } else { std::ptr::null() },
                        nr as u32,
                        nc as u32,
                        j as u32,
                        row_lo as u64,
                        two_lb_u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        bt_w.as_ptr(),
                        sub_w.as_ptr().add(3 * j),
                        tau_w.as_ptr().add(3 * j),
                        ws.ptr_sub_r(),
                        ws.ptr_th_r(),
                        ws.ptr_tau_r(),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_mm(mm_bank),
                        ws.partials.ptr_mut(),
                        g_sec.as_mut_ptr(),
                        st,
                    ),
                    "v6 col_round",
                )?;
            }
            cur_is_a = !cur_is_a;
            let hj_w = mloop.round(&mut g_sec, 4, Some(&cb_sec)).named("v6 col mloop")?;
            let hj = decode_e3_slice(&hj_w)?;
            absorb_ext(ch, SC_ROUND, &hj);
            r_prev = C::challenge(ch, SC_CH);
            mloop.fold(of_c(r_prev)).named("v6 col fold")?;
            rounds.push(hj);
            rho.push(r_prev);
            sub_scale *= eq1_c(sub[j], r_prev);
            tau_scale *= eq1_c(tau[j], r_prev);
            let last_col = j + 1 == nc;
            if j + 1 < col_end || last_col {
                let rp_w = of_c(r_prev);
                let ss_w = of_c(sub_scale);
                let ts_w = of_c(tau_scale);
                let row0 = ws.ptr_row(0);
                unsafe {
                    expf_rc(
                        effi::zkml_1to1_expf_col_pub_step(
                            j as u32,
                            nr as u32,
                            nc as u32,
                            row_lo as u64,
                            rp_w.as_ptr(),
                            ss_w.as_ptr(),
                            ts_w.as_ptr(),
                            ws.ptr_mm(mm_bank),
                            ws.ptr_mm(mm_bank ^ 1),
                            if last_col { std::ptr::null() } else { ws.ptr_sub_c(col_bank) },
                            if last_col { std::ptr::null_mut() } else { ws.ptr_sub_c(col_bank ^ 1) },
                            if last_col { std::ptr::null() } else { ws.ptr_tau_c(col_bank) },
                            if last_col { std::ptr::null_mut() } else { ws.ptr_tau_c(col_bank ^ 1) },
                            if last_col { ws.ptr_sub_r() } else { std::ptr::null() },
                            if last_col { ws.ptr_th_r() } else { std::ptr::null() },
                            if last_col { ws.ptr_tau_r() } else { std::ptr::null() },
                            if last_col { row0 } else { std::ptr::null_mut() },
                            if last_col { row0.add(3 * ws.max_r) } else { std::ptr::null_mut() },
                            if last_col { row0.add(6 * ws.max_r) } else { std::ptr::null_mut() },
                            if last_col { row0.add(9 * ws.max_r) } else { std::ptr::null_mut() },
                            st,
                        ),
                        "v6 col pub_step",
                    )?;
                }
                mm_bank ^= 1;
                if !last_col {
                    col_bank ^= 1;
                } else {
                    row_bank = 0;
                }
            }
        }

        // Early row rounds j = nc .. tail_start (all 1x4096x16 blocks enter here since nr >= 9).
        if tail_start > nc {
            for j in nc..tail_start {
                let (src, dst) = if cur_is_a {
                    (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
                } else {
                    (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
                };
                let len_j = 1usize << (n - j);
                let fold_pub = if j == nc { 0u32 } else { 1u32 };
                let pub_src = ws.ptr_row(row_bank);
                let pub_dst = ws.ptr_row(row_bank ^ 1);
                let rp_w = of_c(r_prev);
                unsafe {
                    expf_rc(
                        effi::zkml_1to1_expf_row_round(
                            src,
                            dst,
                            pub_src,
                            pub_dst,
                            len_j as u32,
                            ws.max_r as u32,
                            fold_pub,
                            two_lb_u64,
                            rp_w.as_ptr(),
                            bt_w.as_ptr(),
                            g_sec.as_mut_ptr(),
                            st,
                        ),
                        "v6 row_round",
                    )?;
                }
                cur_is_a = !cur_is_a;
                if fold_pub != 0 {
                    row_bank ^= 1;
                }
                let hj_w = mloop.round(&mut g_sec, 4, Some(&cb_sec)).named("v6 row mloop")?;
                let hj = decode_e3_slice(&hj_w)?;
                absorb_ext(ch, SC_ROUND, &hj);
                r_prev = C::challenge(ch, SC_CH);
                mloop.fold(of_c(r_prev)).named("v6 row fold")?;
                rounds.push(hj);
                rho.push(r_prev);
            }
        }

        // Transition D2D to ak3_msc::TailTables (25 slots, len = 32) for the last 5 raised rounds.
        let cur_buf = if cur_is_a { ws.buf_a.ptr() } else { ws.buf_b.ptr() };
        let mut tt = TailTables::new(25, 32, st_obj).named("v6 tt")?;
        if tail_start > nc {
            // Pure GPU D2D path (nr >= 6, all 1x4096x16 blocks): fold all 9 tables 64 -> 32 on GPU.
            let mut tt_pre = TailTables::new(9, 64, st_obj).named("v6 tt_pre9")?;
            for s in 0..5 {
                let sl = sec_from_dev_ptr(unsafe { cur_buf.add(s * 3 * 64) }, 3 * 64, st_obj)?;
                tt_pre.load_slot_dev(s, &sl).named("v6 load sec64")?;
            }
            let pub_src = ws.ptr_row(row_bank);
            for p in 0..4 {
                let sl = sec_from_dev_ptr(unsafe { pub_src.add(p * 3 * ws.max_r) }, 3 * 64, st_obj)?;
                tt_pre.load_slot_dev(5 + p, &sl).named("v6 load pub64")?;
            }
            tt_pre.fold(of_c(r_prev)).named("v6 tt_pre fold9")?;
            for s in 0..9 {
                let sl = sec_from_dev_ptr(tt_pre.slot_ptr(s), 3 * 32, st_obj)?;
                tt.load_slot_dev(s, &sl).named("v6 load32")?;
            }
            tt_pre.finish().named("v6 tt_pre finish")?;
        } else if tail_start == nc {
            // Pure GPU D2D path (nr == 5): secret tables fold 64 -> 32; pub_row(0) is already len 32.
            let mut tt_pre = TailTables::new(5, 64, st_obj).named("v6 tt_pre5")?;
            for s in 0..5 {
                let sl = sec_from_dev_ptr(unsafe { cur_buf.add(s * 3 * 64) }, 3 * 64, st_obj)?;
                tt_pre.load_slot_dev(s, &sl).named("v6 load sec64")?;
            }
            tt_pre.fold(of_c(r_prev)).named("v6 tt_pre fold5")?;
            for s in 0..5 {
                let sl = sec_from_dev_ptr(tt_pre.slot_ptr(s), 3 * 32, st_obj)?;
                tt.load_slot_dev(s, &sl).named("v6 load sec32")?;
            }
            tt_pre.finish().named("v6 tt_pre finish")?;
            let pub_src = ws.ptr_row(0);
            for p in 0..4 {
                let sl = sec_from_dev_ptr(unsafe { pub_src.add(p * 3 * ws.max_r) }, 3 * 32, st_obj)?;
                tt.load_slot_dev(5 + p, &sl).named("v6 load pub32")?;
            }
        } else {
            // Small-block path (nr < 5): fold secret tables 64 -> 32 on GPU; upload 32 public entries.
            let mut tt_pre = TailTables::new(5, 64, st_obj).named("v6 tt_pre5s")?;
            for s in 0..5 {
                let sl = sec_from_dev_ptr(unsafe { cur_buf.add(s * 3 * 64) }, 3 * 64, st_obj)?;
                tt_pre.load_slot_dev(s, &sl).named("v6 load sec64s")?;
            }
            tt_pre.fold(of_c(r_prev)).named("v6 tt_pre fold5s")?;
            for s in 0..5 {
                let sl = sec_from_dev_ptr(tt_pre.slot_ptr(s), 3 * 32, st_obj)?;
                tt.load_slot_dev(s, &sl).named("v6 load sec32s")?;
            }
            tt_pre.finish().named("v6 tt_pre finish")?;
            let pub_tabs = build_pub_tail_tables_small(blk, &sub, w, &theta, &tau, &rho, 32)?;
            for (p, words) in pub_tabs.iter().enumerate() {
                let sl = SecSlice::from_host(words, st_obj).named("v6 pub32 upload")?;
                tt.load_slot_dev(5 + p, &sl).named("v6 load pub32s")?;
            }
        }

        // Broadcast secret atom masks into slots 9..14 (A, Bz, att, lo, hi) + M_att^2 into slot 14.
        tt.bcast_slot(9, &atom_masks_dev[b][3]).named("bcast M_A")?;
        tt.bcast_slot(10, &atom_masks_dev[b][4]).named("bcast M_Bz")?;
        tt.bcast_slot(11, &atom_masks_dev[b][2]).named("bcast M_att")?;
        tt.bcast_slot(12, &atom_masks_dev[b][0]).named("bcast M_lo")?;
        tt.bcast_slot(13, &atom_masks_dev[b][1]).named("bcast M_hi")?;
        let m_att_sq = compute_square_on_gpu(&atom_masks_dev[b][2], st_obj)?;
        tt.bcast_slot(14, &m_att_sq).named("bcast M_att_sq")?;
        drop(m_att_sq);

        // Load public coordinate bit tables SX_0..4 (slots 15..20) and S1X_0..4 (slots 20..25).
        for k in 0..5usize {
            let mut sx = Vec::with_capacity(3 * 32);
            let mut s1x = Vec::with_capacity(3 * 32);
            for i in 0..32usize {
                if ((i >> k) & 1) != 0 {
                    sx.extend_from_slice(&ONE);
                    s1x.extend_from_slice(&ZERO);
                } else {
                    sx.extend_from_slice(&ZERO);
                    s1x.extend_from_slice(&ONE);
                }
            }
            let sx_d = SecSlice::from_host(&sx, st_obj).named("sx upload")?;
            let s1x_d = SecSlice::from_host(&s1x, st_obj).named("s1x upload")?;
            tt.load_slot_dev(15 + k, &sx_d).named("load sx")?;
            tt.load_slot_dev(20 + k, &s1x_d).named("load s1x")?;
        }

        // Last 5 raised rounds k = 0..5 (j = n - 5 + k) on K-TAIL + K-ASM.
        let mut kap_bound: Vec<C> = Vec::with_capacity(5);
        for k in 0..5usize {
            let j = tail_start + k;
            let d_k = degs[j];
            let prog = build_e3_tail_prog(k, &kap_bound, ba, bd, batt, n1, n2, n3, two_lb_c)?;
            if k == 0 {
                tt.eval(&prog, d_k, &mut g_sec).named("v6 tail eval 0")?;
            } else {
                tt.fold_eval(of_c(r_prev), &prog, d_k, &mut g_sec).named("v6 tail fold_eval")?;
            }
            let hj_w = mloop.round(&mut g_sec, d_k, Some(&cb_sec)).named("v6 tail mloop")?;
            let hj = decode_e3_slice(&hj_w)?;
            absorb_ext(ch, SC_ROUND, &hj);
            r_prev = C::challenge(ch, SC_CH);
            mloop.fold(of_c(r_prev)).named("v6 tail fold")?;
            kap_bound.push(r_prev * (C::one() - r_prev));
            rounds.push(hj);
            rho.push(r_prev);
        }

        // Final fold (2 -> 1) and GPU masked atom finals (ZERO Secret D2H).
        tt.fold(of_c(r_prev)).named("v6 final fold")?;
        let mut pub_fin = PubBuf::zeroed_on(3, st_obj).named("v6 pub_fin")?;
        let mut atom_final_c = |slot: usize, m_idx: usize, r_val: C| -> Res<C> {
            tt.atom_final(slot, &atom_masks_dev[b][m_idx], of_c(r_val), &mut pub_fin)
                .named("v6 atom_final")?;
            let w = pub_fin.download(3).named("v6 atom_final dl")?;
            to_c([w[0], w[1], w[2]])
        };
        let hat_lo = atom_final_c(3, 0, rho[n - 2])?;
        let hat_hi = atom_final_c(4, 1, rho[n - 1])?;
        let hat_att = atom_final_c(2, 2, rho[n - 3])?;
        let hat_a = atom_final_c(0, 3, rho[n - 5])?;
        let hat_bz = atom_final_c(1, 4, rho[n - 4])?;
        let hat_sm = mask_smax_on_gpu(eng, ex, layer, h, blk, hw, &rho[nc..], rho[n - 1], &atom_masks_dev[b][5])?;
        let masked_finals = [hat_lo, hat_hi, hat_att, hat_a, hat_bz, hat_sm];
        absorb_ext(ch, SC_FINALS, &masked_finals);

        // E5: emit masked score claim right after SC_FINALS inside the block loop (exact match to
        // verify_exp_head_v6_phase_b_hooked).
        let mm_sc = xp::mask_mle(blk, &rho);
        let bracket = hat_sm - hat_lo - two_lb_c * hat_hi + off_c * mm_sc;
        let sc = EvalClaim { point: rho.clone(), value: bracket * inv2f_c - m26_c * mm_sc };
        let e5 = zkml_reduction::fasr_next::exp::e5_score_masks(ex, den_state.shape().heads, nb, h, b, &rho)
            .ok_or("ak3 layer v6: E5 score masks")?;
        let to_e = |x: C| {
            <crate::goldilocks::Ext as ChallengeField>::from_coords(&x.coords()).ok_or("ak3 layer v6: E5 mask is not GF(p^3)")
        };
        crate::gpu1to1::t39b_c6_notes::e5_pend(h, b, [(e5[0].0, to_e(e5[0].1)?), (e5[1].0, to_e(e5[1].1)?), (e5[2].0, to_e(e5[2].1)?)]);
        after(b, &sc, ch);

        // Free and scrub per-block GPU buffers immediately (C4-MEM F3).
        tt.finish().named("v6 tt finish")?;
        mloop.finish().named("v6 mloop finish")?;
        drop(g_sec);
        drop(cb_sec);

        out_blocks.push(ExpBlockMaskedProof { mu_t, rounds, masked_finals, dclaim });
        rhos.push(rho);
        thetas.push(theta);
    }

    Ok((ExpHeadMaskedProof { split, blocks: out_blocks }, rhos, thetas))
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_generic<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    let nb = blocks.len();
    // E1: v_b = W_b-weighted MLE of the block's e = (1 - mm) A Bz.
    let r_split = crate::nvtx::range("ak3.exp.split");
    let mut split: Vec<C> = blocks
        .iter()
        .zip(&hw.blocks)
        .enumerate()
        .map(|(b, (&blk, bw))| {
            let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
            if bw.lo.is_empty() {
                // Device-held witness: e is built on the device from the stack.
                let e = crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| d.e_buf(h, b))?;
                return Ok(w * dev_mle_ptr(eng, e.ptr(), &sub)?);
            }
            Ok(w * dev_mle_base(eng, &block_e_words(blk, bw), &sub)?)
        })
        .collect::<Res<_>>()?;
    drop(r_split);
    if let Some((hh, b, add)) = cheat.exp_split_add {
        if hh == h {
            split[b] += C::from(add);
            if cheat.exp_split_balance {
                split[(b + 1) % nb] -= C::from(add);
            }
        }
    }
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(EXP_CLAIM, &cb);
    let mut early =
        (cheat.exp_order == ExpOrder::RowPointBeforeSplit).then(|| challenges::<C, F>(ch, SC_ROW_POINT, blocks[0].0));
    absorb_ext(ch, EXP_SPLIT, &split);
    let two_lb = C::from(1u64 << ex.lb);
    let mut out = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        let theta: Vec<C> = early.take().unwrap_or_else(|| challenges(ch, SC_ROW_POINT, nr));
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, xp::N_EXP_BATCH);
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
        let len = 1usize << n;
        let r_load = crate::nvtx::range("ak3.exp.load");
        let mut sc = Sc::new_uninit(eng, 10, len).named("sc")?;
        // Slots: W_b, eq(theta, row), 1 - mm, A, Bz, att, eq(tau), lo, hi, mm.
        let s0 = sc.slot(0);
        eng.eq_into(&e3s(&sub), s0).named("eq sub")?;
        eng.lincomb_into(&[(s0 as *const u64, of_c(w))], len, s0).named("W_b")?;
        let s1 = sc.slot(1);
        eng.eq_skip_into(&e3s(&theta), nc, s1).named("eq theta")?;
        if bw.lo.is_empty() {
            // Device-held witness: the 7 slots come from the device stack.
            let o = [2usize, 3, 4, 5, 7, 8, 9].map(|k| sc.slot(k));
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| d.fill_slots(h, b, o))?;
        } else {
            let (mm, omm): (Vec<u64>, Vec<u64>) = {
                use rayon::prelude::*;
                let mm: Vec<u64> = (0..len).into_par_iter().map(|x| mask_bit(blk, x)).collect();
                let omm = mm.par_iter().map(|&m| 1 - m).collect();
                (mm, omm)
            };
            let (wa, wbz) = (par_words(&bw.a), par_words(&bw.bz));
            let cols: [(usize, &[u64]); 7] =
                [(2, &omm), (3, &wa), (4, &wbz), (5, &bw.att), (7, &bw.lo), (8, &bw.hi), (9, &mm)];
            for &(k, c) in cols.iter() {
                let d = eng.upload(c).named("col")?;
                let s = sc.slot(k);
                eng.lift_into(&d, len, s).named("lift")?;
            }
        }
        let s6 = sc.slot(6);
        eng.eq_into(&e3s(&tau), s6).named("eq tau")?;
        drop(r_load);
        // E3 (spec 1.8.2), degree 4.
        let v = Poly::<C>::v;
        let att = v(5);
        let f = v(0)
            .scale(bt[0])
            .add(&v(1).scale(bt[1]))
            .mul(&v(2))
            .mul(&v(3))
            .mul(&v(4))
            .add(&v(1).mul(&att).scale(bt[2]))
            .add(
                &v(6).mul(
                    &att.mul(&v(7).add(&v(8).scale(two_lb)))
                        .scale(bt[3])
                        .add(&att.mul(&v(9)).scale(bt[4]))
                        .add(&att.mul(&att).sub(&att).scale(bt[5])),
                ),
            );
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, xp::EXP_DEGREE, ch)?;
        let r_sm = crate::nvtx::range("ak3.exp.smax");
        let sm = if hw.smax.is_empty() {
            // Device-held witness: the smax column never left the device.
            let off = h * (1usize << ex.log_s) + row_lo;
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                dev_mle_ptr(eng, d.smax_ptr_at(off, 1 << nr)?, &rho[nc..]).map_err(|e| format!("held smax mle: {e:?}"))
            })?
        } else {
            dev_mle_base(eng, &base_words(&hw.smax[row_lo..row_lo + (1 << nr)]), &rho[nc..])?
        };
        drop(r_sm);
        let finals = vec![fin[7], fin[8], fin[5], fin[3], fin[4], sm];
        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 2);
        let e5 = EvalClaim { point: rho.clone(), value: exp_prove::v5_of(ex, blk, &rho, &finals) };
        after(b, &e5, ch);
        out.push(ExpBlockProof { rounds, finals });
        rhos.push(rho);
    }
    Ok((ExpHeadProof { split, blocks: out }, rhos))
}

/// X0: the `smax` batch DS (degree 2).
pub(crate) fn dev_smax<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    ew: &ExpWitness,
    layer: u32,
    rhos: &[Vec<Vec<C>>],
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, C)> {
    deg3::<C>()?;
    let nb_tot = rhos.len() * ex.blocks().len();
    let alpha: Vec<C> = challenges(ch, SC_CLAIM_BATCH, nb_tot);
    let n = ex.log_s + zkml_reduction::fasr_next::cast_exact::ceil_log2(rhos.len());
    let len = 1usize << n;
    let mut eqs = Vec::new();
    let mut k = 0;
    for (h, rh) in rhos.iter().enumerate() {
        for (b, rho) in rh.iter().enumerate() {
            eqs.push((eng.eq(&e3s(&xp::smax_point_with_heads(ex, rhos.len(), h, b, rho))).named("eq")?, alpha[k]));
            k += 1;
        }
    }
    let mut sc = Sc::new_uninit(eng, 2, len).named("sc")?;
    let held = ew.heads.iter().all(|h| h.smax.is_empty());
    let d = if held {
        // Device-held witness: the column goes D2D into a zero padded buffer.
        let mut d = eng.zeroed(len).named("smax")?;
        crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |e| {
            let n = e.smax_len()?;
            if n > len {
                return Err(format!("held smax column {n} cells past {len}"));
            }
            // SAFETY: d holds len >= n words.
            unsafe { e.copy_smax_to(d.ptr_mut(), n) }.map(|_| ())
        })?;
        d
    } else {
        eng.upload(&base_words(&exp_prove::smax_column(ex, ew))).named("smax")?
    };
    let s0 = sc.slot(0);
    eng.lift_into(&d, len, s0).named("lift")?;
    let parts: Vec<(*const u64, E3)> = eqs.iter().map(|(t, a)| (t.ptr(), of_c(*a))).collect();
    let s1 = sc.slot(1);
    eng.lincomb_into(&parts, len, s1).named("g")?;
    let f = Poly::<C>::v(0).mul(&Poly::v(1));
    let (rounds, _rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
    absorb_ext(ch, SC_FINALS, &[fin[0]]);
    Ok((rounds, fin[0]))
}

/// The device side of the exp epilogue.
pub(crate) struct DevExpEpi<C> {
    p: ExpEpiProof<C>,
    y_lo: Option<Tab>,
    y_hi: Option<Tab>,
    /// Per block (table order): weight point, `beta_lo`, `beta_hi`, `lo`, `hi` columns.
    wpt: Vec<(Vec<C>, C, C, ScrubBuf, ScrubBuf)>,
    per_head: usize,
    /// C2': `Y_lo`, `Y_hi` share 1 root (oracle 3), absorbed once.
    one_root: bool,
}

impl<C: ChallengeField> DevExpEpi<C> {
    fn new(x0_rounds: Vec<Vec<C>>, x0_final: C) -> Self {
        DevExpEpi {
            p: ExpEpiProof {
                x0_rounds,
                x0_final,
                y_lo_root: [0; 32],
                y_hi_root: [0; 32],
                y_lo_zeta: Vec::new(),
                y_hi_zeta: Vec::new(),
                tab_rounds: Vec::new(),
                tab_final: C::zero(),
                y_lo_rho: Vec::new(),
                y_hi_zero: Vec::new(),
            },
            y_lo: None,
            y_hi: None,
            wpt: Vec::new(),
            per_head: 0,
            one_root: false,
        }
    }

    /// X3: `Y_lo = sum_b beta_lo_b lo_b*(eq_w)`, `Y_hi` likewise; commit both
    /// (under `c2p` as 1 commitment, oracle 3).
    #[allow(clippy::too_many_arguments)]
    fn commit_ys(
        &mut self,
        eng: &Eng,
        ex: &ExpLayer,
        ew: &ExpWitness,
        layer: u32,
        rhos: &[Vec<Vec<C>>],
        beta: &[C],
        cheat: Cheat,
        c2p: bool,
        reduce: bool,
        oracle: &mut hz::Oracle,
    ) -> Res<()> {
        let (ml, mh) = (1usize << ex.lb, 1usize << ex.hb);
        let _r = crate::nvtx::range("ak3.fin.x3");
        self.per_head = ex.blocks().len();
        // 1 accumulator per Y: a pushed table is folded in and dropped at once.
        let (mut ylo, mut yhi) = (eng.tab(ml).named("Y_lo")?, eng.tab(mh).named("Y_hi")?);
        // Honest path: beta is fixed before the first push (X3, LS-1 pre-combined), so
        // every block pushes beta*e into 1 zeroed accumulator per table, reduced once.
        let fast = !reduce && !cheat.exp_y_shift;
        // Else 1 push scratch (6 m words) for every block: push_fold zeroes it per call.
        let (mut pacc, mut pacc_h) = if fast {
            (eng.zeroed(6 * ml).named("push scratch")?, eng.zeroed(6 * mh).named("push scratch hi")?)
        } else {
            (eng.zeroed(6 * ml.max(mh)).named("push scratch")?, eng.zeroed(1).named("push scratch hi")?)
        };
        let mut k = 0;
        let r_push = crate::nvtx::range("ak3.fin.x3.push");
        for (h, (hw, rh)) in ew.heads.iter().zip(rhos).enumerate() {
            for (b, (bw, rho)) in hw.blocks.iter().zip(rh).enumerate() {
                let held = bw.lo.is_empty();
                if held && (reduce || cheat.exp_y_shift) {
                    return Err("ak3 layer: a device-held witness has no forger paths".to_string());
                }
                let w = if cheat.exp_weight_zero { vec![C::zero(); rho.len()] } else { rho.clone() };
                let e = eng.eq(&e3s(&w)).named("eq")?;
                let (bl, bh) = (beta[2 * k], beta[2 * k + 1]);
                // As they are (an index >= m sets E_INDEX); only the test
                // driver reduces mod the table size, as the forger's reference.
                let shift = cheat.exp_y_shift as u64;
                let (dlo, dhi) = if held {
                    crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| Ok((d.col_copy_n(h, b, 0, e.n)?, d.col_copy_n(h, b, 1, e.n)?)))?
                } else {
                    (eng.upload_staged(&bw.lo).named("lo col")?, eng.upload_staged(&bw.hi).named("hi col")?)
                };
                if fast {
                    eng.push_acc(e.ptr(), e.n, &dlo, ml, of_c(bl), &mut pacc).named("push acc lo")?;
                    eng.push_acc(e.ptr(), e.n, &dhi, mh, of_c(bh), &mut pacc_h).named("push acc hi")?;
                } else if !reduce && shift == 0 {
                    // The pushed indices are the columns themselves: 1 upload each.
                    eng.push_fold(e.ptr(), e.n, &dlo, ml, of_c(bl), &mut pacc, &mut ylo).named("push fold lo")?;
                    eng.push_fold(e.ptr(), e.n, &dhi, mh, of_c(bh), &mut pacc, &mut yhi).named("push fold hi")?;
                } else {
                    let (ilo, ihi): (Vec<u64>, Vec<u64>) = {
                        use rayon::prelude::*;
                        if reduce {
                            (
                                bw.lo.par_iter().map(|&i| (i + shift) % ml as u64).collect(),
                                bw.hi.par_iter().map(|&i| i % mh as u64).collect(),
                            )
                        } else {
                            (bw.lo.par_iter().map(|&i| i + shift).collect(), bw.hi.clone())
                        }
                    };
                    {
                        let up = eng.upload_staged(&ilo).named("lo")?;
                        eng.push_fold(e.ptr(), e.n, &up, ml, of_c(bl), &mut pacc, &mut ylo).named("push fold lo")?;
                    }
                    {
                        let up = eng.upload_staged(&ihi).named("hi")?;
                        eng.push_fold(e.ptr(), e.n, &up, mh, of_c(bh), &mut pacc, &mut yhi).named("push fold hi")?;
                    }
                }
                #[cfg(test)]
                if crate::gpu1to1::ak3::scrub_test::commit_fault() {
                    return Err("ak3 layer: commit_ys test fault".to_string());
                }
                self.wpt.push((w, bl, bh, dlo, dhi));
                k += 1;
            }
        }
        if fast {
            eng.push_fin(&pacc, ml, &mut ylo).named("push fin lo")?;
            eng.push_fin(&pacc_h, mh, &mut yhi).named("push fin hi")?;
        }
        drop((pacc, pacc_h));
        if let Some((j, add, hi)) = cheat.exp_y_add {
            let y = if hi { &mut yhi } else { &mut ylo };
            let mut v = eng.download(y).named("Y")?;
            v[j] = of_c(to_c::<C>(v[j])? + C::from(add));
            *y = eng.upload_tab(&v).named("Y")?;
        }
        if c2p && oracle.forge.is_none() && crate::gpu1to1::p2c_b1::y_dev_hook_active() {
            let _r_commit = crate::nvtx::range("ak3.fin.x3.commit");
            let r = crate::gpu1to1::p2c_b1::call_y_dev_hook(
                C2P_EXP_Y,
                eng,
                &[(CommitId::YLo, &ylo, ex.lb), (CommitId::YHi, &yhi, ex.hb)],
            )?;
            (self.p.y_lo_root, self.p.y_hi_root) = (r, r);
        } else {
            let cols = |t: &Tab| -> Res<Vec<Vec<B>>> {
                use rayon::prelude::*;
                let mut out: Vec<Vec<B>> = (0..3).map(|_| Vec::with_capacity(t.n)).collect();
                eng.download_chunks(t, |first, w| {
                    for (k, col) in out.iter_mut().enumerate() {
                        let n = w.len() / 3;
                        col.spare_capacity_mut()[first..first + n]
                            .par_iter_mut()
                            .zip(w.par_chunks_exact(3))
                            .for_each(|(o, e)| {
                                o.write(B::from(e[k]));
                            });
                    }
                })
                .named("Y")?;
                // SAFETY: every entry `0 .. n` of each column was written above.
                out.iter_mut().for_each(|c| unsafe { c.set_len(t.n) });
                Ok(out)
            };
            let r_cols = crate::nvtx::range("ak3.fin.x3.cols");
            let (lo, hi) = (cols(&ylo)?, cols(&yhi)?);
            drop(r_cols);
            let _r_commit = crate::nvtx::range("ak3.fin.x3.commit");
            if c2p {
                let (lb, hb) = (ex.lb as usize, ex.hb as usize);
                let r = oracle.commit_multi(&[(CommitId::YLo, &lo, lb), (CommitId::YHi, &hi, hb)]);
                (self.p.y_lo_root, self.p.y_hi_root) = (r, r);
            } else {
                self.p.y_lo_root = oracle.commit(CommitId::YLo, &lo, ex.lb as usize);
                self.p.y_hi_root = oracle.commit(CommitId::YHi, &hi, ex.hb as usize);
            }
        }
        self.one_root = c2p;
        self.y_lo = Some(ylo);
        self.y_hi = Some(yhi);
        Ok(())
    }

    fn absorb_roots<F: FsChain>(&self, ch: &mut F) {
        ch.absorb(LS_ROOT, &self.p.y_lo_root);
        if !self.one_root {
            ch.absorb(LS_ROOT, &self.p.y_hi_root);
        }
    }

    /// Witness tree of block `(h, b)`: `p = beta eq(w)`, `q = gamma - index`.
    #[allow(clippy::too_many_arguments)]
    fn wit_tree_into(&self, eng: &Eng, h: usize, b: usize, hi: bool, gamma: C, n: usize, pp: *mut u64, qp: *mut u64) -> Res<()> {
        let (w, bl, bh, dlo, dhi) = self.wpt.get(h * self.per_head + b).named("witness tree block")?;
        let beta = if hi { *bh } else { *bl };
        eng.eq_into(&e3s(w), pp).named("eq w")?;
        eng.lincomb_into(&[(pp as *const u64, of_c(beta))], n, pp).named("beta eq")?;
        let idx = if hi { dhi } else { dlo };
        eng.affine_into(of_c(gamma), of_c(-C::one()), Some(idx), ZERO, None, n, qp).named("q")
    }

    /// The `TabExp` (on `Y_lo`) or `Z0` (on `Y_hi`) table tree.
    fn tab_tree_into(&self, eng: &Eng, hi: bool, gamma: C, n: usize, pp: *mut u64, qp: *mut u64) -> Res<()> {
        let y = if hi { self.y_hi.as_ref() } else { self.y_lo.as_ref() }.named("Y")?;
        eng.lincomb_into(&[(y.ptr(), ONE)], n, pp).named("Y copy")?;
        eng.affine_into(of_c(gamma), of_c(-C::one()), None, ZERO, None, n, qp).named("q")
    }

    /// X6: `Y_lo`, `Y_hi` at `zeta` when the batch has their depth.
    fn open_ys_at_zeta<F: FsChain>(&mut self, eng: &Eng, ex: &ExpLayer, d: usize, z: &[C], ch: &mut F) -> Res<()> {
        for hi in [false, true] {
            let dep = if hi { ex.hb } else { ex.lb };
            if dep as usize != d {
                continue;
            }
            let y = if hi { self.y_hi.as_ref() } else { self.y_lo.as_ref() }.named("Y")?;
            let sv = dev_coord_mles(eng, y, z)?;
            absorb_ext(ch, SC_SLOT_VALS, &sv);
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
            if hi {
                self.p.y_hi_zeta = sv;
            } else {
                self.p.y_lo_zeta = sv;
            }
        }
        Ok(())
    }

    /// X7: the `TabExp` inner-product DS and the `Y_lo` opening.
    fn prove_tab_ip<F: FsChain>(&mut self, eng: &Eng, ex: &ExpLayer, ch: &mut F) -> Res<()> {
        let ylo = self.y_lo.as_ref().named("Y_lo")?;
        let len = 1usize << ex.lb;
        let mut sc = Sc::new_uninit(eng, 2, len).named("sc")?;
        let s0 = sc.slot(0);
        let held_tab = if crate::gpu1to1::wit_dev::held_on() {
            crate::gpu1to1::wit_dev::with_held(|d| Ok(d.tab_ptr_if_matches(&ex.tab))).ok().flatten()
        } else {
            None
        };
        if let Some((ptr, n)) = held_tab.filter(|&(_, n)| n == len) {
            eng.lift_ptr_into(ptr, len, s0).named("lift tab")?;
        } else {
            let tab_u64 = tab_exp_canon_cached(&ex.tab);
            let d = eng.upload_staged(&tab_u64).named("tab")?;
            eng.lift_into(&d, len, s0).named("lift tab")?;
        }
        sc.set(eng, 1, ylo).named("Y_lo")?;
        let f = Poly::<C>::v(0).mul(&Poly::v(1));
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
        absorb_ext(ch, SC_FINALS, &[fin[1]]);
        let sv = dev_coord_mles(eng, ylo, &rho)?;
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.tab_rounds = rounds;
        self.p.tab_final = fin[1];
        self.p.y_lo_rho = sv;
        Ok(())
    }

    /// X7 end: `Y_hi` at the zero point.
    fn open_hi_zero<F: FsChain>(&mut self, eng: &Eng, ch: &mut F) -> Res<()> {
        let yhi = self.y_hi.as_ref().named("Y_hi")?;
        let y0 = yhi.buf.download_slice_on(0, 3, eng.stream()).named("Y_hi")?;
        let sv: Vec<C> = y0.iter().map(|&w| C::from_base(B::from(w))).collect();
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.y_hi_zero = sv;
        Ok(())
    }
}

/// X3 alone on a new epilogue and a new oracle, for the held-arm test of the
/// exp prover (`commit_ys` is private): the `Y_lo` and `Y_hi` roots.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_ys_roots_for_test<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    ew: &ExpWitness,
    layer: u32,
    rhos: &[Vec<Vec<C>>],
    beta: &[C],
    cheat: Cheat,
    c2p: bool,
) -> Res<([u8; 32], [u8; 32])> {
    let mut x = DevExpEpi::<C>::new(Vec::new(), C::zero());
    let mut oracle = hz::Oracle::default();
    x.commit_ys(eng, ex, ew, layer, rhos, beta, cheat, c2p, false, &mut oracle)?;
    Ok((x.p.y_lo_root, x.p.y_hi_root))
}

/// Requant body Q0-Q4 of head `h` (`params` under `req/params`); proof, rho.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_req_body<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    st: &LayerStmt,
    h: usize,
    params: &[u8],
    rw: &ReqWitness,
    cl: &CastClaim<C>,
    zr: &[C],
    ch: &mut F,
) -> Res<(CastBodyProof<C>, Vec<C>)> {
    deg3::<C>()?;
    let ri = &st.reqs[h];
    let (n, rt) = (ri.n(), st.rt);
    ch.absorb(REQ_PARAMS, params);
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(REQ_CLAIM, &cb);
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, rq::N_LEGS + 2);
    let len = 1usize << n;
    let r_load = crate::nvtx::range("ak3.req.load");
    let mut sc = Sc::new_uninit(eng, 3 + rq::N_ATOMS + 2, len).named("sc")?;
    for (k, pt) in [zr, tau.as_slice(), cl.r_out.as_slice()].iter().enumerate() {
        let s = sc.slot(k);
        eng.eq_into(&pt.iter().map(|&c| of_c(c)).collect::<Vec<_>>(), s).named("eq")?;
    }
    if rw.cols[0].is_empty() {
        // REQDEV: the witness is on the device; no host column, no upload.
        use crate::gpu1to1::req_dev as rd;
        rd::each_atom(st.layer, h, |k, a| {
            let s = sc.slot(3 + k);
            eng.lift_ptr_into(a, len, s).named("lift")
        })?;
        let (dd, dh) = rd::dcols(eng, st.layer, h)?;
        for (k, c) in [&dd, &dh].into_iter().enumerate() {
            let s = sc.slot(3 + rq::N_ATOMS + k);
            eng.lift_into(c, len, s).named("lift D")?;
        }
    } else {
        for k in 0..rq::N_ATOMS {
            let d = eng.upload_canon_ring(&rw.cols[k]).named("atom")?;
            let s = sc.slot(3 + k);
            eng.lift_into(&d, len, s).named("lift")?;
        }
        let col_vars = ri.col_vars();
        let d_rows = &rw.d;
        for (k, shift) in [0u32, 1u32].into_iter().enumerate() {
            let d = eng
                .upload_ring_with(len, |off, dst| {
                    use rayon::prelude::*;
                    if dst.len() >= (1 << 15) {
                        dst.par_chunks_mut(1 << 15).enumerate().for_each(|(ci, ch)| {
                            let base = off + (ci << 15);
                            for (j, slot) in ch.iter_mut().enumerate() {
                                *slot = d_rows[(base + j) >> col_vars] >> shift;
                            }
                        });
                    } else {
                        for (j, slot) in dst.iter_mut().enumerate() {
                            *slot = d_rows[(off + j) >> col_vars] >> shift;
                        }
                    }
                })
                .named("D")?;
            let s = sc.slot(3 + rq::N_ATOMS + k);
            eng.lift_into(&d, len, s).named("lift D")?;
        }
    }
    drop(r_load);
    // Q3: eq(zeta) sum delta g + nu eq(tau) sg(sg - 1) + eps eq(r_out) s m
    let one = Poly::<C>::k(C::one());
    let (sg, mlo, mhi, alo, blo, z, d, dh) =
        (Poly::v(3), Poly::v(4), Poly::v(5), Poly::v(6), Poly::v(7), Poly::v(8), Poly::v(9), Poly::v(10));
    let two_s = C::from_base(B::from(2u64).pow_u64(u64::from(rt)));
    let inv = C::from_base(inv_pow2(rt)?);
    let s = one.sub(&sg).sub(&sg);
    let m = mlo.add(&mhi.scale(two_s));
    let a = s.mul(&z).sub(&m.mul(&d)).add(&d.sub(&one).sub(&dh));
    let b = dh.add(&m.mul(&d)).sub(&s.mul(&z));
    let g = [mlo.clone(), mhi.clone(), alo.clone(), a.sub(&alo).scale(inv), blo.clone(), b.sub(&blo).scale(inv)];
    let mut lin = Poly::k(C::zero());
    for (t, gt) in g.iter().enumerate() {
        lin = lin.add(&gt.scale(bt[t]));
    }
    let f = Poly::<C>::v(0)
        .mul(&lin)
        .add(&Poly::v(1).mul(&sg).mul(&sg.sub(&one)).scale(bt[6]))
        .add(&Poly::v(2).mul(&s).mul(&m).scale(bt[7]));
    #[cfg(all(feature = "skel", feature = "field_k3"))]
    if crate::skel::p13_route::form_live_now() {
        return crate::gpu1to1::ak3_mreq::req_masked(eng, st, h, sc, &f, &bt, cl, zr, &tau, ch);
    }
    let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
    let finals = fin[3..3 + rq::N_ATOMS].to_vec();
    absorb_ext(ch, SC_FINALS, &finals);
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 3);
    Ok((CastBodyProof { rounds, finals }, rho))
}

// ---------------------------------------------------------------------------
// The k = 3 layer prover in stages (spec 1.5.5, 1.6.3-1.6.4, 1.7.2, 1.8.2-3).
// ---------------------------------------------------------------------------

/// The device twin of `harness::LayerP`: prologue at `begin`, each unit in
/// the caller's order, epilogue at `finish`.
pub(crate) struct LayerPDev<'a, C: ChallengeField> {
    eng: &'a mut Eng,
    st: &'a LayerStmt,
    ph: &'a mut Phase1,
    wits: &'a [CastWitness],
    rws: &'a [ReqWitness],
    ew: Option<&'a ExpWitness>,
    cheat: Cheat,
    reps: usize,
    dlimbs: Vec<Vec<Vec<ScrubBuf>>>,
    /// Exact `0xF6`: the 6 requant leg columns per head for the T39b RP (empty at other bytes
    /// and after the RP).
    rlegs: Vec<Vec<ScrubBuf>>,
    /// Device atoms of the casts the twin built (`None`: uploaded at `cast`).
    datoms: Vec<Option<Vec<ScrubBuf>>>,
    /// Device codes (u64 words) of the held casts, for the `Y` pushforwards.
    dcodes_held: Vec<Option<ScrubBuf>>,
    mu: Vec<C>,
    gam_r: Vec<C>,
    prologue: Vec<FtBatchProof<C>>,
    /// Version 4: 1 stacked batch per depth (`prologue` stays empty).
    stacks: Vec<StackProof<C>>,
    zeta_r: Vec<(usize, Vec<C>)>,
    claims: Vec<Option<CastClaim<C>>>,
    bodies: Vec<Option<CastBodyProof<C>>>,
    rhos: Vec<Vec<C>>,
    reqs: Vec<Option<CastBodyProof<C>>>,
    eheads: Vec<Option<ExpHeadProof<C>>>,
    erhos: Vec<Option<Vec<Vec<C>>>>,
    /// Test driver only: reduce pushed exp indices mod the table size.
    reduce_idx: bool,
    /// Version 4: the block limb columns `l0, l1, l2` (`2^n_b` words) of each
    /// form B1 instance; the other columns are rebuilt in its cast unit.
    b1: Vec<Option<[ScrubBuf; 3]>>,
    /// Reusable layer-lifetime exp sumcheck workspace (scrubbed/dropped before `finish`).
    exp_ws: Option<ExpFastWs>,
    /// Per-layer `0xF6` Den-slot + D29 device state (scrubbed/freed before epilogue for `C4-MEM`).
    den_state: Option<crate::den_slots::LayerDenState>,
    /// Per-head `0xF6` device-resident E3 round/atom mask slices + masked dclaim callback.
    v6_exp_masks: Option<Vec<V6ExpHeadInput<C>>>,
    /// Per-head `0xF6` masked E3 proofs produced via [`LayerPDev::exp_head`] at exact `0xF6`.
    v6_eheads: Vec<Option<zkml_reduction::fasr_next::exp::ExpHeadMaskedProof<C>>>,
    /// Per-head `0xF6` E3 `theta` points (per block), kept for the layer-end DB closing.
    v6_thetas: Vec<Option<Vec<Vec<C>>>>,
    /// Exact `0xF6`: the layer's C2' main root, for the layer-end DB closing.
    v6_main_root: Option<[u8; 32]>,
    /// Exact `0xF6`: the attempt seed the layer's mask cells derive from.
    v6_seed: Option<&'a crate::c2p_gpu::GpuSeed>,
    /// Exact `0xF6`: the T39b prologue, units and epilogue state (no clear range FT).
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    t39b: Option<Box<crate::gpu1to1::t39b_live::T39bProverLayer>>,
}

/// Device-resident per-head mask inputs for the live `0xF6` [`LayerPDev::exp_head`] path.
pub(crate) struct V6ExpHeadInput<C> {
    pub(crate) e3_round_effs: Vec<crate::gpu1to1::ak3_msc::SecSlice>,
    pub(crate) atom_masks_dev: Vec<[crate::gpu1to1::ak3_msc::SecSlice; 6]>,
    /// `None` uses the live GPU `LayerDenState::eval_e3_dclaim_dev` path (0 B Secret D2H).
    pub(crate) eval_dclaim: Option<Box<dyn FnMut(usize, &[C]) -> Res<[C; 2]>>>,
}

/// The `h` cells as signed words (two's complement) on the device.
fn b1_cells(eng: &Eng, w: &[B]) -> Res<DevBuf<u64>> {
    use rayon::prelude::*;
    let v: Vec<u64> = w.par_iter().map(|&x| zkml_reduction::fasr_next::field::lift_centred(x) as i64 as u64).collect();
    DevBuf::<u64>::upload_on(&v, Class::Secret, eng.stream()).named("B1 cells upload")
}

/// Limb column `limb` of form B1 instance `inst`.
fn b1_limb(b1: &[Option<[ScrubBuf; 3]>], inst: usize, limb: usize) -> Res<&ScrubBuf> {
    let c = chk_at(b1, inst, "b1")?.as_ref().named("B1 columns")?;
    chk_at(c, limb, "b1 limb")
}

fn b1_err(what: &str, e: b1d::B1Err) -> String {
    match e {
        b1d::B1Err::Refused(n) => format!("ak3 layer: {what}: refused: {n}"),
        e => format!("ak3 layer: {what}: {e:?}"),
    }
}

#[cfg(all(feature = "field_k3", feature = "skel"))]
use t39b_bind::{RldBind, RpBind};

/// Exact `0xF6`: the T39b RP leaf sources and RLD columns, bound from the `LayerPDev` columns.
#[cfg(all(feature = "field_k3", feature = "skel"))]
mod t39b_bind {
    use super::*;
    use crate::gpu1to1::t39b_live as tl;
    use crate::gpu_ft_rtie::LeafTileSource;
    use crate::gpu_ls_masked::{RangeSlot, RangeTabTileSource, RangeWitTileSource};
    use zkml_reduction::fasr_next::ls_pair_masked::{
        MaskedLsPairSpec, TableSideSpec, DEN_C_BITS_RECORD, DEN_UL_BITS_RECORD, DEN_UTOP_BITS_RECORD,
    };
    use zkml_reduction::fasr_next::t39b_specs as t39s;
    use zkml_reduction::fasr_next::t39b_wire::RldKind as WireKind;
    use zkml_reduction::goldilocks::Goldilocks3 as Gl3;

    unsafe extern "C" {
        fn zkml_1to1_s2rd_dcols(d_rows: *const u64, n_vars: u32, row_vars: u32, od: *mut u64, odh: *mut u64, st: *mut std::ffi::c_void) -> i32;
    }

    fn bind_err(why: String) -> String {
        format!("{}: {why}", tl::NAME_T39B_LIVE_BIND)
    }

    fn cast_index(st: &LayerStmt, kind: u8, instance: u16) -> Res<usize> {
        t39s::cast_keys(st)
            .iter()
            .position(|c| c.kind == kind && c.instance == instance)
            .ok_or_else(|| bind_err(format!("cast {kind:#04x}/{instance} missing layer {}", st.layer)))
    }

    /// The device columns of the RP leaves.
    pub(super) struct RpBind<'b> {
        pub st: &'b LayerStmt,
        pub dlimbs: &'b [Vec<Vec<ScrubBuf>>],
        pub rlegs: &'b [Vec<ScrubBuf>],
        pub b1: &'b [Option<[ScrubBuf; 3]>],
        pub den: Option<&'b crate::den_slots::LayerDenState>,
        pub dev_mr: Option<(*const u64, usize)>,
    }

    impl RpBind<'_> {
        /// Per leg the committed limbs, then the top limb (the `put_cast` tree order).
        fn cast_slots(&self, i: usize, out: &mut Vec<RangeSlot>) -> Res<()> {
            let legs = self.st.casts[i].legs(self.st.rt);
            let d = self.dlimbs.get(i).filter(|d| d.len() == legs.len()).named("RP cast limb columns")?;
            for (dl, ws) in d.iter().zip(&legs) {
                if dl.len() != ws.len() {
                    return Err(bind_err(format!("cast {i}: {} limb columns for {} limbs", dl.len(), ws.len())));
                }
                out.extend(dl.iter().zip(ws).map(|(c, &w)| RangeSlot::Col { col_ptr: c.ptr(), tag_b: w }));
            }
            Ok(())
        }

        /// The RP sources in `rp_spec` tree order (G18: the RLD18 casts, the requant legs, Den,
        /// the B1 limbs; G23; G25A; G25B; on layer 15 `G_N3`, the staged Mode T limb leaves),
        /// each slot checked against its spec tree.
        pub(super) fn with_src(
            &self,
            eng: &Eng,
            ph: &mut Phase1,
            spec: &MaskedLsPairSpec<Gl3>,
            k: &mut tl::PairProve<'_>,
        ) -> Res<tl::PairUnitOut> {
            let (st, rt) = (self.st, self.st.rt);
            let TableSideSpec::RangeTab { widths, gamma_r: gam, mu, .. } = &spec.table else {
                return Err(bind_err(format!("RP table of layer {} is not a range table", st.layer)));
            };
            let (gam, mu) = (*gam, *mu);
            let plan = t39s::layer_plan(st)?;
            // Layer 15: the Mode T limb leaves staged before P2; scrubbed on every return.
            let gn3 =
                if plan.config.has_g_n3 { Some(crate::gpu1to1::n3_iface_gpu::range_leaf_cols(u32::from(st.layer))?) } else { None };
            let mut g18 = Vec::new();
            for &(kd, ins) in &t39s::rld_cast_order(WireKind::Rld18) {
                self.cast_slots(cast_index(st, kd, ins)?, &mut g18)?;
            }
            if self.rlegs.len() != st.reqs.len() {
                return Err(bind_err(format!("{} requant leg sets held for {} heads", self.rlegs.len(), st.reqs.len())));
            }
            for (h, legs) in self.rlegs.iter().enumerate() {
                let ws = st.req_widths(h);
                if legs.len() != ws.len() {
                    return Err(bind_err(format!("head {h}: {} leg columns for {} widths", legs.len(), ws.len())));
                }
                g18.extend(legs.iter().zip(&ws).map(|(c, &w)| RangeSlot::Col { col_ptr: c.ptr(), tag_b: w }));
            }
            let mut den = None;
            if plan.config.has_den {
                let ds = self.den.and_then(|d| d.slots()).named("0xF6 Den slots for G18")?;
                let (cells, base) = (ds.cells_per_slot(), ds.packed().as_ptr());
                // SAFETY: the packed buffer holds `[u | ul | c]`, `cells` words each.
                let (u, ul, c) = unsafe { (base, base.add(cells), base.add(2 * cells)) };
                den = Some(tl::DenHalf { slot: g18.len(), u, ul, ul_bits: DEN_UL_BITS_RECORD, utop_bits: DEN_UTOP_BITS_RECORD });
                g18.push(RangeSlot::HalfPair { left: Some((ul, DEN_UL_BITS_RECORD)), right: Some((u, DEN_UTOP_BITS_RECORD)) });
                g18.push(RangeSlot::HalfPair { left: Some((c, DEN_C_BITS_RECORD)), right: None });
            }
            let hi = cast_index(st, cast_kind::H, 0)?;
            let b = self.b1.get(hi).and_then(Option::as_ref).named("B1 limb columns for G18")?;
            g18.extend(b.iter().zip(b1r::LIMB_W).map(|(c, w)| RangeSlot::Col { col_ptr: c.ptr(), tag_b: w }));
            let mut groups = vec![g18];
            for kind in [WireKind::Rld23, WireKind::Gate, WireKind::B1] {
                let mut g = Vec::new();
                for &(kd, ins) in &t39s::rld_cast_order(kind) {
                    self.cast_slots(cast_index(st, kd, ins)?, &mut g)?;
                }
                groups.push(g);
            }
            if let Some(c) = &gn3 {
                let ws = spec.wit_groups.get(groups.len()).named("RP G_N3 group spec")?;
                groups.push(tl::gn3_slots(c, ws, gam, mu)?);
            }
            if groups.len() != spec.wit_groups.len() {
                return Err(bind_err(format!("{} RP groups bound, spec has {}", groups.len(), spec.wit_groups.len())));
            }
            let mut depths = Vec::with_capacity(groups.len());
            for (gi, (slots, ws)) in groups.iter().zip(&spec.wit_groups).enumerate() {
                let unit = ws.trees.first().map(|t| t.sub_depth).named("RP group trees")?;
                let mut want = Vec::new();
                for (t, s) in slots.iter().enumerate() {
                    match *s {
                        RangeSlot::Col { tag_b, .. } => want.push((t << unit, unit, tag_b)),
                        RangeSlot::HalfPair { left, right } => {
                            for (side, e) in [left, right].into_iter().enumerate() {
                                if let Some((_, tag)) = e {
                                    want.push(((t << unit) + side * (1 << (unit - 1)), unit - 1, tag));
                                }
                            }
                        }
                        RangeSlot::Pad => {}
                    }
                }
                let got: Vec<(usize, usize, Gl3)> = ws.trees.iter().map(|t| (t.sub_offset as usize, t.sub_depth, t.q_const)).collect();
                let want: Vec<(usize, usize, Gl3)> = want.into_iter().map(|(o, d, w)| (o, d, gam - mu * Gl3::from(u64::from(w)))).collect();
                if got != want {
                    return Err(bind_err(format!("RP group {gi}: {} slots bound do not match {} spec trees", want.len(), got.len())));
                }
                depths.push(unit);
            }
            let mr_len = 1usize << (rt + 1);
            let mr_up;
            let mr_ptr = match self.dev_mr {
                Some((p, l)) if l == mr_len => p,
                _ => {
                    let hc = ph.host_cols();
                    if hc.mr.len() != mr_len {
                        return Err(bind_err(format!("M_R of {} words, table {mr_len}", hc.mr.len())));
                    }
                    mr_up = eng.upload(hc.mr).named("RP M_R upload")?;
                    mr_up.ptr()
                }
            };
            let tab = RangeTabTileSource::new(rt, widths, mr_ptr, gam, mu);
            let mut srcs = Vec::with_capacity(groups.len());
            for (gi, (slots, leaf_depth)) in groups.into_iter().zip(depths).enumerate() {
                let inner = RangeWitTileSource { leaf_depth, slots, gam_r: gam, mu };
                srcs.push(tl::G18TileSource { inner, den: if gi == 0 { den.take() } else { None } });
            }
            let wit: Vec<&dyn LeafTileSource> = srcs.iter().map(|s| s as &dyn LeafTileSource).collect();
            let out = k(&tl::PairSources { wit, tab: &tab });
            drop(srcs);
            drop(gn3);
            out
        }
    }

    /// The device columns of the RLD units.
    pub(super) struct RldBind<'b> {
        pub st: &'b LayerStmt,
        pub datoms: &'b [Option<Vec<ScrubBuf>>],
        pub rws: &'b [ReqWitness],
        pub den: Option<&'b crate::den_slots::LayerDenState>,
    }

    impl RldBind<'_> {
        /// The columns of RLD unit `kind` in atom order, built inside the unit: the cast atoms
        /// `[w, L, H]` (device twin atoms, else Secret uploads of the phase-1 atoms); for RLD18 each
        /// head's `[sg, m_lo, m_hi, z]` atoms and its Den `u`, `c` rows broadcast over the columns.
        pub(super) fn with_cols(&self, eng: &Eng, ph: &mut Phase1, kind: WireKind, k: &mut tl::RldProve<'_>) -> Res<tl::RldUnitOut> {
            let st = self.st;
            let idx: Vec<usize> = t39s::rld_cast_order(kind).iter().map(|&(kd, ins)| cast_index(st, kd, ins)).collect::<Res<_>>()?;
            let mut up: Vec<Option<Vec<ScrubBuf>>> = Vec::with_capacity(idx.len());
            for &i in &idx {
                if self.datoms.get(i).is_some_and(Option::is_some) {
                    up.push(None);
                    continue;
                }
                let n = 1usize << st.casts[i].n();
                let hc = ph.host_cols();
                let at = hc.atoms.get(i).named("phase-1 cast atoms")?;
                // Secret-class: the canonical host copy lives in a WipeGuard, wiped on drop.
                let mut abuf: Vec<u64> = vec![0u64; n];
                let mut asg = WipeGuard::new(&mut abuf);
                let mut v = Vec::with_capacity(at.len());
                for a in at {
                    if a.len() != n {
                        return Err("ak3 layer: a phase-1 atom column is not 2^n words".to_string());
                    }
                    v.push(eng.upload(asg.canon_from(a)?).named("t39b atom upload")?);
                }
                up.push(Some(v));
            }
            let casts: Vec<[&DevBuf<u64>; 3]> = idx
                .iter()
                .zip(&up)
                .map(|(&i, u)| match u.as_ref().or(self.datoms[i].as_ref()).map(Vec::as_slice) {
                    Some([w, l, h]) => Ok([&**w, &**l, &**h]),
                    a => Err(bind_err(format!("cast {i}: {} atoms (RLD casts are not saturable)", a.map_or(0, <[ScrubBuf]>::len)))),
                })
                .collect::<Res<_>>()?;
            let mut heads: Vec<Vec<ScrubBuf>> = Vec::new();
            if kind == WireKind::Rld18 {
                let ds = self.den.and_then(|d| d.slots()).named("0xF6 Den slots for the RLD18 u, c atoms")?;
                let shape = ds.shape();
                let (cells, base) = (ds.cells_per_slot(), ds.packed().as_ptr());
                for (h, ri) in st.reqs.iter().enumerate() {
                    let (n, skip) = (ri.n(), ri.col_vars());
                    let len = 1usize << n;
                    if n < skip || n - skip != shape.log_s || h >= shape.heads {
                        return Err(bind_err(format!("head {h}: {n} variables, {skip} column bits, Den 2^{} rows", shape.log_s)));
                    }
                    let rw = self.rws.get(h).named("requant witness")?;
                    let mut a: Vec<ScrubBuf> = Vec::with_capacity(6);
                    if rw.cols[0].is_empty() {
                        let mut ptrs = [std::ptr::null::<u64>(); rq::N_ATOMS];
                        crate::gpu1to1::req_dev::each_atom(st.layer, h, |kk, p| {
                            *ptrs.get_mut(kk).named("req atom index")? = p;
                            Ok(())
                        })?;
                        for kk in [0usize, 1, 2, 5] {
                            if ptrs[kk].is_null() {
                                return Err(bind_err(format!("head {h} atom {kk} is not device-held")));
                            }
                            a.push(eng.copy_dev(ptrs[kk], len).named("req atom copy")?);
                        }
                    } else {
                        for kk in [0usize, 1, 2, 5] {
                            a.push(eng.upload_canon_ring(rw.cols.get(kk).named("req atom")?).named("req atom upload")?);
                        }
                    }
                    for slot in [0usize, 2] {
                        let mut col = eng.zeroed(len).named("Den column")?;
                        let mut half = eng.zeroed(len).named("Den column scratch")?;
                        // SAFETY: slot `slot` of the packed buffer holds `cells` words; head `h` rows
                        // start at `h << log_s` and `k_dcols` reads `2^log_s` of them.
                        let rc = unsafe {
                            let rows = base.add(slot * cells + (h << shape.log_s));
                            zkml_1to1_s2rd_dcols(rows, n as u32, (n - skip) as u32, col.ptr_mut(), half.ptr_mut(), eng.stream().raw())
                        };
                        if rc != 0 {
                            return Err(format!("ak3 layer: Den row broadcast rc {rc}"));
                        }
                        drop(half);
                        a.push(col);
                    }
                    heads.push(a);
                }
            }
            let reqs: Vec<[&DevBuf<u64>; 6]> = heads.iter().map(|a| [&*a[0], &*a[1], &*a[2], &*a[3], &*a[4], &*a[5]]).collect();
            k(&tl::RldCols { casts, reqs })
        }
    }
}

impl<'a, C: ChallengeField> LayerPDev<'a, C> {
    /// The test driver's form: pushed exp indices reduce mod the table size,
    /// as in the forger's reference (a production proof never does this).
    pub(crate) fn with_host_index_reduce(mut self) -> Self {
        self.reduce_idx = true;
        self
    }

    /// The prologue: `mu`, `gamma` and the range witness batches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin<F: FsChain>(
        eng: &'a mut Eng,
        st: &'a LayerStmt,
        ph: &'a mut Phase1,
        wits: &'a [CastWitness],
        rws: &'a [ReqWitness],
        ew: Option<&'a ExpWitness>,
        cheat: Cheat,
        ch: &mut F,
    ) -> Res<Self> {
        deg3::<C>()?;
        // Prover forgeries this twin does not implement: refuse, never prove
        // honestly (exp_claim_add is applied by the caller, not here).
        if cheat.old_x7
            || cheat.x6_swap
            || cheat.exp_fit.is_some()
            || cheat.req_fit
            || cheat.exp_lie_root
            || cheat.c2p_val_shift.is_some()
            || cheat.seg_pad_zero
            || cheat.seg_row.is_some()
        {
            return Err("LayerPDev: old_x7, x6_swap, exp_fit, req_fit, exp_lie_root, c2p_val_shift, seg_pad_zero and seg_row are host-harness forgeries only".to_string());
        }
        if zkml_verifier::fasr_next::is_v6zk(st.stmt_version())
            && (st.layer as u32) >= crate::den_slots::MAX_LAYERS_V6
        {
            return Err(format!(
                "ak3 layer: 0xF6 layer index {} >= {}",
                st.layer,
                crate::den_slots::MAX_LAYERS_V6
            ));
        }
        eng.begin_batch().named("batch")?;
        let reps = 1;
        let rt = st.rt;
        let widths = st.widths();
        let r_b1 = crate::nvtx::range("ak3.begin.b1");
        let mut b1: Vec<Option<[ScrubBuf; 3]>> = Vec::new();
        for (i, inst) in st.casts.iter().enumerate() {
            let Some(bf) = inst.b1 else {
                b1.push(None);
                continue;
            };
            if rt != 24 {
                return Err("ak3 layer: form B1 needs RT = 24 (the limb trees are 24, 24 and 14 bits)".to_string());
            }
            let m = inst.mlph.as_ref().named("B1 mlp.h")?;
            let n_b = inst.n_b().named("B1 block variables")?;
            let key = (st.layer, inst.p.kind, inst.p.instance);
            if let Some(mut d) = crate::gpu1to1::witdev::take_b1(key) {
                if (d.cols.f, d.cols.f_lo) != (bf.f, bf.f_lo) {
                    return Err("ak3 layer: B1 frac range differs from the statement (F, F_lo)".to_string());
                }
                eprintln!("[WITDEV] b1 stash hit in begin (cell {i})");
                let mut stub = |_: ()| eng.zeroed(1).named("b1 stub");
                let l0 = std::mem::replace(&mut d.cols.l0, stub(())?);
                let l1 = std::mem::replace(&mut d.cols.l1, stub(())?);
                let l2 = std::mem::replace(&mut d.cols.l2, stub(())?);
                crate::gpu1to1::witdev::stash_b1(key, d);
                b1.push(Some([l0, l1, l2]));
                continue;
            }
            let wi = &wits.get(i).named("B1 witness")?.w;
            if wi.len() != 1usize << inst.n() {
                return Err("ak3 layer: B1 witness length".to_string());
            }
            let w = b1_cells(eng, wi)?;
            let c = b1d::b1_witness_at(eng, &w, m.n_c, n_b as u32, zkml_reduction::skel::stmt_version()).map_err(|e| b1_err("B1 witness", e))?;
            if (c.f, c.f_lo) != (bf.f, bf.f_lo) {
                return Err("ak3 layer: B1 frac range differs from the statement (F, F_lo)".to_string());
            }
            // `OH` and the other columns are freed here.
            b1.push(Some([c.l0, c.l1, c.l2]));
        }
        drop(r_b1);
        // Phase 1 built the limbs, requant legs and `M_R` of this layer on the
        // host already (same inputs, same math): upload them, rebuild nothing.
        let r_up = crate::nvtx::range("ak3.begin.upload");
        // Cast columns a device phase 1 already built (taken before the host views borrow `ph`).
        let mut held_dev: Vec<Option<crate::gpu1to1::p2dev::DevCast>> = (0..st.casts.len()).map(|_| None).collect();
        let mut held_flag = vec![false; st.casts.len()];
        let mut dcodes_held: Vec<Option<ScrubBuf>> = (0..st.casts.len()).map(|_| None).collect();
        let mut dev_mr: Option<(*const u64, usize)> = None;
        if let Some(dc) = ph.dev_holder().and_then(|h| h.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>()) {
            dev_mr = dc.mr_ptr();
            for i in 0..st.casts.len() {
                if dc.held.get(i).copied().unwrap_or(false) {
                    held_flag[i] = true;
                    held_dev[i] = dc.take_ak3(i);
                    if held_dev[i].is_none() {
                        return Err("ak3 layer: a device-held cast has no AK3 columns (a P2 holder at P4)".to_string());
                    }
                }
            }
        }
        let (dlimbs, drlegs, datoms) = {
            let hc = ph.host_cols();
            let mr_len = 1usize << (rt + 1);
            let mr_ok = hc.mr.len() == mr_len || dev_mr.is_some_and(|(_, l)| l == mr_len);
            if hc.limbs.len() != st.casts.len() || hc.req_legs.len() != st.reqs.len() || !mr_ok {
                return Err("ak3 layer: phase-1 columns do not match the statement".to_string());
            }
            let up = |v: &[B], want: usize| -> Res<ScrubBuf> {
                if v.len() != want {
                    return Err("ak3 layer: a phase-1 column is not 2^n words".to_string());
                }
                eng.upload_canon_ring(v).named("upload")
            };
            let mut dlimbs: Vec<Vec<Vec<ScrubBuf>>> = Vec::with_capacity(st.casts.len());
            let mut datoms: Vec<Option<Vec<ScrubBuf>>> = Vec::with_capacity(st.casts.len());
            let p2 = crate::gpu1to1::p2dev::on();
            for (i, (inst, legs)) in st.casts.iter().zip(hc.limbs).enumerate() {
                let ws = inst.legs(rt);
                if held_flag[i] {
                    let mut d = held_dev[i].take().ok_or("ak3 layer: a held cast was taken twice")?;
                    dcodes_held[i] = d.codes.take();
                    let n_at = if inst.sat() { 5 } else { 3 };
                    if d.atoms.len() != n_at
                        || d.limbs.len() != ws.len()
                        || d.limbs.iter().zip(&ws).any(|(l, w)| l.len() != w.len())
                    {
                        return Err("ak3 layer: the device columns do not match the legs".to_string());
                    }
                    dlimbs.push(d.limbs);
                    datoms.push(Some(d.atoms));
                    continue;
                }
                if legs.len() != ws.len() || legs.iter().zip(&ws).any(|(l, w)| l.len() != w.len()) {
                    return Err("ak3 layer: phase-1 limb columns do not match the legs".to_string());
                }
                let n = 1usize << inst.n();
                if wits[i].w.is_empty() && inst.b1.is_none() {
                    return Err(format!("ak3 layer: cast {i} has no host witness and no device columns (a skipped site that no twin took)"));
                }
                if p2 && inst.b1.is_none() {
                    if let Some(r) = crate::gpu1to1::p2dev::build_cast(&*eng, inst, &wits[i], st.stmt_version()) {
                        let d = r?;
                        let n_at = if inst.sat() { 5 } else { 3 };
                        if d.atoms.len() != n_at
                            || d.limbs.len() != ws.len()
                            || d.limbs.iter().zip(&ws).any(|(l, w)| l.len() != w.len())
                        {
                            return Err("ak3 layer: the twin's columns do not match the legs".to_string());
                        }
                        dlimbs.push(d.limbs);
                        datoms.push(Some(d.atoms));
                        continue;
                    }
                }
                datoms.push(None);
                dlimbs.push(legs.iter().map(|l| l.iter().map(|c| up(c, n)).collect::<Res<_>>()).collect::<Res<_>>()?);
            }
            let mut drlegs: Vec<Vec<ScrubBuf>> = Vec::with_capacity(st.reqs.len());
            for (h, (ri, legs)) in st.reqs.iter().zip(hc.req_legs).enumerate() {
                let n = 1usize << ri.n();
                if legs[0].is_empty() {
                    // REQDEV: the legs are on the device; device copies.
                    drlegs.push(crate::gpu1to1::req_dev::legs_to(eng, st.layer, h)?);
                    continue;
                }
                drlegs.push(legs.iter().map(|c| up(c, n)).collect::<Res<_>>()?);
            }
            if p2 {
                eprintln!("[P2GPU] AK3 begin: {} of {} casts from the device twin", datoms.iter().flatten().count(), st.casts.len());
            }
            (dlimbs, drlegs, datoms)
        };
        drop(r_up);
        let neg1 = of_c(-C::one());

        // ---- prologue (1.5.5)
        let _r_pro = crate::nvtx::range("ak3.prologue");
        let mu: Vec<C> = challenges(ch, RG_MU, reps);
        let gam_r: Vec<C> = challenges(ch, RG_GAMMA, reps);
        let tag = |b: u32| embed::<C>(b as i128);
        let mut prologue = Vec::new();
        let mut stacks: Vec<StackProof<C>> = Vec::new();
        let v4 = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        let mut zeta_r: Vec<(usize, Vec<C>)> = Vec::new();
        // Exact 0xF6: the T39b prologue (`t39b_prologue`) replaces the range FT batches.
        let t39b_f6 = cfg!(all(feature = "field_k3", feature = "skel")) && zkml_verifier::fasr_next::is_v6zk(st.version);
        let pro_trees = if t39b_f6 { Vec::new() } else { st.prologue_trees(reps) };
        for (d, trees) in pro_trees {
            let (nt, n) = (trees.len(), 1usize << d);
            let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
                let (b, col, rep) = match trees[t] {
                    Tree::RangeWit { inst, leg, limb, rep } => {
                        (st.casts[inst].legs(rt)[leg][limb], &dlimbs[inst][leg][limb], rep)
                    }
                    Tree::ReqWit { head, leg, rep } => (st.req_widths(head)[leg], &drlegs[head][leg], rep),
                    Tree::B1Limb { inst, limb, rep } => (b1r::LIMB_W[limb], b1_limb(&b1, inst, limb)?, rep),
                    _ => return Err("ak3 layer: prologue trees are range witness trees".to_string()),
                };
                let a = of_c(gam_r[rep] - mu[rep] * tag(b));
                eng.affine_into(ONE, ZERO, None, ZERO, None, n, pp).named("p")?;
                eng.affine_into(a, neg1, Some(col), ZERO, None, n, qp).named("q")
            };
            if v4 && cheat.lie_range_root && prologue.is_empty() {
                return Err("E1B3_V4_NO_FT_FORGER: a range root lie has no stacked form".to_string());
            }
            let lie = (cheat.lie_range_root && prologue.is_empty()).then(|| -> Res<_> {
                let hc = ph.host_cols();
                let tab = range::table_entries(rt, &widths);
                let dev_mr_host: Option<zkml_reduction::wipe::SecretVec<u64>> = if hc.mr.len() >= tab.len() {
                    None
                } else if let Some((ptr, len)) = dev_mr {
                    if len < tab.len() {
                        return Err(format!("ak3 layer: lie_range_root: device M_R length {len} < {}", tab.len()));
                    }
                    let copy = eng.copy_dev(ptr, len).named("lie_range_root mr copy")?;
                    let v = copy.download_on(eng.stream()).named("lie_range_root mr download")?;
                    Some(zkml_reduction::wipe::SecretVec::new(v))
                } else {
                    return Err(format!("ak3 layer: lie_range_root: host M_R length {} < {}", hc.mr.len(), tab.len()));
                };
                let mr_slice: &[u64] = match &dev_mr_host {
                    Some(v) => &v[..],
                    None => hc.mr,
                };
                let mut tsum = C::zero();
                for (j, &(v, b)) in tab.iter().enumerate() {
                    let q = gam_r[0] - (C::from_base(B::from(v)) + mu[0] * tag(b));
                    tsum += C::from_base(B::from(mr_slice[j])) * q.inverse().named("q != 0")?;
                }
                let mut others = C::zero();
                for tr in trees.iter().skip(1) {
                    let (b, hcol, dcol) = match *tr {
                        Tree::RangeWit { inst, leg, limb, rep: 0 } => {
                            let c_inst = chk_at(st.casts.as_slice(), inst, "lie cast")?;
                            let legs = c_inst.legs(rt);
                            let bw = *chk_at(chk_at(legs.as_slice(), leg, "lie leg")?.as_slice(), limb, "lie limb")?;
                            let h: &[B] = hc
                                .limbs
                                .get(inst)
                                .and_then(|v| v.get(leg))
                                .and_then(|v| v.get(limb))
                                .map_or(&[], Vec::as_slice);
                            let d = chk_at(chk_at(chk_at(dlimbs.as_slice(), inst, "lie dlimbs")?, leg, "lie dlimbs leg")?, limb, "lie dlimbs limb")?;
                            (bw, h, d)
                        }
                        Tree::ReqWit { head, leg, rep: 0 } => {
                            let bw = *chk_at(st.req_widths(head).as_slice(), leg, "lie req width")?;
                            let h: &[B] = hc.req_legs.get(head).and_then(|v| v.get(leg)).map_or(&[], Vec::as_slice);
                            let d = chk_at(chk_at(drlegs.as_slice(), head, "lie drlegs")?, leg, "lie drlegs leg")?;
                            (bw, h, d)
                        }
                        _ => continue,
                    };
                    if !hcol.is_empty() {
                        for &v in hcol {
                            let q = gam_r[0] - (C::from_base(v) + mu[0] * tag(b));
                            others += q.inverse().named("q != 0")?;
                        }
                    } else {
                        let dv = zkml_reduction::wipe::SecretVec::new(
                            dcol.download_on(eng.stream()).named("lie_range_root col download")?,
                        );
                        for &w in dv.iter() {
                            let q = gam_r[0] - (C::from_base(B::from(w)) + mu[0] * tag(b));
                            others += q.inverse().named("q != 0")?;
                        }
                    }
                }
                Ok((0, [tsum - others, C::one()]))
            });
            let lie = lie.transpose()?;
            // E1 streamed FT (only when on): the same trees as `fill`, as
            // virtual leaf sources.
            let e1_on = crate::gpu1to1::e1_ft::mode()? != 0;
            let (pr, z) = if !e1_on && !v4 {
                dev_ft_by(eng, nt, d, &mut fill, lie, ch)?
            } else {
                let leaves: Vec<crate::gpu1to1::e1_ft::Leaf> = trees
                    .iter()
                    .map(|tr| {
                        let (b, col, rep) = match *tr {
                            Tree::RangeWit { inst, leg, limb, rep } => {
                                let legs = chk_at(st.casts.as_slice(), inst, "cast")?.legs(rt);
                                let b = *chk_at(legs.as_slice(), leg, "cast leg")?
                                    .get(limb)
                                    .ok_or("e1 ft: cast limb index out of range")?;
                                let col = chk_at(chk_at(chk_at(dlimbs.as_slice(), inst, "dlimbs")?, leg, "dlimbs leg")?, limb, "dlimbs limb")?;
                                (b, col, rep)
                            }
                            Tree::ReqWit { head, leg, rep } => (
                                *chk_at(&st.req_widths(head), leg, "req width")?,
                                chk_at(chk_at(drlegs.as_slice(), head, "drlegs")?, leg, "drlegs leg")?,
                                rep,
                            ),
                            Tree::B1Limb { inst, limb, rep } => {
                                (*chk_at(&b1r::LIMB_W, limb, "b1 limb width")?, b1_limb(&b1, inst, limb)?, rep)
                            }
                            _ => return Err("e1 ft: a prologue tree is not a range witness tree".to_string()),
                        };
                        let (g, m) = (*chk_at(gam_r.as_slice(), rep, "gam_r")?, *chk_at(mu.as_slice(), rep, "mu")?);
                        Ok(crate::gpu1to1::e1_ft::Leaf::R { c: of_c(g - m * tag(b)), col: col.ptr() })
                    })
                    .collect::<Res<_>>()?;
                if v4 {
                    let (sp, zn) = crate::gpu1to1::e1_ft::dev_ft_e1_stacked(eng, nt, d, &leaves, None, ch)?;
                    stacks.push(crate::gpu1to1::e1_ft::stack_proof(sp)?);
                    zeta_r.push((d, crate::gpu1to1::e1_ft::leaf_zeta(zn, d)?));
                    continue;
                }
                crate::gpu1to1::e1_ft::dev_ft_e1(eng, nt, d, &leaves, &mut fill, lie, ch)?
            };
            zeta_r.push((d, z));
            prologue.push(pr);
        }
        #[cfg(feature = "field_k3")]
        crate::gpu1to1::ak3_mem::report("prologue done");
        let (nc, nh) = (st.casts.len(), st.exp_heads());
        Ok(LayerPDev {
            eng,
            st,
            ph,
            wits,
            rws,
            ew,
            cheat,
            reps,
            dlimbs,
            rlegs: if t39b_f6 { drlegs } else { Vec::new() },
            datoms,
            dcodes_held,
            mu,
            gam_r,
            prologue,
            stacks,
            zeta_r,
            claims: vec![None; nc],
            bodies: vec![None; nc],
            rhos: vec![Vec::new(); nc],
            reqs: vec![None; st.reqs.len()],
            eheads: vec![None; nh],
            erhos: vec![None; nh],
            reduce_idx: false,
            b1,
            exp_ws: None,
            den_state: None,
            v6_exp_masks: None,
            v6_eheads: vec![None; nh],
            v6_thetas: vec![None; nh],
            v6_main_root: None,
            v6_seed: None,
            #[cfg(all(feature = "field_k3", feature = "skel"))]
            t39b: None,
        })
    }

    /// Exact `0xF6`, after [`Self::init_v6_layer_den_and_masks`]: the T39b prologue units RP,
    /// RLD18 and RLD23 on the layer chain (inert at every other byte).
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    pub(crate) fn t39b_prologue(
        &mut self,
        seed: &crate::c2p_gpu::GpuSeed,
        ch: &mut zkml_reduction::skel::full::SharedChain,
    ) -> Res<()> {
        use crate::gpu1to1::t39b_live as tl;
        use zkml_reduction::fasr_next::t39b_wire::RldKind as WireKind;
        if !zkml_verifier::fasr_next::is_v6zk(self.st.version) {
            return Ok(());
        }
        if self.t39b.is_some() {
            return Err(format!("{}: a second T39b prologue on layer {}", tl::NAME_T39B_LIVE_ORDER, self.st.layer));
        }
        let (mu, gam) = self.prologue_mu_gamma()?;
        let (mu, gam) = (crate::gpu1to1::ak3_rld::words_gl3(&mu)?, crate::gpu1to1::ak3_rld::words_gl3(&gam)?);
        let mut t = Box::new(tl::T39bProverLayer::new(self.st, mu, gam, ch)?);
        let dev_mr = self
            .ph
            .dev_holder()
            .and_then(|h| h.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>())
            .and_then(|dc| dc.mr_ptr());
        let st = self.st;
        let (eng, ph) = (&*self.eng, &mut *self.ph);
        let (dlimbs, rlegs, b1, den) = (&self.dlimbs, &self.rlegs, &self.b1, self.den_state.as_ref());
        let rp = RpBind { st, dlimbs, rlegs, b1, den, dev_mr };
        t.prologue_rp(eng, seed, st, |spec, k| rp.with_src(eng, ph, spec, k), ch)?;
        let cols = RldBind { st, datoms: &self.datoms, rws: self.rws, den };
        t.rld_unit(eng, seed, st, WireKind::Rld18, |k| cols.with_cols(eng, ph, WireKind::Rld18, k), ch)?;
        t.rld_unit(eng, seed, st, WireKind::Rld23, |k| cols.with_cols(eng, ph, WireKind::Rld23, k), ch)?;
        self.rlegs = Vec::new();
        self.t39b = Some(t);
        Ok(())
    }

    /// Exact `0xF6` layer `L - 1`, after [`Self::t39b_prologue`] and before the MLP half: Mode T in
    /// its group form on the layer chain (the verifier's `verify_live_group`). Returns the certificate.
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    pub(crate) fn t39b_n3_mode_t_group(
        &mut self,
        seed: &crate::c2p_gpu::GpuSeed,
        mt: &zkml_reduction::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
        wit: &crate::gpu1to1::n3_mode_t_gpu::ModeTProdWit,
        ch: &mut zkml_reduction::skel::full::SharedChain,
    ) -> Res<zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof> {
        use crate::gpu1to1::t39b_live as tl;
        if !zkml_verifier::fasr_next::is_v6zk(self.st.version) || mt.byte != self.st.version {
            return Err(format!("{}: Mode T group byte {:#04x} on a layer of {:#04x}", tl::NAME_T39B_LIVE_STMT, mt.byte, self.st.version));
        }
        let t = self.t39b.as_mut().named("0xF6 T39b layer state")?;
        t.mode_t_group_unit(seed, mt, wit, ch)
    }

    /// `0xF7` per-layer Mode T v2 (`X3` FIRST, then `X2` SECOND) after [`Self::t39b_prologue`].
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn t39b_n3_mode_t_v2_units(
        &mut self,
        seed: &crate::c2p_gpu::GpuSeed,
        n_layers: usize,
        main_root: [u8; 32],
        attn_frac: u32,
        x3_codes_ptr: *const u16,
        wit_x3: &crate::gpu1to1::n3_mode_t_gpu::LayerSiteV2Witness,
        x2_codes_ptr: *const u16,
        wit_x2: &crate::gpu1to1::n3_mode_t_gpu::LayerSiteV2Witness,
        ch: &mut zkml_reduction::skel::full::SharedChain,
    ) -> Res<(
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
    )> {
        use crate::gpu1to1::t39b_live as tl;
        if !zkml_verifier::fasr_next::is_v7zk(self.st.version) {
            return Err(format!("{}: Mode T v2 on non-0xF7 layer ({:#04x})", tl::NAME_T39B_LIVE_STMT, self.st.version));
        }
        let stream = self.eng.stream();
        let t = self.t39b.as_mut().named("0xF7 T39b layer state")?;
        t.mode_t_v2_units(
            seed,
            self.st.version,
            n_layers,
            main_root,
            attn_frac,
            x3_codes_ptr,
            wit_x3,
            x2_codes_ptr,
            wit_x2,
            ch,
            stream,
        )
    }

    /// Exact `0xF6` cast `i` (S5 U1-U3): `CAST_PARAMS` and `CAST_CLAIM`, then the GATE RLD (or the
    /// 11 B1 lambdas and the B1 RLD); the C6 claim is the cast's stored RLD receiver.
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    fn cast_t39b<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        use crate::gpu1to1::t39b_live as tl;
        use zkml_reduction::fasr_next::t39b_specs as t39s;
        use zkml_reduction::fasr_next::t39b_wire::RldKind as WireKind;
        let st = self.st;
        let inst = st.casts.get(i).named("0xF6 cast")?;
        ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(CAST_CLAIM, &cb);
        match t39s::rld_of_cast(inst.p.kind, inst.p.instance) {
            Some(WireKind::Gate) => {
                let mut t = self.t39b.take().named("0xF6 T39b layer state")?;
                let seed = crate::skel::attempt::seed()?;
                let (eng, ph) = (&*self.eng, &mut *self.ph);
                let cols = RldBind { st, datoms: &self.datoms, rws: self.rws, den: self.den_state.as_ref() };
                let r = t.rld_unit(eng, seed, st, WireKind::Gate, |k| cols.with_cols(eng, ph, WireKind::Gate, k), ch);
                self.t39b = Some(t);
                r?;
            }
            Some(WireKind::B1) => {
                let lam_c = b1r::squeeze_lambdas::<C, _>(ch);
                let lam = lam_c.iter().map(|&c| crate::gpu1to1::ak3_rld::words_gl3(&of_c(c))).collect::<Result<Vec<_>, _>>()?;
                let lam: [_; 11] = lam.try_into().map_err(|_| "ak3 layer: B1 lambdas off 11".to_string())?;
                let mut t = self.t39b.take().named("0xF6 T39b layer state")?;
                let seed = crate::skel::attempt::seed()?;
                let r = self.b1_t39b(&mut t, i, &lam, seed, ch);
                self.t39b = Some(t);
                r?;
            }
            Some(_) => {}
            None => return Err(format!("{}: cast {i} kind {:#04x} has no RLD", tl::NAME_T39B_LIVE_BIND, inst.p.kind)),
        }
        let c = self.t39b.as_ref().named("0xF6 T39b layer state")?.cast_claim(i)?;
        let w3 = crate::gpu1to1::ak3_rld::gl3_words;
        let point: Vec<C> = c.point.iter().map(|&x| to_c(w3(x))).collect::<Res<_>>()?;
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds: Vec::new(), finals: Vec::new() });
        self.rhos[i] = point.clone();
        Ok(EvalClaim { point, value: to_c(w3(c.value))? })
    }

    /// Exact `0xF6` form B1 cast `i`: the B1 RLD unit on the B1 columns, built inside the unit as
    /// in [`Self::cast_b1`] (the committed block limbs replace the rebuilt ones; no limb readback).
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    fn b1_t39b<F: FsChain>(
        &mut self,
        t: &mut crate::gpu1to1::t39b_live::T39bProverLayer,
        i: usize,
        lam: &[zkml_reduction::goldilocks::Goldilocks3; 11],
        seed: &crate::c2p_gpu::GpuSeed,
        ch: &mut F,
    ) -> Res<()> {
        use crate::gpu1to1::t39b_live as tl;
        let st = self.st;
        let inst = &st.casts[i];
        let bf = inst.b1.named("B1 form")?;
        let n_b = inst.n_b().named("B1 block variables")?;
        let k = (bf.f as usize + 6).div_ceil(24);
        let limbs = self.dlimbs.get(i).named("B1 limbs")?;
        if limbs.len() != 2 || limbs.iter().any(|l| l.len() != k) {
            return Err(format!("ak3 layer: 0xF6 B1 cast {i}: {k} limbs per leg expected"));
        }
        let ext: Vec<*const u64> = limbs.iter().flatten().map(|b| b.ptr()).collect();
        let blk = self.b1[i].take().named("B1 columns")?;
        let key = (st.layer, inst.p.kind, inst.p.instance);
        let (eng, wits) = (&*self.eng, self.wits);
        let r = t.b1_unit(
            eng,
            seed,
            st,
            lam,
            (bf.f, bf.f_lo, n_b),
            |prove| {
                let mut blk = blk;
                let (legs, mut cols) = if let Some(d) = crate::gpu1to1::witdev::take_b1(key) {
                    let crate::gpu1to1::witdev::DevB1 { cells, cols, .. } = d;
                    let legs = b1d::cast_legs_ext(eng, &cells, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
                    drop(cells);
                    (legs, cols)
                } else {
                    let w = b1_cells(eng, &wits[i].w)?;
                    let m = inst.mlph.as_ref().named("B1 mlp.h")?;
                    let cols = b1d::b1_witness_at(eng, &w, m.n_c, n_b as u32, zkml_reduction::skel::stmt_version()).map_err(|e| b1_err("B1 witness", e))?;
                    let legs = b1d::cast_legs_ext(eng, &w, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
                    drop(w);
                    (legs, cols)
                };
                std::mem::swap(&mut cols.l2, &mut blk[2]);
                std::mem::swap(&mut cols.l1, &mut blk[1]);
                std::mem::swap(&mut cols.l0, &mut blk[0]);
                drop(blk);
                prove(&tl::B1Dev { cols: &cols, legs: &legs })
            },
            ch,
        );
        self.dlimbs[i] = Vec::new();
        r
    }

    /// Exact `0xF6`: a unit `what` runs only after the T39b prologue (no clear range path).
    fn t39b_gate(&self, what: &str) -> Res<()> {
        #[cfg(all(feature = "field_k3", feature = "skel"))]
        if zkml_verifier::fasr_next::is_v6zk(self.st.version) && self.t39b.is_none() {
            return Err(format!("ak3 layer: exact 0xF6 {what} on layer {} needs the T39b prologue", self.st.layer));
        }
        let _ = what;
        Ok(())
    }

    fn zeta_of(&self, n: usize) -> Res<Vec<C>> {
        Ok(self.zeta_r.iter().find(|z| z.0 == n).named("zeta")?.1.clone())
    }

    /// Cast `i` on its incoming claim (1.6.4 C0-C5); returns the C6 claim.
    pub(crate) fn cast<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        self.t39b_gate("cast")?;
        #[cfg(all(feature = "field_k3", feature = "skel"))]
        if zkml_verifier::fasr_next::is_v6zk(self.st.version) {
            return self.cast_t39b(i, cl, ch);
        }
        if self.st.casts[i].b1.is_some() {
            return self.cast_b1(i, cl, ch);
        }
        let (st, rt) = (self.st, self.st.rt);
        let zeta = self.zeta_of(st.casts[i].n())?;
        let eng = &*self.eng;
        let inst = &st.casts[i];
        ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(CAST_CLAIM, &cb);
        let legs = inst.legs(rt);
        let n_trees: usize = legs.iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let sat = inst.sat();
        let n = 1usize << inst.n();
        let n_atoms = if sat { 5 } else { 3 };
        let committed: usize = legs.iter().map(|l| l.len() - 1).sum();
        let r_load = crate::nvtx::range("ak3.cast.load");
        let mut sc = Sc::new(eng, 1 + n_atoms + committed, n).named("sc")?;
        let zr: Vec<E3> = zeta.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&zr, s0).named("eq")?;
        if let Some(da) = self.datoms[i].take() {
            if da.len() != n_atoms {
                return Err("ak3 layer: the twin's atoms do not match the cast".to_string());
            }
            for (k, a) in da.iter().enumerate() {
                let s = sc.slot(1 + k);
                eng.lift_into(a, n, s).named("lift")?;
            }
        } else {
            let hc = self.ph.host_cols();
            let mut abuf: Vec<u64> = vec![0u64; n];
            let mut asg = WipeGuard::new(&mut abuf);
            for k in 0..n_atoms {
                if hc.atoms[i][k].len() != n {
                    return Err("ak3 layer: a phase-1 atom column is not 2^n words".to_string());
                }
                let d = eng.upload(asg.canon_from(&hc.atoms[i][k])?).named("upload")?;
                let s = sc.slot(1 + k);
                eng.lift_into(&d, n, s).named("lift")?;
            }
        }
        let mut slot = 1 + n_atoms;
        let mut ell: Vec<Poly<C>> = Vec::new();
        let (w, l, h) = (Poly::<C>::v(1), Poly::v(2), Poly::v(3));
        let g = if sat {
            let (sp, sn) = (Poly::v(4), Poly::v(5));
            let t = Poly::k(C::one()).sub(&sp).sub(&sn);
            vec![t.mul(&w.sub(&l)), t.mul(&h.sub(&w)), sp.mul(&w.sub(&l)).add(&sn.mul(&h.sub(&w)))]
        } else {
            vec![w.sub(&l), h.sub(&w)]
        };
        for (li, ws) in legs.iter().enumerate() {
            let k = ws.len();
            let mut acc = Poly::k(C::zero());
            let mut sc_pow = C::one();
            let two_rt = C::from_base(B::from(2u64).pow_u64(u64::from(rt)));
            for lim in 0..k - 1 {
                let s = sc.slot(slot);
                eng.lift_into(&self.dlimbs[i][li][lim], n, s).named("lift limb")?;
                ell.push(Poly::v(slot));
                acc = acc.add(&Poly::v(slot).scale(sc_pow));
                sc_pow *= two_rt;
                slot += 1;
            }
            ell.push(g[li].sub(&acc).scale(C::from_base(inv_pow2(rt * (k as u32 - 1))?)));
        }
        if ell.len() != n_trees {
            return Err(format!("ak3 layer: cast {i} has {} legs for {n_trees} trees", ell.len()));
        }
        drop(r_load);
        let mut f = Poly::k(C::zero());
        for (t, e) in ell.iter().enumerate() {
            f = f.add(&e.scale(delta[t]));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let degree = if sat { 3 } else { 2 };
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, degree, ch)?;
        let finals = fin[1..].to_vec();
        absorb_ext(ch, SC_FINALS, &finals);
        let slots = inst.stack_slots(rt);
        if slots > 0 {
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(slots));
        }
        let c6 = EvalClaim { point: rho.clone(), value: finals[0] };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = rho;
        Ok(c6)
    }

    /// Form B1 `mlp.h` (spec 11.3 (e)): the cast terms and the 11 B1 terms in
    /// 1 DS (`mlph_ds`, folded form), in the order of the host `cast_b1`.
    fn cast_b1<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        let (st, rt) = (self.st, self.st.rt);
        let inst = &st.casts[i];
        let bf = inst.b1.named("B1 form")?;
        let zeta = self.zeta_of(inst.n())?;
        ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(CAST_CLAIM, &cb);
        let n_trees: usize = inst.legs(rt).iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let lam: [C; 11] = b1r::squeeze_lambdas::<C, F>(ch);
        let eng = &*self.eng;
        let blk = self.b1[i].take().named("B1 columns")?;
        let r_load = crate::nvtx::range("ak3.cast.b1.legs");
        let k = (bf.f as usize + 6).div_ceil(24);
        let limbs = self.dlimbs.get(i).named("B1 limbs")?;
        if limbs.len() != 2 || limbs.iter().any(|l| l.len() != k) || n_trees != 2 * k {
            return Err(format!("ak3 layer: B1 cast {i}: {k} limbs per leg expected"));
        }
        // The committed limb columns are the DS cast limbs: no second copy.
        let ext: Vec<*const u64> = limbs.iter().flatten().map(|b| b.ptr()).collect();
        let key = (self.st.layer, inst.p.kind, inst.p.instance);
        let (legs, cols) = if let Some(d) = crate::gpu1to1::witdev::take_b1(key) {
            eprintln!("[WITDEV] b1 stash hit in cast_b1 (cell {i})");
            // Made once at the witness: the block limbs are the prologue's own buffers.
            let crate::gpu1to1::witdev::DevB1 { cells, mut cols, .. } = d;
            let mut blk = blk;
            std::mem::swap(&mut cols.l2, &mut blk[2]);
            std::mem::swap(&mut cols.l1, &mut blk[1]);
            std::mem::swap(&mut cols.l0, &mut blk[0]);
            drop(blk);
            let legs = b1d::cast_legs_ext(eng, &cells, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
            (legs, cols)
        } else {
            let w = b1_cells(eng, &self.wits[i].w)?;
            let n_b = inst.n_b().named("B1 block variables")?;
            let m = inst.mlph.as_ref().named("B1 mlp.h")?;
            let cols = b1d::b1_witness_at(eng, &w, m.n_c, n_b as u32, zkml_reduction::skel::stmt_version()).map_err(|e| b1_err("B1 witness", e))?;
            // The committed block limbs are the ones the prologue range-checked.
            for (a, b) in [(&cols.l0, &blk[0]), (&cols.l1, &blk[1]), (&cols.l2, &blk[2])] {
                if a.download_on(eng.stream()).named("B1 limb")? != b.download_on(eng.stream()).named("B1 limb")? {
                    return Err("ak3 layer: B1 block limbs changed between the prologue and the cast unit".to_string());
                }
            }
            drop(blk);
            let legs = b1d::cast_legs_ext(eng, &w, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
            drop(w);
            (legs, cols)
        };
        drop(r_load);
        let _r = crate::nvtx::range("ak3.cast.b1.ds");
        let zeta_e: Vec<E3> = zeta.iter().map(|&c| of_c(c)).collect();
        let delta_e: Vec<E3> = delta.iter().map(|&c| of_c(c)).collect();
        let lam_e: [E3; 11] = std::array::from_fn(|t| of_c(lam[t]));
        let inp = b1d::DsIn {
            zeta: &zeta_e,
            delta: &delta_e,
            lambda: &lam_e,
            f: bf.f,
            f_lo: bf.f_lo,
            wf: &legs.wf,
            cast: Some(&legs),
            bump: None,
        };
        let (mut rounds, mut point): (Vec<Vec<C>>, Vec<C>) = (Vec::new(), Vec::new());
        let mut bad: Option<String> = None;
        let out = b1d::mlph_ds(eng, &cols, &inp, &mut |_, s4: &[E3; 4]| {
            // Round form (b): s(0), s(2), s(3).
            match [s4[0], s4[2], s4[3]].into_iter().map(to_c::<C>).collect::<Res<Vec<C>>>() {
                Ok(s) => {
                    absorb_ext(ch, SC_ROUND, &s);
                    let r = C::challenge(ch, SC_CH);
                    rounds.push(s);
                    point.push(r);
                    of_c(r)
                }
                Err(e) => {
                    bad = Some(e);
                    ZERO
                }
            }
        })
        .map_err(|e| b1_err("B1 DS", e))?;
        if let Some(e) = bad {
            return Err(e);
        }
        drop(legs);
        drop(cols);
        // The cast limbs are not read again.
        self.dlimbs[i] = Vec::new();
        let finals: Vec<C> = out.finals.into_iter().map(to_c).collect::<Res<_>>()?;
        absorb_ext(ch, SC_FINALS, &finals);
        let nl = inst.committed_limbs(rt);
        for slots in [nl + 1, 5, 3, 3] {
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(slots));
        }
        let c6 = EvalClaim { point: point.clone(), value: *finals.get(1).named("B1 finals")? };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = point;
        Ok(c6)
    }

    /// Requant head `h` on its incoming claim; returns the Q5 claim.
    pub(crate) fn req<F: FsChain>(&mut self, h: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        self.t39b_gate("req")?;
        let st = self.st;
        #[cfg(all(feature = "field_k3", feature = "skel"))]
        if zkml_verifier::fasr_next::is_v6zk(st.version) {
            return self.req_t39b(h, cl, ch);
        }
        let mut p = st.reqs[h].p;
        if let Some(qb) = self.cheat.req_params_qb {
            p.qb = qb;
        }
        let zr = self.zeta_of(st.reqs[h].n())?;
        let (bp, rho) = dev_req_body(self.eng, st, h, &p.to_bytes(), &self.rws[h], cl, &zr, ch)?;
        let ri = &st.reqs[h];
        let scale = rq::pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
        let q5 = EvalClaim { point: rho, value: bp.finals[5] * scale };
        self.reqs[h] = Some(bp);
        Ok(q5)
    }

    /// Requant head `h` at exact `0xF6`: the masked FULL `wo` rounds with no `SC_FINALS`; the F-1
    /// statement and the `[sg, m_lo, m_hi]` columns go to the T39b state. Returns the RLD18
    /// `z -> av_mm(h)` receiver claim.
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    fn req_t39b<F: FsChain>(&mut self, h: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        let st = self.st;
        let ri = st.reqs.get(h).named("requant head")?;
        let (n, rt) = (ri.n(), st.rt);
        if cl.r_out.len() != n || self.reqs.get(h).is_none_or(Option::is_some) {
            return Err(format!("{}: requant head {h} layer {}", crate::gpu1to1::t39b_live::NAME_T39B_LIVE_ORDER, st.layer));
        }
        let mut p = ri.p;
        if let Some(qb) = self.cheat.req_params_qb {
            p.qb = qb;
        }
        ch.absorb(REQ_PARAMS, &p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(REQ_CLAIM, &cb);
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, REQ_BATCH, rq::N_LEGS + 2);
        let len = 1usize << n;
        let eng: &Eng = &*self.eng;
        let rw = self.rws.get(h).named("requant witness")?;
        let mut cols: Vec<ScrubBuf> = Vec::with_capacity(3);
        if rw.cols[0].is_empty() {
            let mut ptrs = [std::ptr::null::<u64>(); rq::N_ATOMS];
            crate::gpu1to1::req_dev::each_atom(st.layer, h, |k, a| {
                *ptrs.get_mut(k).named("req atom index")? = a;
                Ok(())
            })?;
            for &a in &ptrs[..3] {
                if a.is_null() {
                    return Err(format!("ak3 layer: 0xF6 head {h} wo atom is not device-held"));
                }
                cols.push(eng.copy_dev(a, len).named("wo atom copy")?);
            }
        } else {
            for k in 0..3 {
                cols.push(eng.upload_canon_ring(rw.cols.get(k).named("req atom")?).named("wo atom upload")?);
            }
        }
        let mut sc = Sc::new_uninit(eng, 5, len).named("wo sc")?;
        for (k, pt) in [tau.as_slice(), cl.r_out.as_slice()].iter().enumerate() {
            let s = sc.slot(k);
            eng.eq_into(&pt.iter().map(|&c| of_c(c)).collect::<Vec<_>>(), s).named("eq")?;
        }
        for (k, c) in cols.iter().enumerate() {
            let s = sc.slot(2 + k);
            eng.lift_into(c, len, s).named("lift")?;
        }
        // nu eq(tau) sg (sg - 1) + eps eq(r_out) (1 - 2 sg) (m_lo + 2^rt m_hi)
        let one = Poly::<C>::k(C::one());
        let (sg, mlo, mhi) = (Poly::v(2), Poly::v(3), Poly::v(4));
        let two_s = C::from_base(B::from(2u64).pow_u64(u64::from(rt)));
        let s = one.sub(&sg).sub(&sg);
        let m = mlo.add(&mhi.scale(two_s));
        let f = Poly::<C>::v(0)
            .mul(&sg)
            .mul(&sg.sub(&one))
            .scale(bt[6])
            .add(&Poly::v(1).mul(&s).mul(&m).scale(bt[7]));
        let (run, inst) = crate::gpu1to1::ak3_mreq::req_t39b_wo(eng, st, h, sc, &f, &bt, cl, ch)?;
        let g3 = |c: C| crate::gpu1to1::ak3_rld::words_gl3(&of_c(c));
        let g3v = |v: &[C]| v.iter().map(|&c| g3(c)).collect::<Result<Vec<_>, _>>();
        let t = self.t39b.as_mut().named("0xF6 T39b layer state at req")?;
        let spec = crate::gpu1to1::t39b_live::wo_head_spec(
            st,
            &t.plan,
            h,
            (g3v(&run.rho)?, g3(run.eps)?, g3(run.v)?),
            g3v(&tau)?,
            g3v(&cl.r_out)?,
            (g3(bt[6])?, g3(bt[7])?),
        )?;
        let cols: [ScrubBuf; 3] = cols.try_into().map_err(|_| "ak3 layer: 3 wo columns".to_string())?;
        t.put_wo(h, spec, cols, inst)?;
        let z = t.take_req_z(h)?;
        let w = |x| to_c(crate::gpu1to1::ak3_rld::gl3_words(x));
        let point = z.point.iter().map(|&x| w(x)).collect::<Res<Vec<C>>>()?;
        let value = w(z.value)?;
        self.reqs[h] = Some(CastBodyProof { rounds: run.rounds, finals: Vec::new() });
        Ok(EvalClaim { point, value })
    }

    /// Exp head `h` on its dense claim; `after` proves each block's binder.
    pub(crate) fn exp_head<F: FsChain>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        ch: &mut F,
        after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) -> Res<()> {
        if zkml_verifier::fasr_next::is_v6zk(self.st.version) {
            return self.exp_head_v6_dispatch(h, cl, ch, after);
        }
        let (ex, ew) = (self.st.exp.as_ref().named("exp")?, self.ew.named("exp witness")?);
        let (hp, rh) = dev_exp_head_with_ws(
            self.eng,
            ex,
            self.st.layer as u32,
            h,
            &ew.heads[h],
            cl,
            self.cheat,
            ch,
            after,
            &mut self.exp_ws,
        )?;
        self.eheads[h] = Some(hp);
        self.erhos[h] = Some(rh);
        Ok(())
    }

    /// Live exact-`0xF6` dispatch from [`Self::exp_head`]: refuses fail-closed unless device Den +
    /// mask state are attached (no clear fallback), runs `ak3_exp_fast.cu` + `ak3_msc.cu` +
    /// `den_slots.cu` (`eval_e3_dclaim_dev` when `eval_dclaim` is `None`), and invokes `after`
    /// inside the block loop right after each block's `SC_FINALS`.
    #[cfg(feature = "field_k3")]
    fn exp_head_v6_dispatch<F: FsChain>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        ch: &mut F,
        after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) -> Res<()> {
        if self.den_state.as_ref().is_some_and(|d| d.per_head_split()) {
            self.split_v6_head(h, cl)?;
        }
        let ex = self.st.exp.as_ref().named("exp")?;
        let ew = self.ew.named("exp witness")?;
        let ds = self.den_state.as_ref().named("0xF6 den_state required (clear exp_head refused)")?;
        if ds.split_heads_done() <= h {
            return Err(format!("{}: exp head {h} before its split", crate::den_slots::NAME_SPLIT_ORDER));
        }
        let masks_all = self.v6_exp_masks.as_mut().named("0xF6 v6_exp_masks required")?;
        let hm = masks_all.get_mut(h).named("0xF6 head masks")?;
        let mut eval_cb_opt = hm.eval_dclaim.take();
        let res = dev_exp_head_masked_v6(
            self.eng,
            ex,
            self.st.layer as u32,
            h,
            &ew.heads[h],
            &cl.r_out,
            ds,
            &hm.e3_round_effs,
            &hm.atom_masks_dev,
            eval_cb_opt.as_mut().map(|f| f.as_mut() as &mut dyn FnMut(usize, &[C]) -> Res<[C; 2]>),
            &mut self.exp_ws,
            ch,
            after,
        );
        hm.eval_dclaim = eval_cb_opt;
        let (hp, rhos, thetas) = res?;
        self.v6_eheads[h] = Some(hp);
        self.erhos[h] = Some(rhos);
        self.v6_thetas[h] = Some(thetas);
        Ok(())
    }

    /// The D29 split of head `h` on its `av_mm` claim `cl`: the `A` atom of `av_mm` sits at
    /// round `t = log_s - 1`, so `r_t_av = r_out[log_s - 1]` and `kappa_av = r_t_av (1 - r_t_av)`.
    /// Refuses by name unless the split wire `a_wire[h]` equals the `av_mm` value `a[h]`.
    #[cfg(feature = "field_k3")]
    fn split_v6_head(&mut self, h: usize, cl: &CastClaim<C>) -> Res<()> {
        let ex = self.st.exp.as_ref().named("exp")?;
        let ew = self.ew.named("exp witness")?;
        if cl.r_out.len() != 2 * ex.log_s {
            return Err(format!("{NAME_AV_A_WIRE}: head {h} av_mm point length {}", cl.r_out.len()));
        }
        let r_t = *cl.r_out.get(ex.log_s.checked_sub(1).named("log_s")?).named("av_mm r_t")?;
        let kappa = of_c(r_t * (C::one() - r_t));
        let hw = ew.heads.get(h).named("exp head witness")?;
        let v_h = dev_exp_v_blocks_head_into_secret(self.eng, ex, self.st.layer as u32, h, hw, &cl.r_out, &mut self.exp_ws)?;
        let ds = self.den_state.as_mut().named("0xF6 den_state")?;
        let a = ds.run_d29_split_head_dev(h, &v_h, kappa).map_err(|e| format!("0xF6 D29 split head {h}: {e}"))?;
        if a != of_c(cl.y) {
            return Err(format!("{NAME_AV_A_WIRE}: head {h}"));
        }
        Ok(())
    }

    /// Attach the layer's D29 secrets once at `begin`: the split pads (`V6_INST_D29_PADS`), the
    /// Den pads (`V6_INST_DEN_PADS`) and `m_av` of every head, the `av_mm` E-1 scalar at
    /// `av_mm_home_q(h)` (SCAL_TAG), all derived on the device (zero Secret D2H).
    #[cfg(feature = "field_k3")]
    pub(crate) fn attach_v6_split_secrets(&mut self, seed: &crate::c2p_gpu::GpuSeed) -> Res<()> {
        let ex = self.st.exp.as_ref().named("v6 exp stmt")?;
        let nb = ex.blocks().len();
        let heads = self.st.exp_heads();
        let layer = self.st.layer as u32;
        let st_obj = self.eng.stream();
        let shape = zkml_verifier::db_commit::DenShape::new(ex.log_s as u32, heads, nb)
            .map_err(|e| format!("ak3 layer v6: DenShape {e:?}"))?;
        let pads = crate::gpu1to1::ak3_v6den::derive_d29_pads_dev(layer, heads, nb, seed, st_obj)?;
        let den_pads = crate::gpu1to1::ak3_v6den::derive_den_pads_dev(layer, &shape, seed, st_obj)?;
        let qs: Vec<u32> = (0..heads).map(zkml_reduction::fasr_next::exp::d29::av_mm_home_q).collect();
        let mut m_sec = crate::gpu1to1::ak3_msc::SecSlice::zeroed_on(3 * heads, st_obj).named("m_av")?;
        seed.scal_pack_on(zkml_reduction::skel::mask_slot::layer_space(layer), &qs, &mut m_sec, st_obj)?;
        let mut mav = crate::den_slots::SecretDevU64::alloc_uninit(3 * heads, st_obj).named("m_av secret")?;
        d2d_copy_words(mav.as_mut_ptr(), m_sec.as_ptr(), 3 * heads, st_obj)?;
        st_obj.sync("v6 split secrets").named("v6 split secrets sync")?;
        m_sec.scrub_now().named("m_av scrub")?;
        let ds = self.den_state.as_mut().named("0xF6 den_state")?;
        ds.attach_split_secrets_dev(pads, mav, den_pads).map_err(|e| format!("0xF6 D29 split secrets: {e}"))
    }

    #[cfg(not(feature = "field_k3"))]
    fn exp_head_v6_dispatch<F: FsChain>(
        &mut self,
        _h: usize,
        _cl: &CastClaim<C>,
        _ch: &mut F,
        _after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) -> Res<()> {
        Err("ak3 layer v6: 0xF6 masked exp head requires field_k3".to_string())
    }

    /// Prologue `(mu, gamma)` challenges drawn on the real layer transcript at [`Self::begin`].
    pub(crate) fn prologue_mu_gamma(&self) -> Res<([u64; 3], [u64; 3])> {
        deg3::<C>()?;
        let mu = *self.mu.first().named("prologue mu")?;
        let gam = *self.gam_r.first().named("prologue gamma")?;
        Ok((of_c(mu), of_c(gam)))
    }

    /// Live `0xF6` initializer called from `src/skel/full.rs` `Lp::begin`: builds GPU Den leaf
    /// tables after prologue `(mu, gamma)` challenges, derives every per-head E3 round & atom
    /// mask directly on GPU via `GpuSeed::msc_masks_dev` (zero host seed bytes, zero host mask
    /// copies, zero Secret D2H), and attaches both `den_state` and `v6_exp_masks` to `self`.
    #[cfg(feature = "field_k3")]
    pub(crate) fn init_v6_layer_den_and_masks(
        &mut self,
        mut den_state: crate::den_slots::LayerDenState,
        seed: &'a crate::c2p_gpu::GpuSeed,
    ) -> Res<()> {
        deg3::<C>()?;
        self.v6_seed = Some(seed);
        let (mu, gamma) = self.prologue_mu_gamma()?;
        let st_obj = self.eng.stream();
        den_state.build_leaves_after_challenge(mu, gamma).named("v6 den leaves")?;
        let ex = self.st.exp.as_ref().named("v6 exp stmt")?;
        let blocks = ex.blocks();
        let heads = self.st.exp_heads();
        let layer = self.st.layer as u32;
        if heads == 0 || den_state.shape().heads != heads {
            return Err(format!(
                "ak3 layer v6: den heads {} != statement heads {heads}",
                den_state.shape().heads
            ));
        }

        let space = zkml_reduction::skel::mask_slot::layer_space(layer);
        let mut keep_sec: Vec<crate::gpu1to1::ak3_mem::SyncedSecDev> = Vec::new();
        let mut masks_all = Vec::with_capacity(heads);
        for h in 0..heads {
            let mut h_effs = Vec::with_capacity(blocks.len());
            let mut h_atoms = Vec::with_capacity(blocks.len());
            for (b, &(nr, nc, _)) in blocks.iter().enumerate() {
                let degs = xp::e3_masked_round_degs(nr + nc);
                let n_coeffs: usize = degs.iter().map(|&d| d + 1).sum();
                let eff_inst = 0x0001_0000u32 | ((h as u32) << 4) | (b as u32);
                let eff_dev = crate::gpu1to1::ak3_mem::SyncedSecDev::new(
                    seed.msc_masks_dev(space, eff_inst, 0, 3 * n_coeffs)
                        .map_err(|e| format!("v6 eff gpu seed: {e:?}"))?,
                    st_obj,
                );
                st_obj
                    .wait_main()
                    .map_err(|e| format!("v6 eff seed wait_main: {e:?}"))?;
                let eff_sec = sec_from_dev_ptr(eff_dev.ptr(), 3 * n_coeffs, st_obj)?;
                keep_sec.push(eff_dev);
                h_effs.push(eff_sec);

                let atom_inst = 0x0002_0000u32 | ((h as u32) << 4) | (b as u32);
                let atom_dev = crate::gpu1to1::ak3_mem::SyncedSecDev::new(
                    seed.msc_masks_dev(space, atom_inst, 0, 6 * 3)
                        .map_err(|e| format!("v6 atom gpu seed: {e:?}"))?,
                    st_obj,
                );
                st_obj
                    .wait_main()
                    .map_err(|e| format!("v6 atom seed wait_main: {e:?}"))?;
                let mut atom_vec = Vec::with_capacity(6);
                for k in 0..6usize {
                    let a_sec = sec_from_dev_ptr(unsafe { atom_dev.ptr().add(3 * k) }, 3, st_obj)?;
                    atom_vec.push(a_sec);
                }
                keep_sec.push(atom_dev);
                let a_arr: [crate::gpu1to1::ak3_msc::SecSlice; 6] =
                    atom_vec.try_into().ok().named("v6 6 atom masks")?;
                h_atoms.push(a_arr);
            }
            masks_all.push(V6ExpHeadInput {
                e3_round_effs: h_effs,
                atom_masks_dev: h_atoms,
                eval_dclaim: None,
            });
        }
        st_obj
            .sync("v6 exp masks copy")
            .map_err(|e| format!("v6 exp masks copy sync: {e:?}"))?;
        drop(keep_sec);
        #[cfg(all(feature = "skel", feature = "field_k3"))]
        if zkml_verifier::fasr_next::is_v6zk(self.st.stmt_version()) && !crate::gpu1to1::ak3_v6den::has_layer_fill(layer) {
            if let Some(slots) = den_state.slots() {
                let shape = zkml_verifier::db_commit::DenShape::new(
                    ex.log_s as u32,
                    heads,
                    blocks.len(),
                )
                .map_err(|e| format!("ak3 layer v6: DenShape {e:?}"))?;
                crate::gpu1to1::ak3_v6den::register_layer_fill_from_den_slots(
                    self.st.stmt_version(),
                    layer,
                    shape,
                    slots,
                    ex.clone(),
                    st_obj,
                )?;
            }
        }
        self.attach_den_state(den_state)?;
        self.attach_v6_exp_masks(masks_all);
        Ok(())
    }

    /// Compute `v_b` into `Class::Secret` on GPU and run `den_slots.cu` `k_d29_split` for all heads
    /// of this `0xF6` layer (zero Secret D2H of `v_b`, `m_b`, `m_av`, `o_d`).
    #[cfg(feature = "field_k3")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_v6_d29_split(
        &mut self,
        head_r_outs: &[Vec<C>],
        pads_dev: crate::den_slots::SecretDevU64,
        mav_dev: crate::den_slots::SecretDevU64,
        den_pads_dev: crate::den_slots::SecretDevU64,
        kappas: &[[u64; 3]],
    ) -> Res<()> {
        let ex = self.st.exp.as_ref().named("exp")?;
        let ew = self.ew.named("exp witness")?;
        let v_sec = dev_exp_v_blocks_into_secret(self.eng, ex, self.st.layer as u32, ew, head_r_outs, &mut self.exp_ws)?;
        let ds = self.den_state.as_mut().named("0xF6 den_state")?;
        ds.run_d29_split_per_head_dev(kappas, &v_sec, pads_dev, mav_dev, den_pads_dev)
            .named("run_d29_split_per_head_dev")?;
        Ok(())
    }

    /// Attach device-resident `0xF6` Den + D29 split state for this layer (`layer = 0..16`).
    pub(crate) fn attach_den_state(&mut self, state: crate::den_slots::LayerDenState) -> Res<()> {
        if state.layer() != self.st.layer as u32 {
            return Err(format!(
                "ak3 layer: den_state layer {} != statement layer {}",
                state.layer(),
                self.st.layer
            ));
        }
        self.den_state = Some(state);
        Ok(())
    }

    /// Attach per-head device-resident `0xF6` E3 mask slices for [`Self::exp_head`].
    pub(crate) fn attach_v6_exp_masks(&mut self, masks: Vec<V6ExpHeadInput<C>>) {
        self.v6_exp_masks = Some(masks);
    }

    /// Exact `0xF6`: the layer's C2' main root (absorbed at P2) for the layer-end DB closing.
    pub(crate) fn set_v6_main_root(&mut self, root: [u8; 32]) {
        self.v6_main_root = Some(root);
    }

    /// Take the layer's completed `0xF6` masked E3 head proofs.
    pub(crate) fn take_v6_eheads(&mut self) -> Vec<Option<zkml_reduction::fasr_next::exp::ExpHeadMaskedProof<C>>> {
        std::mem::take(&mut self.v6_eheads)
    }

    /// Explicitly scrub and free this layer's Den packed + leaf tables (`C4-MEM` F1/F2).
    pub(crate) fn free_den_tables(&mut self) -> Res<usize> {
        self.v6_exp_masks = None;
        if let Some(mut ds) = self.den_state.take() {
            return ds.free_layer_tables().named("free_den_tables");
        }
        Ok(0)
    }

    /// Live `0xF6` masked E3 head prover (Part 10 `ExpSplit` + Part 6 `m_av` + `F-5` Den commit)
    /// running on unchanged `ak3_exp_fast.cu` + `ak3_msc.cu` + `den_slots.cu` with zero Secret D2H.
    #[cfg(feature = "field_k3")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exp_head_v6_masked<F: FsChain>(
        &mut self,
        h: usize,
        r_out: &[C],
        e3_round_effs: &[crate::gpu1to1::ak3_msc::SecSlice],
        atom_masks_dev: &[[crate::gpu1to1::ak3_msc::SecSlice; 6]],
        eval_dclaim: Option<&mut dyn FnMut(usize, &[C]) -> Res<[C; 2]>>,
        ch: &mut F,
        after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) -> Res<(zkml_reduction::fasr_next::exp::ExpHeadMaskedProof<C>, Vec<Vec<C>>, Vec<Vec<C>>)> {
        let ex = self.st.exp.as_ref().named("exp")?;
        let ew = self.ew.named("exp witness")?;
        let ds = self.den_state.as_ref().named("0xF6 den_state")?;
        dev_exp_head_masked_v6(
            self.eng,
            ex,
            self.st.layer as u32,
            h,
            &ew.heads[h],
            r_out,
            ds,
            e3_round_effs,
            atom_masks_dev,
            eval_dclaim,
            &mut self.exp_ws,
            ch,
            after,
        )
    }

    /// The epilogue (1.8.3), after every unit ran once.
    /// The epilogue and the proof; refuses (named error) on a nonzero device
    /// error word (`E_INDEX`, `E_SCRUB`, ...) or a failed scrub at proof end.
    pub(crate) fn finish<F: FsChain>(self, ch: &mut F) -> Res<LayerProof<C>> {
        let (proof, err, eng) = self.finish_err(ch)?;
        let end = eng.scrub_scratch();
        if err != 0 {
            return Err(format!("ak3 device refusal word {err:#x} (E_NONCANON 1, E_INDEX 2, E_SCRUB 4)"));
        }
        end.map_err(|e| format!("ak3 proof end refused: {e:?}"))?;
        Ok(proof)
    }

    /// As [`Self::finish`]: the proof, the batch error word (not asserted)
    /// and the engine (its scratch not scrubbed yet).
    pub(crate) fn finish_err<F: FsChain>(self, ch: &mut F) -> Res<(LayerProof<C>, u32, &'a mut Eng)> {
        let LayerPDev {
            eng,
            st,
            ph,
            wits,
            rws: _,
            ew,
            cheat,
            reps,
            dlimbs,
            rlegs: _,
            datoms: _,
            mut dcodes_held,
            mu,
            gam_r,
            prologue,
            stacks,
            zeta_r: _,
            claims,
            bodies,
            rhos,
            reqs,
            eheads,
            erhos,
            reduce_idx,
            b1: _,
            exp_ws,
            den_state,
            v6_exp_masks,
            v6_eheads,
            v6_thetas,
            v6_main_root,
            v6_seed,
            #[cfg(all(feature = "field_k3", feature = "skel"))]
            mut t39b,
        } = self;
        let v6 = zkml_verifier::fasr_next::is_v6zk(st.version);
        // Release and scrub the exp sumcheck workspace before epilogue/C2' (C4-MEM). At exact
        // 0xF6 the Den tables and E3 masks stay for the layer end and are freed after it.
        drop(exp_ws);
        let (den_state, v6_exp_masks) = if v6 {
            (den_state, v6_exp_masks)
        } else {
            drop(v6_exp_masks);
            if let Some(mut ds) = den_state {
                ds.free_layer_tables().named("finish_err free_den_tables")?;
            }
            (None, None)
        };
        #[cfg(feature = "field_k3")]
        if v6 {
            let missing = [
                (den_state.as_ref().and_then(|d| d.slots()).is_none(), "den slots"),
                (v6_exp_masks.is_none(), "E3 masks"),
                (v6_main_root.is_none(), "main root"),
                (v6_seed.is_none(), "seed"),
                (eheads.iter().any(Option::is_some), "a clear exp head"),
            ];
            if let Some((_, what)) = missing.iter().find(|m| m.0) {
                return Err(format!("{}: {what}", crate::gpu1to1::ak3_v6den::NAME_V6_LAYER_END));
            }
        }
        #[cfg(not(feature = "field_k3"))]
        if v6 {
            return Err("ak3 layer: the 0xF6 layer end requires field_k3".to_string());
        }
        for inst in st.casts.iter() {
            if inst.b1.is_some() {
                crate::gpu1to1::witdev::forget_b1((st.layer, inst.p.kind, inst.p.instance));
            }
        }
        let eng_mut = eng;
        let r = (|| -> Res<(LayerProof<C>, u32)> {
            let eng = &*eng_mut;
            let claims: Vec<CastClaim<C>> =
                claims.into_iter().map(|c| c.named("every cast unit ran")).collect::<Res<_>>()?;
            let bodies: Vec<CastBodyProof<C>> = bodies.into_iter().map(|b| b.named("cast body")).collect::<Res<_>>()?;
            let reqs: Vec<CastBodyProof<C>> =
                reqs.into_iter().map(|r| r.named("every requant unit ran")).collect::<Res<_>>()?;
            let eheads: Vec<ExpHeadProof<C>> = if v6 {
                Vec::new()
            } else {
                eheads.into_iter().map(|e| e.named("every exp unit ran")).collect::<Res<_>>()?
            };
            let erhos: Vec<Vec<Vec<C>>> = erhos.into_iter().map(|e| e.named("exp rhos")).collect::<Res<_>>()?;
            let nc = st.casts.len();
            let rt = st.rt;
            let widths = st.widths();
            let up = |v: &[u64]| eng.upload_staged(v).named("upload");
            let up_mr = |v: &[u64], want: usize| -> Res<ScrubBuf> {
                check_mr_len(v.len(), want)?;
                up(v)
            };
            let neg1 = of_c(-C::one());
            let fams = st.families();
            let r_y = crate::nvtx::range("ak3.fin.y");
            // Held casts keep their codes on the device; the host widening runs only for the others.
            let dcodes: Vec<_> = wits
                .iter()
                .enumerate()
                .map(|(i, w)| match dcodes_held.get_mut(i).and_then(Option::take) {
                    Some(b) => Ok(b),
                    None if w.codes.is_empty() => Err("ak3 layer: a cast with no host codes and no device codes".to_string()),
                    None => up(&w.codes.iter().map(|&c| c as u64).collect::<Vec<_>>()),
                })
                .collect::<Res<_>>()?;
            let e1s: Vec<Tab> = (0..nc)
                .map(|i| eng.eq(&rhos[i].iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("e1"))
                .collect::<Res<_>>()?;
            let e2s: Vec<Tab> = (0..nc)
                .map(|i| eng.eq(&claims[i].r_out.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("e2"))
                .collect::<Res<_>>()?;
            let ys: Vec<(Tab, Tab)> = (0..nc)
                .map(|i| {
                    let m = 1usize << st.casts[i].table.code_bits();
                    Ok((eng.push(&e1s[i], &dcodes[i], m).named("Y1")?, eng.push(&e2s[i], &dcodes[i], m).named("Y2")?))
                })
                .collect::<Res<_>>()?;
            let use_y_dev = st.c2p
                && !fams.is_empty()
                && ph.oracle.forge.is_none()
                && crate::gpu1to1::p2c_b1::y_dev_hook_active();
            let yh: Vec<(Vec<E3>, Vec<E3>)> = if use_y_dev {
                Vec::new()
            } else {
                let r_dl = crate::nvtx::range("ak3.fin.y.dl");
                let v = ys
                    .iter()
                    .map(|(a, b)| Ok((eng.download(a).named("Y1")?, eng.download(b).named("Y2")?)))
                    .collect::<Res<_>>()?;
                drop(r_dl);
                v
            };
            let is_v6 = zkml_verifier::fasr_next::is_v6zk(st.stmt_version());
            let is_v7 = zkml_verifier::fasr_next::is_v7zk(st.stmt_version());
            let sink_live = zkml_reduction::fasr_next::cast_exact::n3_sink_live(st);
            let sink_ctx: Option<(usize, Vec<E3>, Vec<C>, Tab, Option<Vec<E3>>)> = if sink_live {
                let xi = st
                    .x3_cast_index()
                    .ok_or_else(|| "ak3 layer: n3 sink missing x3 bf16 cast instance".to_string())?;
                let rho_e3 = fetch_n3_sink_rho_gpu(st.layer as u32)?;
                if rho_e3.len() != st.casts[xi].n() {
                    return Err(format!(
                        "ak3 layer: n3 sink rho len {} != x3 cast n {}",
                        rho_e3.len(),
                        st.casts[xi].n()
                    ));
                }
                let rho_c: Vec<C> = rho_e3.iter().map(|&w| to_c(w)).collect::<Res<_>>()?;
                let y_rho_tab = compute_y_rho_chunked_dev(eng, &dcodes[xi], &rho_e3, 19)?;
                let y_rho_host = if use_y_dev {
                    None
                } else {
                    Some(eng.download(&y_rho_tab).named("Y_rho")?)
                };
                Some((xi, rho_e3, rho_c, y_rho_tab, y_rho_host))
            } else {
                None
            };
            let sink_x2_ctx: Option<(usize, Vec<E3>, Vec<C>, Tab, Option<Vec<E3>>)> = if sink_live && is_v7 {
                let x2i = st
                    .x2_cast_index()
                    .ok_or_else(|| "ak3 layer: 0xF7 n3 sink missing x2 bf16 cast instance".to_string())?;
                let rho_e3 = fetch_n3_sink_rho_site_gpu(
                    st.layer as u32,
                    zkml_reduction::fasr_next::n3_iface::N3LayerSite::X2,
                )?;
                if rho_e3.len() != st.casts[x2i].n() {
                    return Err(format!(
                        "ak3 layer: 0xF7 n3 sink x2 rho len {} != x2 cast n {}",
                        rho_e3.len(),
                        st.casts[x2i].n()
                    ));
                }
                let rho_c: Vec<C> = rho_e3.iter().map(|&w| to_c(w)).collect::<Res<_>>()?;
                let y_rho_tab = compute_y_rho_chunked_dev(eng, &dcodes[x2i], &rho_e3, 19)?;
                let y_rho_host = if use_y_dev {
                    None
                } else {
                    Some(eng.download(&y_rho_tab).named("Y_rho_X2")?)
                };
                Some((x2i, rho_e3, rho_c, y_rho_tab, y_rho_host))
            } else {
                None
            };
            drop(r_y);
            let y_cols = |ty: u8| -> Vec<Vec<B>> {
                let mut out = Vec::new();
                for &i in &st.family(ty) {
                    for y in [&yh[i].0, &yh[i].1] {
                        for k in 0..3 {
                            out.push(y.iter().map(|v| B::from(v[k])).collect());
                        }
                    }
                }
                if ty == zkml_verifier::fasr_next::TYPE_BF16 {
                    // Canonical 0xF7 layout: Y_rho_X2 (slots 24..27) FIRST, Y_rho_X3 (slots 27..30) SECOND.
                    if let Some((_, _, _, _, Some(ref y_rho_x2_h))) = sink_x2_ctx {
                        for k in 0..3 {
                            out.push(y_rho_x2_h.iter().map(|v| B::from(v[k])).collect());
                        }
                    }
                    if let Some((_, _, _, _, Some(ref y_rho_h))) = sink_ctx {
                        for k in 0..3 {
                            out.push(y_rho_h.iter().map(|v| B::from(v[k])).collect());
                        }
                    }
                }
                out
            };
            // Every Y coordinate slot of a type: (instance, which, coordinate).
            let y_slots = |ty: u8| -> Vec<(usize, usize, usize)> {
                st.family(ty).into_iter().flat_map(|i| (0..2).flat_map(move |q| (0..3).map(move |k| (i, q, k)))).collect()
            };
            if cheat.exp_order == ExpOrder::IndexRootLate {
                for (id, r) in ph.roots.iter().filter(|x| ph.exp_ids.contains(&x.0)) {
                    hz::absorb_root(*id, r, ch);
                }
            }
            let mut xe = st
                .exp
                .as_ref()
                .map(|ex| -> Res<_> {
                    if is_v6 {
                        return Ok(DevExpEpi::new(Vec::new(), C::zero()));
                    }
                    let _r = crate::nvtx::range("ak3.fin.x0");
                    let (x0_rounds, x0_final) = dev_smax(eng, ex, ew.named("exp witness")?, st.layer as u32, &erhos, ch)?;
                    Ok(DevExpEpi::new(x0_rounds, x0_final))
                })
                .transpose()?;
            let mut y_roots = Vec::new();
            if st.c2p && !fams.is_empty() {
                let _r = crate::nvtx::range("ak3.fin.ycommit");
                // X1 under C2': every family in 1 commitment (oracle 2), plus Y_rho on TYPE_BF16
                // at N3_Y_RHO_OFFSET when the N3 sink is active at 0xF6 layer L-1.
                let r = if use_y_dev {
                    let mut tabs: Vec<(CommitId, &Tab, u32)> = Vec::new();
                    for &ty in &fams {
                        let cb = code_bits_of(ty) as u32;
                        for &i in &st.family(ty) {
                            tabs.push((CommitId::Y(ty), &ys[i].0, cb));
                            tabs.push((CommitId::Y(ty), &ys[i].1, cb));
                        }
                        if ty == zkml_verifier::fasr_next::TYPE_BF16 {
                            // Canonical 0xF7 order: Y_rho_X2 (24<<16) FIRST, Y_rho_X3 (27<<16) SECOND.
                            if let Some((_, _, _, ref y_rho_x2_tab, _)) = sink_x2_ctx {
                                tabs.push((CommitId::Y(ty), y_rho_x2_tab, cb));
                            }
                            if let Some((_, _, _, ref y_rho_tab, _)) = sink_ctx {
                                tabs.push((CommitId::Y(ty), y_rho_tab, cb));
                            }
                        }
                    }
                    crate::gpu1to1::p2c_b1::call_y_dev_hook(C2P_CAST_Y, eng, &tabs)?
                } else {
                    let cols: Vec<(u8, Vec<Vec<B>>)> = fams.iter().map(|&ty| (ty, y_cols(ty))).collect();
                    let parts: Vec<hz::C2pPart<'_>> =
                        cols.iter().map(|(ty, c)| (CommitId::Y(*ty), &c[..], code_bits_of(*ty))).collect();
                    ph.oracle.commit_multi(&parts)
                };
                ch.absorb(LS_ROOT, &r);
                y_roots = vec![r; fams.len()];
            }
            for &ty in fams.iter().filter(|_| !st.c2p) {
                let _r = crate::nvtx::range("ak3.fin.ycommit");
                let r = ph.oracle.commit(CommitId::Y(ty), &y_cols(ty), code_bits_of(ty));
                ch.absorb(LS_ROOT, &r);
                y_roots.push(r);
            }
            let nbt = st.exp.as_ref().map_or(0, |e| if is_v6 { st.exp_heads() * e.blocks().len() } else { e.nb() });
            let n3 = if sink_live {
                zkml_reduction::fasr_next::cast_exact::n3_sink_count_at(st.stmt_version())
            } else {
                0
            };
            let beta: Vec<C> = challenges(ch, LS_BATCH, 2 * nc + 2 * nbt + n3);
            let (beta_rho_x2, beta_rho) = if sink_live && is_v7 {
                (Some(beta[2 * nc + 2 * nbt]), Some(beta[2 * nc + 2 * nbt + 1]))
            } else if sink_live {
                (None, Some(beta[2 * nc + 2 * nbt]))
            } else {
                (None, None)
            };
            let late = cheat.exp_order == ExpOrder::GammaBeforeY;
            if is_v6 && late {
                return Err(format!(
                    "{}: GammaBeforeY refused at 0xF6 unified R-ORDER",
                    xp::NAME_GAMMA_BEFORE_Y
                ));
            }
            if let Some(x) = xe.as_mut() {
                #[cfg(feature = "field_k3")]
                if is_v6 {
                    crate::gpu1to1::ak3_v6den::commit_x3_v6_hook(st.stmt_version(), st.layer)?;
                }
                let (ex, ew) = (st.exp.as_ref().named("exp")?, ew.named("exp witness")?);
                x.commit_ys(eng, ex, ew, st.layer as u32, &erhos, &beta[2 * nc..2 * nc + 2 * nbt], cheat, st.c2p, reduce_idx, &mut ph.oracle)?;
                if !late {
                    x.absorb_roots(ch);
                }
            }
            let gam_ls: Vec<C> = challenges(ch, LS_GAMMA, reps);
            if let (true, Some(x)) = (late, xe.as_ref()) {
                x.absorb_roots(ch);
            }
            // Exact 0xF6: CP8, CP16, F-1 and SinkG replace the clear epilogue FT batches.
            #[cfg(all(feature = "field_k3", feature = "skel"))]
            let t39b_mid = match (is_v6, t39b.take()) {
                (true, Some(mut t)) => {
                    use crate::gpu1to1::ak3_rld::words_gl3;
                    use crate::gpu1to1::t39b_live as tl;
                    let w3 = |c: C| words_gl3(&of_c(c));
                    let beta3: Vec<_> = beta.iter().map(|&b| w3(b)).collect::<Result<_, _>>()?;
                    let g_ls = w3(*gam_ls.first().named("gam_ls")?)?;
                    let pts = zkml_reduction::fasr_next::t39b_specs::CpPoints {
                        rho: rhos.iter().map(|r| r.iter().map(|&c| w3(c)).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?,
                        r_out: claims.iter().map(|c| c.r_out.iter().map(|&x| w3(x)).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?,
                        sink: match (beta_rho, sink_ctx.as_ref()) {
                            (Some(b), Some((_, rho_e3, ..))) => Some((w3(b)?, rho_e3.iter().map(|w| words_gl3(w)).collect::<Result<Vec<_>, _>>()?)),
                            _ => None,
                        },
                        sink_x2: match (beta_rho_x2, sink_x2_ctx.as_ref()) {
                            (Some(b), Some((_, rho_e3, ..))) => Some((w3(b)?, rho_e3.iter().map(|w| words_gl3(w)).collect::<Result<Vec<_>, _>>()?)),
                            _ => None,
                        },
                    };
                    let dev = tl::CpDev {
                        codes: dcodes.iter().map(|b| b.ptr()).collect(),
                        ys: ys.iter().map(|(a, b)| (a.ptr(), b.ptr())).collect(),
                        sink: sink_ctx.as_ref().map(|(xi, _, _, y, _)| (*xi, y.ptr())),
                        sink_x2: sink_x2_ctx.as_ref().map(|(x2i, _, _, y, _)| (*x2i, y.ptr())),
                    };
                    let seed = crate::skel::attempt::seed()?;
                    let (_, log_n, _) = zkml_reduction::skel::full::c2p_main(st);
                    t.epilogue_cp(eng, seed, st, &beta3, g_ls, &pts, |s, k| tl::cp_with_src(st, s, &dev, &beta3, &pts, k), ch)?;
                    t.epilogue_f1(eng, seed, ch)?;
                    if is_v7 {
                        t.sink_g_units_v2(
                            eng,
                            seed,
                            st.version,
                            log_n,
                            sink_ctx.as_ref().map(|s| &s.3),
                            sink_x2_ctx.as_ref().map(|s| &s.3),
                            ch,
                        )?;
                    } else {
                        t.sink_g_unit(eng, seed, log_n, sink_ctx.as_ref().map(|s| &s.3), ch)?;
                    }
                    let nl = zkml_reduction::fasr_next::cast_exact::n3_total_layers().named("0xF6 total layers")? as usize;
                    t.finish(st.version, nl)?;
                    true
                }
                (true, None) => return Err("ak3 layer: 0xF6 T39b layer state missing (no clear epilogue)".to_string()),
                (false, _) => false,
            };
            #[cfg(not(all(feature = "field_k3", feature = "skel")))]
            let t39b_mid = {
                let _ = beta_rho_x2;
                false
            };
            let r_epi = crate::nvtx::range("ak3.fin.epi");
            #[cfg(test)]
            let drop_dev_mr = EPI_DROP_DEV_MR.with(|c| c.get());
            #[cfg(not(test))]
            let drop_dev_mr = false;
            let dev_mr: Option<(*const u64, usize)> = if drop_dev_mr {
                None
            } else {
                ph.dev_holder()
                    .and_then(|h| h.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>())
                    .and_then(|dc| dc.mr_ptr())
            };
            let mr = ph.host_cols().mr;
            let tab_entries = LazyRangeTab::new(rt, &widths);
            let mut epilogue = Vec::new();
            let mut stacks = stacks;
            let v4 = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
            let mut y_vals_zeta: Vec<Vec<C>> = vec![Vec::new(); fams.len()];
            let epi_trees = if t39b_mid { Vec::new() } else { st.epilogue_trees(reps) };
            for (d, trees) in epi_trees {
                let (nt, n) = (trees.len(), 1usize << d);
                // The range tables are the same for every rep: 1 upload per depth.
                let mut range_up: Option<(Option<ScrubBuf>, ScrubBuf, ScrubBuf)> = None;
                let mut e_rho_up: Option<Tab> = None;
                let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
                    match trees[t] {
                        Tree::CodeWit { inst, rep } => {
                            let mut parts = vec![
                                (e1s[inst].ptr(), of_c(beta[2 * inst])),
                                (e2s[inst].ptr(), of_c(beta[2 * inst + 1])),
                            ];
                            if let (Some(br), Some((xi, rho_e3, _, _, _))) = (beta_rho, sink_ctx.as_ref()) {
                                if inst == *xi {
                                    if e_rho_up.is_none() {
                                        e_rho_up = Some(eng.eq(rho_e3).named("e_rho")?);
                                    }
                                    if let Some(er) = e_rho_up.as_ref() {
                                        parts.push((er.ptr(), of_c(br)));
                                    }
                                }
                            }
                            eng.lincomb_into(&parts, n, pp).named("p")?;
                            eng.affine_into(of_c(gam_ls[rep]), neg1, Some(&dcodes[inst]), ZERO, None, n, qp).named("q")
                        }
                        Tree::YTab { ty, rep } => {
                            let mut parts: Vec<(*const u64, E3)> = st
                                .family(ty)
                                .into_iter()
                                .flat_map(|i| [(ys[i].0.ptr(), of_c(beta[2 * i])), (ys[i].1.ptr(), of_c(beta[2 * i + 1]))])
                                .collect();
                            if ty == zkml_verifier::fasr_next::TYPE_BF16 {
                                if let (Some(br), Some((_, _, _, y_rho_tab, _))) = (beta_rho, sink_ctx.as_ref()) {
                                    parts.push((y_rho_tab.ptr(), of_c(br)));
                                }
                            }
                            eng.lincomb_into(&parts, n, pp).named("p")?;
                            eng.affine_into(of_c(gam_ls[rep]), neg1, None, ZERO, None, n, qp).named("q")
                        }
                        Tree::RangeTab { rep } => {
                            if range_up.is_none() {
                                let te = tab_entries.get();
                                let dm = if dev_mr.is_some_and(|(_, l)| l == n) { None } else { Some(up_mr(mr, n)?) };
                                range_up = Some((
                                    dm,
                                    up(&te.iter().map(|e| e.0).collect::<Vec<_>>())?,
                                    up(&te.iter().map(|e| u64::from(e.1)).collect::<Vec<_>>())?,
                                ));
                            }
                            let (dm, tv, tb) = range_up.as_ref().ok_or("range tables missing")?;
                            match (dev_mr.filter(|&(_, l)| l == n), dm) {
                                (Some((p, _)), _) => eng.lift_ptr_into(p, n, pp).named("p")?,
                                (None, Some(b)) => eng.lift_into(b, n, pp).named("p")?,
                                (None, None) => return Err("range table m missing".to_string()),
                            }
                            let s2 = of_c(-mu[rep]);
                            eng.affine_into(of_c(gam_r[rep]), neg1, Some(tv), s2, Some(tb), n, qp).named("q")
                        }
                        Tree::ExpWit { head, block, hi, rep } => {
                            let x = xe.as_ref().named("exp epilogue")?;
                            x.wit_tree_into(eng, head, block, hi, gam_ls[rep], n, pp, qp)
                        }
                        Tree::ExpTab { hi, rep } => {
                            let x = xe.as_ref().named("exp epilogue")?;
                            x.tab_tree_into(eng, hi, gam_ls[rep], n, pp, qp)
                        }
                        _ => Err("ak3 layer: unexpected epilogue tree".to_string()),
                    }
                };
                // E1 streamed FT (only when on): the same trees as `fill`, as virtual
                // leaf sources (YTab p and the range multiplicities materialized once).
                let r_ft = crate::nvtx::range("ak3.fin.epi.ft");
                let (pr, z) = if crate::gpu1to1::e1_ft::mode()? == 0 && !v4 {
                    let (p, z) = dev_ft_by(eng, nt, d, &mut fill, None, ch)?;
                    (Some(p), z)
                } else {
                    use crate::gpu1to1::e1_ft::{Leaf, dev_ft_e1, fallback_line, fit_point};
                    let need_rt = trees.iter().any(|t| matches!(t, Tree::RangeTab { .. }));
                    let dm_e1 = if need_rt && !dev_mr.is_some_and(|(_, l)| l == n) { Some(up_mr(mr, n)?) } else { None };
                    let dm_e1_ptr: Option<*const u64> = if need_rt {
                        dev_mr.filter(|&(_, l)| l == n).map(|(p, _)| p).or_else(|| dm_e1.as_ref().map(|b| b.ptr()))
                    } else {
                        None
                    };
                    let mut keep_t: Vec<Tab> = Vec::new();
                    for tr in trees.iter() {
                        if let Tree::YTab { ty, .. } = *tr {
                            let mut parts: Vec<(*const u64, E3)> = st
                                .family(ty)
                                .into_iter()
                                .map(|i| -> Res<_> {
                                    let y = chk_at(ys.as_slice(), i, "ys")?;
                                    let (b0, b1) = (*chk_at(beta.as_slice(), 2 * i, "beta")?, *chk_at(beta.as_slice(), 2 * i + 1, "beta")?);
                                    Ok([(y.0.ptr(), of_c(b0)), (y.1.ptr(), of_c(b1))])
                                })
                                .collect::<Res<Vec<_>>>()?
                                .into_iter()
                                .flatten()
                                .collect();
                            if ty == zkml_verifier::fasr_next::TYPE_BF16 {
                                if let (Some(br), Some((_, _, _, y_rho_tab, _))) = (beta_rho, sink_ctx.as_ref()) {
                                    parts.push((y_rho_tab.ptr(), of_c(br)));
                                }
                            }
                            let mut t = eng.tab_uninit(n).named("e1 Y p")?;
                            let o = t.buf.ptr_mut();
                            eng.lincomb_into(&parts, n, o).named("e1 Y p")?;
                            keep_t.push(t);
                        }
                    }
                    let leaves: Result<Vec<Leaf>, LeafErr> = {
                        let mut yk = keep_t.iter();
                        trees
                            .iter()
                            .map(|tr| match *tr {
                                Tree::CodeWit { inst, rep } => {
                                    let mut pts = vec![
                                        fit_point(*chk_at(beta.as_slice(), 2 * inst, "beta")?, chk_at(rhos.as_slice(), inst, "rhos")?, d)
                                            .ok_or("codewit_point_1_short")?,
                                        fit_point(
                                            *chk_at(beta.as_slice(), 2 * inst + 1, "beta")?,
                                            &chk_at(claims.as_slice(), inst, "claims")?.r_out,
                                            d,
                                        )
                                        .ok_or("codewit_point_2_short")?,
                                    ];
                                    if let (Some(br), Some((xi, _, rho_c, _, _))) = (beta_rho, sink_ctx.as_ref()) {
                                        if inst == *xi {
                                            pts.push(
                                                fit_point(br, rho_c, d)
                                                    .ok_or("codewit_sink_point_short")?,
                                            );
                                        }
                                    }
                                    Ok(Leaf::W {
                                        gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?),
                                        col: chk_at(dcodes.as_slice(), inst, "dcodes")?.ptr(),
                                        pts,
                                    })
                                }
                                Tree::YTab { rep, .. } => Ok(Leaf::Y {
                                    gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?),
                                    p: yk.next().ok_or("ytab_table_missing")?.ptr(),
                                }),
                                Tree::RangeTab { rep } => Ok(Leaf::T {
                                    gamma: of_c(*chk_at(gam_r.as_slice(), rep, "gam_r")?),
                                    mu: of_c(*chk_at(mu.as_slice(), rep, "mu")?),
                                    m: dm_e1_ptr.ok_or("rangetab_m_missing")?,
                                    rt,
                                    widths: widths.clone(),
                                }),
                                Tree::ExpWit { head, block, hi, rep } => {
                                    let x = xe.as_ref().ok_or("exp_epilogue_missing")?;
                                    let (w, bl, bh, dlo, dhi) = chk_at(x.wpt.as_slice(), head * x.per_head + block, "wpt")?;
                                    if w.len() != d {
                                        return Err("expwit_point_length_not_depth".into());
                                    }
                                    let (beta_w, idx) = if hi { (*bh, dhi) } else { (*bl, dlo) };
                                    let pt = fit_point(beta_w, w, d).ok_or("expwit_point_short")?;
                                    Ok(Leaf::W { gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?), col: idx.ptr(), pts: vec![pt] })
                                }
                                Tree::ExpTab { hi, rep } => {
                                    let x = xe.as_ref().ok_or("exp_epilogue_missing")?;
                                    let y = if hi { x.y_hi.as_ref() } else { x.y_lo.as_ref() }.ok_or("exptab_y_missing")?;
                                    Ok(Leaf::Y { gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?), p: y.ptr() })
                                }
                                _ => Err("tree_kind_without_leaf".into()),
                            })
                            .collect()
                    };
                    let out = match &leaves {
                        Ok(lv) if v4 => {
                            let (sp, zn) = crate::gpu1to1::e1_ft::dev_ft_e1_stacked(eng, nt, d, lv, None, ch)?;
                            stacks.push(crate::gpu1to1::e1_ft::stack_proof(sp)?);
                            (None, crate::gpu1to1::e1_ft::leaf_zeta(zn, d)?)
                        }
                        Ok(lv) => {
                            let (p, z) = dev_ft_e1(eng, nt, d, lv, &mut fill, None, ch)?;
                            (Some(p), z)
                        }
                        Err(LeafErr::Bad(e)) => return Err(e.clone()),
                        Err(LeafErr::Fall(why)) if v4 => {
                            return Err(format!("E1FT_STACK_REFUSED reason={why} nt={nt} depth={d}"));
                        }
                        Err(LeafErr::Fall(why)) => {
                            fallback_line(why, nt, d, "?");
                            let (p, z) = dev_ft_by(eng, nt, d, &mut fill, None, ch)?;
                            (Some(p), z)
                        }
                    };
                    drop(leaves);
                    drop(keep_t);
                    drop(dm_e1);
                    out
                };
                drop(r_ft);
                let _r_ym = crate::nvtx::range("ak3.fin.epi.mles");
                if let Some(pr) = pr {
                    epilogue.push(pr);
                }
                if trees.iter().any(|t| matches!(t, Tree::CodeWit { .. })) {
                    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(st.code_stack(d).len()));
                }
                if !is_v6 {
                    if let Some(ex) = &st.exp {
                        for _h in 0..st.exp_heads() {
                            for b in 0..ex.blocks().len() {
                                if ex.n_b(b) == d {
                                    let _: C = C::challenge(ch, SC_SLOT_POINT);
                                }
                            }
                        }
                    }
                }
                for (fi, &ty) in fams.iter().enumerate() {
                    if !trees.contains(&Tree::YTab { ty, rep: 0 }) {
                        continue;
                    }
                    let extra_y = if ty == zkml_verifier::fasr_next::TYPE_BF16 {
                        sink_ctx.as_ref().map(|(_, _, _, t, _)| t)
                    } else {
                        None
                    };
                    let sv = y_mles_with_extra(eng, &ys, &y_slots(ty), extra_y, &z)?;
                    absorb_ext(ch, SC_SLOT_VALS, &sv);
                    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(sv.len()));
                    y_vals_zeta[fi] = sv;
                }
                if !is_v6 {
                    if let Some(x) = xe.as_mut() {
                        x.open_ys_at_zeta(eng, st.exp.as_ref().named("exp")?, d, &z, ch)?;
                    }
                }
            }
            drop(r_epi);
            let _r_ip = crate::nvtx::range("ak3.fin.ip");
            let eps: Vec<C> = challenges(ch, LS_IP_BATCH, nc + 4);
            if !is_v6 {
                if let Some(x) = xe.as_mut() {
                    x.prove_tab_ip(eng, st.exp.as_ref().named("exp")?, ch)?;
                }
            }
            let mut ip = Vec::new();
            for &ty in &fams {
                let fam = st.family(ty);
                let m = 1usize << code_bits_of(ty);
                let mut sc = Sc::new_uninit(eng, 7 * fam.len(), m).named("sc")?;
                let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
                let mut f = Poly::k(C::zero());
                // Public code tables: cache device copies within this family loop (freed at
                // loop end) and canonical u64 columns across layers (0 secrets).
                let mut dev_tabs: std::collections::HashMap<IpTableKey, [ScrubBuf; 5]> =
                    std::collections::HashMap::new();
                for (j, &i) in fam.iter().enumerate() {
                    let inst = &st.casts[i];
                    let has_seg = inst.mlph.is_some() && !zkml_reduction::fasr_next::site::no_seg();
                    if let Some(key) = ip_table_key(st, i) {
                        if !dev_tabs.contains_key(&key) {
                            let host_cols = ip_table_canon_cached(st, i, key);
                            let mut bufs: Vec<ScrubBuf> = Vec::with_capacity(5);
                            for c in host_cols.iter() {
                                let d = eng
                                    .upload_ring_with(c.len(), |off, dst| {
                                        dst.copy_from_slice(&c[off..off + dst.len()]);
                                    })
                                    .named("upload")?;
                                bufs.push(d);
                            }
                            let Ok(arr) = <[ScrubBuf; 5]>::try_from(bufs) else {
                                return Err("ak3 ip: table column count".to_string());
                            };
                            dev_tabs.insert(key, arr);
                        }
                        let Some(bufs) = dev_tabs.get(&key) else {
                            return Err("ak3 ip: cached table missing".to_string());
                        };
                        for (k, d) in bufs.iter().enumerate() {
                            let s = sc.slot(7 * j + k);
                            eng.lift_into(d, m, s).named("table col")?;
                        }
                    } else {
                        let tb: &CodeTable = &inst.table;
                        let seg = opt_c_seg(inst);
                        let (c_sp, c_sn) = match &seg {
                            Some(sg) => (sg.clone(), vec![B::from(0u64); sg.len()]),
                            None => (tb.col_sp(), tb.col_sn()),
                        };
                        let tcols = [zkml_reduction::fasr_next::silu::x7_val_col(st, i), tb.col_lo(), tb.col_hi(), c_sp, c_sn];
                        for (k, c) in tcols.iter().enumerate() {
                            let d = eng.upload_canon_ring(c).named("upload")?;
                            let s = sc.slot(7 * j + k);
                            eng.lift_into(&d, m, s).named("table col")?;
                        }
                    }
                    sc.set(eng, 7 * j + 5, &ys[i].0).named("Y1")?;
                    sc.set(eng, 7 * j + 6, &ys[i].1).named("Y2")?;
                    let o = 7 * j;
                    let (val, lo, hi, sp, sn, y1, y2) =
                        (Poly::v(o), Poly::v(o + 1), Poly::v(o + 2), Poly::v(o + 3), Poly::v(o + 4), Poly::v(o + 5), Poly::v(o + 6));
                    let mut t = lo.mul(&y1).add(&hi.mul(&y1).scale(e1)).add(&val.mul(&y2).scale(e4));
                    if inst.sat() {
                        t = t.add(&sp.mul(&y1).scale(e2)).add(&sn.mul(&y1).scale(e3));
                    } else if has_seg {
                        t = t.add(&sp.mul(&y1).scale(e2));
                    }
                    f = f.add(&t.scale(eps[i]));
                }
                drop(dev_tabs);
                let (rounds, rho, finals) = {
                    #[cfg(all(feature = "skel", feature = "field_k3"))]
                    let p7_ty = if zkml_reduction::skel::x7_place::x7_place_live_now() {
                        zkml_reduction::skel::x7_place::p7_family_ty(st, ty, &fam)
                    } else {
                        None
                    };
                    #[cfg(not(all(feature = "skel", feature = "field_k3")))]
                    let p7_ty: Option<zkml_reduction::class_a_v6::CodeTy> = None;

                    #[cfg(all(feature = "skel", feature = "field_k3"))]
                    let live_ip_h = p7_ty.is_none()
                        && crate::skel::p13_route::form_live_now()
                        && fam.iter().any(|&i| st.casts[i].mlph.is_some());
                    #[cfg(not(all(feature = "skel", feature = "field_k3")))]
                    let live_ip_h = false;

                    if let Some(code_ty) = p7_ty {
                        #[cfg(all(feature = "skel", feature = "field_k3"))]
                        {
                            crate::gpu1to1::ak3_mreq::x7_ip_masked(eng, st, ty, code_ty, &fam, &claims, &eps, sc, &f, ch)?
                        }
                        #[cfg(not(all(feature = "skel", feature = "field_k3")))]
                        {
                            let _ = code_ty;
                            return Err("ak3_layer: x7_ip_masked requires skel+field_k3".into());
                        }
                    } else if live_ip_h {
                        #[cfg(all(feature = "skel", feature = "field_k3"))]
                        {
                            crate::gpu1to1::ak3_mreq::ip_masked(eng, st, ty, &fam, &claims, &eps, sc, &f, ch)?
                        }
                        #[cfg(not(all(feature = "skel", feature = "field_k3")))]
                        return Err("ak3_mreq: requires skel and field_k3".to_string());
                    } else {
                        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
                        let finals: Vec<C> = (0..fam.len()).flat_map(|j| [fin[7 * j + 5], fin[7 * j + 6]]).collect();
                        absorb_ext(ch, SC_FINALS, &finals);
                        (rounds, rho, finals)
                    }
                };
                // IP-FINALS F-a (exact 0xF6, masked X7 family): no Y slot value, absorb or slot point
                #[cfg(all(feature = "skel", feature = "field_k3"))]
                let fa = zkml_reduction::fasr_next::cast_exact::ipf_fa_live(st.stmt_version())
                    && zkml_reduction::skel::x7_place::x7_place_live_now()
                    && zkml_reduction::skel::x7_place::p7_family_ty(st, ty, &fam).is_some();
                #[cfg(not(all(feature = "skel", feature = "field_k3")))]
                let fa = false;
                let slot_vals = if fa {
                    Vec::new()
                } else {
                    let sv = y_mles(eng, &ys, &y_slots(ty), &rho)?;
                    absorb_ext(ch, SC_SLOT_VALS, &sv);
                    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(y_slots(ty).len()));
                    sv
                };
                ip.push(IpProof { rounds, finals, slot_vals });
            }
            {
                let cb = |v: usize| v * 8 * C::DEGREE;
                let nr = |r: &Vec<Vec<C>>| r.iter().map(|x| x.len()).sum::<usize>();
                for &k in &[0x02u8, 0x03, 0x04, 0x01, 0x06, 0x07, 0x05, 0x0A] {
                    let idx: Vec<usize> = (0..st.casts.len()).filter(|&i| st.casts[i].p.kind == k).collect();
                    let rv: usize = idx.iter().map(|&i| nr(&bodies[i].rounds)).sum();
                    let fv: usize = idx.iter().map(|&i| bodies[i].finals.len()).sum();
                    let iv = 2 * idx.len();
                    eprintln!("[CASTLEAK] layer {} kind {:#04x} inst {} body_round_vals {} body_finals {} ip_finals {} bytes {}", st.layer, k, idx.len(), rv, fv, iv, cb(rv + fv + iv));
                }
                for (fi, &ty) in fams.iter().enumerate() {
                    let (rv, sl, yz) = (nr(&ip[fi].rounds), ip[fi].slot_vals.len(), y_vals_zeta[fi].len());
                    eprintln!("[CASTLEAK] layer {} family {:#04x} ip_round_vals {} ip_slot_vals {} y_vals_zeta {} bytes {}", st.layer, ty, rv, sl, yz, cb(rv + sl + yz));
                }
                let ftv: usize = epilogue.iter().map(|b| 2 * b.roots.len() + b.layers.iter().map(|l| nr(&l.rounds) + 4 * l.children.len()).sum::<usize>()).sum();
                let stv: usize = stacks.iter().map(|s| 2 * s.roots.len() + s.unstack.len() + s.layers.iter().map(|l| nr(&l.rounds) + 4).sum::<usize>()).sum();
                eprintln!("[CASTLEAK] layer {} epilogue_ft_vals {} stack_vals {} bytes {}", st.layer, ftv, stv, cb(ftv + stv));
            }
            // Exact 0xF6 layer end (T8): DB closing form A1, then the X4/X5 + X7 tail.
            #[cfg(feature = "field_k3")]
            if v6 {
                use crate::gpu1to1::ak3_v6den as v6d;
                let fail = |what: &str| format!("{}: {what}", v6d::NAME_V6_LAYER_END);
                let ex = st.exp.as_ref().ok_or_else(|| fail("exp statement"))?;
                let x = xe.as_ref().ok_or_else(|| fail("exp epilogue"))?;
                let ds = den_state.as_ref().ok_or_else(|| fail("den state"))?;
                let masks = v6_exp_masks.as_ref().ok_or_else(|| fail("E3 masks"))?;
                let (heads, nb) = (st.exp_heads(), ex.blocks().len());
                let head_proofs = v6_eheads.into_iter().map(|p| p.ok_or_else(|| fail("E3 head proof"))).collect::<Res<Vec<_>>>()?;
                let thetas = v6_thetas.into_iter().map(|t| t.ok_or_else(|| fail("E3 thetas"))).collect::<Res<Vec<_>>>()?;
                let (mut z_lo, mut z_hi) = (Vec::with_capacity(heads), Vec::with_capacity(heads));
                for h in 0..heads {
                    let (mut lo, mut hi) = (Vec::with_capacity(nb), Vec::with_capacity(nb));
                    for b in 0..nb {
                        let w = x.wpt.get(h * nb + b).ok_or_else(|| fail("exp column"))?;
                        lo.push(&*w.3);
                        hi.push(&*w.4);
                    }
                    z_lo.push(lo);
                    z_hi.push(hi);
                }
                let inp = v6d::V6LayerEnd {
                    version: st.stmt_version(),
                    layer: st.layer,
                    ex,
                    heads,
                    main_root: v6_main_root.ok_or_else(|| fail("main root"))?,
                    slots: ds.slots().ok_or_else(|| fail("den slots"))?,
                    head_proofs,
                    thetas,
                    rhos: &erhos,
                    atom_masks_a: masks.iter().map(|m| m.atom_masks_dev.iter().map(|a| &a[3]).collect()).collect(),
                    z_lo,
                    z_hi,
                    y_root: x.p.y_lo_root,
                    y_lo: x.y_lo.as_ref().ok_or_else(|| fail("Y_lo"))?,
                    y_hi: x.y_hi.as_ref().ok_or_else(|| fail("Y_hi"))?,
                    beta: beta.get(2 * nc..2 * nc + 2 * nbt).ok_or_else(|| fail("LS_BATCH"))?,
                    gamma_ls: *gam_ls.first().ok_or_else(|| fail("LS_GAMMA"))?,
                };
                let wire = v6d::prove_v6_layer_end(eng, inp, v6_seed.ok_or_else(|| fail("seed"))?, ch)?;
                v6d::arm_v6_finish_wire(st.layer, wire);
                v6d::finish_v6_den_hook_heads(st.version, st.layer, Some(heads))?;
            }
            #[cfg(not(feature = "field_k3"))]
            let _ = (v6_eheads, v6_thetas, v6_main_root, v6_seed);
            let exp = xe
                .map(|mut x| -> Res<_> {
                    if !is_v6 {
                        x.open_hi_zero(eng, ch)?;
                    }
                    {
                        let (hn, bn) = (eheads.len(), eheads.first().map_or(0, |e| e.blocks.len()));
                        let sv: usize = eheads.iter().map(|e| e.split.len()).sum();
                        let rv: usize = eheads.iter().flat_map(|e| e.blocks.iter()).map(|b| b.rounds.iter().map(|r| r.len()).sum::<usize>()).sum();
                        let fv: usize = eheads.iter().flat_map(|e| e.blocks.iter()).map(|b| b.finals.len()).sum();
                        let p = &x.p;
                        let ev: usize = p.x0_rounds.iter().map(|r| r.len()).sum::<usize>() + 1 + p.y_lo_zeta.len() + p.y_hi_zeta.len()
                            + p.tab_rounds.iter().map(|r| r.len()).sum::<usize>() + 1 + p.y_lo_rho.len() + p.y_hi_zero.len();
                        let nb = (sv + rv + fv + ev) * 8 * C::DEGREE + 64;
                        eprintln!("[EXPLEAK] layer {} heads {} blocks {} split_vals {} round_vals {} finals {} epi_vals {} bytes {}", st.layer, hn, bn, sv, rv, fv, ev, nb);
                    }
                    Ok(ExpProof { heads: eheads, epi: x.p })
                })
                .transpose()?;
            // The witness uploads drop here, so their scrubs count in the word.
            drop(dlimbs);
            let err = eng.err_word().unwrap_or(crate::gpu1to1::ak3::E_NONCANON);
            Ok((LayerProof { prologue, casts: bodies, reqs, y_roots, epilogue, y_vals_zeta, ip, exp, stacks }, err))
        })();
        drop(v6_exp_masks);
        let freed = den_state.map_or(Ok(0), |mut ds| ds.free_layer_tables().named("finish_err free_den_tables"));
        match r.and_then(|pe| freed.map(|_| pe)) {
            Ok((p, err)) => Ok((p, err, eng_mut)),
            Err(e) => {
                let _ = eng_mut.scrub_scratch();
                Err(e)
            }
        }
    }
}

/// Key for caching public IP code-table columns across instances and layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct IpTableKey {
    q: zkml_verifier::fasr_next::CastQuantizer,
    kcap: Option<u32>,
    silu_gate: bool,
    b1: Option<(u32, u32)>,
    no_seg: bool,
}

fn ip_table_key(st: &LayerStmt, i: usize) -> Option<IpTableKey> {
    let inst = st.casts.get(i)?;
    if inst.mlph.is_some() && inst.b1.is_none() {
        return None;
    }
    Some(IpTableKey {
        q: inst.table.q,
        kcap: inst.table.kcap,
        silu_gate: zkml_reduction::fasr_next::silu::is_silu_gate(st, i),
        b1: inst.b1.map(|b| (b.f_lo, b.f)),
        no_seg: zkml_reduction::fasr_next::site::no_seg(),
    })
}

/// Canonical Goldilocks u64 of a signed i64 (|x| < P).
#[inline]
fn i64_to_gl_canon(x: i64) -> u64 {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    if x >= 0 { x as u64 } else { P.wrapping_sub(x.unsigned_abs()) }
}

/// Public canonical u64 columns `[val, lo, hi, sp, sn]` for IP sumcheck, cached across layers.
fn ip_table_canon_cached(
    st: &LayerStmt,
    i: usize,
    key: IpTableKey,
) -> std::sync::Arc<[Vec<u64>; 5]> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<IpTableKey, Arc<[Vec<u64>; 5]>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return hit;
    }
    let inst = &st.casts[i];
    let tb: &CodeTable = &inst.table;
    let val: Vec<u64> = if key.silu_gate {
        zkml_reduction::fasr_next::silu::silu_code_table().into_iter().map(canon).collect()
    } else {
        tb.rows.iter().map(|r| i64_to_gl_canon(r.val)).collect()
    };
    let lo: Vec<u64> = tb.rows.iter().map(|r| i64_to_gl_canon(r.lo)).collect();
    let hi: Vec<u64> = tb.rows.iter().map(|r| i64_to_gl_canon(r.hi)).collect();
    let (sp, sn) = if let Some(sg) = opt_c_seg(inst) {
        let len = sg.len();
        (sg.into_iter().map(canon).collect(), vec![0u64; len])
    } else {
        (
            tb.rows.iter().map(|r| u64::from(r.sp)).collect(),
            tb.rows.iter().map(|r| u64::from(r.sn)).collect(),
        )
    };
    let entry = Arc::new([val, lo, hi, sp, sn]);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(key).or_insert_with(|| entry.clone()).clone()
}

/// Option (c) at `mlp.h` (spec 10.18 (c8)): `SEG` takes the SP place (weight
/// `eps''`) and SN is zero. `None` for any other instance.
fn opt_c_seg(inst: &CastInst) -> Option<Vec<B>> {
    inst.mlph.as_ref().filter(|_| !zkml_reduction::fasr_next::site::no_seg())?;
    if let Some(bf) = inst.b1 {
        // Form B1: POW[r] = 2^(F_lo + (r >> 8)) in the SP place.
        let rows = 1usize << zkml_verifier::fasr_next::MLPH_TABLE_BITS;
        let hi_count = rows >> 8;
        let pows: Vec<B> = (0..hi_count).map(|hi| B::from(2u64).pow_u64((bf.f_lo as usize + hi) as u64)).collect();
        return Some((0..rows).map(|r| pows[r >> 8]).collect());
    }
    Some(zkml_reduction::fasr_next::mlph::MlpH::seg_col())
}

/// The k = 3 device prover of a layer slice, units in table order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_dev<C: ChallengeField, F: FsChain>(
    eng: &mut Eng,
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> Res<LayerProof<C>> {
    let (p, err) = prove_layer_dev_err(eng, st, ph, wits, rws, ew, claims, req_claims, exp_claims, cheat, ch)?;
    if err != 0 {
        return Err(format!("ak3 layer: device error word {err:#x}"));
    }
    Ok(p)
}

/// As [`prove_layer_dev`]; returns the batch error word, not asserting 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_dev_err<C: ChallengeField, F: FsChain>(
    eng: &mut Eng,
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> Res<(LayerProof<C>, u32)> {
    let mut lp = LayerPDev::begin(eng, st, ph, wits, rws, ew, cheat, ch)?.with_host_index_reduce();
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], ch)?;
            }
            Unit::Req(h) => {
                lp.req(h, &req_claims[h], ch)?;
            }
            Unit::Exp(h) => {
                lp.exp_head(h, &exp_claims[h], ch, &mut |_, _, _| {})?;
            }
        }
    }
    let (p, err, _) = lp.finish_err(ch)?;
    Ok((p, err))
}
