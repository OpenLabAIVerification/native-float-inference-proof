use crate::gpu1to1::a1b_ffi;
use crate::gpu1to1::ak3::{DEG_MAX, E3, Eng, MAX_BLOCKS, Sc};
use crate::gpu1to1::ak3_ffi;
use crate::gpu1to1::ak3_layer::{Named, Poly, PowU64, Res, deg3, of_c, to_c};
use crate::gpu1to1::ak3_mem::Stream;
use crate::gpu1to1::ak3_msc::{MaskedLoop, SecSlice, TailProg, TailTables};
use zkml_reduction::fasr_next::field::{B, ChallengeField, eq_eval, interp_at};
use zkml_reduction::fasr_next::fs::{FsChain, absorb_ext, challenges};
use zkml_reduction::fasr_next::tags::*;

/// Output of one FULL-form masked `Sc` sum-check run on `ak3_msc.cu`.
#[derive(Clone, Debug)]
pub(crate) struct MaskedScFullOut<C: ChallengeField> {
    pub(crate) rounds: Vec<Vec<C>>,
    pub(crate) rho: Vec<C>,
    pub(crate) fin: Vec<C>,
    pub(crate) mu_t: C,
    pub(crate) eps: C,
    pub(crate) v: C,
    pub(crate) phi: C,
}

/// Test-only thread-local hook observing `HostSecretE3` drop scrub state (safe under `--test-threads=12`).
#[cfg(test)]
mod host_scrub_hook {
    use std::cell::RefCell;

    #[derive(Default)]
    struct State {
        on: bool,
        skip: bool,
        log: Vec<(&'static str, bool)>,
    }

    thread_local! {
        static ST: RefCell<State> = RefCell::new(State::default());
    }

    pub(super) fn start(skip_scrub: bool) {
        ST.with(|s| {
            let mut s = s.borrow_mut();
            s.on = true;
            s.skip = skip_scrub;
            s.log.clear();
        });
    }

    pub(super) fn stop() -> Vec<(&'static str, bool)> {
        ST.with(|s| {
            let mut s = s.borrow_mut();
            s.on = false;
            s.skip = false;
            std::mem::take(&mut s.log)
        })
    }

    pub(super) fn skip_now() -> bool {
        ST.with(|s| {
            let s = s.borrow();
            s.on && s.skip
        })
    }

    pub(super) fn record(tag: &'static str, nonzero: bool) {
        ST.with(|s| {
            let mut s = s.borrow_mut();
            if s.on {
                s.log.push((tag, nonzero));
            }
        });
    }
}

#[cfg(not(test))]
mod host_scrub_hook {
    #[inline(always)]
    pub(super) fn skip_now() -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn record(_tag: &'static str, _nonzero: bool) {}
}

/// RAII guard for a host Secret `ChallengeField` value: volatile-zeroed on every return and unwind.
#[cfg(feature = "skel")]
struct SecretFieldGuard<C: ChallengeField>(C);

#[cfg(feature = "skel")]
impl<C: ChallengeField> SecretFieldGuard<C> {
    fn new(v: C) -> Self {
        Self(v)
    }

    fn as_ref(&self) -> &C {
        &self.0
    }
}

#[cfg(feature = "skel")]
impl<C: ChallengeField> Drop for SecretFieldGuard<C> {
    fn drop(&mut self) {
        // SAFETY: `&mut self.0` is valid, aligned, and owned by `self`.
        unsafe { std::ptr::write_volatile(&mut self.0, C::zero()) };
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host Secret `GF(p^3)` triple volatile-zeroed on drop (normal return, error, and unwind).
pub(crate) struct HostSecretE3 {
    words: E3,
    tag: &'static str,
}

impl HostSecretE3 {
    pub(crate) fn new(words: E3) -> Self {
        Self::new_tagged("e3", words)
    }

    pub(crate) fn new_tagged(tag: &'static str, words: E3) -> Self {
        Self { words, tag }
    }

    #[cfg(feature = "skel")]
    fn from_guard<C: ChallengeField>(tag: &'static str, guard: SecretFieldGuard<C>) -> Self {
        let words = of_c(*guard.as_ref());
        drop(guard);
        Self::new_tagged(tag, words)
    }

    #[cfg(feature = "skel")]
    pub(crate) fn is_zero(&self) -> bool {
        self.words == [0, 0, 0]
    }

    /// Multiply this host Secret `GF(p^3)` scalar by public `pub_coef`, holding every intermediate
    /// field value in an RAII [`SecretFieldGuard`] and returning the product in [`HostSecretE3`].
    #[cfg(feature = "skel")]
    pub(crate) fn scale_public_tagged<C: ChallengeField>(&self, tag: &'static str, pub_coef: C) -> Res<Self> {
        let m = SecretFieldGuard::new(to_c::<C>(self.words)?);
        let o = SecretFieldGuard::new(pub_coef * *m.as_ref());
        Ok(Self::from_guard(tag, o))
    }

    pub(crate) fn upload_and_scrub(mut self, stream: Stream) -> Res<SecSlice> {
        let out = SecSlice::from_host(&self.words, stream).named("mreq secret upload")?;
        if !host_scrub_hook::skip_now() {
            self.scrub_now();
        }
        Ok(out)
    }

    pub(crate) fn scrub_now(&mut self) {
        for w in &mut self.words {
            // SAFETY: `w` is a valid, aligned `&mut u64` owned by `self`.
            unsafe { std::ptr::write_volatile(w, 0u64) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for HostSecretE3 {
    fn drop(&mut self) {
        if !host_scrub_hook::skip_now() {
            self.scrub_now();
        }
        host_scrub_hook::record(self.tag, self.words != [0, 0, 0]);
    }
}

/// Evaluate polynomial `f` at folded table values `fin` (pure public field arithmetic).
pub(crate) fn eval_poly<C: ChallengeField>(f: &Poly<C>, fin: &[C]) -> Res<C> {
    let mut acc = C::zero();
    for (mono, coef) in &f.0 {
        let mut prod = *coef;
        for &idx in mono {
            let v = *fin
                .get(idx as usize)
                .ok_or_else(|| format!("ak3_mreq: poly index {idx} out of range {}", fin.len()))?;
            prod *= v;
        }
        acc += prod;
    }
    Ok(acc)
}

/// Copy `words` device `u64` words from `src` into a fresh `Class::Secret` `SecSlice` (D2D only).
pub(crate) fn sec_slice_from_dev_ptr(src: *const u64, words: usize, stream: Stream) -> Res<SecSlice> {
    if src.is_null() || words == 0 {
        return Err("ak3_mreq: null or empty device mask pointer".to_string());
    }
    let mut dst = SecSlice::zeroed_on(words, stream).named("mreq effs d2d")?;
    // SAFETY: `src` and `dst` each hold `words` device u64 words on `stream`.
    let rc = unsafe { a1b_ffi::zkml_1to1_a1b_d2d(dst.as_mut_ptr(), src, words, stream.raw()) };
    if rc != 0 {
        return Err(format!("ak3_mreq: d2d copy failed rc={rc}"));
    }
    Ok(dst)
}

/// Run `n = log2(sc.len)` FULL-form masked sum-check rounds of degree `d` (`2` or `3`) on
/// unchanged `s2ak3_e3.cu` (`sc_round_plan`) + `ak3_msc.cu` (`MaskedLoop`: `K-SUM` + `K-ASM`).
///
/// Zero plain-round words cross to the host: `partials_sec` and `g_sec` are `Class::Secret`,
/// `K-ASM` zeroes `g_sec` in place each round, and every secret buffer is explicitly scrubbed
/// before return (and on drop/error/unwind via `SecSlice::drop`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_sc_full_rounds<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    f: &Poly<C>,
    d: usize,
    degs: &[usize],
    effs_sec: SecSlice,
    o_sec: SecSlice,
    ch: &mut F,
) -> Res<MaskedScFullOut<C>> {
    let (core, sc) = masked_sc_full_core(eng, sc, f, d, degs, effs_sec, o_sec, ch)?;
    let fin: Vec<C> = sc.finals(eng).named("mreq finals")?.into_iter().map(to_c).collect::<Res<_>>()?;
    let phi = eval_poly(f, &fin)?;
    let MaskedScFullCore { rounds, rho, mu_t, eps, v } = core;
    Ok(MaskedScFullOut { rounds, rho, fin, mu_t, eps, v, phi })
}

/// The public part of a FULL masked run that sends no `SC_FINALS`.
pub(crate) struct MaskedScFullCore<C> {
    pub rounds: Vec<Vec<C>>,
    pub rho: Vec<C>,
    pub mu_t: C,
    pub eps: C,
    pub v: C,
}

/// [`masked_sc_full_rounds`] without the `sc.finals` download: the folded `Sc` comes back
/// unread (`Class::Secret`, scrubbed on drop).
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_sc_full_core<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    f: &Poly<C>,
    d: usize,
    degs: &[usize],
    effs_sec: SecSlice,
    o_sec: SecSlice,
    ch: &mut F,
) -> Res<(MaskedScFullCore<C>, Sc)> {
    masked_sc_full_core_with(eng, sc, f, d, degs, effs_sec, o_sec, None, ch)
}

/// The F-1 raised tail of a `wo` unit at exact `0xF6` on `Sc` slots `[eq_tau, eq_out, sg, mlo, mhi]`:
/// the last 2 rounds sum `g(sg + X(1-X) m_sg, m + X(1-X)(m_lo + 2^rt m_hi))` on `TailTables`.
pub(crate) struct WoTail<C> {
    pub(crate) nu: C,
    pub(crate) eps_req: C,
    pub(crate) two_rt: C,
    /// `[m_sg, m_lo, m_hi]`, 1 ext3 each, `Class::Secret`.
    pub(crate) masks: [SecSlice; 3],
}

/// Tail table slots: the 5 `Sc` slots, then the broadcast masks, `m_sg^2` and `X`, `1 - X`.
const WT_MSG: u16 = 5;
const WT_MSQ: u16 = 6;
const WT_MLO: u16 = 7;
const WT_MHI: u16 = 8;
const WT_SX: u16 = 9;
const WT_S1X: u16 = 10;
const WT_SLOTS: usize = 11;

impl<C: ChallengeField> WoTail<C> {
    /// `nu eq_tau sg (sg - 1) + eps_req eq_out (1 - 2 sg)(mlo + 2^rt mhi)` on 5 public values.
    fn summand(&self, x: &[C; 5]) -> C {
        let [et, eo, sg, lo, hi] = *x;
        self.nu * et * sg * (sg - C::one()) + self.eps_req * eo * (C::one() - sg - sg) * (lo + self.two_rt * hi)
    }

    /// Round `n - 2`: `sg' = sg + X(1-X) m_sg`; `m'` is `m` as `X_(n-1)` is 0 or 1 (degree 5).
    fn prog_sg(&self) -> Res<TailProg> {
        let (nu, e, tw) = (self.nu, self.eps_req, self.two_rt);
        let two = C::one() + C::one();
        let (msg, sx, s1x, msq) = (WT_MSG, WT_SX, WT_S1X, WT_MSQ);
        let monos: Vec<(C, Vec<u16>)> = vec![
            (nu, vec![0, 2, 2]),
            (two * nu, vec![0, 2, msg, sx, s1x]),
            (nu, vec![0, msq, sx, s1x, sx, s1x]),
            (-nu, vec![0, 2]),
            (-nu, vec![0, msg, sx, s1x]),
            (e, vec![1, 3]),
            (e * tw, vec![1, 4]),
            (-two * e, vec![1, 2, 3]),
            (-two * e * tw, vec![1, 2, 4]),
            (-two * e, vec![1, msg, sx, s1x, 3]),
            (-two * e * tw, vec![1, msg, sx, s1x, 4]),
        ];
        wt_prog(&monos)
    }

    /// Round `n - 1` after `r_(n-2)`: `sg' = sg + k2 m_sg`, `m' = m + X(1-X)(m_lo + 2^rt m_hi)` (degree 4).
    fn prog_m(&self, k2: C) -> Res<TailProg> {
        let (nu, e, tw) = (self.nu, self.eps_req, self.two_rt);
        let two = C::one() + C::one();
        let mut monos: Vec<(C, Vec<u16>)> = vec![
            (nu, vec![0, 2, 2]),
            (two * nu * k2, vec![0, 2, WT_MSG]),
            (nu * k2 * k2, vec![0, WT_MSQ]),
            (-nu, vec![0, 2]),
            (-nu * k2, vec![0, WT_MSG]),
        ];
        let a: [(C, Vec<u16>); 3] = [(C::one(), vec![]), (-two, vec![2]), (-two * k2, vec![WT_MSG])];
        let b: [(C, Vec<u16>); 4] =
            [(C::one(), vec![3]), (tw, vec![4]), (C::one(), vec![WT_MLO, WT_SX, WT_S1X]), (tw, vec![WT_MHI, WT_SX, WT_S1X])];
        for (ca, ia) in &a {
            for (cb, ib) in &b {
                let mut ix = vec![1u16];
                ix.extend_from_slice(ia);
                ix.extend_from_slice(ib);
                monos.push((e * *ca * *cb, ix));
            }
        }
        wt_prog(&monos)
    }
}

fn wt_prog<C: ChallengeField>(monos: &[(C, Vec<u16>)]) -> Res<TailProg> {
    let m: Vec<(E3, Vec<u16>)> = monos.iter().map(|(c, ix)| (of_c(*c), ix.clone())).collect();
    TailProg::new(WT_SLOTS, &m).named("wo tail program")
}

/// Public `X` and `1 - X` tables of the current tail length in slots `WT_SX`, `WT_S1X`.
fn wt_load_x(tt: &mut TailTables, stream: Stream) -> Res<()> {
    let len = tt.len();
    let (mut sx, mut s1x) = (vec![0u64; 3 * len], vec![0u64; 3 * len]);
    for p in 0..len {
        if p & 1 == 1 { sx[3 * p] = 1 } else { s1x[3 * p] = 1 }
    }
    let sx = SecSlice::from_host(&sx, stream).named("wo tail X upload")?;
    let s1x = SecSlice::from_host(&s1x, stream).named("wo tail 1-X upload")?;
    tt.load_slot_dev(WT_SX as usize, &sx).named("wo tail X load")?;
    tt.load_slot_dev(WT_S1X as usize, &s1x).named("wo tail 1-X load")
}

fn wt_square(m: &SecSlice, stream: Stream) -> Res<SecSlice> {
    let mut tt = TailTables::new(1, 2, stream).named("wo tail square tables")?;
    tt.bcast_slot(0, m).named("wo tail square bcast")?;
    let prog = TailProg::new(1, &[([1, 0, 0], vec![0, 0])]).named("wo tail square program")?;
    let mut out = SecSlice::zeroed_on(9, stream).named("wo tail square out")?;
    tt.eval(&prog, 2, &mut out).named("wo tail square eval")?;
    tt.finish().named("wo tail square finish")?;
    let sq = sec_slice_from_dev_ptr(out.as_ptr(), 3, stream)?;
    out.scrub_now().named("wo tail square scrub")?;
    Ok(sq)
}

/// Rounds `n - 2` and `n - 1` of a raised `wo` unit: `sc` holds 4 entries per slot. Returns the 2
/// masked messages, their challenges and `v = h_(n-1)(r_(n-1))`.
fn wo_tail_rounds<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: &Sc,
    t: &WoTail<C>,
    mloop: &mut MaskedLoop,
    o_sec: &SecSlice,
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, C)> {
    let s = eng.stream();
    if sc.len != 4 || sc.ntab != 5 || t.masks.iter().any(|m| m.len() < 3) {
        return Err(format!("ak3_mreq: wo tail needs 5 Sc slots of 4 entries and 3 masks (got {} x {})", sc.ntab, sc.len));
    }
    let mut tt = TailTables::new(WT_SLOTS, 4, s).named("wo tail tables")?;
    for k in 0..5 {
        // SAFETY: slot `k` of `sc` holds `3 * 4` words, the length `load_slot_ptr` copies.
        unsafe { tt.load_slot_ptr(k, sc.slot_const(k)) }.named("wo tail slot load")?;
    }
    let [msg, mlo, mhi] = &t.masks;
    tt.bcast_slot(WT_MSG as usize, msg).named("wo tail m_sg")?;
    let mut msq = wt_square(msg, s)?;
    tt.bcast_slot(WT_MSQ as usize, &msq).named("wo tail m_sg^2")?;
    msq.scrub_now().named("wo tail m_sg^2 scrub")?;
    tt.bcast_slot(WT_MLO as usize, mlo).named("wo tail m_lo")?;
    tt.bcast_slot(WT_MHI as usize, mhi).named("wo tail m_hi")?;
    wt_load_x(&mut tt, s)?;
    let mut g = SecSlice::zeroed_on(3 * 7, s).named("wo tail g")?;
    let (mut hs, mut rs) = (Vec::with_capacity(2), Vec::with_capacity(2));
    tt.eval(&t.prog_sg()?, 6, &mut g).named("wo tail eval n-2")?;
    let h2: Vec<C> = mloop.round(&mut g, 5, Some(o_sec)).named("wo tail k_asm n-2")?.into_iter().map(to_c).collect::<Res<_>>()?;
    absorb_ext(ch, SC_ROUND, &h2);
    let r2 = C::challenge(ch, SC_CH);
    mloop.fold(of_c(r2)).named("wo tail k_sum fold n-2")?;
    tt.fold(of_c(r2)).named("wo tail fold n-2")?;
    wt_load_x(&mut tt, s)?;
    tt.eval(&t.prog_m(r2 * (C::one() - r2))?, 5, &mut g).named("wo tail eval n-1")?;
    let h1: Vec<C> = mloop.round(&mut g, 4, Some(o_sec)).named("wo tail k_asm n-1")?.into_iter().map(to_c).collect::<Res<_>>()?;
    absorb_ext(ch, SC_ROUND, &h1);
    let r1 = C::challenge(ch, SC_CH);
    let v = interp_at(&h1, r1).named("wo tail interp_at")?;
    mloop.fold(of_c(r1)).named("wo tail k_sum fold n-1")?;
    g.scrub_now().named("wo tail g scrub")?;
    tt.finish().named("wo tail finish")?;
    hs.extend([h2, h1]);
    rs.extend([r2, r1]);
    Ok((hs, rs, v))
}

/// [`masked_sc_full_core`] with an optional raised `wo` tail: rounds `0..n-2` run as ever, the last 2
/// on [`WoTail`] at the degrees `degs[n-2..]` (`[5, 4]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_sc_full_core_with<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    mut sc: Sc,
    f: &Poly<C>,
    d: usize,
    degs: &[usize],
    effs_sec: SecSlice,
    mut o_sec: SecSlice,
    tail: Option<&WoTail<C>>,
    ch: &mut F,
) -> Res<(MaskedScFullCore<C>, Sc)> {
    deg3::<C>()?;
    if d != 2 && d != 3 {
        return Err(format!("ak3_mreq: unsupported FULL plain degree {d} (expected 2 or 3)"));
    }
    if sc.len < 2 || !sc.len.is_power_of_two() {
        return Err(format!("ak3_mreq: invalid Sc len {}", sc.len));
    }
    let n = sc.len.trailing_zeros() as usize;
    let raised = zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units::wo_raised_degs(n).filter(|_| d == 3);
    let shape_ok = match tail {
        None => degs == vec![d; n].as_slice() || raised.as_deref() == Some(degs),
        Some(_) => raised.as_deref() == Some(degs),
    };
    if !shape_ok {
        return Err(format!("ak3_mreq: FULL degree table mismatch (want [{d}; {n}] or {raised:?}, got {degs:?})"));
    }
    if let Some(t) = tail {
        let x: [C; 5] = std::array::from_fn(|i| C::from_base(B::from(3 + 7 * i as u64)));
        if eval_poly(f, &x)? != t.summand(&x) {
            return Err("ak3_mreq: wo tail summand differs from the head program".to_string());
        }
    }
    if o_sec.len() < 3 {
        return Err("ak3_mreq: secret offset slice holds fewer than 3 words".to_string());
    }

    let st_obj = eng.stream();
    let prog_host = f.encode()?;
    let prog = eng.upload(&prog_host).named("mreq program upload")?;

    // Secret device scratch for `sc_round_plan`: `partials` (MAX_BLOCKS * (DEG_MAX + 1) ext3)
    // and `g_sec` (d + 1 ext3). Never downloaded to host; scrubbed on finish, error, and unwind.
    let mut partials_sec =
        SecSlice::zeroed_on(3 * MAX_BLOCKS * (DEG_MAX + 1), st_obj).named("mreq partials_sec")?;
    let mut g_sec = SecSlice::zeroed_on(3 * (d + 1), st_obj).named("mreq g_sec")?;

    let mut mloop = MaskedLoop::new(degs, effs_sec, st_obj).named("mreq mloop new")?;
    let mu_t_w = mloop.prep().named("mreq mloop prep")?;
    let mu_t = to_c(mu_t_w)?;
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    mloop.set_eps(of_c(eps)).named("mreq mloop set_eps")?;

    let mut rounds: Vec<Vec<C>> = Vec::with_capacity(n);
    let mut rho: Vec<C> = Vec::with_capacity(n);
    let mut v = C::zero();

    let n_head = if tail.is_some() { n - 2 } else { n };
    for j in 0..n_head {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            // SAFETY: `sc.base()` holds `3 * sc.ntab * sc.len` words, `partials_sec` holds
            // `3 * MAX_BLOCKS * (DEG_MAX + 1)` words, `g_sec` holds `3 * (d + 1)` words.
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc.base(),
                    sc.len as u64,
                    sc.ntab as u32,
                    prog.ptr(),
                    prog_host.as_ptr(),
                    f.0.len() as u32,
                    d as u32,
                    partials_sec.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    st_obj.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("ak3_mreq: sc_round_plan failed rc={rc} at round {j}"));
            }
        }
        // K-ASM adds `o * 2^-(j+1)`, combines with `eps` and mask `s_j`, zeros `g_sec` in place.
        let hj_w = mloop.round(&mut g_sec, d, Some(&o_sec)).named("mreq k_asm round")?;
        let hj: Vec<C> = hj_w.into_iter().map(to_c).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &hj);
        let r = C::challenge(ch, SC_CH);
        if j + 1 == n {
            v = interp_at(&hj, r).named("mreq interp_at last round")?;
        }
        mloop.fold(of_c(r)).named("mreq k_sum fold")?;
        sc.fold(eng, of_c(r)).named("mreq sc fold")?;
        rounds.push(hj);
        rho.push(r);
    }
    if let Some(t) = tail {
        let (hs, rs, v_tail) = wo_tail_rounds(eng, &sc, t, &mut mloop, &o_sec, ch)?;
        rounds.extend(hs);
        rho.extend(rs);
        v = v_tail;
    }

    // Explicit device scrubs of every secret buffer before downloading public `sc.finals`.
    mloop.finish().named("mreq mloop finish")?;
    g_sec.scrub_now().named("mreq g_sec scrub")?;
    partials_sec.scrub_now().named("mreq partials_sec scrub")?;
    o_sec.scrub_now().named("mreq o_sec scrub")?;

    Ok((MaskedScFullCore { rounds, rho, mu_t, eps, v }, sc))
}

/// Test-only switch to skip the `S0` `wait_main()` barrier before X7 masked reads (`K3-c` G1
/// stream-delay hazard planted no-wait control; production always runs `wait_main()`).
#[cfg(test)]
thread_local! {
    static X7_SKIP_S0_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only RAII guard skipping X7 `S0` `wait_main()` for the `K3-c` planted no-wait control.
#[cfg(test)]
pub struct X7SkipS0Guard {
    prev: bool,
}

#[cfg(test)]
impl Drop for X7SkipS0Guard {
    fn drop(&mut self) {
        X7_SKIP_S0_TEST.with(|c| c.set(self.prev));
    }
}

/// Skip `S0` `wait_main()` on the current thread until the returned guard drops (`K3-c` control).
#[cfg(test)]
pub fn x7_skip_s0_for_test() -> X7SkipS0Guard {
    let prev = X7_SKIP_S0_TEST.with(|c| c.replace(true));
    X7SkipS0Guard { prev }
}

fn x7_skip_s0_now() -> bool {
    #[cfg(test)]
    {
        X7_SKIP_S0_TEST.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Core `X2` device execution `S0..S8` for one Part 7 X7 DS unit on `Eng`'s compute stream:
/// - `S0`: `eng.stream().wait_main()` before any masked read (skipped ONLY by `K3-c` planted control);
/// - `S3..S4`: `seed.scal_pack_on(space, qs, &mut mp_sec, s)` -> `eng.lincomb_into(&parts, 1, o_sec)` -> explicit `mp_sec.scrub_now()`;
/// - `S5`: `seed.msc_masks_on(space, inst, 0, &mut effs_sec, s)`;
/// - `S6..S8`: `masked_sc_full_rounds` (deg-2 FULL form, scrubs `mloop`, `g_sec`, `partials_sec`, `o_sec`).
/// Zero host copies of Secret mask scalars or round masks (`mp/o/effs/g/partials` perform 0 B Secret D2H;
/// only the existing clear wire `sc.finals` download at `src/gpu1to1/ak3.rs:2421` runs per unit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn x7_prove_core_gpu<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    seed: &crate::c2p_gpu::GpuSeed,
    space: u32,
    inst: u32,
    k_p: usize,
    qs: &[u32],
    c_coeffs: &[E3],
    sc: Sc,
    f: &Poly<C>,
    ch: &mut F,
    finals: bool,
) -> Res<MaskedScFullOut<C>> {
    deg3::<C>()?;
    if qs.is_empty() || qs.len() != c_coeffs.len() {
        return Err(format!("ak3_mreq::x7: invalid member list qs={} coeffs={}", qs.len(), c_coeffs.len()));
    }
    if sc.len != (1usize << k_p) {
        return Err(format!("ak3_mreq::x7: Sc len {} != 2^{k_p}", sc.len));
    }
    let s = eng.stream();
    // S0: order non-blocking `Eng` compute stream after legacy stream 0 before reading device state.
    if !x7_skip_s0_now() {
        s.wait_main().named("x7 S0 wait_main")?;
    }
    // S3-S4: gather packed `Class::Secret` home scalars on `s` and linear-combine into `o_sec` (0 Secret D2H).
    let mut mp_sec = SecSlice::zeroed_on(3 * qs.len(), s).named("x7 mp_sec")?;
    seed.scal_pack_on(space, qs, &mut mp_sec, s).named("x7 scal_pack_on")?;
    let mut o_sec = SecSlice::zeroed_on(3, s).named("x7 o_sec")?;
    let parts: Vec<(*const u64, E3)> = (0..qs.len())
        .map(|idx| {
            // SAFETY: `mp_sec` holds `3 * qs.len()` `u64` words on `s`.
            let p = unsafe { mp_sec.as_ptr().add(3 * idx) };
            (p, c_coeffs[idx])
        })
        .collect();
    eng.lincomb_into(&parts, 1, o_sec.as_mut_ptr()).named("x7 lincomb_into")?;
    mp_sec.scrub_now().named("x7 mp_sec scrub")?;
    drop(mp_sec);

    // S5: derive `9 * k_p` `Class::Secret` round mask words directly on `s` (0 Secret D2H).
    let mut effs_sec = SecSlice::zeroed_on(9 * k_p, s).named("x7 effs_sec")?;
    seed.msc_masks_on(space, inst, 0, &mut effs_sec, s).named("x7 msc_masks_on")?;

    // S6-S8: FULL-form deg-2 masked sum-check (`ak3_msc.cu`); scrubs `effs_sec`, `o_sec`, `g_sec`, `partials_sec`.
    let degs = vec![2usize; k_p];
    if finals {
        return masked_sc_full_rounds(eng, sc, f, 2, &degs, effs_sec, o_sec, ch);
    }
    // IP-FINALS F-a: no finals download, no host phi; the folded Sc is scrubbed on drop
    let (core, _sc) = masked_sc_full_core(eng, sc, f, 2, &degs, effs_sec, o_sec, ch)?;
    let MaskedScFullCore { rounds, rho, mu_t, eps, v } = core;
    Ok(MaskedScFullOut { rounds, rho, fin: Vec::new(), mu_t, eps, v, phi: C::zero() })
}

/// Test-support entry exposing `x7_prove_core_gpu` for `K3-a` (`x7ds_ref` twin equality),
/// `K3-c` (G1 stream-delay hazard), and `K3-g` (`0` Secret D2H + scrub canary + Arm I).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn x7_prove_direct_gpu_for_test<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    seed: &crate::c2p_gpu::GpuSeed,
    space: u32,
    inst: u32,
    k_p: usize,
    qs: &[u32],
    c_coeffs: &[[u64; 3]],
    tables: &[Vec<C>],
    f_weights: &[C],
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>, C, C, C, C)> {
    x7_prove_direct_gpu_with_for_test(eng, seed, space, inst, k_p, qs, c_coeffs, tables, f_weights, ch, true)
}

/// As [`x7_prove_direct_gpu_for_test`], with the `finals` switch (false: the IP-FINALS F-a path at 0xF6).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn x7_prove_direct_gpu_with_for_test<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    seed: &crate::c2p_gpu::GpuSeed,
    space: u32,
    inst: u32,
    k_p: usize,
    qs: &[u32],
    c_coeffs: &[[u64; 3]],
    tables: &[Vec<C>],
    f_weights: &[C],
    ch: &mut F,
    finals: bool,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>, C, C, C, C)> {
    let n_elem = 1usize << k_p;
    if tables.len() != 2 * f_weights.len() || tables.is_empty() {
        return Err("x7_prove_direct_gpu_for_test: tables must be 2 * n_pairs (val_i, y_i)".into());
    }
    let mut sc = Sc::new(eng, tables.len(), n_elem).named("x7 test Sc")?;
    let mut f = Poly(Vec::new());
    for (j, tab) in tables.iter().enumerate() {
        if tab.len() != n_elem {
            return Err(format!("x7_prove_direct_gpu_for_test: table {j} len {} != {n_elem}", tab.len()));
        }
        let words: Vec<E3> = tab.iter().map(|&c| of_c(c)).collect();
        let t = eng.upload_tab(&words).named("x7 test table upload")?;
        sc.set(eng, j, &t).named("x7 test sc set")?;
    }
    for (p, &w) in f_weights.iter().enumerate() {
        let term = Poly::v(2 * p).mul(&Poly::v(2 * p + 1)).scale(w);
        f = f.add(&term);
    }
    let out = x7_prove_core_gpu(eng, seed, space, inst, k_p, qs, c_coeffs, sc, &f, ch, finals)?;
    Ok((out.rounds, out.rho, out.fin, out.mu_t, out.eps, out.v, out.phi))
}

// ---------------------------------------------------------------------------
// Live skel-gated prover entries: MREQCAST (`wo`, unit `256+h`), CX-2 (`down`, unit `288`),
// and W4 Part 7 X7 DS (`x7_ds_fp8` unit `289`, `x7_ds_bf16` unit `290`).
// ---------------------------------------------------------------------------

#[cfg(feature = "skel")]
mod live {
    use super::*;
    use crate::gpu_ntt::MaskEffs;
    use crate::resident::reduce::home_scalar_from;
    use crate::skel::{attempt, msc_route, p13_route};
    use zkml_reduction::fasr_next::cast_exact::{CastBodyProof, CastClaim, LayerStmt};
    use zkml_reduction::fasr_next::cast_table::code_bits_of;
    use zkml_reduction::fasr_next::requant::{self as rq, ReqInst};
    use zkml_reduction::goldilocks::Ext as E;
    use zkml_reduction::skel::mask_slot::layer_space;
    use zkml_reduction::skel::v4v::msc_ds;
    use zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units;

    fn to_ext<C: ChallengeField>(c: C) -> Res<E> {
        if E::DEGREE != 3 {
            return Err(format!("ak3_mreq: Ext degree {} != 3 (build with field_k3)", E::DEGREE));
        }
        to_c::<E>(of_c(c))
    }

    fn from_ext<C: ChallengeField>(x: E) -> Res<C> {
        if E::DEGREE != 3 {
            return Err(format!("ak3_mreq: Ext degree {} != 3 (build with field_k3)", E::DEGREE));
        }
        to_c::<C>(of_c(x))
    }

    fn to_ext_vec<C: ChallengeField>(xs: &[C]) -> Res<Vec<E>> {
        xs.iter().map(|&c| to_ext(c)).collect()
    }

    /// Convert `MaskEffs` into a `Class::Secret` `SecSlice` (D2D copy for `Dev`, zero host copy).
    fn effs_to_sec_slice(effs: &MaskEffs, stream: Stream) -> Res<SecSlice> {
        match effs {
            MaskEffs::Dev { buf, .. } => {
                // `MaskEffs::Dev` is derived on legacy stream 0 (`c2p_gpu`); order non-blocking
                // `stream` after stream 0 before reading `buf` (zero host sync).
                stream.wait_main().named("mreq effs wait_main")?;
                sec_slice_from_dev_ptr(buf.ptr(), buf.words(), stream)
            }
            MaskEffs::Host(rounds) => {
                let mut words = Vec::with_capacity(rounds.iter().map(|r| 3 * r.len()).sum());
                for r in rounds {
                    for &c in r {
                        words.extend_from_slice(&of_c(c));
                    }
                }
                let out = SecSlice::from_host(&words, stream).named("mreq host effs upload")?;
                for w in &mut words {
                    // SAFETY: owned `Vec<u64>` element.
                    unsafe { std::ptr::write_volatile(w, 0u64) };
                }
                std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                Ok(out)
            }
        }
    }

    /// Build `o_sec = beta * kappa * m_q` on GPU (`Class::Secret`), holding BOTH `m_q` and `o`
    /// in RAII [`HostSecretE3`] wrappers volatile-scrubbed on every return, error, and unwind
    /// (zero unguarded `E` copy left on stack).
    pub(super) fn build_offset_sec<C: ChallengeField>(
        layer: u32,
        q: u32,
        beta: C,
        kappa: E,
        stream: Stream,
    ) -> Res<SecSlice> {
        if <E as ark_ff::Zero>::is_zero(&kappa) {
            return Err(format!("{}: layer {layer} q {q}", msc_ds::NAME_P13_KAPPA_RAISED));
        }
        // Validate & convert public `beta` BEFORE loading any Secret host scalar.
        let beta_e = to_ext(beta)?;
        let seed = attempt::seed()?;
        let mut words = Vec::new();
        let m_guard = SecretFieldGuard::new(home_scalar_from(seed, layer_space(layer), q, &mut words)?);
        let m_home = HostSecretE3::from_guard("m_home", m_guard);
        if m_home.is_zero() {
            return Err(format!("ak3_mreq: home scalar at layer {layer} q {q} is 0"));
        }
        let o_host = m_home.scale_public_tagged("o_val", beta_e * kappa)?;
        o_host.upload_and_scrub(stream)
    }

    /// Cross-check `phi` against the verifier's public `cast_exact::verify_req_body` formula when
    /// `ri.d` is populated (non-empty `D_b`).
    #[allow(clippy::too_many_arguments)]
    fn verify_req_phi_public<C: ChallengeField>(
        ri: &ReqInst,
        rt: u32,
        zr: &[C],
        tau: &[C],
        r_out: &[C],
        bt: &[C],
        rho: &[C],
        finals: &[C],
        phi: C,
    ) -> Res<()> {
        if ri.d.is_empty() {
            return Ok(());
        }
        let (sg, mlo, mhi, alo, blo, z) = (finals[0], finals[1], finals[2], finals[3], finals[4], finals[5]);
        let (d, dh) = ri.d_at(rho).named("mreq d_at")?;
        let gs = rq::req_legs(rt, sg, mlo, mhi, alo, blo, z, d, dh);
        let lin = bt[..rq::N_LEGS].iter().zip(&gs).fold(C::zero(), |acc, (dt, g)| acc + *dt * *g);
        let m = mlo + C::from_base(B::from(2u64).pow_u64(u64::from(rt))) * mhi;
        let want = eq_eval(zr, rho).named("eq zr")? * lin
            + bt[6] * eq_eval(tau, rho).named("eq tau")? * sg * (sg - C::one())
            + bt[7] * eq_eval(r_out, rho).named("eq r_out")? * (C::one() - sg - sg) * m;
        if phi != want {
            return Err("ak3_mreq::req_masked: phi mismatch against public requant formula".to_string());
        }
        Ok(())
    }

    /// `MREQCAST` (`wo`, head `h`, unit `256 + h`, `k_P = 18`, `d' = 3`, `O_l` `q = 420 + 2h`):
    /// live masked requant body dispatched from `ak3_layer::dev_req_body` when `form_live_now()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn req_masked<C: ChallengeField, F: FsChain>(
        eng: &Eng,
        st: &LayerStmt,
        h: usize,
        sc: Sc,
        f: &Poly<C>,
        bt: &[C],
        cl: &CastClaim<C>,
        zr: &[C],
        tau: &[C],
        ch: &mut F,
    ) -> Res<(CastBodyProof<C>, Vec<C>)> {
        deg3::<C>()?;
        if bt.len() < rq::N_LEGS + 2 {
            return Err(format!("ak3_mreq::req_masked: bt len {} < {}", bt.len(), rq::N_LEGS + 2));
        }
        let layer = st.layer as u32;
        let ri = st.reqs.get(h).named("req inst")?;
        let n = ri.n();
        // The reader's table: at 0xF6 the last 2 masks are raised, the plain rounds stay degree 3.
        let degs = full_units::round_degs(full_units::Kind::Wo(h), n);
        let kind = p13_route::UnitKind::Wo(h);
        let place = p13_route::unit_place(kind)?;

        let note = p13_route::take(layer, kind)?;
        let cl_y_ext = to_ext(cl.y)?;
        if note.value != cl_y_ext {
            return Err(format!(
                "ak3_mreq::req_masked: layer {layer} head {h} claim value differs from raised wo DS final"
            ));
        }

        // K4: beta = eps_RB * 2^out_frac (NEVER 2^num_frac).
        let two_out = C::from_base(B::from(2u64).pow_u64(u64::from(ri.p.out_frac)));
        let beta = bt[7] * two_out;
        let o_sec = build_offset_sec(layer, note.q, beta, note.kappa, eng.stream())?;

        let it = msc_route::port_next_at("req", layer, place, n, &degs)?;
        msc_route::register_port_unit(&it, &degs)?;
        let effs_sec = effs_to_sec_slice(&it.effs, eng.stream())?;

        let out = masked_sc_full_rounds(eng, sc, f, 3, &degs, effs_sec, o_sec, ch)?;
        let finals = out.fin[3..3 + rq::N_ATOMS].to_vec();
        verify_req_phi_public(ri, st.rt, zr, tau, &cl.r_out, bt, &out.rho, &finals, out.phi)?;

        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 3);

        msc_route::port_finish(
            &it,
            to_ext(out.eps)?,
            to_ext(out.mu_t)?,
            &to_ext_vec(&out.rho)?,
            &[],
            to_ext(out.v)?,
        )?;
        msc_route::port_phi_set(&it, to_ext(out.phi)?);
        p13_route::record_term(
            layer,
            p13_route::P13Term {
                place: it.place.inst as usize,
                q: note.q,
                kappa: note.kappa,
                w: to_ext(beta)?,
            },
        )?;
        p13_route::record_unit_mu_t(layer, it.place.inst, to_ext(out.mu_t)?);

        // Sanity check: confirm kappa converts cleanly to `C`.
        let _ = from_ext::<C>(note.kappa)?;
        Ok((CastBodyProof { rounds: out.rounds, finals }, out.rho))
    }

    /// The raised tail of head `h`: `nu = bt[6]`, `eps_req = bt[7]`, `2^rt`, and the 3 F-1 masks
    /// `m(layer, rs_groups)` the hats read, each in a `Class::Secret` slice.
    fn wo_tail_of<C: ChallengeField>(st: &LayerStmt, h: usize, bt: &[C], stream: Stream) -> Res<WoTail<C>> {
        use crate::gpu1to1::t39b_masks::{home_scalar, Home};
        let layer = st.layer as u32;
        let plan = zkml_reduction::fasr_next::t39b_specs::layer_plan(st)?;
        let groups = plan
            .wo_finals
            .and_then(|w| w.head_groups(h))
            .ok_or_else(|| format!("ak3_mreq::req_t39b_wo: no F-1 groups layer {layer} head {h}"))?;
        let seed = attempt::seed()?;
        let mask = |q: u32| -> Res<SecSlice> {
            let m = home_scalar(seed, Home::Layer { l: layer, q })?;
            let host = HostSecretE3::new_tagged("m_wo_tail", of_c(m.get()));
            drop(m);
            if host.is_zero() {
                return Err(format!("ak3_mreq::req_t39b_wo: F-1 mask at layer {layer} q {q} is 0"));
            }
            host.upload_and_scrub(stream)
        };
        let masks = [mask(groups[0])?, mask(groups[1])?, mask(groups[2])?];
        let two_rt = C::from_base(B::from(2u64).pow_u64(u64::from(st.rt)));
        Ok(WoTail { nu: bt[6], eps_req: bt[7], two_rt, masks })
    }

    /// `0xF6` `wo` head `h` (unit `256 + h`): the masked FULL rounds of [`req_masked`] with no
    /// `SC_FINALS`, the last 2 on the F-1 raised summand at degrees `[5, 4]`. Returns the run and
    /// the port instance; `phi` comes after the F-1 hats.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn req_t39b_wo<C: ChallengeField, F: FsChain>(
        eng: &Eng,
        st: &LayerStmt,
        h: usize,
        sc: Sc,
        f: &Poly<C>,
        bt: &[C],
        cl: &CastClaim<C>,
        ch: &mut F,
    ) -> Res<(MaskedScFullCore<C>, u32)> {
        deg3::<C>()?;
        if !zkml_verifier::fasr_next::is_v6zk(st.version) {
            return Err(format!("ak3_mreq::req_t39b_wo: statement {:#x} is not 0xF6", st.version));
        }
        if bt.len() < rq::N_LEGS + 2 {
            return Err(format!("ak3_mreq::req_t39b_wo: bt len {} < {}", bt.len(), rq::N_LEGS + 2));
        }
        let layer = st.layer as u32;
        let ri = st.reqs.get(h).named("req inst")?;
        let n = ri.n();
        let degs = full_units::wo_raised_degs(n).ok_or_else(|| format!("ak3_mreq::req_t39b_wo: head {h} has {n} rounds"))?;
        let kind = p13_route::UnitKind::Wo(h);
        let place = p13_route::unit_place(kind)?;
        let note = p13_route::take(layer, kind)?;
        if note.value != to_ext(cl.y)? {
            return Err(format!("ak3_mreq::req_t39b_wo: layer {layer} head {h} claim differs from the raised wo DS final"));
        }
        let two_out = C::from_base(B::from(2u64).pow_u64(u64::from(ri.p.out_frac)));
        let beta = bt[7] * two_out;
        let o_sec = build_offset_sec(layer, note.q, beta, note.kappa, eng.stream())?;
        let it = msc_route::port_next_at("req", layer, place, n, &degs)?;
        msc_route::register_port_unit(&it, &degs)?;
        let effs_sec = effs_to_sec_slice(&it.effs, eng.stream())?;
        let mut tail = wo_tail_of(st, h, bt, eng.stream())?;
        let run = masked_sc_full_core_with(eng, sc, f, 3, &degs, effs_sec, o_sec, Some(&tail), ch);
        for m in &mut tail.masks {
            m.scrub_now().named("wo tail mask scrub")?;
        }
        let (out, sc) = run?;
        drop(sc);
        msc_route::port_finish(&it, to_ext(out.eps)?, to_ext(out.mu_t)?, &to_ext_vec(&out.rho)?, &[], to_ext(out.v)?)?;
        p13_route::record_term(
            layer,
            p13_route::P13Term { place: it.place.inst as usize, q: note.q, kappa: note.kappa, w: to_ext(beta)? },
        )?;
        p13_route::record_unit_mu_t(layer, it.place.inst, to_ext(out.mu_t)?);
        let _ = from_ext::<C>(note.kappa)?;
        Ok((out, it.place.inst))
    }

    /// Records the `0xF6` `wo` closing `phi` of port `inst` (the F-1 `phi_wo_hat`).
    pub(crate) fn wo_phi_set<C: ChallengeField>(layer: u32, inst: u32, phi: C) -> Res<()> {
        msc_route::port_phi_set_at(layer, inst, to_ext(phi)?);
        Ok(())
    }

    /// `CX-2` (`down`, unit `288`, `k_P = 16`, `d' = 2`, `O_l` `q = 417`):
    /// live masked IP DS of the `TYPE_BF16` cast family holding `mlp.h`, dispatched from
    /// `ak3_layer::LayerPDev::finish` when `form_live_now()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ip_masked<C: ChallengeField, F: FsChain>(
        eng: &Eng,
        st: &LayerStmt,
        ty: u8,
        fam: &[usize],
        claims: &[CastClaim<C>],
        eps: &[C],
        sc: Sc,
        f: &Poly<C>,
        ch: &mut F,
    ) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
        deg3::<C>()?;
        let nc = st.casts.len();
        if eps.len() < nc + 4 {
            return Err(format!("ak3_mreq::ip_masked: eps len {} < {}", eps.len(), nc + 4));
        }
        let m_bits = code_bits_of(ty);
        if m_bits != 16 || sc.len != (1usize << 16) {
            return Err(format!(
                "ak3_mreq::ip_masked: expected depth-16 family (code_bits=16, len=65536), got bits={m_bits} len={}",
                sc.len
            ));
        }
        let h_indices: Vec<usize> = fam.iter().copied().filter(|&i| st.casts[i].mlph.is_some()).collect();
        let i_h = match h_indices.as_slice() {
            [idx] => *idx,
            [] => return Err("ak3_mreq::ip_masked: called on family with no mlp.h cast".to_string()),
            _ => return Err(format!("ak3_mreq::ip_masked: multiple mlp.h casts in family: {h_indices:?}")),
        };
        if st.casts[i_h].silu.is_some() {
            return Err("ak3_mreq::ip_masked: mlp.h cast cannot carry silu flag".to_string());
        }

        let layer = st.layer as u32;
        let degs = vec![2usize; m_bits];
        let note = p13_route::take(layer, p13_route::UnitKind::Down)?;
        let y_h_ext = to_ext(claims[i_h].y)?;
        if note.value != y_h_ext {
            return Err(format!(
                "ak3_mreq::ip_masked: layer {layer} mlp.h claim value differs from raised down DS final"
            ));
        }

        // CX-2 offset weight: beta = eps[i_h] * e4 * 2^F (where F = st.casts[i_h].p.q.f).
        let e4 = eps[nc + 3];
        let two_f = C::from_base(B::from(1u64 << st.casts[i_h].p.q.f));
        let beta = eps[i_h] * e4 * two_f;
        let o_sec = build_offset_sec(layer, note.q, beta, note.kappa, eng.stream())?;

        let it = msc_route::port_next_at("ip_h", layer, p13_route::P13_IP_H_INST, m_bits, &degs)?;
        msc_route::register_port_unit(&it, &degs)?;
        let effs_sec = effs_to_sec_slice(&it.effs, eng.stream())?;

        let out = masked_sc_full_rounds(eng, sc, f, 2, &degs, effs_sec, o_sec, ch)?;
        let finals: Vec<C> = (0..fam.len()).flat_map(|j| [out.fin[7 * j + 5], out.fin[7 * j + 6]]).collect();
        absorb_ext(ch, SC_FINALS, &finals);

        msc_route::port_finish(
            &it,
            to_ext(out.eps)?,
            to_ext(out.mu_t)?,
            &to_ext_vec(&out.rho)?,
            &[],
            to_ext(out.v)?,
        )?;
        msc_route::port_phi_set(&it, to_ext(out.phi)?);
        p13_route::record_term(
            layer,
            p13_route::P13Term {
                place: it.place.inst as usize,
                q: note.q,
                kappa: note.kappa,
                w: to_ext(beta)?,
            },
        )?;
        p13_route::record_unit_mu_t(layer, it.place.inst, to_ext(out.mu_t)?);

        Ok((out.rounds, out.rho, finals))
    }

    /// W4 `X2`: live exact-`0xF6` GPU prover for Part 7 X7 DS (`x7_ds_fp8` unit `289`, `x7_ds_bf16`
    /// unit `290`, plus optional combined CX-2 `down` on `TYPE_BF16`).
    /// Runs `S0..S8` on `Eng`'s stream using `GpuSeed::scal_pack_on` + `Eng::lincomb_into` +
    /// `GpuSeed::msc_masks_on` + `masked_sc_full_rounds` (zero host Secret mask copies; 0 B Secret
    /// D2H from `mp/o/effs/g/partials`, pinned to the 2 clear `sc.finals` downloads at `ak3.rs:2421`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn x7_ip_masked<C: ChallengeField, F: FsChain>(
        eng: &Eng,
        st: &LayerStmt,
        ty: u8,
        code_ty: zkml_reduction::class_a_v6::CodeTy,
        fam: &[usize],
        claims: &[CastClaim<C>],
        eps: &[C],
        sc: Sc,
        f: &Poly<C>,
        ch: &mut F,
    ) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
        use ark_ff::Zero;
        use zkml_reduction::class_a_v6::CodeTy;
        use zkml_reduction::fasr_next::site::silu_keep_2f;
        use zkml_reduction::skel::x7_place;

        deg3::<C>()?;
        let nc = st.casts.len();
        if eps.len() < nc + 4 {
            return Err(format!("ak3_mreq::x7_ip_masked: eps len {} < {}", eps.len(), nc + 4));
        }
        let m_bits = code_bits_of(ty);
        let layer = st.layer as u32;
        let is_bf16 = code_ty == CodeTy::Bf16;

        // S1: look up X7 unit placement from `SCHED` (refuses if missing from SCHED or in 256..=288).
        let (space_x7, inst_x7, first_round, k_p) = msc_route::x7_unit_place(layer, is_bf16)?;
        if k_p != m_bits || sc.len != (1usize << k_p) {
            return Err(format!(
                "ak3_mreq::x7_ip_masked: layer {layer} {:?} k_p={k_p} vs code_bits={m_bits} sc.len={}",
                code_ty, sc.len
            ));
        }

        // S2: assemble `(q, beta * kappa)` in exact shared `PART7_KINDS` order (+ optional CX-2 `down`).
        let e4 = eps[nc + 3];
        let mut qs: Vec<u32> = Vec::new();
        let mut c_coeffs: Vec<E3> = Vec::new();
        let mut closing_offsets: Vec<(u32, E, E)> = Vec::new();

        let ih = fam.iter().copied().find(|&i| st.casts[i].mlph.is_some());
        let mut down_used = false;
        if let (CodeTy::Bf16, Some(i_h)) = (code_ty, ih) {
            if p13_route::form_live_now() {
                let note = p13_route::take(layer, p13_route::UnitKind::Down)?;
                let y_h_ext = to_ext(claims[i_h].y)?;
                if note.value != y_h_ext {
                    return Err(format!(
                        "ak3_mreq::x7_ip_masked: layer {layer} mlp.h claim differs from raised down DS final"
                    ));
                }
                let two_f = C::from_base(B::from(1u64 << st.casts[i_h].p.q.f));
                let beta_down = eps[i_h] * e4 * two_f;
                if beta_down.is_zero() {
                    return Err(format!("{}: layer {layer} down beta is zero", x7_place::NAME_X7_BETA_ZERO));
                }
                let beta_e = to_ext(beta_down)?;
                let c_down = beta_e * note.kappa;
                if c_down.is_zero() {
                    return Err(format!("{}: layer {layer} down beta*kappa is zero", x7_place::NAME_X7_BETA_ZERO));
                }
                qs.push(note.q);
                c_coeffs.push(of_c(c_down));
                closing_offsets.push((note.q, beta_e, note.kappa));
                down_used = true;
            }
        }

        let include_next_carry = is_bf16 && msc_route::has_x7_carry_note(layer);
        let members = x7_place::order_p7_members(st, fam, code_ty, include_next_carry)?;
        if members.is_empty() {
            return Err(format!("ak3_mreq::x7_ip_masked: layer {layer} {:?} has 0 Part 7 members", code_ty));
        }
        for mem in &members {
            let note = if mem.is_next_carry {
                msc_route::peek_x7_carry_note(layer).ok_or_else(|| {
                    format!("ak3_mreq::x7_ip_masked: layer {layer} missing next-layer x_batch carry note")
                })?
            } else {
                msc_route::peek_class_a_note(layer, mem.site, mem.unit_idx).ok_or_else(|| {
                    format!(
                        "ak3_mreq::x7_ip_masked: layer {layer} missing ClassANote ({}, {})",
                        mem.site, mem.unit_idx
                    )
                })?
            };
            if note.home.0 != space_x7 {
                return Err(format!(
                    "ak3_mreq::x7_ip_masked: layer {layer} member ({}, {}) home space {} != layer space {space_x7}",
                    mem.site, mem.unit_idx, note.home.0
                ));
            }
            let inst = &st.casts[mem.cast_idx];
            let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
            let drop_2f = inst.silu.is_some() && !silu_keep_2f();
            let beta = if drop_2f { eps[mem.cast_idx] * e4 } else { eps[mem.cast_idx] * e4 * two_f };
            if beta.is_zero() || note.kappa.is_zero() {
                return Err(format!(
                    "{}: layer {layer} member ({}, {}) has zero beta or kappa",
                    x7_place::NAME_X7_BETA_ZERO, mem.site, mem.unit_idx
                ));
            }
            let beta_e = to_ext(beta)?;
            let c_i = beta_e * note.kappa;
            qs.push(note.home.1);
            c_coeffs.push(of_c(c_i));
            closing_offsets.push((note.home.1, beta_e, note.kappa));
        }

        // Exact 0xF6 C6 (S4-01, S4-05): the masked `mlp.out` branch of the X3 split and, at the sink,
        // the head `x` hand are family casts outside the Part 7 members; their masks ride in the offset.
        if is_bf16 {
            use zkml_reduction::fasr_next::rld::C6ConsumerSite as Cs;
            use zkml_verifier::fasr_next::cast_kind as ck;
            for &i in fam {
                let inst = &st.casts[i];
                let site = match (inst.p.kind, inst.p.instance) {
                    (ck::MLP_OUT, 0) => Cs::X3SplitToMlpOutX7,
                    (ck::X3, 0) if layer == 15 => Cs::HeadXToL15X7,
                    _ => continue,
                };
                let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
                let drop_2f = inst.silu.is_some() && !silu_keep_2f();
                let beta = if drop_2f { eps[i] * e4 } else { eps[i] * e4 * two_f };
                let (y, beta_e) = (to_ext(claims[i].y)?, to_ext(beta)?);
                if let Some((q, c)) = crate::gpu1to1::t39b_c6_notes::c6_x7_read_offset(layer, site, y, beta_e)? {
                    qs.push(q);
                    c_coeffs.push(of_c(c));
                }
            }
        }

        // Exact 0xF6 T39b: the family's RLD `L`, `H` and B1 `POW` receivers ride in the offset.
        let t39b = zkml_verifier::fasr_next::is_v6zk(st.stmt_version());
        if t39b {
            if space_x7 != layer_space(layer) {
                return Err(format!(
                    "{}: layer {layer} X7 space {space_x7} is not the layer space",
                    zkml_reduction::fasr_next::t39b_specs::NAME_T39B_X7_RECV
                ));
            }
            let b1: Vec<bool> = st.casts.iter().map(|c| c.b1.is_some()).collect();
            let eps_e = to_ext_vec(&eps[..nc])?;
            let (e1, e2) = (to_ext(eps[nc])?, to_ext(eps[nc + 1])?);
            for (q, c) in crate::gpu1to1::t39b_c6_notes::x7_take_family(layer, is_bf16, fam, &b1, &eps_e, (e1, e2))? {
                qs.push(q);
                c_coeffs.push(of_c(c));
            }
        }

        // S0 + S3..S8 on GPU (`Eng`'s compute stream, zero Secret D2H, explicit SecSlice scrubs).
        let seed = attempt::seed()?;
        // IP-FINALS F-a (exact 0xF6): no Y final leaves the device or reaches the wire
        let fa = zkml_reduction::fasr_next::cast_exact::ipf_fa_live(st.stmt_version());
        let out = x7_prove_core_gpu(eng, seed, space_x7, inst_x7, k_p, &qs, &c_coeffs, sc, f, ch, !fa)?;
        let finals: Vec<C> = if fa {
            Vec::new()
        } else {
            let v: Vec<C> = (0..fam.len()).flat_map(|j| [out.fin[7 * j + 5], out.fin[7 * j + 6]]).collect();
            absorb_ext(ch, SC_FINALS, &v);
            v
        };

        // S7: record `mu_t` (for container 8 / wire) and X7 producer closing (for `O_l` `layer_lin_claims_formb`).
        let mu_t_e = to_ext(out.mu_t)?;
        x7_place::record_prover_x7_mu_t(layer, code_ty, mu_t_e);
        if down_used {
            p13_route::record_unit_mu_t(layer, p13_route::P13_IP_H_INST, mu_t_e);
            msc_route::note_x7_down(layer);
        }
        let eps_p = to_ext(out.eps)?;
        let mut value = if fa { to_ext(out.v)? } else { to_ext(out.v - out.eps * out.phi)? };
        let y_cols = if fa {
            let Some(yt) = zkml_reduction::fasr_next::cast_exact::ipf_y_terms(st, ty, fam, eps, &out.rho, out.eps) else {
                return Err(zkml_reduction::fasr_next::cast_exact::NAME_IPF_Y_TERMS.to_string());
            };
            yt.into_iter()
                .map(|t| -> Res<_> {
                    Ok(zkml_reduction::fasr_next::msc::LinTerm {
                        oracle: t.oracle,
                        offset: t.offset,
                        log_size: t.log_size,
                        point: to_ext_vec(&t.point)?,
                        coef: to_ext(t.coef)?,
                    })
                })
                .collect::<Res<Vec<_>>>()?
        } else {
            Vec::new()
        };
        if t39b {
            value -= crate::gpu1to1::t39b_c6_notes::x7_t39b_shift(layer, is_bf16, eps_p, k_p)?;
        }
        msc_route::record_x7_closing(msc_route::X7Closing {
            layer,
            ty: code_ty,
            inst: inst_x7,
            first_round,
            k_p,
            eps_p,
            point: to_ext_vec(&out.rho)?,
            value,
            offsets: closing_offsets,
            y_cols,
        });

        Ok((out.rounds, out.rho, finals))
    }
}

#[cfg(feature = "skel")]
pub(crate) use live::{ip_masked, req_masked, req_t39b_wo, wo_phi_set, x7_ip_masked};

// ---------------------------------------------------------------------------
// GPU Kill Test K0 + MREQCAST + CX-2 + L5 + D2H + Scrub + T-SC1 Test Suite
// ---------------------------------------------------------------------------
