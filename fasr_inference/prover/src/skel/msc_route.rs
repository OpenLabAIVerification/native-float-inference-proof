//! Statement version 4, private weights: the masked weight sum-checks of the port
//! (spec 11.6 (a), (d)). The route holds the per-proof schedule, derives each
//! instance's masks from the attempt's seed, and collects the closing linear
//! claims (for `O_end`) and the messages (`mu_t`, rounds, `c`) of every instance.

use ark_ff::One;
use std::cell::RefCell;
use zkml_reduction::resident::reduce::masked_port::classc_c1b as cc;
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, BLOCK_CELLS, MSC_SLOT_CELLS};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::skel::msc_prove::{schedule_ks, MaskedSc};

/// What 1 instance sends (spec 11.6 (d)): `mu_t`, the form (b) rounds, the activation final.
#[derive(Clone, Debug)]
pub struct Msg {
    pub inst: u32,
    pub mu_t: E,
    pub rounds: Vec<[E; 2]>,
    /// `s(3)` of the raised round of a [`finish_d`] instance as `(round, value)`: the wire carrier of that
    /// round is `[s0, s2, s3]`, so `rounds[j]` alone does not hold the whole message (WDS P2-2). `None` for
    /// [`finish`] (all rounds degree 2).
    pub s3: Option<(usize, E)>,
    pub c: E,
}

/// The masks and place of 1 instance.
pub struct Inst {
    pub inst: u32,
    pub first_round: u64,
    pub k: usize,
    pub effs: MaskEffs,
}

/// The mask form of a route instance: device-filled (`Dev`) with a cuda build.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub use crate::gpu_ntt::MaskEffs;

/// Without a device there are no masks (the route is built for its schedule only).
#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[derive(Default)]
pub struct MaskEffs;

struct St {
    layers: u32,
    ks: Vec<usize>,
    first: Vec<u64>,
    msc_base: u64,
    next: usize,
    lin: Vec<LinClaim<E>>,
    msgs: Vec<Msg>,
}

thread_local! {
    static ST: RefCell<Option<St>> = const { RefCell::new(None) };
    static LAST: RefCell<Vec<Msg>> = const { RefCell::new(Vec::new()) };
}

/// The messages of the last finished proof (for the proof writer).
pub fn last_messages() -> Vec<Msg> {
    LAST.with(|l| l.borrow().clone())
}

/// First round of each weight DS instance. Parts 3+12 live (`p312`): the Unembed DS (inst 0) runs
/// at `[round0 - k0, round0)` and the layer and embed instances (1..) shift to `[0, round0 - k0)`.
pub(crate) fn schedule_first(ks: &[usize], p312: bool) -> Vec<u64> {
    let mut first = vec![0u64; ks.len()];
    let mut at = 0u64;
    let order: Vec<usize> = if p312 && !ks.is_empty() { (1..ks.len()).chain([0]).collect() } else { (0..ks.len()).collect() };
    for i in order {
        first[i] = at;
        at += ks[i] as u64;
    }
    first
}

/// Start the route of 1 proof: the schedule of `layers` layers and the layout's MSC base.
pub fn begin(layers: u32, msc_base: u64) -> Result<(), String> {
    crate::gpu1to1::t39b_c6_notes::c6_begin_proof();
    let p312 = zkml_reduction::skel::v4v::head_p312_c1b::head_p312_masked_now();
    let ks = schedule_ks(layers);
    let first = schedule_first(&ks, p312);
    let at: u64 = ks.iter().map(|&k| k as u64).sum();
    if at * BLOCK_CELLS > MSC_SLOT_CELLS {
        return Err(format!("the MSC schedule of {layers} layers needs {at} rounds: over the MSC slot"));
    }
    // Z2-B: the head frame of this proof, and no head unit of an earlier attempt
    let geo = HeadGeo { base: msc_base, cells: MSC_SLOT_CELLS, round0: at };
    HEAD_GEO.with(|g| *g.borrow_mut() = Some(geo));
    PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
    port_phi_clear(HEAD_PORT_LAYER);
    HEAD_FRAME.with(|f| *f.borrow_mut() = None);
    HOMED.with(|h| h.borrow_mut().clear());
    GATHER_X0.with(|gx| *gx.borrow_mut() = None);
    let next = if p312 && !ks.is_empty() { 1 } else { 0 };
    ST.with(|s| *s.borrow_mut() = Some(St { layers, ks, first, msc_base, next, lin: Vec::new(), msgs: Vec::new() }));
    Ok(())
}

pub use crate::resident::embed_scatter_sound::NAME_P7_GATHER_TARGET;

/// P2-D privacy control refusal name (P6): zero `x0` home mask scalar refused at the prover.
pub const NAME_P7_X0_ZERO_MASK: &str = "p7 x0 zero mask";

/// Part 7 (`VfinalA`) unified key at explicit statement byte `stmt`: delegates directly to
/// `masked_port::p7_unified_at` so prover and verifier share one predicate.
pub fn p7_unified_at(stmt: u8) -> bool {
    zkml_reduction::resident::reduce::masked_port::p7_unified_at(stmt)
}

/// [`p7_unified_at`] at the active statement byte: delegates directly to
/// `masked_port::p7_unified` so prover and verifier share one predicate and byte source.
pub fn p7_unified() -> bool {
    zkml_reduction::resident::reduce::masked_port::p7_unified()
}

/// P2-D P6 privacy control: refuse a zero `x0` home mask scalar by name.
pub fn check_p7_x0_mask(m: E) -> Result<(), String> {
    if <E as ark_ff::Zero>::is_zero(&m) {
        return Err(format!("{NAME_P7_X0_ZERO_MASK}: x0 home mask scalar m is 0"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct GatherX0Pending {
    pt: Vec<E>,
    a: E,
    w_offset: u64,
}

thread_local! {
    static GATHER_X0: RefCell<Option<GatherX0Pending>> = const { RefCell::new(None) };
}

/// Register the layer-0 `x0` claim hand-off `(pt, a, w_offset)` before `masked_weight_ds` at the
/// Part 7 key (`design_p7_x7k8_final` 1.3). Setting twice before a take is refused by name.
pub fn set_gather_x0(pt: Vec<E>, a: E, w_offset: u64) -> Result<(), String> {
    GATHER_X0.with(|gx| {
        let mut g = gx.borrow_mut();
        if g.is_some() {
            return Err(format!("{NAME_P7_GATHER_TARGET}: set_gather_x0 called twice before a take"));
        }
        *g = Some(GatherX0Pending { pt, a, w_offset });
        Ok(())
    })
}

/// Clear a pending `GATHER_X0` hand-off (abort/unwind cleanup).
pub fn clear_gather_x0() {
    GATHER_X0.with(|gx| *gx.borrow_mut() = None);
}

/// P2-D P5 closing hook: at the Part 7 key, when `w_offset` is the `"embedding"` model slot,
/// take the pending `GATHER_X0` hand-off and append `T_x0 = {oracle 6, x0 slot, pt, -eps * 2^-k}`
/// with `claim.value += coef_x0 * a`, then canonicalize. Inert at `0x04`, `0xF4`, `0xF5` of record.
fn gather_x0_close(
    layers: u32,
    w_offset: u64,
    eps: E,
    nk: usize,
    mut claim: LinClaim<E>,
) -> Result<LinClaim<E>, String> {
    use ark_ff::{Field, Zero};
    use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
    if !p7_unified() {
        return Ok(claim);
    }
    let slots = zkml_reduction::skel::v4v::model_slots(layers);
    let is_embed = slots
        .iter()
        .find(|s| w_offset >= s.offset && w_offset - s.offset < (1u64 << s.log_size))
        .is_some_and(|s| s.name == "embedding" && w_offset == s.offset);
    if !is_embed {
        return Ok(claim);
    }
    let gx = GATHER_X0
        .with(|cell| cell.borrow_mut().take())
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: missing gather x0 hand-off for embedding closing"))?;
    if gx.w_offset != w_offset {
        return Err(format!("{NAME_P7_GATHER_TARGET}: gather x0 w_offset mismatch"));
    }
    if eps.is_zero() {
        return Err(format!("{NAME_P7_GATHER_TARGET}: eps is 0"));
    }
    let slog = gx
        .pt
        .len()
        .checked_sub(11)
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: x0 point len {} < 11", gx.pt.len()))?;
    let seq = 1u32
        .checked_shl(slog as u32)
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: x0 seq shift overflow ({slog})"))?;
    let table = zkml_reduction::fasr_next::c2p_verify::v4::boundary_slot_table(seq, layers)
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: unregistered shape (1, {seq}, {layers})"))?;
    let slot = table
        .iter()
        .find(|s| s.name == "x0")
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: missing x0 slot in boundary table"))?;
    if gx.pt.len() != slot.log_size as usize {
        return Err(format!(
            "{NAME_P7_GATHER_TARGET}: x0 point len {} != slot log_size {}",
            gx.pt.len(),
            slot.log_size
        ));
    }
    let x0_hi = slot.offset.saturating_add(1u64 << slot.log_size.min(63));
    if claim.terms.iter().any(|t| {
        t.oracle == ORACLE_BOUNDARY
            && t.offset < x0_hi
            && t.offset.saturating_add(1u64 << t.log_size.min(63)) > slot.offset
    }) {
        return Err(format!("{NAME_P7_GATHER_TARGET}: existing claim term overlaps x0 slot"));
    }
    let two_inv_k = E::from(2u64)
        .pow([nk as u64])
        .inverse()
        .ok_or_else(|| format!("{NAME_P7_GATHER_TARGET}: 2^k is 0"))?;
    let coef_x0 = -(eps * two_inv_k);
    claim.terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: slot.offset,
        log_size: slot.log_size,
        point: gx.pt,
        coef: coef_x0,
    });
    claim.value += coef_x0 * gx.a;
    Ok(claim.canonical())
}

thread_local! {
    static HEAD_GEO: RefCell<Option<HeadGeo>> = const { RefCell::new(None) };
}

/// The O_end frame of the head units of this proof (set by [`begin`]).
pub fn head_geo() -> Result<HeadGeo, String> {
    HEAD_GEO.with(|g| *g.borrow()).ok_or_else(|| "head frame: the MSC route is not started".to_string())
}

pub fn on() -> bool {
    ST.with(|s| s.borrow().is_some())
}

/// SC-05: named refusal text when `ZKML_MSC_EFFS_HOST` is set under hiding.
#[cfg_attr(not(any(test, feature = "stmt_dev")), allow(dead_code))]
const NAME_HOST_EFFS_HIDING: &str = "REFUSED ZKML_MSC_EFFS_HOST under hiding (site MscRoute)";

/// Test-only Dev-vs-Host override (always `false` outside `#[cfg(test)]`, defaults `false` in tests).
#[cfg(all(test, feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
thread_local! {
    static TEST_ALLOW_HOST_EFFS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// SC-05 decision predicate: refuse `ZKML_MSC_EFFS_HOST` by name under hiding outside
/// an explicit `#[cfg(test)]` Dev-vs-Host check.
#[cfg_attr(not(any(test, feature = "stmt_dev")), allow(dead_code))]
fn check_host_effs_allowed_at(set: bool, hiding: bool, allow_test_ref: bool) -> Result<bool, String> {
    if !set {
        return Ok(false);
    }
    if hiding && !allow_test_ref {
        return Err(NAME_HOST_EFFS_HIDING.into());
    }
    Ok(true)
}

#[cfg_attr(not(any(test, feature = "stmt_dev")), allow(dead_code))]
fn hiding_active_for_msc() -> bool {
    use zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    crate::resident::model::sound::hiding_from_env() != zkml_verifier::sound_inference::HidingPolicy::OPEN
        || zkml_reduction::privacy_profile::active() != zkml_verifier::profile::Profile::Open
        || zkml_reduction::skel::c2p_mode() == MODE_H1K3E
        || zkml_verifier::fasr_next::is_part_f(zkml_reduction::skel::stmt_version())
        || crate::stmt_v13::version_from_str(std::env::var("ZKML_STMT_VERSION").ok().as_deref())
            .is_ok_and(zkml_verifier::fasr_next::is_part_f)
}

/// DEV knob `ZKML_MSC_EFFS_HOST`: the trunk host form of the mask words, the reference
/// of the Dev-vs-Host proof byte check (a build without `stmt_dev` has no such path).
/// SC-05: refused by name under hiding outside a `#[cfg(test)]` Dev-vs-Host check.
#[cfg(all(feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_knob() -> Result<bool, String> {
    let set = std::env::var_os("ZKML_MSC_EFFS_HOST").is_some();
    #[cfg(test)]
    let allow_test = TEST_ALLOW_HOST_EFFS.with(|c| c.get());
    #[cfg(not(test))]
    let allow_test = false;
    check_host_effs_allowed_at(set, hiding_active_for_msc(), allow_test)
}

#[cfg(all(not(feature = "stmt_dev"), any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_knob() -> Result<bool, String> {
    Ok(false)
}

#[cfg(all(not(feature = "stmt_dev"), any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_ref(_: &crate::c2p_gpu::GpuSeed, _: u32, _: u32, _: usize, _: &[usize], _: bool) -> Result<MaskEffs, String> {
    Err("host mask form: only in a stmt_dev build".into())
}

/// Test counter: calls of the host mask-word D2H of this module (SC-05 probe).
#[cfg(all(test, feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
static HOST_EFFS_D2H: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The trunk host form: words to the host, `eff_from_words` / `port_effs`, source zeroed.
#[cfg(all(feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_ref(seed: &crate::c2p_gpu::GpuSeed, space: u32, inst: u32, nw: usize, degs: &[usize], flat: bool) -> Result<MaskEffs, String> {
    use zkml_reduction::skel::msc_prove::eff_from_words;
    #[cfg(test)]
    HOST_EFFS_D2H.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let mut words = if flat { seed.msc_masks(inst, nw / 9) } else { seed.msc_masks_in(space, inst, 0, nw) }
        .map_err(|e| format!("MSC masks: {e:?}"))?;
    let effs: Result<Vec<Vec<E>>, String> = if flat {
        Ok((0..nw / 9).map(|j| eff_from_words::<E>(&words[9 * j..9 * j + 9]).to_vec()).collect())
    } else {
        port_effs(&words, degs)
    };
    for w in words.iter_mut() {
        // SAFETY: `w` is a valid `&mut u64`; the raw mask words are secret.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    Ok(MaskEffs::Host(effs?))
}

/// The next instance (`k` rounds): refused by name if the schedule differs.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn next(k: usize) -> Result<Inst, String> {
    let (inst, first_round) = ST.with(|s| -> Result<(u32, u64), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        let i = st.next;
        match st.ks.get(i) {
            Some(&want) if want == k => {}
            other => return Err(format!("MSC schedule mismatch at instance {i}: schedule {other:?}, sum-check has {k} rounds")),
        }
        st.next += 1;
        Ok((i as u32, st.first[i]))
    })?;
    let seed = crate::skel::attempt::seed()?;
    if host_effs_knob()? {
        return Ok(Inst { inst, first_round, k, effs: host_effs_ref(&seed, 0, inst, 9 * k, &vec![2; k], true)? });
    }
    // The words stay on the device (flat counter u = 9j + 3e + t = the effs layout).
    let buf = seed.msc_masks_dev(0, inst, 0, 9 * k).map_err(|e| format!("MSC masks: {e:?}"))?;
    let effs = MaskEffs::Dev { buf, degs: vec![2; k] };
    Ok(Inst { inst, first_round, k, effs })
}

/// Record 1 finished instance: its closing claim on the weight slot and its messages.
/// `w_point` is the weight point built from the sum-check point.
pub fn finish(
    it: &Inst,
    eps: E,
    mu_t: E,
    rounds: &[[E; 3]],
    point: &[E],
    c: E,
    v: E,
    w_offset: u64,
    w_log: u32,
    w_point: Vec<E>,
) -> Result<(), String> {
    ST.with(|s| -> Result<(), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        // Z8 (part 13): at exact 0xF6 a `wo`, `down` or `unembed` DS final leaves the prover only
        // masked (`a = c + kappa m`, CC-58). The masked emission is not built, so the clear final
        // is refused here by name, before any message or claim is kept. Inert at every other byte.
        if let Some(site) = p13_site_refused(st.layers, w_offset) {
            return Err(format!("{}: {site}", zkml_reduction::skel::v4v::msc_ds::NAME_P13_EMIT));
        }
        let mut claim = MaskedSc::<E>::closing(eps, point, c, v, st.msc_base, it.first_round, w_offset, w_log, &|_: &[E]| w_point.clone())
            .ok_or("MSC closing terms")?;
        // L2b: a weight DS that discharges a masked class C final closes on the verifier's claim
        // value, with the home term of that final (E-34 N3a-C); every other DS is unchanged
        if let Some(h) = classc_consumer(st.layers, w_offset, w_log)? {
            claim = classc_close(st.msc_base, h, eps, point, &vec![2; point.len()], claim)?;
        }
        // P2-D (design_p7_x7k8_final 1.3 P5): at the Part 7 key, the embed gather closing adds
        // T_x0 = {oracle 6, x0 slot, pt, -eps * 2^-k} and value -= eps * 2^-k * a. Inert elsewhere.
        claim = gather_x0_close(st.layers, w_offset, eps, point.len(), claim)?;
        // T39b C6 (S4-01, S4-04): the O_end read of the masked incoming claim, once; inert when none is pending
        let stmt = zkml_reduction::resident::reduce::masked_port::statement_byte();
        claim = crate::gpu1to1::t39b_c6_notes::c6_weight_ds_close(stmt, claim, c, point.len())?;
        st.lin.push(claim);
        st.msgs.push(Msg { inst: it.inst, mu_t, rounds: rounds.iter().map(|h| [h[0], h[2]]).collect(), s3: None, c });
        Ok(())
    })
}

/// Zero a Secret-class scalar with a volatile store (the compiler may not drop it).
pub fn scrub_final(x: &mut E) {
    // SAFETY: `x` is a valid, aligned `&mut E`; the value is the clear activation final of a DS.
    unsafe { std::ptr::write_volatile(x, <E as ark_ff::Zero>::zero()) };
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// [`finish`] for the caller that holds the clear activation final `*c` of a weight DS: `f` gets a
/// copy of `*c`. The wrapper's local copy is zeroed on every path. On `Err` (the part 13 refusal at
/// exact 0xF6 is one) and on unwind, `*c` is zeroed too, before the error returns or the unwind
/// continues. On `Ok`, `*c` is left for the proof writer (the message holds the same value). The
/// by-value parameter inside the frame of `f` is not zeroed here.
pub fn finish_scrubbing(c: &mut E, f: impl FnOnce(E) -> Result<(), String>) -> Result<(), String> {
    let mut copy = *c;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(copy)));
    scrub_final(&mut copy);
    match r {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => {
            scrub_final(c);
            Err(e)
        }
        Err(payload) => {
            scrub_final(c);
            std::panic::resume_unwind(payload)
        }
    }
}

/// L2 (WDS_RAISE, additive): [`next`] for a weight DS with a degree table. `raised` takes `d' = 3` at the
/// last round (`9 k + 3` mask words, flat counter `c = 9 j + 3 e + t`, device only). A host mask form is
/// refused: no Secret mask copy on the host.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn next_d(k: usize, raised: bool) -> Result<Inst, String> {
    let (inst, first_round) = ST.with(|s| -> Result<(u32, u64), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        let i = st.next;
        match st.ks.get(i) {
            Some(&want) if want == k => {}
            other => return Err(format!("MSC schedule mismatch at instance {i}: schedule {other:?}, sum-check has {k} rounds")),
        }
        st.next += 1;
        Ok((i as u32, st.first[i]))
    })?;
    let degs = zkml_reduction::skel::v4v::msc_ds::weight_degs(k, raised)?;
    let seed = crate::skel::attempt::seed()?;
    if host_effs_knob()? {
        return Err("weight DS at a live part 13 byte: the host mask form is refused (device masks only)".into());
    }
    let buf = seed.msc_masks_dev(0, inst, 0, MaskEffs::words_for(&degs)).map_err(|e| format!("MSC masks: {e:?}"))?;
    Ok(Inst { inst, first_round, k, effs: MaskEffs::Dev { buf, degs } })
}

/// L2: the home `(space, q)` of the scalar `m` of weight instance `inst` of this proof (WDSADD G-a): the
/// unembed `(0, 1392)`, layer `l` unit `u` at `inst = 1 + 83 (L - 1 - l) + u` is `(1 + l, 417 + u)`. The embed
/// gather (the last instance) has no scalar: refused by name.
pub fn wds_home(inst: u32) -> Result<(u32, u32), String> {
    use zkml_reduction::fasr_next::part13_mask::{DOWN_Q, UNEMBED_Q};
    let layers = ST.with(|s| s.borrow().as_ref().map(|st| st.layers)).ok_or("MSC route not started")?;
    if inst == 0 {
        return Ok((0, UNEMBED_Q));
    }
    let i = inst - 1;
    if u64::from(i) >= 83 * u64::from(layers) {
        return Err(format!("weight DS instance {inst}: the embed gather has no home scalar"));
    }
    let l = layers - 1 - i / 83;
    Ok((zkml_reduction::skel::mask_slot::layer_space(l), DOWN_Q + i % 83))
}

/// L2: the name of the weight slot that holds `w_offset` (`embedding`, `unembedding`, `wo_3`, ...), by this
/// proof's layer count.
pub fn weight_slot_name(w_offset: u64) -> Option<String> {
    let layers = ST.with(|s| s.borrow().as_ref().map(|st| st.layers))?;
    zkml_reduction::skel::v4v::model_slots(layers)
        .into_iter()
        .find(|s| w_offset >= s.offset && w_offset - s.offset < (1u64 << s.log_size))
        .map(|s| s.name)
}

/// T39b C6: the `(layer, site)` whose masked claim the weight DS on `(w_offset, w_log)` consumes (the twin of
/// the verifier's `msc_ds::s4_site_of`): `down_l`, `gate_l`, `wv_l` head `g` of 8, `wo_l` head `h` of 32.
pub fn c6_weight_site(w_offset: u64, w_log: u32) -> Option<(u32, zkml_reduction::fasr_next::rld::C6ConsumerSite)> {
    use zkml_reduction::fasr_next::rld::C6ConsumerSite as S;
    use zkml_reduction::skel::mask_slot::{OEND_T39B_HEADS, OEND_T39B_KV_HEADS};
    let layers = ST.with(|s| s.borrow().as_ref().map(|st| st.layers))?;
    let sl = zkml_reduction::skel::v4v::model_slots(layers)
        .into_iter()
        .find(|s| w_offset >= s.offset && w_offset - s.offset < (1u64 << s.log_size))?;
    let sub = sl.log_size.checked_sub(w_log)?;
    let (n, h) = (1u64 << sub, (w_offset - sl.offset) >> w_log);
    if (w_offset - sl.offset) & ((1u64 << w_log) - 1) != 0 {
        return None;
    }
    let (name, l) = sl.name.rsplit_once('_')?;
    let l: u32 = l.parse().ok()?;
    let site = match (name, n) {
        ("down", 1) => S::MlpOutToDownDs,
        ("gate", 1) => S::GateToGateDs,
        ("wv", n) if n == OEND_T39B_KV_HEADS => S::VToWvDs(h as usize),
        ("wo", n) if n == OEND_T39B_HEADS => S::X2SplitToWoDs(h as usize),
        _ => return None,
    };
    Some((l, site))
}

#[allow(clippy::too_many_arguments)]
pub fn finish_d(
    it: &Inst,
    degs: &[usize],
    eps: E,
    mu_t: E,
    rounds: &[Vec<E>],
    point: &[E],
    a: E,
    v: E,
    w_offset: u64,
    w_log: u32,
    w_point: Vec<E>,
) -> Result<(), String> {
    ST.with(|s| -> Result<(), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        // The masked emission of unembed is not built (L3); wo and down are built when L6 is live.
        if let Some(site) = p13_site_refused(st.layers, w_offset) {
            if !crate::skel::p13_route::receiver_built_for_slot(&site) {
                return Err(format!("{}: {site}", zkml_reduction::skel::v4v::msc_ds::NAME_P13_EMIT));
            }
        }
        let classc = classc_consumer(st.layers, w_offset, w_log)?;
        // C5: a class C weight DS never also takes the pending C6 receiver of another weight DS
        let stmt = zkml_reduction::resident::reduce::masked_port::statement_byte();
        let c6 = crate::gpu1to1::t39b_c6_notes::c6_weight_ds_pending() || c6_pending_plant();
        cc::home_c6_exclusive(stmt, classc.is_some(), c6, "the raised weight DS")?;
        let offsets: Vec<u64> = (0..degs.len() as u64).map(|j| st.msc_base + BLOCK_CELLS * (it.first_round + j)).collect();
        let mut claim = MaskedSc::<E>::closing_d(eps, point, a, v, degs, &offsets, w_offset, w_log, &|_: &[E]| w_point.clone())?;
        // L2b: the class C weight DS closes on the verifier's value with the home term (degree-aware)
        if let Some(h) = classc {
            claim = classc_close(st.msc_base, h, eps, point, degs, claim)?;
        }
        // P2-D parity on the L7 live path: embed gather keeps degree 2 and appends T_x0 at the Part 7 key.
        claim = gather_x0_close(st.layers, w_offset, eps, point.len(), claim)?;
        // the raised round keeps its s(3) (`rounds[j]` has `degs[j]` values: [s0, s2, s3])
        let s3 = match degs.iter().position(|&d| d == 3) {
            Some(j) => Some((j, *rounds.get(j).and_then(|r| r.get(2)).ok_or("raised round without s(3)")?)),
            None => None,
        };
        // T39b C6 (S4-01, S4-04): the O_end read of the masked incoming claim, once; inert when none is pending
        claim = crate::gpu1to1::t39b_c6_notes::c6_weight_ds_close(stmt, claim, a, point.len())?;
        st.lin.push(claim);
        st.msgs.push(Msg { inst: it.inst, mu_t, rounds: rounds.iter().map(|h| [h[0], h[1]]).collect(), s3, c: a });
        Ok(())
    })
}

/// Prover-side Part 13 byte predicate (keeps all `part13_mask::` calls inside `msc_route.rs`).
pub(crate) fn part13_masked_at(stmt: u8) -> bool {
    zkml_reduction::fasr_next::part13_mask::masked_at(stmt)
}

/// The part 13 site (`wo_l`, `down_l`, `unembedding`) of the weight slot at `w_offset`, if the
/// statement byte is exactly 0xF6 (`is_v6zk`; never `base_version`).
fn p13_site_refused(layers: u32, w_offset: u64) -> Option<String> {
    use zkml_reduction::resident::reduce::masked_port as mp;
    #[cfg(test)]
    if SKIP_P13_GATE.with(|c| c.get()) {
        return None;
    }
    if !zkml_reduction::fasr_next::part13_mask::masked_at(mp::statement_byte()) {
        return None;
    }
    let slots = zkml_reduction::skel::v4v::model_slots(layers);
    let s = slots.iter().find(|s| w_offset >= s.offset && w_offset - s.offset < (1u64 << s.log_size))?;
    (s.name == "unembedding" || s.name.starts_with("wo_") || s.name.starts_with("down_")).then(|| s.name.clone())
}

#[cfg(test)]
thread_local! {
    /// Test mutant: the part 13 prover gate is off (the unguarded leak control).
    static SKIP_P13_GATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The proof's closing claims and messages; ends the route. Refuses if the schedule is not complete.
pub fn take() -> Result<(Vec<LinClaim<E>>, Vec<Msg>), String> {
    ST.with(|s| {
        let st = s.borrow_mut().take().ok_or("MSC route not started")?;
        if st.next != st.ks.len() {
            return Err(format!("MSC route ended after {} of {} instances", st.next, st.ks.len()));
        }
        let left = HOMED.with(|h| std::mem::take(&mut *h.borrow_mut()).len());
        if left != 0 {
            return Err(format!("{}: {left} masked class C finals have no weight sum-check at the end of the proof", cc::NAME_C_UNIT));
        }
        if GATHER_X0.with(|gx| gx.borrow_mut().take().is_some()) {
            return Err(format!("{NAME_P7_GATHER_TARGET}: gather x0 hand-off was not taken before end of proof"));
        }
        LAST.with(|l| *l.borrow_mut() = st.msgs.clone());
        Ok((st.lin, st.msgs))
    })
}

/// Host copy of Secret-class words (L-056, R-284), as a slice only: no method can grow it, so no
/// reallocation frees an unscrubbed buffer. It is zeroed with volatile stores when it drops, so
/// every early `?` return and every panic unwind scrubs it. A test build logs, per drop, whether
/// the buffer read back as 0 (`SKIP_HOST_SCRUB` is the mutant that skips the zero).
pub struct HostSecret(Vec<u64>);

impl HostSecret {
    pub fn new(v: Vec<u64>) -> Self {
        HostSecret(v)
    }

    /// Test: the capacity of the buffer (a buffer allocated at its final size has `len == capacity`).
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.0.capacity()
    }
}

impl std::ops::Deref for HostSecret {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        &self.0
    }
}

impl std::ops::DerefMut for HostSecret {
    fn deref_mut(&mut self) -> &mut [u64] {
        &mut self.0
    }
}

impl Drop for HostSecret {
    fn drop(&mut self) {
        #[cfg(test)]
        if SKIP_HOST_SCRUB.with(|c| c.get()) {
            HOST_SCRUB_LOG.with(|l| l.borrow_mut().push(self.0.iter().all(|&w| w == 0)));
            return;
        }
        for w in self.0.iter_mut() {
            // SAFETY: `w` is a valid `&mut u64`; the words are secret.
            unsafe { std::ptr::write_volatile(w, 0) };
        }
        #[cfg(test)]
        HOST_SCRUB_LOG.with(|l| l.borrow_mut().push(self.0.iter().all(|&w| w == 0)));
    }
}

#[cfg(test)]
thread_local! {
    /// Test: per dropped `HostSecret`, whether it read back as 0 after the drop scrub.
    static HOST_SCRUB_LOG: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    /// Test mutant: the drop does not zero (control of the scrub tests).
    static SKIP_HOST_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The cells of the MSC slot of oracle 6 (spec 11.6 (e)): 1 block of 16 cells per round, in
/// schedule order, cell `cell_in_block(d_j, e, t)` of round `j` of instance `i` = mask word
/// `mask_counter(degs, j, e, t)`, `degs = weight_degs(k, raised)` (the other cells are 0). Derived from the attempt's seed; the raw words are
/// zeroed. The slot data is secret: the buffer scrubs itself when it drops.
/// `slot_cells`: the final length when the proof adds head cells after the weight rounds (the
/// buffer is allocated once at that length, so nothing is ever reallocated); `None`: the rounds
/// only (every byte but 0xF5). Refused by name: a length below the weight rounds.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn mask_slot_cells(layers: u32, slot_cells: Option<usize>) -> Result<HostSecret, String> {
    let seed = crate::skel::attempt::seed()?;
    // Secret-class: `msc_masks_in` copies the words of 1 instance to the host (`HostSecret` below).
    let live = mask_fill_live();
    fill_live_agrees(zkml_reduction::resident::reduce::masked_port::statement_byte(), live)?;
    mask_slot_cells_with(layers, slot_cells, live, |i, n| seed.msc_masks_in(0, i, 0, n).map_err(|e| format!("MSC masks: {e:?}")))
}

/// Refusal: the raised decision of the O_end block fill differs from the verifier's at the byte.
pub const NAME_MASK_FILL_LIVE: &str = "MASK_FILL_LIVE: the O_end block fill and the verifier differ on the raised form";

/// The raised decision of the O_end block fill: the prover's part 13 live form at the active byte.
pub(crate) fn mask_fill_live() -> bool {
    crate::skel::p13_route::form_live_now()
}

/// `fill` (the fill's decision) equals the verifier's raised form of a layer weight DS at `stmt`.
pub(crate) fn fill_live_agrees(stmt: u8, fill: bool) -> Result<(), String> {
    use zkml_reduction::skel::v4port::Site;
    let v = zkml_reduction::skel::v4v::msc_ds::wds_raised_at(stmt, Site::Down);
    if fill != v {
        return Err(format!("{NAME_MASK_FILL_LIVE}: stmt {stmt:#04x} fill {fill} verifier {v}"));
    }
    Ok(())
}

/// The device-free core of [`mask_slot_cells`]: `masks(i, n)` gives the `n` mask words of
/// instance `i` (Secret-class; each buffer is held in a [`HostSecret`]). `live`: the part 13
/// live form, where every weight DS but the embed gather (the last instance) is raised.
pub fn mask_slot_cells_with(
    layers: u32,
    slot_cells: Option<usize>,
    live: bool,
    mut masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<HostSecret, String> {
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    let ks = schedule_ks(layers);
    let rounds: usize = ks.iter().sum();
    let need = rounds * BLOCK_CELLS as usize;
    let len = match slot_cells {
        Some(n) if n < need => return Err(format!("MSC slot of {n} cells is below the {need} cells of the weight rounds")),
        Some(n) => n,
        None => need,
    };
    let mut cells = HostSecret::new(vec![0u64; len]);
    let p312 = zkml_reduction::skel::v4v::head_p312_c1b::head_p312_masked_now();
    let start_i = if p312 && !ks.is_empty() { 1 } else { 0 };
    let mut at = 0usize;
    let last = ks.len().saturating_sub(1);
    for (i, &k) in ks.iter().enumerate().skip(start_i) {
        let degs = zkml_reduction::skel::v4v::msc_ds::weight_degs(k, live && i != last)?;
        let nw = 3 * degs.iter().map(|d| d + 1).sum::<usize>();
        let words = HostSecret::new(masks(i as u32, nw)?);
        if words.len() != nw {
            return Err(format!("MSC masks: {} words, instance {i} wants {nw}", words.len()));
        }
        for (j, &d) in degs.iter().enumerate() {
            let blk = (at + j) * BLOCK_CELLS as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[blk + cell_in_block(d, e, t)?] = words[mask_counter(&degs, j, e, t)? as usize];
                }
            }
        }
        at += k;
    }
    Ok(cells)
}

/// The mask slot of layer `layer` in oracle 1 (d0 D17), for the layer's main commitment: refused
/// by name if the data reaches it. Prints the data end, the slot start, the margin and the
/// ColSlot count (`[MGLUE]` line, shape only). The mask words come from the attempt's seed on
/// the device and are zeroed after use. Returns `(slot start, cells)`; the caller writes the
/// cells into the main cells and zeroes them after the commitment (secret).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn layer_slot(
    layer: u32,
    log_n: u32,
    log_m: u32,
    data_end: u64,
    col_slots: usize,
    units: &[zkml_reduction::skel::mask_slot::Unit],
    groups: &[[u64; 4]],
    ftsc: &[[u64; 4]],
    ft: &[u64],
) -> Result<(u64, Vec<u64>), String> {
    use zkml_reduction::skel::mask_slot::layer_slot_cells;
    let seed = crate::skel::attempt::seed()?;
    let r = layer_slot_cells(layer, log_n, log_m, data_end, units, groups, ftsc, ft, &mut |space, inst, n| {
        seed.msc_masks_in(space, inst, 0, n as usize).map_err(|e| format!("MSC masks: {e:?}"))
    });
    let top = 1u64 << log_n;
    eprintln!(
        "[MGLUE] layer {layer} data end {data_end} slot start {} margin {} colslots {col_slots} units {} (2^{log_n}, m = 2^{log_m})",
        top - (1 << 20),
        (top - (1 << 20)) as i64 - data_end as i64,
        units.len()
    );
    r
}

/// A device-scatter unit of the layer mask slot (d0 D17): shapes only, no mask word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotUnit {
    /// Round-mask blocks of 1 instance: `space`, `deg[j]`, `base[j]` (cells inside the slot).
    Rounds { space: u32, deg: Vec<u32>, base: Vec<u32> },
    /// FT blinds c, d of stack `f` (2^k entries) at `frame` (R-C).
    Ftbl { space: u32, k: u32, frame: u32 },
}

/// Stash key: (layer, kind, instance). Never a heap pointer; cleared at layer end.
pub type SlotKey = (u32, u32, u32);
pub const KIND_ROUNDS: u32 = 0;
pub const KIND_FTBL: u32 = 1;
/// Cells of the mask slot window (d0 D17: [2^log_n - 2^20, 2^log_n - 2^19)).
pub const SLOT_WINDOW: u64 = 1 << 19;

thread_local! {
    static UNITS: RefCell<std::collections::BTreeMap<SlotKey, SlotUnit>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
    /// Home scalar groups of each scheduled layer (R-S), set with the schedule.
    static HOME_Q: RefCell<std::collections::BTreeMap<u32, u32>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
}

pub const NAME_SCALAR_COUNT: &str = "home scalar groups: registered units differ from the schedule";

/// Home scalar groups of the schedule of `layer` (sum of atoms over its port list); None when
/// no schedule is registered.
pub fn layer_home_scalars(layer: u32) -> Option<u32> {
    HOME_Q.with(|m| m.borrow().get(&layer).copied())
}

/// Home scalar groups of the round units registered for `layer`, by site atoms (not the schedule).
fn registered_home_scalars(layer: u32) -> u32 {
    let list = port_layer_list();
    UNITS.with(|m| {
        m.borrow().keys().filter(|k| k.0 == layer && k.1 == KIND_ROUNDS).filter_map(|k| list.get(k.2 as usize)).map(|x| x.1).sum()
    })
}

/// Register 1 unit of a layer's slot. A key twice is refused by name.
pub fn register_unit(key: SlotKey, u: SlotUnit) -> Result<(), String> {
    UNITS.with(|m| match m.borrow_mut().insert(key, u) {
        None => Ok(()),
        Some(_) => Err(format!("slot unit {key:?} registered twice")),
    })
}

/// Units registered for `layer`.
pub fn layer_units(layer: u32) -> usize {
    UNITS.with(|m| m.borrow().keys().filter(|k| k.0 == layer).count())
}

/// Drop the units of `layer` (stash only, no device call).
pub fn drop_layer(layer: u32) {
    UNITS.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
    HOME_Q.with(|m| m.borrow_mut().remove(&layer));
    X7_CLOSINGS.with(|c| c.borrow_mut().retain(|x| x.layer != layer));
    LAST_X7_CLOSING_COUNTS.with(|m| m.borrow_mut().remove(&layer));
    X7_DOWN.with(|s| s.borrow_mut().remove(&layer));
    crate::skel::p13_route::reset_layer(layer);
}

/// Clear the per-layer X7 closing counts (`check_layer_lin_formb` reads them), so a failed proof
/// cannot leave stale counts for a differently shaped proof in the same process (`Neon P3-3`).
pub fn clear_x7_closing_counts() {
    LAST_X7_CLOSING_COUNTS.with(|m| m.borrow_mut().clear());
}

/// Drop every unit (proof start and abort scrub).
pub fn drop_all() {
    UNITS.with(|m| m.borrow_mut().clear());
    HOME_Q.with(|m| m.borrow_mut().clear());
    SCHED.with(|m| m.borrow_mut().clear());
    SCHED_REQUIRED.with(|c| c.set(false));
    HOMED.with(|h| h.borrow_mut().clear());
    GATHER_X0.with(|gx| *gx.borrow_mut() = None);
    X7_CARRY_NOTES.with(|c| c.borrow_mut().clear());
    X7_CLOSINGS.with(|c| c.borrow_mut().clear());
    LAST_X7_CLOSING_COUNTS.with(|m| m.borrow_mut().clear());
    X7_DOWN.with(|s| s.borrow_mut().clear());
    crate::skel::p13_route::reset();
    zkml_reduction::skel::x7_place::reset_prover_x7_mu_ts();
}

/// End of the first main commit: the units stay when a redo or restore follows.
pub fn end_first_commit(layer: u32, redo_follows: bool) {
    if !redo_follows {
        drop_layer(layer);
    }
}

/// The round-mask unit of 1 port instance for the device scatter: `space` of the layer, the mask
/// degree of every round (`degs`, from `degree_table`), `base[j]` = the R-B frame of round
/// `first_round + j` inside the slot (d0 D17, `round_frame_cell`). Shapes only, no mask word.
/// Refused by name: a degree off the table or a frame past R-B.
pub fn port_slot_unit(layer: u32, first_round: u64, degs: &[usize]) -> Result<SlotUnit, String> {
    use zkml_reduction::skel::mask_slot::{layer_space, R_B_CELLS, R_B_START, ROUND_FRAME};
    let mut base = Vec::with_capacity(degs.len());
    for (j, &d) in degs.iter().enumerate() {
        zkml_reduction::skel::msc_prove::block_cells(d).map_err(|e| format!("slot unit: round {j}: {e}"))?;
        let at = R_B_START + ROUND_FRAME * (first_round + j as u64);
        if at + ROUND_FRAME > R_B_START + R_B_CELLS {
            return Err(format!("slot unit: round {} is past region R-B", first_round + j as u64));
        }
        base.push(at as u32);
    }
    Ok(SlotUnit::Rounds { space: layer_space(layer), deg: degs.iter().map(|&d| d as u32).collect(), base })
}

/// Register the round masks of the port instance `it` (degrees `degs`, 1 per round) under
/// (layer, KIND_ROUNDS, instance), so [`scatter_layer`] writes its cells.
/// With a schedule (P-CLAIM-228) this checks the unit registered before the main commit
/// and inserts nothing; a degree, round or instance mismatch is refused by name.
pub fn register_port_unit(it: &PortInst, degs: &[usize]) -> Result<(), String> {
    if degs.len() != it.k {
        return Err(format!("slot unit: {} degrees for {} rounds", degs.len(), it.k));
    }
    let u = port_slot_unit(it.layer, it.place.first_round, degs)?;
    let key = (it.layer, KIND_ROUNDS, it.place.inst);
    match sched_unit(it.layer, it.place.inst) {
        Some(sh) => {
            if sh.first_round != it.place.first_round || sh.degs != degs {
                return Err(format!(
                    "{NAME_SHAPE_MISMATCH}: layer {} unit {} ({}) arm rounds {} degs {:?}, schedule rounds {} degs {:?}",
                    it.layer, it.place.inst, sh.site, it.place.first_round, degs, sh.first_round, sh.degs
                ));
            }
            // The unit may be gone after a first commit with no redo; if held it must be equal.
            match UNITS.with(|m| m.borrow().get(&key).cloned()) {
                Some(held) if held != u => Err(format!("{NAME_SHAPE_MISMATCH}: layer {} unit {} slot unit differs", it.layer, it.place.inst)),
                _ => Ok(()),
            }
        }
        None if SCHED.with(|m| m.borrow().contains_key(&it.layer)) => {
            Err(format!("{NAME_SHAPE_MISMATCH}: layer {} unit {} is past the schedule", it.layer, it.place.inst))
        }
        None if SCHED_REQUIRED.with(|c| c.get()) => {
            Err(format!("{NAME_NO_SCHEDULE}: layer {} unit {}", it.layer, it.place.inst))
        }
        None => register_unit(key, u),
    }
}

// ---- P0 shape schedule (P-CLAIM-227/-228): the units exist before the first main commit ----

pub const NAME_SHAPE_MISMATCH: &str = "port shape schedule: arm differs from the registered unit";
pub const NAME_ABSENT_UNIT: &str = "port shape schedule: absent optional unit";
pub const NAME_NO_SCHEDULE: &str = "port shape schedule: no schedule registered before the main commit";

/// Public layer dims of the schedule: (n_s_vars, n_model_vars, n_dim_vars, n_ff_vars).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerDims {
    pub ns: usize,
    pub nm: usize,
    pub nd: usize,
    pub nf: usize,
}

/// 1 port unit of the public shape schedule: site, instance, first round, round degrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitShape {
    pub site: &'static str,
    pub inst: u32,
    pub first_round: u64,
    pub degs: Vec<usize>,
}

fn raised(k: usize, d: usize, up: &[usize]) -> Vec<usize> {
    (0..k).map(|j| if up.contains(&j) { d + 1 } else { d }).collect()
}

/// Round degrees of 1 unit of `site` from the public dims (the degree rule of its arm).
pub fn site_degs(site: &str, d: LayerDims) -> Result<Vec<usize>, String> {
    let two = |k: usize| -> Result<Vec<usize>, String> {
        if k < 2 {
            return Err(format!("port shape schedule: {site} needs k >= 2, k = {k}"));
        }
        Ok(raised(k, 2, &[k - 2, k - 1]))
    };
    let one = |k: usize| -> Result<Vec<usize>, String> {
        if k < 1 {
            return Err(format!("port shape schedule: {site} has 0 rounds"));
        }
        Ok(raised(k, 2, &[k - 1]))
    };
    match site {
        "swiglu" => {
            let k = d.ns + d.nf;
            if k < 2 {
                return Err(format!("port shape schedule: swiglu needs k >= 2, k = {k}"));
            }
            Ok(raised(k, 3, &[k - 2, k - 1]))
        }
        "normed_batch" | "normed_wide_join" | "x2_batch" | "n1_batch" | "x_batch" => one(d.ns + d.nm),
        // L1a (E-33 r4): the linked row-scale unit has 2 atoms (rounds n-2 and n-1 raised)
        "mlp_norm" | "n1_norm" if zkml_reduction::resident::reduce::masked_port::rsl_c1b::linked_now() => two(d.ns),
        "mlp_norm" | "n1_norm" => one(d.ns),
        "av_mm" => two(d.ns),
        "scores_mm" => two(d.nd),
        "q_join" | "k_batch" | "v_batch" | "q_rope" | "k_rope" => one(d.ns + d.nd),
        "req" => {
            let k = d.ns + d.nd;
            if k < 1 {
                return Err(format!("port shape schedule: req has 0 rounds"));
            }
            // 0xF6 raises the wo tail to [5, 4]; every other byte keeps d' = 3 in every round.
            use zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units;
            Ok(full_units::round_degs(full_units::Kind::Wo(0), k))
        }
        "ip_h" => Ok(vec![2; 16]),
        _ => Err(format!("port shape schedule: unknown site {site}")),
    }
}

/// The 256 units of 1 layer, every optional unit present, in port_layer_list order.
pub fn layer_shapes(d: LayerDims) -> Result<Vec<UnitShape>, String> {
    let mut r = 0u64;
    port_layer_list()
        .into_iter()
        .enumerate()
        .map(|(i, (site, _, _))| {
            let degs = site_degs(site, d)?;
            let u = UnitShape { site, inst: i as u32, first_round: r, degs };
            r += u.degs.len() as u64;
            Ok(u)
        })
        .collect()
}

thread_local! {
    static SCHED: RefCell<std::collections::BTreeMap<u32, Vec<UnitShape>>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
    static SCHED_REQUIRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn sched_unit(layer: u32, inst: u32) -> Option<UnitShape> {
    SCHED.with(|m| m.borrow().get(&layer).and_then(|v| v.get(inst as usize).cloned()))
}

/// Site names of the 2 appended Part 7 X7 DS units (`design_p7_x7k8_final` 3.6).
pub const SITE_X7_FP8: &str = "x7_ds_fp8";
pub const SITE_X7_BF16: &str = "x7_ds_bf16";

/// All port + FULL units of `layer` plus the 2 appended Part 7 X7 DS units placed by the unified
/// `zkml_reduction::skel::x7_place::place_x7_from_units` helper (X1: computes `inst = max + 1,
/// max + 2` and `first_round = R_l`, refusing any X7 `inst` inside `256..=288` live or not).
pub fn layer_shapes_with_x7_for_layer(layer: u32, d: LayerDims) -> Result<Vec<UnitShape>, String> {
    use zkml_reduction::skel::mask_slot::{X7_K_BF16, X7_K_FP8, X7_ROUND_DEG};
    use zkml_reduction::skel::x7_place::{place_x7_from_units, ExistingUnit};
    let mut shapes = layer_shapes(d)?;
    let existing: Vec<ExistingUnit> = shapes
        .iter()
        .map(|u| ExistingUnit { inst: u.inst, rounds: u.degs.len() as u64 })
        .collect();
    let place = place_x7_from_units(layer, &existing)?;
    shapes.push(UnitShape {
        site: SITE_X7_FP8,
        inst: place.fp8_inst,
        first_round: place.fp8_first_round,
        degs: vec![X7_ROUND_DEG; X7_K_FP8],
    });
    shapes.push(UnitShape {
        site: SITE_X7_BF16,
        inst: place.bf16_inst,
        first_round: place.bf16_first_round,
        degs: vec![X7_ROUND_DEG; X7_K_BF16],
    });
    Ok(shapes)
}

/// [`layer_shapes_with_x7_for_layer`] at layer 0 (convenience alias for schedule/census callers).
pub fn layer_shapes_with_x7(d: LayerDims) -> Result<Vec<UnitShape>, String> {
    layer_shapes_with_x7_for_layer(0, d)
}

/// Look up `(space_x7, inst_x7, first_round, k_p)` for the scheduled X7 DS unit of `layer` from
/// `SCHED` (no literal instance numbers). Refused by name if the X7 unit was not scheduled or if
/// its `inst` falls inside `is_p13_unit_inst` (`256..=288`).
pub fn x7_unit_place(layer: u32, is_bf16: bool) -> Result<(u32, u32, u64, usize), String> {
    use zkml_reduction::skel::x7_place::{is_p13_unit_inst, NAME_X7_MISSING_SCHED, NAME_X7_PLACE_P13_OVERLAP};
    let want_site = if is_bf16 { SITE_X7_BF16 } else { SITE_X7_FP8 };
    let sh = SCHED
        .with(|m| {
            m.borrow()
                .get(&layer)
                .and_then(|v| v.iter().find(|u| u.site == want_site).cloned())
        })
        .ok_or_else(|| format!("{NAME_X7_MISSING_SCHED}: layer {layer} {want_site}"))?;
    if is_p13_unit_inst(sh.inst) {
        return Err(format!("{NAME_X7_PLACE_P13_OVERLAP}: layer {layer} {want_site} inst {}", sh.inst));
    }
    Ok((port_space(layer), sh.inst, sh.first_round, sh.degs.len()))
}

/// True iff BOTH X7 DS units (`x7_ds_fp8`, `x7_ds_bf16`) of `layer` are scheduled AND registered
/// in `UNITS` (already covered by `scatter_layer_guarded`). Used by `x7_fill.rs` to avoid double-scatter.
pub fn has_registered_x7_units(layer: u32) -> bool {
    let Ok((_, fp8_inst, _, _)) = x7_unit_place(layer, false) else {
        return false;
    };
    let Ok((_, bf16_inst, _, _)) = x7_unit_place(layer, true) else {
        return false;
    };
    UNITS.with(|m| {
        let m = m.borrow();
        m.contains_key(&(layer, KIND_ROUNDS, fp8_inst))
            && m.contains_key(&(layer, KIND_ROUNDS, bf16_inst))
    })
}

/// Register every port unit of `layer` from the public schedule, before its first main
/// commit; from then on an arm in a layer with no schedule is refused by name. At exact `0xF6`
/// (`x7_place_live`), appends the 2 X7 DS units (24 R-B frames, 768 cells) via `x7_place` after
/// the 256 port + 33 FULL units (`inst = 289, 290`, `first_round = 3,492, 3,500`, 291 total units)
/// without shifting any existing unit; inert at `0x04`, `0xF4`, `0xF5`.
pub fn register_layer_schedule(layer: u32, d: LayerDims) -> Result<usize, String> {
    if SCHED.with(|m| m.borrow().contains_key(&layer)) || layer_units(layer) != 0 {
        return Err(format!("port shape schedule: layer {layer} has units already"));
    }
    let live_x7 = zkml_reduction::skel::x7_place::x7_place_live_now();
    let shapes = if live_x7 {
        layer_shapes_with_x7_for_layer(layer, d)?
    } else {
        layer_shapes(d)?
    };
    if live_x7 {
        // E-a': the live port + FULL + X7 end stays inside the T39b plan's port band.
        let l = u16::try_from(layer).map_err(|_| format!("port shape schedule: layer {layer}"))?;
        zkml_reduction::fasr_next::t39b_specs::port_full_x7_end_ok(l, shapes_rb_end(&shapes))?;
    }
    for sh in &shapes {
        register_unit((layer, KIND_ROUNDS, sh.inst), port_slot_unit(layer, sh.first_round, &sh.degs)?)?;
    }
    let n = shapes.len();
    let q: u32 = port_layer_list().iter().map(|x| x.1).sum();
    HOME_Q.with(|m| m.borrow_mut().insert(layer, q));
    SCHED.with(|m| m.borrow_mut().insert(layer, shapes));
    SCHED_REQUIRED.with(|c| c.set(true));
    Ok(n)
}

fn shapes_rb_end(shapes: &[UnitShape]) -> u64 {
    shapes.iter().map(|u| u.first_round + u.degs.len() as u64).max().unwrap_or(0)
}

/// The `R-B` frame end of the registered schedule of `layer` (port + FULL + X7 at `0xF6`).
pub fn layer_sched_rb_end(layer: u32) -> Option<u64> {
    SCHED.with(|m| m.borrow().get(&layer).map(|v| shapes_rb_end(v)))
}

/// Mask cells that [`scatter_layer`] writes for `layer` in region R-B: `3 (d' + 1)` per round
/// of every registered round unit (D17). 0 when none is registered.
pub fn layer_round_cells(layer: u32) -> u64 {
    UNITS.with(|m| {
        m.borrow()
            .iter()
            .filter(|(k, _)| k.0 == layer)
            .map(|(_, u)| match u {
                SlotUnit::Rounds { deg, .. } => deg.iter().map(|&d| 3 * (d as u64 + 1)).sum(),
                SlotUnit::Ftbl { .. } => 0,
            })
            .sum()
    })
}

/// The oracle of the layer main commitment in a layer linear claim (D20: layer claims use 1 to 3).
pub const ORACLE_LAYER_MAIN: u32 = 1;

/// The layer's linear claims from its port closings (S11, d0 D14 closing line): 1 claim per
/// closing, `sigma = v - eps phi` at weight 1 on the mask-sum terms of its rounds, the block terms
/// of round `j` at the frame cell `round_frame_cell(log_n, first_round, j)` of oracle 1. `phi`
/// is the arm's value of `phi(point, finals)` (the caller's masked finals). Refused by name
/// (RED-MC1): no closings, a point of other length than `k`, or a block term that fails.
pub fn layer_lin_claims(
    closings: &[PortClosing],
    log_n: u32,
    phi: &dyn Fn(&PortClosing) -> E,
    column: &dyn Fn(&PortClosing, usize) -> Result<Vec<LinTerm<E>>, String>,
) -> Result<Vec<LinClaim<E>>, String> {
    layer_lin_claims_formb(closings, &PortEdges::default(), log_n, phi, column)
}

/// [`layer_lin_claims`] with the form (b) edges (P-PROOF-481 (3)): the sigma claim of a
/// receiving unit P gains 1 term per incoming edge on the source final's scalar group, weight
/// `eps_P alpha^i / 2^k_P` (A4, A5: value unchanged); a bound final has no scalar claim and no
/// column term (its binding is P's sigma claim).
pub fn layer_lin_claims_formb(
    closings: &[PortClosing],
    edges: &PortEdges,
    log_n: u32,
    phi: &dyn Fn(&PortClosing) -> E,
    column: &dyn Fn(&PortClosing, usize) -> Result<Vec<LinTerm<E>>, String>,
) -> Result<Vec<LinClaim<E>>, String> {
    use ark_ff::Field;
    use zkml_reduction::skel::mask_slot::round_frame_cell_checked;
    if closings.is_empty() {
        return Err("RED-MC1: a masked layer has no linear claims (lin would be None)".into());
    }

    {
        let mut layers: Vec<u32> = closings.iter().map(|c| c.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        let notes: Vec<ClassANote> = layers.iter().flat_map(|&l| take_class_a_notes(l)).collect();
        for c in closings {
            for a in 0..c.finals.len() {
                if !edges.is_bound(c.place.inst, a)
                    && edges.clear_of(c.place.inst, a).is_none()
                    && p7_homed_in_layer(edges, c.place.inst, a)
                    && !notes.iter().any(|n| n.layer == c.layer && n.place == c.place.inst) {
                    return Err(format!("{}: layer {} unit {}", zkml_reduction::class_a_v6::NAME_P7_NO_NOTE, c.layer, c.place.inst));
                }
            }
        }
    }

    if zkml_reduction::resident::reduce::masked_port::v6zk_in_force() {
        let left: Vec<String> = closings
            .iter()
            .flat_map(|c| (0..c.finals.len()).map(move |a| (c, a)))
            .filter(|&(c, a)| !edges.is_bound(c.place.inst, a) && !homed_in_layer(edges, c.place.inst, a))
            .map(|(c, a)| format!("{}:{}.{a}", c.place.inst, edges.sites.get(c.place.inst as usize).copied().unwrap_or("?")))
            .collect();
        if !left.is_empty() {
            let name = zkml_reduction::skel::v4v::NAME_V6_ZL7_LEFT;
            return Err(format!("{name}: layer {} unit:kind.final {}", closings[0].layer, left.join(" ")));
        }
    }
    let mut out = Vec::with_capacity(closings.len());
    for c in closings {
        if c.point.len() != c.k {
            return Err(format!("RED-MC1: closing of unit {} has {} challenges for {} rounds", c.place.inst, c.point.len(), c.k));
        }
        let zero_atom_p13 = matches!(edges.sites.get(c.place.inst as usize), Some(&"req") | Some(&"ip_h"))
            || (crate::skel::p13_route::form_live_now() && crate::skel::p13_route::is_p13_unit_inst(c.place.inst));
        if c.finals.is_empty() && !zero_atom_p13 {
            return Err(format!("RED-MC1: closing of unit {} has no final", c.place.inst));
        }
        if c.degs.len() != c.k {
            return Err(format!("RED-MC1: closing of unit {} has {} degrees for {} rounds", c.place.inst, c.degs.len(), c.k));
        }
        let mut block = Vec::new();
        for (j, gj) in c.point.iter().enumerate() {
            let at = round_frame_cell_checked(log_n, c.place.first_round, j as u64)?;
            block.extend(zkml_reduction::resident::reduce::masked_port::round_block(*gj, c.degs[j], at)?);
        }
        let inv2k = E::from(1u64 << c.k).inverse().ok_or("RED-MC1: 2^k not invertible")?;
        for &(si, a, w) in edges.incoming(c.place.inst) {
            let src = closings.iter().find(|x| x.place.inst == si).ok_or_else(|| format!("{NAME_EDGE_SITE}: source unit {si} has no closing"))?;
            let t = port_scalar_terms(src, a + 1, log_n, c.eps * w * inv2k, 1)?.pop().ok_or("RED-MC1: edge term")?;
            block.push(t);
        }
        for pt in crate::skel::p13_route::terms(c.layer, c.place.inst as usize) {
            block.push(crate::skel::p13_route::lin_term(log_n, c.eps, inv2k, &pt)?);
        }
        // T39b C6 (exact 0xF6): eps_P w kappa / 2^k_P on the mask home of each masked C6 input of this unit
        let stmt = zkml_reduction::resident::reduce::masked_port::statement_byte();
        block.extend(crate::gpu1to1::t39b_c6_notes::c6_unit_lin_terms(stmt, log_n, c.layer, c.place.inst as usize, c.eps, c.k)?);
        // d0 v8 D14 (d), E-27 S11: 1 sigma claim at weight 1 (block terms only, phi over all
        // finals) plus 1 Z-L7 scalar claim per masked final at its g/offset cell. ASSUMED:
        // f_C = 1 (committed atom; the E-2 factor of a virtual atom is OWED), value = the sent
        // final (the atom's column term is the layer-lin owner's); S_O offset q (P-CLAIM-84).
        // C1a fold (M-X91): a clear final adds w kappa m on its own cell to this claim,
        // value w (fa - vf); it has no Z-L7 residual claim (E-5: exactly 1 claim holds m).
        let mut value = c.v - c.eps * phi(c);
        for a in 0..c.finals.len() {
            let Some((vf, w)) = edges.clear_of(c.place.inst, a) else { continue };
            if edges.is_bound(c.place.inst, a) {
                return Err(format!("{NAME_VF_COUNT}: unit {} final {a} clear and bound", c.place.inst));
            }
            let t = port_scalar_terms(c, a + 1, log_n, w, 1)?.pop().ok_or("RED-MC1: fold term")?;
            block.push(t);
            value += w * (c.finals[a] - vf);
        }
        out.push(LinClaim { terms: block, value }.canonical());
        for a in 0..c.finals.len() {
            if edges.is_bound(c.place.inst, a) || edges.clear_of(c.place.inst, a).is_some() {
                continue;
            }
            // L2b: a masked class C final has no layer scalar claim: its m is at O_end and its
            // weight sum-check holds the only term (N3a-C, NAME_C_HOME_TWICE counts it there)
            if homed_in_layer(edges, c.place.inst, a) {
                continue;
            }
            // coef = f_C kappa(r_(t_g)) (1+X)(1+X^2), f_C = 1 (port_scalar_terms weight).
            let term = port_scalar_terms(c, a + 1, log_n, E::one(), 1)?.pop().ok_or("RED-MC1: scalar term")?;
            // The atom's column at the final point (Z-L7 residual): the consumer's terms
            // (layer-lin owner), or its refusal by name for a virtual atom (E-2 OWED).
            let col = column(c, a)?;
            if col.is_empty() {
                return Err(format!(
                    "RED-MC1: final {a} of unit {} ({}) has no column term",
                    c.place.inst,
                    edges.sites.get(c.place.inst as usize).copied().unwrap_or("?")
                ));
            }
            let mut terms = col;
            terms.push(term);
            out.push(LinClaim { terms, value: c.finals[a] }.canonical());
        }
    }

    let x7_cs = take_x7_closings(closings[0].layer);
    LAST_X7_CLOSING_COUNTS.with(|m| {
        m.borrow_mut().insert(closings[0].layer, x7_cs.len());
    });
    for xc in x7_cs {
        out.push(x7_lin_claim(log_n, &xc)?);
    }
    crate::skel::p13_route::check_layer_consumed(closings[0].layer)?;
    crate::gpu1to1::t39b_c6_notes::c6_check_terms_drained(closings[0].layer)?;
    crate::gpu1to1::t39b_c6_notes::c6_check_consumed(closings[0].layer)?;
    crate::gpu1to1::t39b_c6_notes::x7_check_consumed(closings[0].layer)?;
    Ok(out)
}

/// Final `atom` of unit `inst` is homed outside the layer list: a masked class C final (O_end), a
/// masked part 7 final, or an `av_mm` final 0 at exactly 0xF6 (Den slot): no layer scalar claim.
fn homed_in_layer(edges: &PortEdges, inst: u32, atom: usize) -> bool {
    #[cfg(test)]
    if HOMED_TEST_OFF.with(|c| c.get()) {
        return false;
    }
    use zkml_reduction::resident::reduce::masked_port as mp;
    let av = |s: &str| s == "av_mm" && mp::av_den_homed_at(inst as usize, mp::verifier_site(s), atom);
    edges.sites.get(inst as usize).is_some_and(|&s| classc_homed(inst, s, atom) || p7_homed_in_layer(edges, inst, atom) || av(s))
}

fn p7_homed_in_layer(edges: &PortEdges, inst: u32, atom: usize) -> bool {
    edges.sites.get(inst as usize).is_some_and(|&s| zkml_reduction::resident::reduce::masked_port::p7_homed_unit(s, atom))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassANote {
    pub layer: u32,
    pub site: &'static str,
    pub place: u32,
    /// `(space, q)` of the home scalar of the mask (`O_l`, `O_(l-1)` for x_batch.0, `O_end` q 528 at layer 0).
    pub home: (u32, u32),
    pub kappa: E,
}

/// Prover-side Part 7 X7 DS closing record (public transcript fields only; zero Secret values).
#[derive(Clone, Debug, PartialEq)]
pub struct X7Closing {
    pub layer: u32,
    pub ty: zkml_reduction::class_a_v6::CodeTy,
    pub inst: u32,
    pub first_round: u64,
    pub k_p: usize,
    pub eps_p: E,
    pub point: Vec<E>,
    pub value: E,
    /// `(q, beta, kappa)` for every offset term riding on this X7 DS closing (P7 homes + optional CX-2 down).
    pub offsets: Vec<(u32, E, E)>,
    /// IP-FINALS F-a (exact 0xF6): the `6 n` Y column terms on oracle 2.
    pub y_cols: Vec<LinTerm<E>>,
}

thread_local! {
    static CLASS_A_NOTES: std::cell::RefCell<Vec<ClassANote>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Cross-layer `x_batch` carry notes keyed by `home_layer = note.layer - 1` so layer `l` can
    /// read layer `l + 1`'s `x_batch` note even after `take_class_a_notes(l + 1)` drained layer `l + 1`.
    static X7_CARRY_NOTES: std::cell::RefCell<std::collections::BTreeMap<u32, ClassANote>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    static X7_CLOSINGS: std::cell::RefCell<Vec<X7Closing>> = const { std::cell::RefCell::new(Vec::new()) };
    static LAST_X7_CLOSING_COUNTS: std::cell::RefCell<std::collections::BTreeMap<u32, usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// Layers whose X7 BF16 DS closing took the `down` note (CX-2 offset) in place of `ip_h`.
    static X7_DOWN: std::cell::RefCell<std::collections::BTreeSet<u32>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

/// Exact `0xF6`: the X7 BF16 DS closing of `layer` took the `down` note, so its own sum-check
/// carries `ip_h` (`inst = 288`) and the separate unit does not run.
pub fn note_x7_down(layer: u32) {
    X7_DOWN.with(|s| s.borrow_mut().insert(layer));
}

pub const NAME_DOWN_TWICE: &str = "port shape schedule: down carried by X7 and opened as ip_h";

/// Every appended Part 13 unit (`req(0..32)`, `ip_h`) of a scheduled layer ran, except
/// `ip_h` when the layer's X7 closing carried `down`; `ip_h` run twice is refused by name.
fn p13_units_complete(layer: u32, opened: &std::collections::BTreeMap<u32, &'static str>, x7_down: bool) -> Result<(), String> {
    use crate::skel::p13_route::{P13_IP_H_INST, P13_REQ_INST0};
    for inst in P13_REQ_INST0..=P13_IP_H_INST {
        let has = opened.contains_key(&inst);
        if inst == P13_IP_H_INST && x7_down {
            if has {
                return Err(format!("{NAME_DOWN_TWICE}: layer {layer}"));
            }
            continue;
        }
        if !has {
            let site = if inst == P13_IP_H_INST { "ip_h" } else { "req" };
            return Err(format!("{NAME_ABSENT_UNIT}: layer {layer} missing unit {inst} {site}"));
        }
    }
    Ok(())
}

/// Record the note of a masked part 7 final (a second note of the same (layer, place) replaces the first).
pub fn record_class_a_note(note: ClassANote) {
    CLASS_A_NOTES.with(|c| {
        let mut c = c.borrow_mut();
        c.retain(|n| (n.layer, n.place) != (note.layer, note.place));
        c.push(note);
    });
    if note.site == "x_batch" && note.layer >= 1 {
        X7_CARRY_NOTES.with(|c| {
            c.borrow_mut().insert(note.layer - 1, note);
        });
    }
}

/// Peek the `idx`-th `ClassANote` of `(layer, site)` (in ascending `place` order) without draining
/// `CLASS_A_NOTES` (used by `ak3_mreq::x7_ip_masked` before `layer_lin_claims_formb` drains them).
pub fn peek_class_a_note(layer: u32, site: &str, idx: usize) -> Option<ClassANote> {
    CLASS_A_NOTES.with(|c| {
        let mut mine: Vec<ClassANote> = c
            .borrow()
            .iter()
            .copied()
            .filter(|n| n.layer == layer && n.site == site)
            .collect();
        mine.sort_by_key(|n| n.place);
        mine.get(idx).copied()
    })
}

pub fn has_x7_carry_note(layer: u32) -> bool {
    X7_CARRY_NOTES.with(|c| c.borrow().contains_key(&layer))
}

/// Peek layer `layer + 1`'s `x_batch` carry note homed in `O_layer`.
pub fn peek_x7_carry_note(layer: u32) -> Option<ClassANote> {
    X7_CARRY_NOTES.with(|c| c.borrow().get(&layer).copied())
}

/// Record a prover-side X7 DS producer closing for `layer_lin_claims_formb`.
pub fn record_x7_closing(closing: X7Closing) {
    X7_CLOSINGS.with(|c| {
        let mut c = c.borrow_mut();
        c.retain(|x| (x.layer, x.ty) != (closing.layer, closing.ty));
        c.push(closing);
    });
}

pub fn take_x7_closings(layer: u32) -> Vec<X7Closing> {
    X7_CLOSINGS.with(|c| {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *c.borrow_mut())
            .into_iter()
            .partition(|x| x.layer == layer);
        *c.borrow_mut() = rest;
        mine
    })
}

/// Build the canonical `LinClaim<E>` on `O_l` for one prover-side `X7Closing` (matches verifier
/// `vf::p7_expected_producers` + `p13_receivers::lin_term` bit for bit).
pub fn x7_lin_claim(log_n: u32, c: &X7Closing) -> Result<LinClaim<E>, String> {
    use ark_ff::Field;
    use zkml_reduction::skel::mask_slot::round_frame_cell_checked;
    use zkml_reduction::skel::v4v::msc_ds::p13_receivers::{self, RcvTerm};
    if c.point.len() != c.k_p {
        return Err(format!("x7_lin_claim: point len {} != k_p {}", c.point.len(), c.k_p));
    }
    let mut terms = Vec::new();
    for (j, gj) in c.point.iter().enumerate() {
        let at = round_frame_cell_checked(log_n, c.first_round, j as u64)?;
        terms.extend(zkml_reduction::resident::reduce::masked_port::round_block(
            *gj,
            zkml_reduction::skel::x7_place::X7_DEGREE,
            at,
        )?);
    }
    let inv2k = E::from(1u64 << c.k_p)
        .inverse()
        .ok_or("x7_lin_claim: 2^k_p not invertible")?;
    for &(q, beta, kappa) in &c.offsets {
        terms.push(p13_receivers::lin_term(log_n, c.eps_p, inv2k, &RcvTerm { q, w: beta, kappa }));
    }
    // T39b C6 (S4-01, S4-05), exact 0xF6: the BF16 X7 DS reads the m_c branch and, at the sink, the head hand
    let bf16 = c.ty == zkml_reduction::class_a_v6::CodeTy::Bf16;
    if bf16 {
        let stmt = zkml_reduction::resident::reduce::masked_port::statement_byte();
        terms.extend(crate::gpu1to1::t39b_c6_notes::c6_x7_lin_terms(stmt, log_n, c.layer, c.eps_p, c.k_p)?);
    }
    // T39b, exact 0xF6: the RLD `L`/`H` receiver terms and the B1 `R-E5` column terms.
    terms.extend(crate::gpu1to1::t39b_c6_notes::x7_t39b_lin_terms(log_n, c.layer, bf16, c.eps_p, c.k_p)?);
    terms.extend(c.y_cols.iter().cloned());
    Ok(LinClaim { terms, value: c.value }.canonical())
}

/// Take the part 7 notes of `layer` (the layer claim list reads them once); the other layers keep theirs.
pub fn take_class_a_notes(layer: u32) -> Vec<ClassANote> {
    CLASS_A_NOTES.with(|c| {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *c.borrow_mut()).into_iter().partition(|n| n.layer == layer);
        *c.borrow_mut() = rest;
        mine
    })
}

/// Drop every part 7 note (a proof starts or ends, or aborts): no note crosses a proof.
pub fn clear_class_a_notes() {
    CLASS_A_NOTES.with(|c| c.borrow_mut().clear());
    X7_CARRY_NOTES.with(|c| c.borrow_mut().clear());
    X7_CLOSINGS.with(|c| c.borrow_mut().clear());
}

/// Is final `atom` of the unit `site` (verifier kind `kind`) a part 7 class A final that is masked at the
/// byte in force (part 7 off `CLEAR_AT_C1B` at 0xF5, or 0xF6)? False at every other byte: `0x04`, `0xF4`
/// and `0xF5` of record keep the clear fold. The same key as the verifier's (`masked_port::p7_unified`).
pub fn class_a_p7(site: &str, kind: &str, atom: usize) -> bool {
    use zkml_reduction::resident::reduce::masked_port as mp;
    mp::p7_unified() && mp::vf_part(site, kind, atom) == Some(mp::ClearPart::VfinalA)
}

/// `(space, q)` of the home scalar of a part 7 final: `O_l` (layer space, the unit's own group); for
/// x_batch.0 of layer `l >= 1` the group of the x_batch label of layer `l - 1` in `O_(l-1)`; for
/// x_batch.0 of layer 0 the `x0` group of `O_end` (the head space, q 528). Refused by name when the owner
/// table has no `x0` band.
pub fn class_a_home_key(layer: u32, site: &str, first_q: u32, atom: u32) -> Result<(u32, u32), String> {
    let q = first_q.checked_add(atom).ok_or("class A home: q overflow")?;
    if site != "x_batch" {
        return Ok((port_space(layer), q));
    }
    if layer == 0 {
        let q0 = u32::try_from(zkml_reduction::class_a_v6::x0_home_q()).map_err(|_| zkml_reduction::class_a_v6::NAME_OEND_HOME.to_string())?;
        return Ok((port_space(HEAD_PORT_LAYER), q0));
    }
    Ok((port_space(layer - 1), q))
}

#[cfg(test)]
thread_local! {
    /// Test: the homed rule off, the layer as it stood before the class C code (interim arm (e)).
    static HOMED_TEST_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test plant: the next raised weight DS also read a C6 receiver (the C5 control).
    static C6_PENDING_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn c6_pending_plant() -> bool {
    C6_PENDING_PLANT.with(|c| c.get())
}
/// The C5 plant of the tests; false in every build that is not a test.
#[cfg(not(test))]
fn c6_pending_plant() -> bool {
    false
}

/// The list reaches the wire only whole: per closing 1 sigma claim and 1 scalar claim per final. The
/// caller sets `lin = Some(list)` after this check.
pub fn check_layer_lin(expected: usize, finals: &[usize], lin: &[LinClaim<E>]) -> Result<(), String> {
    let want: usize = finals.iter().map(|f| 1 + f).sum();
    if expected == 0 || finals.len() != expected || lin.len() != want || lin.iter().any(|c| c.terms.is_empty()) {
        return Err(format!("RED-MC1: layer lin has {} claims, expected {want} (1 sigma + 1 scalar per final of {expected} closings, none empty)", lin.len()));
    }
    // Each closing: a sigma claim (block terms, log_size 4, or 5 for d' >= 4) then scalar claims.
    let mut at = 0;
    for f in finals {
        let sg = &lin[at];
        if sg.terms.iter().any(|t| t.log_size != 4 && t.log_size != 5) {
            return Err("RED-MC1: the closing sigma claim carries a scalar term (per-atom form refused)".into());
        }
        for sc in &lin[at + 1..at + 1 + f] {
            if sc.terms.len() < 2 || sc.terms.iter().filter(|t| t.log_size == 2).count() != 1 {
                return Err("RED-MC1: a masked final has no scalar claim (per-atom form refused)".into());
            }
        }
        at += 1 + f;
    }
    Ok(())
}

pub fn check_layer_lin_formb(closings: &[PortClosing], edges: &PortEdges, lin: &[LinClaim<E>]) -> Result<(), String> {
    if closings.is_empty() {
        return Err("RED-MC1: empty closings".into());
    }
    let own = |c: &PortClosing, a: usize| !edges.is_bound(c.place.inst, a) && edges.clear_of(c.place.inst, a).is_none() && !homed_in_layer(edges, c.place.inst, a);
    let want: usize = closings.iter().map(|c| 1 + (0..c.finals.len()).filter(|&a| own(c, a)).count()).sum();
    let x7_live = zkml_reduction::skel::x7_place::x7_place_live_now();
    let layer = closings[0].layer;
    let want_x7 = if x7_live {
        LAST_X7_CLOSING_COUNTS
            .with(|m| m.borrow().get(&layer).copied())
            .unwrap_or_else(|| X7_CLOSINGS.with(|c| c.borrow().iter().filter(|x| x.layer == layer).count()))
    } else {
        0
    };
    let len_ok = lin.len() == want + want_x7;
    if !len_ok || lin.iter().any(|c| c.terms.is_empty()) {
        return Err(format!(
            "RED-MC1: layer lin has {} claims, expected {} ({want} port + {want_x7} X7; none empty)",
            lin.len(),
            want + want_x7,
        ));
    }
    let mut at = 0;
    for c in closings {
        let sg = &lin[at];
        let n_clear = (0..c.finals.len()).filter(|&a| edges.clear_of(c.place.inst, a).is_some()).count();
        let n_p13 = crate::skel::p13_route::terms(c.layer, c.place.inst as usize).len();
        let n_c6 = crate::gpu1to1::t39b_c6_notes::c6_unit_term_count(c.layer, c.place.inst as usize);
        let n_edge = edges.incoming(c.place.inst).len() + n_clear + n_p13 + n_c6;
        let blk = |l: u32| l == 4 || (l == 5 && c.degs.iter().any(|&d| d >= 4));
        if sg.terms.iter().filter(|t| t.log_size == 2).count() != n_edge || sg.terms.iter().any(|t| t.log_size != 2 && !blk(t.log_size)) {
            return Err(format!("RED-MC1: the sigma claim of unit {} carries other than its {n_edge} edge and fold terms", c.place.inst));
        }
        let f = (0..c.finals.len()).filter(|&a| own(c, a)).count();
        for sc in &lin[at + 1..at + 1 + f] {
            if sc.terms.len() < 2 || sc.terms.iter().filter(|t| t.log_size == 2).count() != 1 {
                return Err("RED-MC1: a masked final has no scalar claim (per-atom form refused)".into());
            }
        }
        at += 1 + f;
    }
    // exact 0xF6: each noted B1 POW column term rides on exactly 1 X7 closing (empty elsewhere)
    let pow = crate::gpu1to1::t39b_c6_notes::x7_pow_cols(layer);
    let mut n_pow = 0;
    for x7c in &lin[at..] {
        let n_blk = x7c.terms.iter().filter(|t| t.log_size == 4).count();
        let n_off = x7c.terms.iter().filter(|t| t.log_size == 2).count();
        let n_col = x7c.terms.iter().filter(|t| t.log_size != 2 && t.log_size != 4 && pow.contains(&(t.oracle, t.offset, t.log_size))).count();
        n_pow += n_col;
        // IP-FINALS F-a (exact 0xF6): 6 Y column terms per family cast on oracle 2 at size 2^k_P
        let fa = zkml_reduction::fasr_next::cast_exact::ipf_fa_live(zkml_reduction::resident::reduce::masked_port::statement_byte());
        let n_y = x7c
            .terms
            .iter()
            .filter(|t| t.oracle == zkml_reduction::fasr_next::c2p::pcs::ORACLE_CAST_Y && t.log_size as usize == n_blk && !pow.contains(&(t.oracle, t.offset, t.log_size)))
            .count();
        let k_ok = n_blk == zkml_reduction::skel::mask_slot::X7_K_FP8
            || n_blk == zkml_reduction::skel::mask_slot::X7_K_BF16;
        let y_ok = if fa { n_y > 0 && n_y % 6 == 0 } else { n_y == 0 };
        if !k_ok || !y_ok || n_off == 0 || n_blk + n_off + n_col + n_y != x7c.terms.len() {
            return Err(format!(
                "RED-MC1: trailing X7 DS closing claim has invalid shape (blocks={n_blk}, offsets={n_off}, pow={n_col}, y={n_y}, total={})",
                x7c.terms.len()
            ));
        }
    }
    if n_pow != pow.len() {
        return Err(format!("RED-MC1: X7 closings carry {n_pow} of {} B1 POW column terms layer {layer}", pow.len()));
    }
    Ok(())
}

/// B5 (`R-E5`, W5 M-L8) prover-side basis change `L2 -> L2' = L2 - sum_{k in {0, 1, 5}} (coef_k / kappa_k) * L1_k`
/// for `scores_mm` E5 consumer closings on `ORACLE_LAYER_MAIN`, matching verifier
/// `den_p10_c1b::build_e5_score_consumer_claims` so every E5 score mask (`q_lo`, `q_hi`, `q_sm`)
/// has exact 1 reader (`L1_k`) across the layer.
#[cfg(feature = "field_k3")]
pub fn apply_e5_basis_change_prover(
    log_n: u32,
    heads: usize,
    nb: usize,
    atom_closings: &[LinClaim<zkml_reduction::goldilocks::Goldilocks3>],
    specs: &[zkml_reduction::skel::v4v::den_p10_c1b::E5ScoreConsumerSpec],
) -> Result<Vec<LinClaim<zkml_reduction::goldilocks::Goldilocks3>>, String> {
    zkml_reduction::skel::v4v::den_p10_c1b::build_e5_score_consumer_claims(
        log_n,
        heads,
        nb,
        atom_closings,
        specs,
    )
    .map_err(|r| format!("R-E5 prover basis change refused: {}", r.why))
}

/// Exact 0xF6 E5 (`R-E5`): take the sigma claim `L2` of every noted scores_mm closing out of
/// `lin` (the order `check_layer_lin_formb` checks) as its Den consumer spec; the verifier
/// twin is `masked_port::closing_claims_e5`.
#[cfg(feature = "field_k3")]
pub fn e5_split_formb(
    closings: &[PortClosing],
    edges: &PortEdges,
    lin: &mut Vec<LinClaim<E>>,
) -> Result<Vec<zkml_reduction::skel::v4v::den_p10_c1b::E5ScoreConsumerSpec>, String> {
    use ark_ff::Field;
    use zkml_reduction::fasr_next::field::ChallengeField;
    let own = |c: &PortClosing, a: usize| !edges.is_bound(c.place.inst, a) && edges.clear_of(c.place.inst, a).is_none() && !homed_in_layer(edges, c.place.inst, a);
    let x = E::basis(1);
    let tail = (E::one() + x) * (E::one() + x * x);
    let (mut at, mut taken, mut out) = (0usize, Vec::new(), Vec::new());
    for c in closings {
        if let Some((head, block, [sm, lo, hi])) = crate::gpu1to1::t39b_c6_notes::e5_unit(c.layer, c.place.inst as usize) {
            if edges.sites.get(c.place.inst as usize) != Some(&"scores_mm") {
                return Err(format!("{}: layer {} unit {} is not scores_mm", crate::gpu1to1::t39b_c6_notes::NAME_E5_PROVER_NOTE, c.layer, c.place.inst));
            }
            let l2 = lin.get(at).ok_or("R-E5 prover: the sigma claim of a noted closing is missing")?;
            let inv2k = E::from(1u64 << c.k).inverse().ok_or("R-E5 prover: 2^k not invertible")?;
            let coef = |w: E| c.eps * w * inv2k * tail;
            out.push(zkml_reduction::skel::v4v::den_p10_c1b::E5ScoreConsumerSpec {
                head,
                block,
                coef_lo: coef(lo.1),
                coef_hi: coef(hi.1),
                coef_sm: coef(sm.1),
                extra_terms: l2.terms.clone(),
                target_val: l2.value,
            });
            taken.push(at);
        }
        at += 1 + (0..c.finals.len()).filter(|&a| own(c, a)).count();
    }
    for i in taken.into_iter().rev() {
        lin.remove(i);
    }
    Ok(out)
}

/// Write the units of `layer` into the main cells on the device (no host mask word). Returns the
/// number of units written; 0 and no device call when none is registered. `cells` is the device
/// cell array of 2^log_n words; `data_end` is the end of the data columns: a slot that starts
/// below it is refused by name (it would overwrite data). The caller calls [`clear_layer`] after
/// the commitment.
///
/// # Safety
/// `cells` points to 2^log_n device words, valid for the call.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub unsafe fn scatter_layer_guarded(layer: u32, cells: *mut u64, log_n: u32, data_end: u64) -> Result<usize, String> {
    let units: Vec<(SlotKey, SlotUnit)> =
        UNITS.with(|m| m.borrow().iter().filter(|(k, _)| k.0 == layer).map(|(k, u)| (*k, u.clone())).collect());
    if units.is_empty() {
        return Ok(0);
    }
    if log_n < 20 {
        return Err(format!("mask slot: 2^{log_n} cells is under the slot start"));
    }
    let start = (1u64 << log_n) - (1 << 20);
    if start < data_end {
        return Err(format!("mask slot: slot start {start} lies below the data end {data_end} (overlap refused)"));
    }
    if layer_home_scalars(layer).is_none() && registered_home_scalars(layer) > 0 {
        #[cfg(test)]
        let allowed = ALLOW_UNSCHEDULED.with(|c| c.get());
        #[cfg(not(test))]
        let allowed = false;
        if !allowed {
            return Err(format!("{NAME_NO_SCHEDULE}: layer {layer} has port units with scalar-cell terms and no schedule"));
        }
    }
    let seed = crate::skel::attempt::seed()?;
    // SAFETY: the slot window lies inside the 2^log_n cells of the caller.
    let slot = unsafe { crate::c2p_gpu::MaskSlot::borrowed(cells.add(start as usize), SLOT_WINDOW) }
        .map_err(|e| format!("mask slot: {e:?}"))?;
    for ((_, kind, inst), u) in &units {
        match u {
            SlotUnit::Rounds { space, deg, base } => {
                debug_assert_eq!(*kind, KIND_ROUNDS);
                seed.msc_scatter(&slot, *space, *inst, deg, base)
            }
            SlotUnit::Ftbl { space, k, frame } => {
                debug_assert_eq!(*kind, KIND_FTBL);
                seed.ftbl_scatter(&slot, *space, *inst, *k, *frame)
            }
        }
        .map_err(|e| format!("mask slot scatter {:?}: {e:?}", (layer, kind, inst)))?;
    }
    scatter_home_scalars(&seed, &slot, layer)?;
    Ok(units.len())
}

#[cfg(test)]
thread_local! {
    pub(crate) static SKIP_HOME_SCALARS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Slot-frame tests that register units with no schedule (they read no scalar cell).
    pub(crate) static ALLOW_UNSCHEDULED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Write the home scalar groups of a scheduled layer into R-S (the cells the edge terms of the
/// layer claim read). The count is the schedule's; registered units that differ refuse by name.
/// No-op without a schedule. Under cfg(test) only, `SKIP_HOME_SCALARS` skips the write (the control).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn scatter_home_scalars(seed: &crate::c2p_gpu::GpuSeed, slot: &crate::c2p_gpu::MaskSlot, layer: u32) -> Result<(), String> {
    let Some(nq) = layer_home_scalars(layer) else { return Ok(()) };
    let reg = registered_home_scalars(layer);
    if nq == 0 || reg != nq {
        return Err(format!("{NAME_SCALAR_COUNT}: layer {layer} schedule {nq} registered {reg}"));
    }
    let n_total = if crate::skel::p13_route::form_live_now() {
        nq + crate::skel::p13_route::P13_WDS_SCALARS_PER_LAYER
    } else {
        nq
    };
    crate::skel::mask_audit::scalar_groups_expected(n_total as u64);
    #[cfg(test)]
    if SKIP_HOME_SCALARS.with(|c| c.get()) {
        return Ok(());
    }
    seed.scal_scatter(slot, zkml_reduction::skel::mask_slot::layer_space(layer), 0, n_total).map_err(|e| format!("mask slot scal scatter layer {layer}: {e:?}"))?;
    crate::skel::mask_audit::scalar_groups_written(n_total as u64);
    Ok(())
}

/// Test-only 3-argument form: no data end known, so the overlap guard sees 0.
///
/// # Safety
/// As [`scatter_layer_guarded`].
#[cfg(all(test, any(feature = "cuda", feature = "cuda_kernels")))]
#[allow(dead_code)]
pub unsafe fn scatter_layer(layer: u32, cells: *mut u64, log_n: u32) -> Result<usize, String> {
    // SAFETY: forwarded.
    unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }
}

/// Layer end: zero the slot window on the device (when units were written) and drop the layer's
/// units. `cells` as for [`scatter_layer`]; a null pointer only drops the stash.
///
/// # Safety
/// As [`scatter_layer`].
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub unsafe fn clear_layer(layer: u32, cells: *mut u64, log_n: u32) -> Result<(), String> {
    let n = layer_units(layer);
    UNITS.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
    HOME_Q.with(|m| m.borrow_mut().remove(&layer));
    if n == 0 || cells.is_null() {
        return Ok(());
    }
    let start = (1u64 << log_n) - (1 << 20);
    // SAFETY: as in scatter_layer.
    let slot = unsafe { crate::c2p_gpu::MaskSlot::borrowed(cells.add(start as usize), SLOT_WINDOW) }
        .map_err(|e| format!("mask slot: {e:?}"))?;
    slot.zero().map_err(|e| format!("mask slot zero: {e:?}"))
}

// ---- Port-unit schedule (P-CLAIM-79): d0 D7 unit list, D8 home scalars, D20 closings sink ----

/// Sent finals (masked atoms, 1 home scalar each) of 1 port instance, by site: D8.
/// `(site, atoms, optional)`: the site name is the codec field (proof_wire.rs).
const PORT_ATOMS: [(&str, u32, bool); 12] = [
    ("swiglu", 2, false),
    ("normed_batch", 1, false),
    ("normed_wide_join", 1, true),
    ("mlp_norm", 1, false),
    ("x2_batch", 1, false),
    ("av_mm", 2, false),
    ("scores_mm", 2, false),
    ("q_join", 1, true),
    ("q_rope", 1, false),
    ("k_batch", 1, true),
    ("k_rope", 1, false),
    ("v_batch", 1, true),
];
const PORT_TAIL: [(&str, u32, bool); 3] = [("n1_batch", 1, false), ("n1_norm", 1, false), ("x_batch", 1, false)];

pub fn port_layer_list() -> Vec<(&'static str, u32, bool)> {
    let a = |n: &str| *PORT_ATOMS.iter().find(|x| x.0 == n).expect("site");
    let mut v = vec![a("swiglu"), a("normed_batch"), a("normed_wide_join"), a("mlp_norm"), a("x2_batch")];
    for _ in 0..32 {
        v.push(a("av_mm"));
        v.extend([a("scores_mm"); 4]);
        v.extend([a("q_join"), a("q_rope")]);
    }
    for _ in 0..8 {
        v.extend([a("k_batch"), a("k_rope"), a("v_batch")]);
    }
    v.extend(PORT_TAIL);
    if crate::skel::p13_route::form_live_now() {
        for _ in 0..crate::skel::p13_route::P13_REQ_COUNT {
            v.push(("req", 0, false));
        }
        v.push(("ip_h", 0, false));
    }
    v
}

/// Instances and home scalars of 1 layer with every optional unit present.
pub const PORT_UNITS_PER_LAYER: u32 = 256;
pub const PORT_SCALARS_PER_LAYER: u32 = 417;

// ---- Head form A (Z2-B, E-32): the head port space at C1b (0xF5) ----

pub use zkml_reduction::skel::mask_slot::{HeadGeo, HEAD_INST0, HEAD_PORT_LAYER, HEAD_Q0};
/// Sites of the head port space in wire order: the logit-row batch (always), the committed
/// row-scale batch (optional, last). The names are the call sites of `batch_claims_at`.
pub const HEAD_SITE_LOGIT: &str = "logit_row_batch";
pub const HEAD_SITE_ROWSCALE: &str = "rowscale_batch";
const HEAD_ATOMS: [(&str, u32, bool); 2] = [(HEAD_SITE_LOGIT, 1, false), (HEAD_SITE_ROWSCALE, 1, true)];

/// The head sites that are masked units at the statement byte in force (0xF5 and the part off
/// `CLEAR_AT_C1B`), in wire order. Empty at 0xF4 and at every other byte.
pub fn head_masked_sites() -> Vec<&'static str> {
    HEAD_ATOMS.iter().map(|x| x.0).filter(|s| zkml_reduction::resident::reduce::masked_port::head_masked(s)).collect()
}

/// The public unit list of a port layer: the head space has its own (masked sites only).
pub fn port_list_of(layer: u32) -> Vec<(&'static str, u32, bool)> {
    if layer == HEAD_PORT_LAYER {
        HEAD_ATOMS.iter().copied().filter(|x| head_masked_sites().contains(&x.0)).collect()
    } else {
        port_layer_list()
    }
}

/// The mask space of a port layer: the head key is O_end (space 0), layer `l` is `1 + l`.
pub fn port_space(layer: u32) -> u32 {
    if layer == HEAD_PORT_LAYER {
        0
    } else {
        zkml_reduction::skel::mask_slot::layer_space(layer)
    }
}

/// The place of 1 port unit in its layer: instance number, first round (R_i of D17) and
/// first home scalar q. Pure function of the public list and the rounds of earlier units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortPlace {
    pub inst: u32,
    pub first_round: u64,
    pub first_q: u32,
}

/// A closing of 1 port unit for the layer's T2 (D20): the layer linear claim is built from it
/// when the layer opening starts. The terms need the layer-slot geometry (OWED, body step 2).
#[derive(Clone, Debug)]
pub struct PortClosing {
    pub layer: u32,
    pub place: PortPlace,
    pub k: usize,
    pub eps: E,
    pub point: Vec<E>,
    /// The masked finals of the unit, one per atom (swiglu has 2): all are bound.
    pub finals: Vec<E>,
    pub v: E,
    /// d'_j of each round: the closing block form of round j (MSCDEG layout).
    pub degs: Vec<usize>,
}

pub struct PortInst {
    /// Round `j` holds `degs[j] + 1` coefficients (d0 D7 counter order).
    pub effs: MaskEffs,
    pub layer: u32,
    pub k: usize,
    pub place: PortPlace,
    /// Masked atoms of the unit (its finals): from the public site table.
    pub atoms: u32,
    /// d'_j of each round (`k` entries), from the unit's degree table.
    pub degs: Vec<usize>,
}

#[derive(Default)]
struct PortLayer {
    pos: usize,
    inst: u32,
    rounds: u64,
    q: u32,
    done: Vec<PortClosing>,
    /// Site of each unit by instance number (form (b) edge kinds).
    sites: Vec<&'static str>,
    edges: PortEdges,
    /// Appended Part 13 FULL units (`inst >= 256`: `req(0..32)`, `ip_h`) opened out-of-band.
    p13_opened: std::collections::BTreeMap<u32, &'static str>,

    p13_rounds: u64,
}

thread_local! {
    static PORT: RefCell<std::collections::BTreeMap<u32, PortLayer>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
}

/// Words of the unit's masks: `3 * sum (d'_j + 1)` (d0 D7: `c = 3 (D_j + e) + t`).
/// Refused by name: an empty table, or a degree outside 2..=7.
pub fn port_mask_words(degs: &[usize]) -> Result<usize, String> {
    if degs.is_empty() {
        return Err("port masks: a unit with 0 rounds".into());
    }
    if let Some(d) = degs.iter().find(|&&d| !(2..=7).contains(&d)) {
        return Err(format!("port masks: round degree {d} outside 2..=7"));
    }
    Ok(3 * degs.iter().map(|d| d + 1).sum::<usize>())
}

/// Split the words of `degs` into per-round coefficient vectors (pure).
pub fn port_effs(words: &[u64], degs: &[usize]) -> Result<Vec<Vec<E>>, String> {
    use zkml_reduction::skel::msc_prove::eff_from_words;
    let n = port_mask_words(degs)?;
    if words.len() != n {
        return Err(format!("port masks: {} words, degree table wants {n}", words.len()));
    }
    let mut at = 0;
    Ok(degs
        .iter()
        .map(|&d| {
            let w = &words[at..at + 3 * (d + 1)];
            at += 3 * (d + 1);
            // coefficient e = sum_t w[3e+t] X^t, as eff_from_words but any e count
            (0..=d).map(|e| eff_from_words::<E>(&[w[3 * e], w[3 * e + 1], w[3 * e + 2], 0, 0, 0, 0, 0, 0])[0]).collect()
        })
        .collect())
}

/// Take the next port unit of `layer`, which must be `site` in the public list (an absent
/// optional unit is skipped); refused by name otherwise. `degs` is the unit's D10 degree
/// table (`k` entries); the masks come from the seed.
pub fn port_next(site: &'static str, layer: u32, k: usize, degs: &[usize]) -> Result<PortInst, String> {
    if degs.len() != k {
        return Err(format!("port masks: degree table has {} rounds, unit has {k}", degs.len()));
    }
    let nw = port_mask_words(degs)?;
    let place = port_place(site, layer, k)?;
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    let effs = {
        let seed = crate::skel::attempt::seed()?;
        if host_effs_knob()? {
            host_effs_ref(&seed, port_space(layer), place.inst, nw, degs, false)?
        } else {
            let buf = seed
                .msc_masks_dev(port_space(layer), place.inst, 0, nw)
                .map_err(|e| format!("MSC masks: {e:?}"))?;
            MaskEffs::Dev { buf, degs: degs.to_vec() }
        }
    };
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let effs = {
        let _ = nw;
        MaskEffs

    };
    let atoms = match site {
        "req" | "ip_h" => 0,
        _ => PORT_ATOMS.iter().chain(PORT_TAIL.iter()).chain(HEAD_ATOMS.iter()).find(|x| x.0 == site).map_or(1, |x| x.1),
    };
    Ok(PortInst { effs, layer, k, place, atoms, degs: degs.to_vec() })
}

pub fn port_next_at(site: &'static str, layer: u32, inst: u32, k: usize, degs: &[usize]) -> Result<PortInst, String> {
    if degs.len() != k {
        return Err(format!("port masks: degree table has {} rounds, unit has {k}", degs.len()));
    }
    if !crate::skel::p13_route::is_p13_unit_inst(inst) {
        return Err(format!("port_next_at: inst {inst} is outside appended Part 13 places 256..289"));
    }
    let want_site = if inst == crate::skel::p13_route::P13_IP_H_INST { "ip_h" } else { "req" };
    if site != want_site {
        return Err(format!("port_next_at: inst {inst} expects {want_site}, called {site}"));
    }
    let nw = port_mask_words(degs)?;
    let place = PORT.with(|m| -> Result<PortPlace, String> {
        let mut m = m.borrow_mut();
        let st = m.entry(layer).or_default();
        if st.p13_opened.contains_key(&inst) {
            return Err(format!("port_next_at: layer {layer} unit {inst} ({site}) opened twice"));
        }
        let sched = SCHED.with(|s| s.borrow().contains_key(&layer));
        let first_round = if sched {
            let sh = sched_unit(layer, inst).ok_or_else(|| {
                format!("{NAME_SHAPE_MISMATCH}: layer {layer} unit {inst} ({site}) missing from schedule")
            })?;
            if sh.site != site || sh.degs.len() != k || sh.degs != degs {
                return Err(format!(
                    "{NAME_SHAPE_MISMATCH}: layer {layer} unit {inst} {site} k {k} degs {degs:?}, schedule {} k {} degs {:?}",
                    sh.site, sh.degs.len(), sh.degs
                ));
            }
            sh.first_round
        } else {
            if SCHED_REQUIRED.with(|c| c.get()) {
                return Err(format!("{NAME_NO_SCHEDULE}: layer {layer} unit {inst} ({site})"));
            }
            let r = st.p13_rounds;
            st.p13_rounds += k as u64;
            r
        };
        if first_round
            .checked_add(k as u64)
            .is_none_or(|end| end > zkml_reduction::skel::mask_slot::R_B_MAX_FRAMES)
        {
            return Err(format!(
                "port_next_at: R-B capacity overflow: layer {layer} unit {inst} ({site}) first_round {first_round} + {k} > {}",
                zkml_reduction::skel::mask_slot::R_B_MAX_FRAMES
            ));
        }
        st.p13_opened.insert(inst, site);
        Ok(PortPlace { inst, first_round, first_q: 0 })
    })?;
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    let effs = {
        let seed = crate::skel::attempt::seed()?;
        if host_effs_knob()? {
            host_effs_ref(&seed, port_space(layer), place.inst, nw, degs, false)?
        } else {
            let buf = seed
                .msc_masks_dev(port_space(layer), place.inst, 0, nw)
                .map_err(|e| format!("MSC masks: {e:?}"))?;
            MaskEffs::Dev { buf, degs: degs.to_vec() }
        }
    };
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let effs = {
        let _ = nw;
        MaskEffs
    };
    Ok(PortInst { effs, layer, k, place, atoms: 0, degs: degs.to_vec() })
}

/// The pure part of [`port_next`]: the place of the next unit, no mask.
pub fn port_place(site: &str, layer: u32, k: usize) -> Result<PortPlace, String> {
    let list = port_list_of(layer);
    PORT.with(|m| -> Result<PortPlace, String> {
        let mut m = m.borrow_mut();
        let st = m.entry(layer).or_insert_with(|| {
            if layer == HEAD_PORT_LAYER {
                PortLayer { inst: HEAD_INST0, q: HEAD_Q0, ..Default::default() }
            } else {
                PortLayer::default()
            }
        });
        let sched = SCHED.with(|s| s.borrow().contains_key(&layer));
        while st.pos < list.len() && list[st.pos].0 != site && list[st.pos].2 {
            if sched {
                return Err(format!("{NAME_ABSENT_UNIT}: layer {layer} unit {} {} (called {site})", st.inst, list[st.pos].0));
            }
            st.pos += 1;
        }
        match list.get(st.pos) {
            Some(&(name, atoms, _)) if name == site => {
                let p = PortPlace { inst: st.inst, first_round: st.rounds, first_q: st.q };
                if let Some(sh) = sched_unit(layer, st.inst).filter(|_| sched) {
                    if sh.site != site || sh.degs.len() != k || sh.first_round != st.rounds {
                        return Err(format!(
                            "{NAME_SHAPE_MISMATCH}: layer {layer} unit {} {site} k {k} round {}, schedule {} k {} round {}",
                            st.inst, st.rounds, sh.site, sh.degs.len(), sh.first_round
                        ));
                    }
                }
                st.sites.push(name);
                st.pos += 1;
                st.inst += 1;
                st.rounds += k as u64;
                st.q += atoms;
                Ok(p)
            }
            other => Err(format!("port schedule order: layer {layer} unit {} is {other:?}, called {site}", st.inst)),
        }
    })
}

/// The scalar-group terms of 1 port closing (C1, DEV draft). ASSUMED draft statements:
/// P-CLAIM-91 (D14 scalar group: 1 aligned 4-cell group per masked atom, point
/// (X/(1+X), X^2/(1+X^2)), coefficient c_claim (1+X)(1+X^2)); P-CLAIM-84 (S_O numbering,
/// ports first). The home-scalar case is PROPOSED (d0 :176). The S_O offset q is OWED (no d0
/// line, :177-178): group `q = first_q + g` at `scal_group_cell`. MULTIPLIED form (d0 :182-191):
/// `c_claim = weight * kappa(r_t)`, `weight` = the public weight of the scalar in the closing's
/// check equation, eps included (never divided out); `t = group_coord(k, g)`, `kappa(Y) =
/// Y (1 - Y)`. The D20 data term on oracles 1 to 3 is the caller's (layer-lin owner), not built here.
/// `atoms` is the number of masked atoms of the unit; `weight` is 1 only if the closing check
/// has no eps factor on the scalar.
pub fn port_scalar_terms(
    cl: &PortClosing,
    atoms: usize,
    log_n: u32,
    weight: E,
    oracle: u32,
) -> Result<Vec<zkml_reduction::fasr_next::msc::LinTerm<E>>, String> {
    use zkml_reduction::skel::mask_slot::{active_oend_stmt_byte, oend_scal_cell, oend_scal_cells};
    if oracle != 1 && oracle != 6 {
        return Err(format!("port closing terms: scalar oracle {oracle} is not 1 (layer slot) or 6 (O_end slot)"));
    }
    use ark_ff::{Field, One};
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::skel::mask_slot::scal_group_cell;
    use zkml_reduction::skel::msc_prove::group_coord;
    if E::DEGREE != 3 {
        return Err("port closing terms: masked forms are GF(p^3) only (build with field_k3)".into());
    }
    if cl.point.len() != cl.k {
        return Err(format!("port closing: point has {} coordinates, unit has {} rounds", cl.point.len(), cl.k));
    }
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("port closing: 1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("port closing: 1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    (0..atoms)
        .map(|g| {
            let t = group_coord(cl.k, g)?;
            let r = cl.point[t];
            let kappa = r * (one - r);
            Ok(zkml_reduction::fasr_next::msc::LinTerm {
                oracle,
                offset: {
                    let q = (cl.place.first_q as u64) + g as u64;
                    if oracle == 6 { oend_scal_cell(oend_scal_cells(active_oend_stmt_byte()), q, 0)? } else { scal_group_cell(log_n, q) }
                },
                log_size: 2,
                point: vec![z1, z2],
                coef: weight * kappa * tail,
            })
        })
        .collect()
}

/// Record the closing of 1 finished port unit in the layer's T2 sink.
pub fn port_finish(it: &PortInst, eps: E, mu_t: E, point: &[E], finals: &[E], v: E) -> Result<(), String> {
    if finals.len() != it.atoms as usize {
        return Err(format!("port closing: unit {} has {} finals, {} given (every final is bound)", it.place.inst, it.atoms, finals.len()));
    }
    let _ = mu_t; // goes to the wire field (MV2a), not to the closing
    PORT.with(|m| -> Result<(), String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        st.done.push(PortClosing { layer: it.layer, place: it.place, k: it.k, eps, point: point.to_vec(), finals: finals.to_vec(), v, degs: it.degs.clone() });
        // L2b: a masked class C final waits for its weight sum-check (1 record each, never twice)
        for a in 0..finals.len() {
            let Some((unit, idx, q)) = classc_home_in(st, it.layer, it.place.inst, a)? else {
                continue;
            };
            let r = point[zkml_reduction::skel::msc_prove::group_coord(it.k, a)?];
            let rec = Homed { layer: it.layer, unit, idx, q, kappa: r * (E::one() - r) };
            HOMED.with(|h| -> Result<(), String> {
                let mut h = h.borrow_mut();
                if h.iter().any(|x| (x.layer, x.unit, x.idx) == (rec.layer, rec.unit, rec.idx) || x.q == q) {
                    return Err(format!("{}: layer {} {unit} {idx} registered twice", cc::NAME_C_HOME_TWICE, it.layer));
                }
                h.push(rec);
                Ok(())
            })?;
        }
        Ok(())
    })
}

thread_local! {
    static PHI: RefCell<std::collections::HashMap<(u32, u32), E>> = RefCell::new(Default::default());
}

/// Record phi(point, finals) of a finished unit, from the arm's public operands (public value).
pub fn port_phi_set(it: &PortInst, phi: E) {
    port_phi_set_at(it.layer, it.place.inst, phi);
}

/// [`port_phi_set`] by `(layer, inst)`, for a closing whose `phi` is known after its unit.
pub fn port_phi_set_at(layer: u32, inst: u32, phi: E) {
    PHI.with(|m| m.borrow_mut().insert((layer, inst), phi));
}

pub fn port_phi_take(c: &PortClosing) -> Result<E, String> {
    PHI.with(|m| m.borrow_mut().remove(&(c.layer, c.place.inst)))
        .ok_or_else(|| format!("port closing: unit {} of layer {} has no phi recorded by its arm", c.place.inst, c.layer))
}

pub fn port_phi_clear(layer: u32) {
    PHI.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
}

// ---- Head form A: the closing claims and the mask cells of the head units (Z2-B) ----

fn ceil_log2_u(x: u64) -> usize {
    x.next_power_of_two().trailing_zeros() as usize
}

/// Rounds of each masked head unit in wire order, from the public layout (the same `k` the
/// verifier reads off the batch arity): the logit-row batch `17 + 1 + 3 + pad`, the row-scale
/// batch `ceil_log2(seq) + ceil_log2(2 L + 1) + pad`.
pub fn head_unit_ks(seq: u32, layers: u32) -> Result<Vec<(&'static str, usize)>, String> {
    use zkml_reduction::fasr_next::c2p_verify::v4::{n_pad_vars_logit, n_pad_vars_rowscale};
    // the byte filter first: no head site masked (0xF4 and every other byte) reads no layout
    if head_masked_sites().is_empty() {
        return Ok(Vec::new());
    }
    let shape = (1, seq, layers);
    let pad_l = n_pad_vars_logit(shape).ok_or_else(|| format!("head units: PE{shape:?} is not a mode-7 layout"))? as usize;
    let pad_r = n_pad_vars_rowscale(shape).ok_or_else(|| format!("head units: PE{shape:?} is not a mode-7 layout"))? as usize;
    let k_logit = 17 + 1 + 3 + pad_l;
    let k_rows = ceil_log2_u(seq as u64) + ceil_log2_u(2 * layers as u64 + 1) + pad_r;
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let rs_active = zkml_reduction::resident::model::sound::rowscale_batch_claims(layers as usize, 1, stmt) > 0;
    Ok(head_masked_sites()
        .into_iter()
        .filter(|&s| s != HEAD_SITE_ROWSCALE || rs_active)
        .map(|s| (s, if s == HEAD_SITE_LOGIT { k_logit } else { k_rows }))
        .collect())
}

/// D10 degrees of a head unit: 1 masked atom, the last round raised to 3.
pub fn head_degs(k: usize) -> Vec<usize> {
    let mut v = vec![2; k];
    if let Some(l) = v.last_mut() {
        *l = 3;
    }
    v
}

/// The scalar-group term the joined claim of the head unit at `site` gets (E-32 4.2): the
/// closing of the unit that just ran, at the home scalar cell of its group, coefficient
/// `kappa(r_t) (1 + X)(1 + X^2)`. `None` when the site is no masked head unit at this byte.
/// Refused by name: no closing for the site, or a value that is not the unit's masked final.
pub fn head_final_term(site: &str, value: E) -> Result<Option<LinTerm<E>>, String> {
    if !head_masked_sites().contains(&site) {
        return Ok(None);
    }
    let geo = head_geo()?;
    PORT.with(|m| -> Result<Option<LinTerm<E>>, String> {
        let m = m.borrow();
        let st = m.get(&HEAD_PORT_LAYER).ok_or_else(|| format!("head unit {site}: no head port unit ran"))?;
        let (Some(c), Some(&last)) = (st.done.last(), st.sites.last()) else {
            return Err(format!("head unit {site}: no closing"));
        };
        if last != site || c.finals.len() != 1 || c.finals[0] != value {
            return Err(format!("head unit {site}: the last closing is {last}, or its final is not the joined value"));
        }
        let end: u64 = st.done.iter().map(|x| x.k as u64).sum();
        let mut t = port_scalar_terms(c, 1, 0, E::one(), 6)?.pop().ok_or("head unit: scalar term")?;
        t.offset = geo.scal_cell(end, c.place.first_q as u64, 0)?;
        Ok(Some(t))
    })
}

/// End of the head port space: 1 sigma claim per masked head unit, `v - eps phi` on the round
/// blocks at the head frame of oracle 6 (the twin of the verifier's `head_a::sigma_claim`, written
/// from the closing of the prover). Empty when no head site is masked. Refused by name: a required
/// unit that did not run.
pub fn head_sigma_claims() -> Result<Vec<LinClaim<E>>, String> {
    let sites = head_masked_sites();
    if sites.is_empty() {
        return Ok(Vec::new());
    }
    if !port_layer(HEAD_PORT_LAYER) {
        if port_list_of(HEAD_PORT_LAYER).iter().any(|x| !x.2) {
            return Err("head port space: a required masked head unit did not run".into());
        }
        return Ok(Vec::new());
    }
    let geo = head_geo()?;
    let (done, _) = port_layer_end_formb(HEAD_PORT_LAYER)?;
    done.iter()
        .map(|c| {
            let mut terms = Vec::new();
            for (j, g) in c.point.iter().enumerate() {
                let at = geo.round_cell(c.place.first_round, j as u64);
                let mut t = zkml_reduction::resident::reduce::masked_port::round_block(*g, c.degs[j], at)?;
                for x in t.iter_mut() {
                    x.oracle = 6;
                }
                terms.extend(t);
            }
            let phi = port_phi_take(c)?;
            Ok(LinClaim { terms, value: c.v - c.eps * phi }.canonical())
        })
        .collect()
}

/// Home scalar key `(mask space, group q)` of atom `atom` of the unit placed at `place` of `layer`.
/// The prover's home scalar (`port_home_scalar`) and the committed scalar cell
/// ([`head_scalar_key`]) both read this space: a head unit is in the O_end space 0, never in
/// `layer_space(HEAD_PORT_LAYER)`.
pub fn home_scalar_key(layer: u32, place: &PortPlace, atom: u32) -> Result<(u32, u32), String> {
    // L2b: a masked class C final has its home at O_end (space 0), not in the layer space
    let homed = PORT.with(|m| -> Result<Option<(&'static str, usize, u32)>, String> {
        let m = m.borrow();
        match m.get(&layer) {
            Some(st) => classc_home_in(st, layer, place.inst, atom as usize),
            None => Ok(None),
        }
    })?;
    if let Some((_, _, q)) = homed {
        return Ok((0, q));
    }
    let q = place.first_q.checked_add(atom).ok_or("home scalar: q overflow")?;
    Ok((port_space(layer), q))
}

// ---- L2b: the class C finals homed at O_end (Z2-D part 8, E-34 N3a-C) ----

/// A masked class C final waiting for the weight sum-check that discharges it. `kappa` is public
/// (`r (1 - r)` of the unit's closing point); the home scalar is read from the seed again at the
/// closing and scrubbed there, so this record holds nothing Secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Homed {
    layer: u32,
    unit: &'static str,
    idx: usize,
    q: u32,
    kappa: E,
}

thread_local! {
    static HOMED: RefCell<Vec<Homed>> = const { RefCell::new(Vec::new()) };
}

/// Is final `atom` of the port unit `site` at public place `inst` a class C final that is masked and
/// homed at the byte in force? Keyed on the explicit class C table (place, unit, atom), never on the kind.
pub fn classc_homed(inst: u32, site: &str, atom: usize) -> bool {
    cc::homed_entry(inst as usize, zkml_reduction::resident::reduce::masked_port::verifier_site(site), atom).is_some_and(|(unit, _)| unit == site)
}

/// `(unit, index, O_end q)` of final `atom` of unit `inst` of the layer state `st`, when it is a
/// masked class C final: head `h` of `q_rope`, group `g` of `k_rope`, read from the explicit class C
/// table by public place (never counted by kind). `Ok(None)` for every other final, at every byte but 0xF5, and in the head space.
fn classc_home_in(st: &PortLayer, layer: u32, inst: u32, atom: usize) -> Result<Option<(&'static str, usize, u32)>, String> {
    if layer == HEAD_PORT_LAYER {
        return Ok(None);
    }
    let Some(&site) = st.sites.get(inst as usize) else {
        return Ok(None);
    };
    let kind = zkml_reduction::resident::reduce::masked_port::verifier_site(site);
    let Some((unit, idx)) = cc::homed_entry(inst as usize, kind, atom) else {
        return Ok(None);
    };
    // fail closed: the table entry must be this very unit, and the public layer must be the table
    if unit != site {
        return Err(format!("{}: place {inst} is {site}, the class C table has {unit} {idx}", cc::NAME_C_UNIT));
    }
    cc::class_c_check()?;
    let j = cc::home_j(unit, idx).ok_or_else(|| format!("{}: {unit} {idx}", cc::NAME_C_UNIT))?;
    Ok(Some((unit, idx, cc::home_q(layer, j)?)))
}

/// The class C final a weight sum-check discharges: `(layer, unit, index)` from the weight slot
/// `(w_offset, w_log)` (`wq_l` per head, `wk_l` per group, `up_l` whole). `Ok(None)` for every other
/// slot and when part 8 is not masked. Refused by name: a `wq` or `wk` sub-slot of the wrong size.
fn classc_consumer(layers: u32, w_offset: u64, w_log: u32) -> Result<Option<(u32, &'static str, usize)>, String> {
    if !cc::classc_masked() {
        return Ok(None);
    }
    let slots = zkml_reduction::skel::v4v::model_slots(layers);
    let Some(s) = slots.iter().find(|s| w_offset >= s.offset && w_offset - s.offset < (1u64 << s.log_size)) else {
        return Ok(None);
    };
    let Some((kind, l)) = s.name.split_once('_') else {
        return Ok(None);
    };
    let Ok(layer) = l.parse::<u32>() else {
        return Ok(None);
    };
    let (unit, heads): (&'static str, u32) = match kind {
        "wq" => ("q_rope", cc::N_Q_HEADS as u32),
        "wk" => ("k_rope", cc::N_KV_HEADS as u32),
        "up" => {
            return Ok((w_offset == s.offset && w_log == s.log_size).then_some((layer, "swiglu", 0)));
        }
        _ => return Ok(None),
    };
    if w_log + heads.trailing_zeros() != s.log_size {
        return Err(format!("{}: {kind}_{layer} sub-slot of 2^{w_log} cells, {heads} heads of 2^{}", cc::NAME_C_UNIT, s.log_size));
    }
    Ok(Some((layer, unit, ((w_offset - s.offset) >> w_log) as usize)))
}

/// Does the weight DS on `(w_offset, w_log)` discharge a masked class C final (its C claim is `fa`,
/// not `x`)? The debug check of `matmul_reduce_w` skips exactly these.
pub fn classc_ds(w_offset: u64, w_log: u32) -> bool {
    ST.with(|s| s.borrow().as_ref().is_some_and(|st| matches!(classc_consumer(st.layers, w_offset, w_log), Ok(Some(_)))))
}

/// The home scalar `m` of O_end group `q` from the seed (3 words; the 4 word buffer is zeroed).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn classc_m(q: u32) -> Result<E, String> {
    let seed = crate::skel::attempt::seed()?;
    let mut words = Vec::new();
    crate::resident::reduce::home_scalar_from(seed, 0, q, &mut words)
}

#[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
fn classc_m(_q: u32) -> Result<E, String> {
    Err("class C home scalar: needs cuda_kernels + skel".to_string())
}

/// Close the weight sum-check of masked class C final `h` (round degrees `degs`): the claim built on
/// the data gets the verifier's value and the home term (twin of
/// `skel::v4v::classc_c1b::weight_consumer`). Refused by name: no unit waiting for this sum-check.
fn classc_close(msc_base: u64, h: (u32, &'static str, usize), eps: E, point: &[E], degs: &[usize], claim: LinClaim<E>) -> Result<LinClaim<E>, String> {
    let at = HOMED.with(|p| p.borrow().iter().position(|x| (x.layer, x.unit, x.idx) == h));
    let Some(at) = at else {
        return Err(format!("{}: weight sum-check of layer {} {} {} has no masked unit", cc::NAME_C_UNIT, h.0, h.1, h.2));
    };
    let pending = HOMED.with(|p| p.borrow_mut().remove(at));
    let cell = cc::home_cell(msc_base, MSC_SLOT_CELLS, pending.q)?;
    let m = classc_m(pending.q)?;
    cc::home_adjust(claim, eps, point, degs, pending.kappa, m, cell)
}

/// Put the class C homes of every layer into the O_end slot buffer `cells` (the whole slot, from
/// `base`): group `q = Q_C0 + 41 l + j`, 4 words of the seed at the top-relative scalar region
/// (`scal(q)`; Secret-class, each buffer is a [`HostSecret`]). No-op unless part 8 is masked.
/// Refused by name: a buffer that is not the whole slot, a home outside the owner band.
pub fn classc_fill_cells(
    layers: u32,
    base: u64,
    cells: &mut [u64],
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
) -> Result<usize, String> {
    if !cc::classc_masked() {
        return Ok(0);
    }
    let mut n = 0;
    for l in 0..layers {
        for j in 0..cc::CLASS_C_PER_LAYER {
            let q = cc::home_q(l, j)?;
            let at = cc::home_cell(base, cells.len() as u64, q)? - base;
            let sw = HostSecret::new(scal(q)?);
            if sw.len() < 4 {
                return Err(format!("class C scalar: {} words, 4 wanted", sw.len()));
            }
            let at = at as usize;
            cells[at..at + 4].copy_from_slice(&sw[..4]);
            n += 1;
        }
    }
    Ok(n)
}

/// Key `(space, q)` of the committed home scalar group of masked head unit `u` (wire order).
pub fn head_scalar_key(u: u32) -> (u32, u32) {
    (port_space(HEAD_PORT_LAYER), HEAD_Q0 + u)
}

/// Cells of the O_end MSC slot buffer the head units need: the whole slot of the head frame, so
/// the buffer is allocated once ([`mask_slot_cells`]). `None` when no head site is masked.
pub fn head_slot_cells(seq: u32, layers: u32) -> Result<Option<usize>, String> {
    let head_live = zkml_reduction::skel::v4v::head_p312_c1b::head_p312_masked_now()
        || zkml_reduction::skel::v4v::head_p4_c1b::head_p4_masked_now();
    if head_unit_ks(seq, layers)?.is_empty() && !cc::classc_masked() && !head_live {
        return Ok(None);
    }
    usize::try_from(head_geo()?.cells).map(Some).map_err(|_| "head frame: slot size".to_string())
}

/// The place of each masked head unit in the head frame that the commitment holds (wire order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadFrameUnit {
    pub site: &'static str,
    pub k: usize,
    pub place: PortPlace,
}

/// The head frame from the public unit list: instance `HEAD_INST0 + u`, first round = the rounds
/// of the earlier units, first home scalar `HEAD_Q0 + u`. Pure.
pub fn head_frame_plan(ks: &[(&'static str, usize)]) -> Vec<HeadFrameUnit> {
    let mut first = 0u64;
    ks.iter()
        .enumerate()
        .map(|(u, &(site, k))| {
            let place = PortPlace { inst: HEAD_INST0 + u as u32, first_round: first, first_q: HEAD_Q0 + u as u32 };
            first += k as u64;
            HeadFrameUnit { site, k, place }
        })
        .collect()
}

thread_local! {
    /// The head frame of the oracle 6 commitment of this proof (set by [`head_fill_cells`], cleared
    /// by [`begin`]): what the head arms are checked against.
    static HEAD_FRAME: RefCell<Option<Vec<HeadFrameUnit>>> = const { RefCell::new(None) };
}

/// Refused by name: a head arm that differs from the committed head frame.
pub const NAME_HEAD_ARM_MISMATCH: &str = "head port unit: arm differs from the committed head frame";

/// Replaces `register_port_unit` for the head units (R-201): a head unit has no layer slot and
/// no P0 schedule, so its arm is checked against the frame that [`head_fill_cells`] committed:
/// the site is in the frame, `k` equals the committed `k`, the place (instance, first round,
/// first scalar) equals the committed place and the degrees are the D10 table of that `k`.
/// Fails closed when no head frame was committed.
pub fn check_head_unit(site: &str, k: usize, place: &PortPlace, degs: &[usize]) -> Result<(), String> {
    HEAD_FRAME.with(|f| {
        let f = f.borrow();
        let plan = f.as_ref().ok_or_else(|| format!("{NAME_HEAD_ARM_MISMATCH}: no head frame was committed (unit {site})"))?;
        let u = plan.iter().find(|u| u.site == site).ok_or_else(|| format!("{NAME_HEAD_ARM_MISMATCH}: {site} is not in the committed frame"))?;
        if u.k != k || u.place != *place || degs != head_degs(k).as_slice() {
            return Err(format!(
                "{NAME_HEAD_ARM_MISMATCH}: {site} arm k {k} at {place:?} degrees {degs:?}, committed k {} at {:?}",
                u.k, u.place
            ));
        }
        Ok(())
    })
}

/// The head mask cells of oracle 6 for the commitment (E-32 1.4, 1.5): the round blocks of each
/// masked head unit at the head frame (stride 16) and its home scalar group at the top-relative
/// scalar region, written into the slot buffer `cells` (exactly the whole slot, allocated once
/// by [`mask_slot_cells`]). From the seed only, never from the transcript. SECRET-class host
/// copy: every raw word buffer is a [`HostSecret`], zeroed when it drops (also on an early `?`
/// return and on a panic); the caller's `cells` is one too. No-op when no head site is masked.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn head_slot_fill(seq: u32, layers: u32, cells: &mut [u64]) -> Result<(), String> {
    let ks = head_unit_ks(seq, layers)?;
    let classc = cc::classc_masked();
    if ks.is_empty() && !classc {
        return Ok(());
    }
    let seed = crate::skel::attempt::seed()?;
    head_fill_cells(
        &ks,
        layers,
        cells,
        |u, nw| seed.msc_masks_in(0, HEAD_INST0 + u, 0, nw).map_err(|e| format!("head masks: {e:?}")),
        |u| {
            let (space, q) = head_scalar_key(u);
            seed.scal_words(space, q, 1).map_err(|e| format!("head scalar: {e:?}"))
        },
    )?;
    // L2b: the 41 class C homes of every layer, from the seed (space 0, `q = Q_C0 + 41 l + j`)
    if classc {
        let geo = head_geo()?;
        if cells.len() as u64 != geo.cells {
            return Err(format!("class C homes: the slot buffer has {} cells, the MSC slot {}", cells.len(), geo.cells));
        }
        classc_fill_cells(layers, geo.base, cells, |q| seed.scal_words(0, q, 1).map_err(|e| format!("class C scalar: {e:?}")))?;
    }
    Ok(())
}

/// The device-free core of [`head_slot_fill`]: `masks(u, n)` gives the `n` mask words of unit `u`
/// and `scal(u)` its 4 home scalar words (both Secret-class; each is held in a [`HostSecret`]).
pub fn head_fill_cells(
    ks: &[(&'static str, usize)],
    layers: u32,
    cells: &mut [u64],
    mut masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    if ks.is_empty() {
        return Ok(());
    }
    if schedule_ks(layers).len() as u64 > HEAD_INST0 as u64 {
        return Err(format!("head units: instance {HEAD_INST0} is taken by the weight schedule of {layers} layers"));
    }
    let geo = head_geo()?;
    let total: u64 = ks.iter().map(|x| x.1 as u64).sum();
    geo.scal_cell(total, HEAD_Q0 as u64 + ks.len() as u64 - 1, 3)?;
    if cells.len() as u64 != geo.cells {
        return Err(format!("head units: the slot buffer has {} cells, the MSC slot {}", cells.len(), geo.cells));
    }
    HEAD_FRAME.with(|f| *f.borrow_mut() = Some(head_frame_plan(ks)));
    let mut first = 0u64;
    for (u, &(_, k)) in ks.iter().enumerate() {
        let degs = head_degs(k);
        let nw = port_mask_words(&degs)?;
        let words = HostSecret::new(masks(u as u32, nw)?);
        if words.len() != nw {
            return Err(format!("head masks: {} words, unit {u} wants {nw}", words.len()));
        }
        for (j, &d) in degs.iter().enumerate() {
            let at = (geo.round_cell(first, j as u64) - geo.base) as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[at + cell_in_block(d, e, t)?] = words[mask_counter(&degs, j, e, t)? as usize];
                }
            }
        }
        let sw = HostSecret::new(scal(u as u32)?);
        if sw.len() < 4 {
            return Err(format!("head scalar: {} words, 4 wanted", sw.len()));
        }
        let at = (geo.scal_cell(total, HEAD_Q0 as u64 + u as u64, 0)? - geo.base) as usize;
        cells[at..at + 4].copy_from_slice(&sw[..4]);
        first += k as u64;
    }
    Ok(())
}

/// Refusal: the frame of the `O_end` fills differs from the frame of the `x0` claim.
pub const NAME_X0_HOME_FRAME: &str = "part 7 x0 home: the fill frame differs from the claim frame";
/// Name of the `x0` home fill (tests and refusals).
pub const NAME_X0_HOME_FILL: &str = "part 7 x0 home fill";
/// Refusal: another fill already wrote a cell of the `x0` home group.
pub const NAME_X0_HOME_OVERLAP: &str = "part 7 x0 home: another fill wrote the x0 home group";

/// Device-free core of the part 7 `x0` home fill: at exact 0xF6 with part 7 masked, the 3 words of
/// `words()` (`seed.scal_words(0, 528, 1)`, the arm's key) go to the 4-cell home group the claim reads
/// (`classa_p7_c1b::x0_home_cell_at`), cell 3 = 0. `cells` is the slot buffer indexed from `geo.base`;
/// `geo` must be the frame of `PE(1, seq, layers)`. Returns the cells written (0 off the key).
#[cfg(feature = "field_k3")]
pub fn x0_home_fill_cells(
    stmt: u8,
    seq: u32,
    layers: u32,
    geo: &HeadGeo,
    cells: &mut [u64],
    words: impl FnOnce() -> Result<Vec<u64>, String>,
) -> Result<usize, String> {
    use zkml_reduction::skel::v4v::classa_p7_c1b as p7;
    if !(zkml_reduction::resident::reduce::masked_port::p7_unified_at(stmt) && zkml_verifier::fasr_next::is_v6zk(stmt)) {
        return Ok(0);
    }
    let pe = p7::head_geo_pe(seq, layers).map_err(|r| r.why)?;
    if (geo.base, geo.cells) != (pe.base, pe.cells) || cells.len() as u64 != geo.cells {
        return Err(format!("{NAME_X0_HOME_FRAME}: fill ({}, {}) with {} cells, claim ({}, {})", geo.base, geo.cells, cells.len(), pe.base, pe.cells));
    }
    let rel = p7::x0_home_cell_at(pe, stmt).map_err(|r| r.why)? - pe.base;
    let w = HostSecret::new(words()?);
    if w.len() < 3 {
        return Err(format!("{NAME_X0_HOME_FILL}: {} words, 3 wanted", w.len()));
    }
    let at = usize::try_from(rel).map_err(|_| format!("{NAME_X0_HOME_FILL}: cell {rel}"))?;
    let dst = cells.get_mut(at..at + 4).ok_or_else(|| format!("{NAME_X0_HOME_FILL}: cell {rel} outside the slot"))?;
    if dst.iter().any(|&c| c != 0) {
        return Err(format!("{NAME_X0_HOME_OVERLAP}: cell {rel}"));
    }
    dst[..3].copy_from_slice(&w[..3]);
    dst[3] = 0;
    Ok(4)
}

/// The part 7 `x0` home fill of the `O_end` slot buffer (`commit_boundary`): the words of
/// `seed.scal_words(0, x0_home_q, 1)`, the key of the arm (`class_a_home_key(0, "x_batch", ..)`).
/// SECRET-class host copy: the 3 words live in a [`HostSecret`] (zeroed on drop and unwind).
#[cfg(all(feature = "field_k3", any(feature = "cuda", feature = "cuda_kernels")))]
pub fn x0_home_slot_fill(seq: u32, layers: u32, cells: &mut [u64]) -> Result<usize, String> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let geo = head_geo()?;
    x0_home_fill_keyed(stmt, seq, layers, &geo, cells, |space, q, n| {
        let seed = crate::skel::attempt::seed()?;
        seed.scal_words(space, q, n).map_err(|e| format!("{NAME_X0_HOME_FILL}: {e:?}"))
    })
}

/// [`x0_home_fill_cells`] with the arm's key: `words_at(space, q, 1)` at
/// `class_a_home_key(0, "x_batch", 0, 0)`, the key the claim's mask `m` comes from.
#[cfg(feature = "field_k3")]
pub fn x0_home_fill_keyed(
    stmt: u8,
    seq: u32,
    layers: u32,
    geo: &HeadGeo,
    cells: &mut [u64],
    words_at: impl FnOnce(u32, u32, u32) -> Result<Vec<u64>, String>,
) -> Result<usize, String> {
    let (space, q) = class_a_home_key(0, "x_batch", 0, 0)?;
    x0_home_fill_cells(stmt, seq, layers, geo, cells, || words_at(space, q, 1))
}

/// Device-free core of [`head_live_slot_fill`]: writes the round blocks (`Unembed` DS at
/// `[round0 - k0, round0)`, `RF`, `M`, `head_norm` in the `OE-X3` head reserve) and the O_end
/// scalar homes (`Q_M_U_RF`, `Q_M_M`, `Q_M_U_NORM`, `Q_M_X_NORM`, `Q_UNEMBED`) for live C1b
/// parts 3, 12, and 4. Every mask/scalar word buffer is held in a [`HostSecret`].
#[allow(clippy::too_many_arguments)]
pub fn head_live_fill_cells(
    seq: u32,
    layers: u32,
    n_vocab_vars: usize,
    stmt: u8,
    geo: &HeadGeo,
    cells: &mut [u64],
    mut masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use zkml_reduction::skel::mask_slot::{oend_scal_cells, Q_UNEMBED};
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    use zkml_reduction::skel::v4v::head_p312_c1b as p312;
    use zkml_reduction::skel::v4v::head_p4_c1b as p4;

    let p312_on = p312::head_p312_pair_ok_at(stmt).map_err(str::to_string)?;
    let p4_on = p4::head_p4_masked_at(stmt);
    if !p312_on && !p4_on {
        return Ok(());
    }
    if cells.len() as u64 != geo.cells {
        return Err(format!("head_live_fill: buffer {} cells, MSC slot {}", cells.len(), geo.cells));
    }
    let ks = schedule_ks(layers);
    let n_k = *ks.first().ok_or("head_live_fill: empty weight schedule")?;
    let n_s = seq.trailing_zeros() as usize;
    let first_r = p312::head_live_first_round(seq, layers, stmt)?;
    let d_rf = p312::degs_rf(n_s);
    let d_m = p312::degs_m(n_vocab_vars);
    let d_ds = p312::degs_ds(n_k, p4_on);
    let d_norm = p4::degs_norm(n_s).map_err(str::to_string)?;

    let write_blocks = |cells: &mut [u64],
                        inst: u32,
                        degs: &[usize],
                        cell_of: &dyn Fn(u64) -> u64,
                        masks: &mut dyn FnMut(u32, usize) -> Result<Vec<u64>, String>|
     -> Result<(), String> {
        let nw = port_mask_words(degs)?;
        let words = HostSecret::new(masks(inst, nw)?);
        if words.len() != nw {
            return Err(format!("head_live masks inst {inst:#x}: {} words, want {nw}", words.len()));
        }
        for (j, &d) in degs.iter().enumerate() {
            let at = (cell_of(j as u64) - geo.base) as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[at + cell_in_block(d, e, t)?] = words[mask_counter(degs, j, e, t)? as usize];
                }
            }
        }
        Ok(())
    };

    let scal_cells = oend_scal_cells(stmt);
    let write_scal = |cells: &mut [u64],
                      q: u64,
                      scal: &mut dyn FnMut(u32) -> Result<Vec<u64>, String>|
     -> Result<(), String> {
        let sw = HostSecret::new(scal(q as u32)?);
        if sw.len() < 4 {
            return Err(format!("head_live scalar q={q}: {} words, want 4", sw.len()));
        }
        let at = (geo.scal_cell_region(scal_cells, p312::OEX3_HEAD_END_MAX, q, 0)? - geo.base) as usize;
        cells[at..at + 4].copy_from_slice(&sw[..4]);
        Ok(())
    };

    if p312_on {
        if geo.round0 < n_k as u64 {
            return Err(format!("head_live_fill: round0 {} < n_k {n_k}", geo.round0));
        }
        let ds_first_abs = geo.round0 - n_k as u64;
        write_blocks(
            cells,
            p312::UNEMBED_DS_INST,
            &d_ds,
            &|j| geo.base + BLOCK_CELLS * (ds_first_abs + j),
            &mut masks,
        )?;
        let rf_first = first_r;
        let m_first = rf_first + d_rf.len() as u64;
        if m_first + d_m.len() as u64 > p312::OEX3_HEAD_END_MAX {
            return Err("head_live_fill: P312 overflows OE-X3 head reserve".into());
        }
        write_blocks(cells, p312::HEAD_LIVE_INST_RF, &d_rf, &|j| geo.round_cell(rf_first, j), &mut masks)?;
        write_blocks(cells, p312::HEAD_LIVE_INST_M, &d_m, &|j| geo.round_cell(m_first, j), &mut masks)?;
        write_scal(cells, p312::Q_M_U_RF, &mut scal)?;
        write_scal(cells, p312::Q_M_M, &mut scal)?;
    }

    if p4_on {
        let norm_first = first_r + d_rf.len() as u64 + d_m.len() as u64;
        if norm_first + d_norm.len() as u64 > p312::OEX3_HEAD_END_MAX {
            return Err("head_live_fill: P4 overflows OE-X3 head reserve".into());
        }
        write_blocks(cells, p4::HEAD_LIVE_INST_NORM, &d_norm, &|j| geo.round_cell(norm_first, j), &mut masks)?;
        write_scal(cells, p312::Q_M_U_NORM, &mut scal)?;
        write_scal(cells, p312::Q_M_X_NORM, &mut scal)?;
        write_scal(cells, Q_UNEMBED, &mut scal)?;
    }
    Ok(())
}

/// [`head_live_fill_cells`] using the active attempt seed during `commit_boundary`.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn head_live_slot_fill(seq: u32, layers: u32, cells: &mut [u64]) -> Result<(), String> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let p312_on = zkml_reduction::skel::v4v::head_p312_c1b::head_p312_pair_ok_at(stmt).map_err(str::to_string)?;
    let p4_on = zkml_reduction::skel::v4v::head_p4_c1b::head_p4_masked_at(stmt);
    if !p312_on && !p4_on {
        return Ok(());
    }
    let btab = zkml_reduction::fasr_next::c2p_verify::v4::boundary_slot_table(seq, layers)
        .ok_or_else(|| format!("head_live_slot_fill: unregistered shape (1, {seq}, {layers})"))?;
    let lc = btab
        .iter()
        .find(|s| s.name == "logit_col_0")
        .ok_or_else(|| "head_live_slot_fill: missing logit_col_0 slot".to_string())?;
    let geo = head_geo()?;
    let seed = crate::skel::attempt::seed()?;
    head_live_fill_cells(
        seq,
        layers,
        lc.log_size as usize,
        stmt,
        &geo,
        cells,
        |inst, nw| seed.msc_masks_in(0, inst, 0, nw).map_err(|e| format!("head_live masks: {e:?}")),
        |q| seed.scal_words(0, q, 1).map_err(|e| format!("head_live scalar: {e:?}")),
    )
}

/// True once a port unit of `layer` ran (the layer has a port schedule to close).
pub fn port_layer(layer: u32) -> bool {
    PORT.with(|m| m.borrow().contains_key(&layer))
}

/// The round counts of the closed port units (`inst < 256`) of `layer` in `inst` order, left in
/// place; `None` if the layer has no port schedule.
pub fn port_unit_rounds(layer: u32) -> Option<Vec<u64>> {
    PORT.with(|m| {
        m.borrow().get(&layer).map(|st| {
            let mut d: Vec<&PortClosing> = st.done.iter().filter(|c| c.place.inst < PORT_UNITS_PER_LAYER).collect();
            d.sort_by_key(|c| c.place.inst);
            d.iter().map(|c| c.point.len() as u64).collect()
        })
    })
}

thread_local! {
    static CUR_LAYER: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The layer driver names the layer it proves; port units read it (never the open map).
pub fn set_cur_layer(layer: Option<u32>) {
    CUR_LAYER.with(|c| c.set(layer));
}

/// Layer the driver set. Refused by name if none; refused if a port layer is open and differs.
pub fn take_cur_layer() -> Option<u32> {
    CUR_LAYER.with(|c| c.take())
}
pub fn no_layer_current() -> bool {
    CUR_LAYER.with(|c| c.get()).is_none()
}
/// The layer the driver set, with no open-layer check; `None` in the head port space.
pub fn cur_layer_raw() -> Option<u32> {
    CUR_LAYER.with(|c| c.get()).filter(|&l| l != HEAD_PORT_LAYER)
}
pub fn cur_layer() -> Result<u32, String> {
    let l = CUR_LAYER.with(|c| c.get()).ok_or("port layer: the layer driver set no current layer")?;
    // The head port space opens at its 1st unit and stays open to O_end, across every layer. It is a space of
    // its own, so a layer unit does not read it as an open layer. Any other open layer still refuses.
    let open: Vec<u32> =
        PORT.with(|m| m.borrow().keys().copied().filter(|&k| l == HEAD_PORT_LAYER || k != HEAD_PORT_LAYER).collect());
    if let [o] = open[..] {
        if o != l {
            return Err(format!("port layer: current layer {l} but layer {o} has the open port units"));
        }
    }
    Ok(l)
}

/// Layer of the open port unit: the one layer with a started port schedule.
/// Refused by name if none is open or more than 1 is open.
pub fn open_port_layer() -> Result<u32, String> {
    PORT.with(|m| {
        let m = m.borrow();
        let mut k = m.keys();
        match (k.next(), k.next()) {
            (Some(&l), None) => Ok(l),
            (None, _) => Err("port layer: no open port unit".into()),
            (Some(_), Some(_)) => Err(format!("port layer: {} port layers open, expected 1", m.len())),
        }
    })
}

/// End of the port part of `layer`: refused by name if a non-optional unit was not run.
/// Returns the closings in list order (for the layer's T2) and clears the layer.
pub fn port_layer_end(layer: u32) -> Result<Vec<PortClosing>, String> {
    port_layer_end_formb(layer).map(|x| x.0)
}

/// [`port_layer_end`] plus the form (b) edges of the layer.
pub fn port_layer_end_formb(layer: u32) -> Result<(Vec<PortClosing>, PortEdges), String> {
    let list = port_list_of(layer);
    PORT.with(|m| -> Result<(Vec<PortClosing>, PortEdges), String> {
        let mut st = m.borrow_mut().remove(&layer).ok_or("port schedule: layer not started")?;
        let seq_end = if layer != HEAD_PORT_LAYER && !st.p13_opened.is_empty() {
            PORT_UNITS_PER_LAYER as usize
        } else {
            list.len()
        };
        if st.pos < seq_end && list[st.pos..seq_end].iter().any(|x| !x.2) {
            return Err(format!("port schedule: layer {layer} ended after {} of the units", st.inst));
        }
        let had_sched = SCHED.with(|s| s.borrow_mut().remove(&layer)).is_some();
        let x7_down = X7_DOWN.with(|s| s.borrow_mut().remove(&layer));
        if had_sched && st.pos < seq_end {
            return Err(format!("{NAME_ABSENT_UNIT}: layer {layer} ended at unit {} {}", st.inst, list[st.pos].0));
        }
        if layer != HEAD_PORT_LAYER && !st.p13_opened.is_empty() {
            if had_sched {
                p13_units_complete(layer, &st.p13_opened, x7_down)?;
            }
            st.done.sort_by_key(|c| c.place.inst);
            let max_inst = st.p13_opened.keys().next_back().copied().unwrap_or(0) as usize;
            if st.sites.len() <= max_inst {
                st.sites.resize(max_inst + 1, "");
            }
            for (&inst, &site) in &st.p13_opened {
                st.sites[inst as usize] = site;
            }
        }
        let mut e = st.edges;
        e.sites = st.sites;
        Ok((st.done, e))
    })
}

#[cfg(test)]
pub(crate) fn port_closings_take_for_test(layer: u32) -> Result<(Vec<PortClosing>, PortEdges), String> {
    PORT.with(|m| -> Result<(Vec<PortClosing>, PortEdges), String> {
        let mut st = m.borrow_mut().remove(&layer).ok_or("port schedule: layer not started")?;
        SCHED.with(|s| s.borrow_mut().remove(&layer));
        st.done.sort_by_key(|c| c.place.inst);
        if !st.p13_opened.is_empty() {
            let max_inst = st.p13_opened.keys().next_back().copied().unwrap_or(0) as usize;
            if st.sites.len() <= max_inst {
                st.sites.resize(max_inst + 1, "");
            }
            for (&inst, &site) in &st.p13_opened {
                st.sites[inst as usize] = site;
            }
        }
        let mut e = st.edges;
        e.sites = st.sites;
        Ok((st.done, e))
    })
}

/// Form (b) of P-PROOF-481, class B: a masked final read as the input claim of a masked port
/// unit of the same layer (source site, final index, receiving site). Closed list; class C
/// (into a weight matmul) is not in it and keeps the named refusal of the column term.
pub const FORMB_EDGES: [(&str, usize, &str); 7] = [
    ("scores_mm", 0, "q_join"),
    ("scores_mm", 1, "k_batch"),
    ("av_mm", 1, "v_batch"),
    ("normed_wide_join", 0, "mlp_norm"),
    ("normed_batch", 0, "mlp_norm"),
    ("mlp_norm", 0, "x2_batch"),
    ("n1_norm", 0, "x_batch"),
];
/// Class B finals of 1 layer with every optional unit present: 128 + 128 + 32 + 3.
pub const FORMB_B_PER_LAYER: usize = 291;
pub const NAME_EDGE_UNBOUND: &str = "form (b): a class B final is not bound by its receiving unit";
pub const NAME_EDGE_SITE: &str = "form (b): an edge outside the closed class B list";
pub const NAME_EDGE_COUNT: &str = "form (b): class B final count of the layer";

/// Form (b) edges of 1 layer: the bound source finals and, per receiving unit, its incoming
/// edges (source instance, final index, public weight alpha^i of the input claim).
#[derive(Clone, Debug, Default)]
pub struct PortEdges {
    pub sites: Vec<&'static str>,
    pub bound: Vec<(u32, usize)>,
    pub into: std::collections::BTreeMap<u32, Vec<(u32, usize, E)>>,
    /// C1a class A: (instance, final, clear value vf, fold weight w) of each clear final.
    pub clear: Vec<(u32, usize, E, E)>,
}

impl PortEdges {
    pub fn clear_of(&self, inst: u32, atom: usize) -> Option<(E, E)> {
        self.clear.iter().find(|x| (x.0, x.1) == (inst, atom)).map(|x| (x.2, x.3))
    }
    pub fn is_bound(&self, inst: u32, atom: usize) -> bool {
        self.bound.contains(&(inst, atom))
    }
    pub fn incoming(&self, inst: u32) -> &[(u32, usize, E)] {
        self.into.get(&inst).map_or(&[], |v| v.as_slice())
    }
}

/// Bind the inputs of receiving unit `it` at `dest` (form (b)): each input (claim value,
/// weight alpha^i) that equals an unbound masked final of a closed-list source of the layer
/// becomes 1 edge (first unbound match in list order). Returns the edge count; with 1 or
/// more the caller sets the input claim of the arm (`gpu_ntt::set_msc_input_claim`).
pub fn port_edges_in(it: &PortInst, dest: &str, inputs: &[(E, E)]) -> Result<usize, String> {
    // a head unit (Z2-B) has no form (b) edge: its inputs are the claims of the head proof
    if it.layer == HEAD_PORT_LAYER {
        return Ok(0);
    }
    PORT.with(|m| -> Result<usize, String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        if st.sites.get(it.place.inst as usize) != Some(&dest) {
            return Err(format!("{NAME_EDGE_SITE}: unit {} is not {dest}", it.place.inst));
        }
        // By position, as the verifier (masked_port.rs bind_inputs): each listed edge into
        // this place reads input p and must equal the final a of its source place.
        let place = it.place.inst as usize;
        let mut got: Vec<(u32, usize, E)> = Vec::new();
        for &(s, a, _, p) in zkml_reduction::resident::reduce::masked_port::formb_edge_list_full().iter().filter(|x| x.2 == place) {
            let Some(&(value, w)) = inputs.get(p) else { continue };
            let src = st.done.iter().find(|c| c.place.inst as usize == s).filter(|_| s < place);
            let Some(c) = src.filter(|c| a < c.finals.len()) else {
                return Err(format!("{NAME_EDGE_SITE}: input {place}.{p} has no source final {s}.{a}"));
            };
            let used = st.edges.is_bound(c.place.inst, a) || st.edges.clear_of(c.place.inst, a).is_some();
            if used {
                return Err(format!("{NAME_EDGE_SITE}: final {s}.{a} is bound twice"));
            }
            if c.finals[a] != value {
                return Err(format!("{NAME_EDGE_SITE}: input {place}.{p} is not the final {s}.{a} of its tuple"));
            }
            got.push((c.place.inst, a, w));
        }
        let n = got.len();
        for &(i, a, _) in &got {
            st.edges.bound.push((i, a));
        }
        if n > 0 {
            st.edges.into.insert(it.place.inst, got);
        }
        let p13_n = crate::skel::p13_route::bind_batch(it.layer, it.place.inst as usize, dest, inputs)?;
        let idx = same_name_index(&st.sites, place);
        let c6_n = crate::gpu1to1::t39b_c6_notes::c6_bind_unit(it.layer, place, dest, idx, inputs)?;
        Ok(n + p13_n + c6_n)
    })
}

/// Index of unit `place` among the units of the same name before it (its head or kv group).
fn same_name_index(sites: &[&'static str], place: usize) -> usize {
    sites.get(place).map_or(0, |&s| sites[..place].iter().filter(|&&x| x == s).count())
}

/// `(layer, place)` of a port unit and its head (or kv group) index: the key of its C6 binding.
pub fn c6_unit_key(it: &PortInst) -> Result<(u32, usize, usize), String> {
    PORT.with(|m| {
        let m = m.borrow();
        let st = m.get(&it.layer).ok_or("port schedule: layer not started")?;
        let place = it.place.inst as usize;
        Ok((it.layer, place, same_name_index(&st.sites, place)))
    })
}

/// The class B finals the layer must bind: every final of a closed-list source whose
/// receiving site ran (normed_batch.0 only when normed_wide_join is absent).
pub fn formb_expected(e: &PortEdges, closings: &[PortClosing]) -> Vec<(u32, usize)> {
    let has = |s: &str| e.sites.contains(&s);
    let mut out = Vec::new();
    for c in closings {
        let Some(&src) = e.sites.get(c.place.inst as usize) else { continue };
        for a in 0..c.finals.len() {
            let want = FORMB_EDGES.iter().any(|&(s, x, d)| s == src && x == a && has(d))
                && !(src == "normed_batch" && has("normed_wide_join"));
            if want {
                out.push((c.place.inst, a));
            }
        }
    }
    out
}

/// The site list of form (b) is closed: every expected class B final is bound exactly once
/// and nothing else is. Returns the count bound (291 in a full layer).
pub fn formb_check(e: &PortEdges, closings: &[PortClosing]) -> Result<usize, String> {
    let mut want = formb_expected(e, closings);
    let mut have = e.bound.clone();
    want.sort_unstable();
    have.sort_unstable();
    if let Some(x) = want.iter().find(|x| !have.contains(x)) {
        return Err(format!("{NAME_EDGE_UNBOUND}: unit {} final {}", x.0, x.1));
    }
    if have.len() != want.len() || have.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("{NAME_EDGE_SITE}: {} bound, {} expected", have.len(), want.len()));
    }
    let n_in: usize = e.into.values().map(Vec::len).sum();
    if n_in != have.len() {
        return Err(format!("{NAME_EDGE_SITE}: {n_in} incoming edges for {} bound finals", have.len()));
    }
    Ok(have.len())
}

/// C1a clear finals of a listed site, ascending, by the verifier's closed list in force.
pub fn vf_atoms(site: &str) -> Vec<usize> {
    zkml_reduction::resident::reduce::masked_port::vf_atoms(site)
}
pub const NAME_VF_COUNT: &str = "C1a clear class A and C final list of the layer";

/// Record final `atom` of unit `it` as clear: value `vf`, fold weight `w` (alpha^(atom + 1)).
pub fn port_clear_set(it: &PortInst, atom: usize, vf: E, w: E) -> Result<(), String> {
    PORT.with(|m| -> Result<(), String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        let inst = it.place.inst;
        if atom >= it.atoms as usize || st.edges.is_bound(inst, atom) || st.edges.clear_of(inst, atom).is_some() {
            return Err(format!("{NAME_VF_COUNT}: unit {inst} final {atom} is bound, set twice or out of range"));
        }
        st.edges.clear.push((inst, atom, vf, w));
        Ok(())
    })
}

/// The class A list is closed: per listed site every unit has its clear final, nothing
/// else is clear, and a full layer holds 85. Returns the count.
pub fn vf_check(e: &PortEdges, closings: &[PortClosing]) -> Result<usize, String> {
    let site_of = |inst: u32| e.sites.get(inst as usize).copied();
    let mut n = 0;
    for c in closings {
        let want = site_of(c.place.inst).map(vf_atoms).unwrap_or_default();
        for a in 0..c.finals.len() {
            let clear = e.clear_of(c.place.inst, a).is_some();
            if clear != want.contains(&a) {
                return Err(format!("{NAME_VF_COUNT}: unit {} ({:?}) final {a} clear {clear}", c.place.inst, site_of(c.place.inst)));
            }
            n += usize::from(clear);
        }
    }
    if n != e.clear.len() {
        return Err(format!("{NAME_VF_COUNT}: {} recorded, {n} on closings", e.clear.len()));
    }
    Ok(n)
}

/// Part F switch on SB14[8]: STDEV's helper (zkml-verifier fasr_next), never an env flag alone.
pub fn is_part_f(stmt: &[u8]) -> bool {
    stmt.get(8).is_some_and(|&b| zkml_verifier::fasr_next::is_part_f(b))
}
