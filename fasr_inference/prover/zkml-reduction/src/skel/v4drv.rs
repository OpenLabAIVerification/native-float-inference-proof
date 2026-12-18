//! **The version-4 body driver** (spec v1.4.5 11.1, 11.4, 11.5, 11.7 (b)).
//!
//! The port body of the verifier runs on `t` and calls the hooks here in the
//! spec order: `SB14`, `MR14` (before P1), `BR14` (first P2 event), P2 and the
//! P4 begin and finish of each layer, then, after the embed gather, the
//! collected port claims and `O_end`. Every hook forwards to the one
//! [`V4Verifier`] of the proof; the first refusal is kept with its site and
//! every later hook fails closed. No version-3 opening path is reachable
//! from here: the layer opening is RPCS-V's, the port has no Ligero.

use std::cell::RefCell;

use crate::fasr_next::c2p_verify::{Claim, Commitment, Statement};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::skel::v4port;
use crate::skel::v4v::{msc_ds, Refused, V4Verifier};
use crate::transcript::Transcript;

thread_local! {
    static DRV: RefCell<Option<V4Verifier>> = const { RefCell::new(None) };
    static FIRST: RefCell<Option<Refused>> = const { RefCell::new(None) };
    static HEADS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    /// Statement layer count `L` of the installed verifier, readable while `DRV` is borrowed.
    static LAYERS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// Model root of the last installed verifier (mode 7: the root read from the proof).
    static MODEL_ROOT: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
}

/// The model root of the last installed verifier, kept after [`take`] for `G-EW-F`.
pub fn last_model_root() -> Option<[u8; 32]> {
    MODEL_ROOT.with(|m| m.get())
}

/// The statement layer count `L` of the installed driver, if any (never borrows the driver, so it
/// is safe inside a hook). Feeds `cast_exact::n3_sink_live` on the verifier path.
pub fn installed_layers() -> Option<u32> {
    LAYERS.with(|l| l.get())
}

/// The head counts `(n_q, n_kv)` of the auditor's dims (private schedule).
pub fn set_heads(n_q: usize, n_kv: usize) {
    HEADS.with(|h| h.set(Some((n_q, n_kv))));
}

/// Private schedule (11.4 (g) after (c2)): (model, boundary, linear) claims.
pub fn private_schedule(layers: u32, n_q: usize, n_kv: usize) -> (usize, usize, usize) {
    let msc = 2 + layers as usize * (3 + 2 * n_q + 2 * n_kv);
    (0, 4, msc + 2)
}

/// Claims of the open profile at `L` layers: 7 per layer (`wq`, `wo`, `wk`,
/// `wv`, gate, up, down), unembedding, embedding and `x0` (P4A map).
pub fn open_claim_count(layers: u32) -> usize {
    7 * layers as usize + 3
}

/// Start the body of 1 proof: the verifier is built (screen and parse done)
/// and the claim sink is cleared.
pub fn install(v: V4Verifier) {
    FIRST.with(|f| *f.borrow_mut() = None);
    // L2b: a refused earlier proof of this thread must not leave class C homes for this one
    crate::skel::v4v::classc_c1b::reset();
    crate::skel::v4v::rtie_c1b::reset();
    crate::skel::v4v::head_p312_c1b::reset();
    crate::skel::v4v::head_p4_c1b::reset();
    HEADS.with(|h| h.set(None));
    v4port::begin();
    crate::skel::v4v::head_a::reset();
    // Private weights: the masked weight DS arm and its closing claims.
    msc_ds::clear();
    if v.st.hiding.weights() {
        if let Err(e) = msc_ds::begin(v.st.shape) {
            keep(e);
        }
    }
    LAYERS.with(|l| l.set(Some(v.st.layers())));
    MODEL_ROOT.with(|m| m.set(Some(v.model_record().root)));
    DRV.with(|d| *d.borrow_mut() = Some(v));
}

/// Remove the driver (the end of a proof, or a test).
pub fn take() -> Option<V4Verifier> {
    msc_ds::clear();
    // part 7: the layer record and the N3 note of this proof never reach the next one
    crate::resident::reduce::masked_port::p7_reset();
    crate::skel::v4v::head_a::reset();
    crate::skel::v4v::rtie_c1b::reset();
    crate::skel::v4v::head_p312_c1b::reset();
    crate::skel::v4v::head_p4_c1b::reset();
    LAYERS.with(|l| l.set(None));
    DRV.with(|d| d.borrow_mut().take())
}

/// Keep a refusal of a producer (the masked weight DS): later hooks fail closed.
pub fn refuse(r: Refused) {
    keep(r);
}

/// Is a driver installed on this thread?
pub fn installed() -> bool {
    DRV.with(|d| d.borrow().is_some())
}

/// The first refusal of the body, if any.
pub fn refusal() -> Option<Refused> {
    FIRST.with(|f| f.borrow().clone())
}

fn keep(r: Refused) {
    eprintln!("[V4] {}", r.line());
    FIRST.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_none() {
            *f = Some(r);
        }
    });
}

/// Run `f` on the driver. A refusal is kept and ends in `None`; after the
/// first refusal no hook runs.
pub fn with<R>(f: impl FnOnce(&mut V4Verifier) -> Result<R, Refused>) -> Option<R> {
    if refusal().is_some() {
        return None;
    }
    let r = DRV.with(|d| match d.borrow_mut().as_mut() {
        Some(v) => f(v),
        None => Err(Refused {
            site: crate::skel::v4v::V4Site::Input,
            why: "no version-4 verifier (the body ran without the file route)".into(),
        }),
    });
    match r {
        Ok(x) => Some(x),
        Err(e) => {
            keep(e);
            None
        }
    }
}

/// First event on `t`: `SB14`. It must be the statement block adopted with
/// the layer design (the 2 builders of the bytes agree).
pub fn absorb_sb14(t: &mut Transcript) -> Option<()> {
    absorb_sb14_with(t, crate::skel::sb13())
}

/// [`absorb_sb14`] against the bytes `adopted` with the layer design.
pub fn absorb_sb14_with(t: &mut Transcript, adopted: Option<&[u8]>) -> Option<()> {
    with(|v| {
        if adopted != Some(v.st.sb14().as_slice()) {
            return Err(Refused {
                site: crate::skel::v4v::V4Site::Statement,
                why: "the 2 SB14 builders differ".into(),
            });
        }
        crate::fasr_next::v6_guards::absorb_ew_digest_first(t, v.st.sb14().get(8).copied().unwrap_or(0));
        v.absorb_sb14(t)
    })
}

/// `MR14`, right after `SB14` and before P1.
pub fn absorb_mr14(t: &mut Transcript) -> Option<()> {
    with(|v| v.absorb_mr14(t))
}

/// `BR14`, the first P2 event. Private weights: `msc/root6` is 1 frame on `t`
/// right after it (spec v1.4.7 E-11), before the first `msc/mu_t`.
pub fn absorb_br14(t: &mut Transcript) -> Option<()> {
    with(|v| {
        v.absorb_br14(t)?;
        if let Some(root) = v.msc_root6() {
            use crate::fasr_next::fs::FsChain;
            crate::fasr_next::tview::TView::new(t).absorb(crate::fasr_next::tags::MSC_ROOT6, &root);
        }
        Ok(())
    })
}

/// Challenges on `t` need both roots first (O-1): the masked DS asks.
pub fn challenge_ok() -> Option<()> {
    with(|v| v.challenge_ok())
}

/// True iff a version-4 driver is installed, BR14 (`msc/root6`) is bound, and `late_root6` is off.
pub fn root6_bound() -> bool {
    if crate::fasr_next::site::late_root6() || refusal().is_some() {
        return false;
    }
    DRV.with(|d| match d.borrow().as_ref() {
        Some(v) => v.challenge_ok().is_ok() && v.msc_root6().is_some(),
        None => false,
    })
}

/// Profile and shape screen of the plaintext row scales, before any event
/// (E-14 (6)).
pub fn check_row_scales(
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| v.check_row_scales(final_rf, attn_r, mlp_rf))
}

/// `RS14`, right after `BR14` (open profile; absent at the private profile).
pub fn absorb_rs14(
    t: &mut Transcript,
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| v.absorb_rs14(t, final_rf, attn_r, mlp_rf))
}

/// Code-path guard: the operands the reduces use are the RS14 copy.
pub fn check_rs14_operands(
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| {
        if !v.rs_open() {
            return Ok(());
        }
        v.check_rs14_operand(0, final_rf)?;
        for l in 0..attn_r.len() {
            v.check_rs14_operand(1 + 2 * l, &attn_r[l])?;
            v.check_rs14_operand(2 + 2 * l, &mlp_rf[l])?;
        }
        Ok(())
    })
}

/// P2 of layer `l` (V-M2).
pub fn p2(l: u32) -> Option<()> {
    with(|v| v.p2(l))
}

/// The layer groups are deferred (`n_g >= 2`): the A14 limit event is then the
/// prefix T2 (`c2p/claims`), not `c2p/gamma` (CC-14).
pub fn layers_deferred() -> Option<bool> {
    with(|v| Ok(v.deferred()))
}

/// P4 entry of layer `l` (V-M3).
pub fn begin(l: u32) -> Option<()> {
    with(|v| v.begin(l))
}

/// Layer `l`'s derived T2 linear claims and slot groups, before its finish
/// (R14): the Record-door finish then runs the copy tie (d0 D14, D17, D20).
pub fn set_layer_lin(l: u32, derived: Vec<crate::fasr_next::c2p_verify::LinClaim>, items: Vec<crate::fasr_next::msc::TieItem>, n_lin_sched: usize) -> Option<()> {
    with(|v| v.set_layer_lin(l, derived, items, n_lin_sched))
}

/// The finish of layer `l`: its C2' opening on `C_l` (`n_g = 1`), or its
/// prefix and, at the last layer of a group, the group end right after.
pub fn finish_layer<F: FsChain>(l: u32, ch: &mut F, st: &Statement, cs: &[Commitment], claims: &[Vec<Claim>]) -> Option<()> {
    with(|v| {
        if let Some(g) = v.finish(l, ch, st, &st.params, cs, claims)? {
            v.group_end(l, g)?;
        }
        Ok(())
    })
}

/// E-18 (b)(4): the port's pad count of a joined column against E-12.
pub fn pad_check(which: crate::skel::v4port::Joined, port: usize) -> Option<()> {
    with(|v| v.pad_check(which, port))
}

/// A linear claim of a producer (mode 7: the masked sum-check closings).
pub fn lin_claim(c: crate::fasr_next::c2p_verify::LinClaim) -> Option<()> {
    with(|v| v.lin_claim(c))
}

/// The end of the body: the port's claims in producer order into `Lambda`,
/// then `O_end` on `t`, then V-M4 (every layer CLOSED, `O_end` ran once).
pub fn end(t: &mut Transcript) -> Option<()> {
    end_with(t, None).map(|_| ())
}

/// [`end`] with the parts a test door needs: the `C_end` chain, the `O_end`
/// shapes, the parameters and the claim count (`None`: no count check).
#[cfg(any(test, feature = "test-support"))]
pub struct EndDoor {
    pub p: crate::fasr_next::c2p_verify::Params,
    pub shapes: ((u32, u32), (u32, u32)),
    pub chain: Blake3Chain,
    pub want: Option<usize>,
}

#[cfg(any(test, feature = "test-support"))]
pub fn end_test(t: &mut Transcript, door: EndDoor) -> Option<[u8; 32]> {
    end_with(t, Some(door))
}

#[cfg(any(test, feature = "test-support"))]
type Door = EndDoor;
#[cfg(not(any(test, feature = "test-support")))]
type Door = std::convert::Infallible;

fn end_with(t: &mut Transcript, door: Option<Door>) -> Option<[u8; 32]> {
    let claims = match v4port::end() {
        Ok(c) => c,
        Err(w) => {
            keep(Refused { site: crate::skel::v4v::V4Site::Input, why: w });
            return None;
        }
    };
    let masked = msc_ds::take_claims();
    // Z8 (part 13): at exact 0xF6 every masked final needs its producer closing (inert elsewhere)
    let p13_layers = with(|v| Ok(v.st.layers() as usize));
    let p13_heads = HEADS.with(|h| h.get()).map(|(nq, _)| nq);
    if let Err(e) = msc_ds::p13_end_dims(p13_layers, p13_heads) {
        keep(e);
        return None;
    }
    // Z2-B: the masked head units (0xF5) close at O_end; layer closings are all taken by now.
    let head = crate::resident::reduce::masked_port::take_layer_closings(crate::skel::mask_slot::HEAD_PORT_LAYER);
    let port_closings = crate::resident::reduce::masked_port::leftover_closings();
    crate::resident::reduce::masked_port::take_closings();
    with(|v| {
        crate::resident::reduce::masked_port::unbound_closings(port_closings)
            .map_err(|why| Refused { site: crate::skel::v4v::V4Site::Statement, why })?;
        let n_head = v.bind_head(head)?;
        let n_c1b = crate::skel::v4v::c1b_oend::bind_all(v)?;
        v4port::feed(v, &claims)?;
        for c in &masked {
            v.msc_claim(c)?;
        }
        // B4 of record (L2b, E-34 r5): every class C home is in exactly 1 term of Lambda, counted
        // once all claims are in (the bind step above runs before the port and weight DS claims)
        crate::skel::v4v::classc_c1b::check_all(v)?;
        crate::skel::v4v::rtie_c1b::check_all(v)?;
        crate::skel::v4v::rtie_c1b::head_ft::check_all(v)?;

        crate::skel::v4v::classa_p7_c1b::check_all(v)?;
        // D-a: the class A homes of every layer settle once part 7 and the x0 reader are checked
        crate::skel::v4v::classa_p7_c1b::settle_homes(v)?;
        // N3 band reads and Mode T duties, counted after every claim is in
        crate::skel::v4v::n3_oend_c1b::end_checks(v)?;
        // T-O3 on the file route (a test door brings its own count).
        let mut want_total = (!v.st.hiding.weights()).then(|| open_claim_count(v.st.layers()));
        if v.st.hiding.weights() && door.is_none() {
            let Some((nq, nkv)) = HEADS.with(|h| h.get()) else {
                return Err(Refused { site: crate::skel::v4v::V4Site::Input, why: "private claim schedule: no head counts".into() });
            };
            // each masked head unit and C1b O_end binder adds its linear claim count
            let mut want = private_schedule(v.st.layers(), nq, nkv);
            let stmt_byte = v.st.sb14().get(8).copied().unwrap_or(0);
            if crate::skel::v4v::rtie_c1b::rtie_masked_at(stmt_byte) {
                // Masked RTIE replaces the clear Site::RowscaleMult boundary opening with L_T in Lambda.lin.
                want.1 = want.1.saturating_sub(1);
            }
            if crate::skel::v4v::rtie_c1b::head_ft::headft_masked_at(stmt_byte) {
                // Masked head FT replaces the 2 clear Site::LimbMult boundary openings with L_T[0..2] in Lambda.lin.
                want.1 = want.1.saturating_sub(crate::committed_logit_row::HEAD_FT_INSTANCES_V6);
            }
            if crate::skel::v4v::head_p312_c1b::head_p312_masked_at(stmt_byte) {
                // Masked Unembed DS moved out of msc_ds into head_p312_c1b (counted in n_c1b).
                want.2 = want.2.saturating_sub(1);
            }
            if crate::resident::model::sound::rowscale_batch_claims(v.st.layers() as usize, 1, stmt_byte) == 0 {
                // No clear rowscale claims remain, so Joined::RowScale is skipped.
                want.2 = want.2.saturating_sub(1);
            }
            want.2 += n_head + n_c1b;

            let stmt_byte = v.st.sb14().get(crate::skel::v4v::SB14_STMT_AT).copied().unwrap_or(0);
            if crate::resident::reduce::masked_port::p7_unified_at(stmt_byte) {
                want.1 = want.1.saturating_sub(1);
            }
            if !skip_private_tuple_guard() {
                let l = v.lambda();
                let got = (l.model.len(), l.boundary.len(), l.lin.len());
                if got != want {
                    return Err(Refused {
                        site: crate::skel::v4v::V4Site::Input,
                        why: format!("{}: (model, boundary, linear) {got:?}, schedule {want:?}", crate::skel::v4v::NAME_COUNT_SCHED),
                    });
                }
            }

            if !skip_private_oend_want() {
                want_total = Some(want.0 + want.1 + want.2);
            }
        }
        let d = match door {
            #[cfg(any(test, feature = "test-support"))]
            Some(d) => v.o_end_with(t, &d.p, d.want, Some(d.shapes), Some(d.chain))?,
            #[cfg(not(any(test, feature = "test-support")))]
            Some(d) => match d {},
            None => {
                v.o_end_with(t, &crate::fasr_next::c2p_verify::verify::SETTLED, want_total, None, None)?
            }
        };
        v.done()?;
        Ok(d)
    })
}

fn skip_private_tuple_guard() -> bool {
    #[cfg(all(test, feature = "field_k3"))]
    {
        return cc31_mutants::SKIP_TUPLE.with(|c| c.get());
    }
    #[cfg(not(all(test, feature = "field_k3")))]
    false
}

fn skip_private_oend_want() -> bool {
    #[cfg(all(test, feature = "field_k3"))]
    {
        return cc31_mutants::SKIP_OEND_WANT.with(|c| c.get());
    }
    #[cfg(not(all(test, feature = "field_k3")))]
    false
}

#[cfg(all(test, feature = "field_k3"))]
pub(crate) mod cc31_mutants {
    use std::cell::Cell;
    thread_local! {
        pub(super) static SKIP_TUPLE: Cell<bool> = const { Cell::new(false) };
        pub(super) static SKIP_OEND_WANT: Cell<bool> = const { Cell::new(false) };
    }
    pub struct Guard;
    impl Guard {
        pub fn on(skip_tuple: bool, skip_oend_want: bool) -> Self {
            SKIP_TUPLE.with(|c| c.set(skip_tuple));
            SKIP_OEND_WANT.with(|c| c.set(skip_oend_want));
            Guard
        }
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            SKIP_TUPLE.with(|c| c.set(false));
            SKIP_OEND_WANT.with(|c| c.set(false));
        }
    }
}
