//! Statement version 4 claim routing, always compiled: the port prover asks
//! here at each former Ligero opening site. Off without the `skel` feature.

use zkml_reduction::goldilocks::Ext;
use zkml_verifier::profile::Profile;

pub const OPEN_ONLY_FLAGS: [&str; 15] = [
    "ZKML_REQDEV",
    "ZKML_PORTDEV",
    "ZKML_WIT_DEV",
    "ZKML_AK3_DEVTX",
    "ZKML_WITDEV",
    "ZKML_P2GPU",
    "ZKML_FWD_LAZY_EXP",
    "ZKML_WITDEV_B1SKIP",
    "ZKML_WITDEV_HOLD",
    "ZKML_SMAXDEV",
    "ZKML_WF_ACC_PRIV",
    "ZKML_1TO1_A8_WEXP_CF",
    "ZKML_B1_DEV",
    "ZKML_P2C_DEV",
    "ZKML_FWD_HEDGE_CF",
];

/// `Ok` only under the open profile. Reads the profile itself, never through
/// `skel::open_profile_ok`, so no change of the layer gate can widen it.
pub fn open_only_at(p: Profile) -> Result<(), String> {
    if p == Profile::Open {
        Ok(())
    } else {
        Err(format!("the new-design layer runs only under the `open` privacy profile; this run is `{}`", p.name()))
    }
}

/// [`open_only_at`] at the active profile.
pub fn open_only() -> Result<(), String> {
    open_only_at(zkml_reduction::privacy_profile::active())
}

/// Without the private test records, no device path is authorized.
pub const LIFTED: [(&str, &str, &str); 0] = [];

pub fn private_lift_ok_at(name: &str, p: Profile, table: &[(&str, &str, &str)]) -> Result<(), String> {
    if table.iter().any(|(f, t, s)| *f == name && !t.is_empty() && !s.is_empty()) {
        return Ok(());
    }
    open_only_at(p)
}

/// A set open-only flag under a non-open profile, refused by name unless lifted.
pub fn flag_open_only_at(name: &str, on: bool, p: Profile) -> Result<bool, String> {
    if on {
        private_lift_ok_at(name, p, &LIFTED).map_err(|why| format!("{name} refused: {why}"))?;
    }
    Ok(on)
}

/// The value of the boolean flag `name`; a set flag under a non-open profile
/// panics by name before the path it enables runs.
pub fn flag_open_only(name: &str) -> bool {
    flag_open_only_at(name, zkml_reduction::runtime::flag(name), zkml_reduction::privacy_profile::active())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// The startup screen: the first of the 14 open-only flags that `is_set` reports,
/// under a non-open profile, is refused by name.
pub fn screen_open_only_flags_at(p: Profile, is_set: impl Fn(&str) -> bool) -> Result<(), String> {
    for n in OPEN_ONLY_FLAGS {
        flag_open_only_at(n, is_set(n), p)?;
    }
    screen_witdev_flags_at(p, &is_set)
}

/// The cast witness of a private proof (item L4) runs only held on the device: ZKML_WITDEV and ZKML_WITDEV_HOLD
/// together, with ZKML_P2GPU (the consumer) and ZKML_WIT_DEV (the held exp witness that P2GPU needs). Any other mix of
/// these under a private profile is refused by name, never an inert flag or a silent host form; ZKML_WITDEV_B1SKIP
/// (item L5) stays refused. `ZKML_B1_DEV` likewise requires `ZKML_P2GPU` and `ZKML_WIT_DEV` under private profiles.
/// The text names the profile and the flags, no value.
pub fn screen_witdev_flags_at(p: Profile, is_set: &impl Fn(&str) -> bool) -> Result<(), String> {
    if p == Profile::Open {
        return Ok(());
    }
    let (w, h, b1, b1dev) = (
        is_set("ZKML_WITDEV"),
        is_set("ZKML_WITDEV_HOLD"),
        is_set("ZKML_WITDEV_B1SKIP"),
        is_set("ZKML_B1_DEV"),
    );
    if b1dev && !b1 {
        if !is_set("ZKML_P2GPU") {
            return Err(format!("ZKML_B1_DEV refused: under the `{}` privacy profile ZKML_B1_DEV needs ZKML_P2GPU", p.name()));
        }
        if !is_set("ZKML_WIT_DEV") {
            return Err(format!("ZKML_B1_DEV refused: under the `{}` privacy profile ZKML_B1_DEV needs ZKML_WIT_DEV", p.name()));
        }
    }
    if !w && !h && !b1 {
        return Ok(());
    }
    let why = if b1 {
        Some("ZKML_WITDEV_B1SKIP stays refused")
    } else if w != h {
        Some("ZKML_WITDEV and ZKML_WITDEV_HOLD run together")
    } else if !is_set("ZKML_P2GPU") {
        Some("ZKML_WITDEV_HOLD needs ZKML_P2GPU")
    } else if !is_set("ZKML_WIT_DEV") {
        Some("ZKML_P2GPU needs ZKML_WIT_DEV")
    } else {
        None
    };
    match why {
        Some(why) => Err(format!("ZKML_WITDEV refused: under the `{}` privacy profile the device cast witness runs held only: {why}", p.name())),
        None => Ok(()),
    }
}

/// [`screen_open_only_flags_at`] on the process environment and the active profile.
pub fn screen_open_only_flags() -> Result<(), String> {
    screen_open_only_flags_at(zkml_reduction::privacy_profile::active(), zkml_reduction::runtime::flag)
}

#[cfg(feature = "skel")]
pub fn on() -> bool {
    crate::skel::v4::route::on()
}
#[cfg(not(feature = "skel"))]
pub fn on() -> bool {
    false
}

#[cfg(feature = "skel")]
pub fn claim(kind: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::route::claim(kind, point, value)
}
#[cfg(not(feature = "skel"))]
pub fn claim(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

#[cfg(feature = "skel")]
pub fn x0(point: &[Ext], value: Ext) {
    crate::skel::v4::route::x0(point, value)
}
#[cfg(not(feature = "skel"))]
pub fn x0(_: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

#[cfg(feature = "skel")]
pub fn set_layer(l: u32) {
    crate::skel::v4::route::set_layer(l)
}
#[cfg(not(feature = "skel"))]
pub fn set_layer(_: u32) {}

#[cfg(feature = "skel")]
pub fn refuse_private(site: &str) {
    crate::skel::v4::route::refuse_private(site)
}
#[cfg(not(feature = "skel"))]
pub fn refuse_private(_: &str) {}

/// Is the masked weight sum-check route (MSC, private profile) on?
#[cfg(feature = "skel")]
pub fn msc_on() -> bool {
    crate::skel::msc_route::on()
}
#[cfg(not(feature = "skel"))]
pub fn msc_on() -> bool {
    false
}

/// Offset and log size of the oracle-5 slot of a weight kind at the current layer.
#[cfg(feature = "skel")]
pub fn weight_slot(kind: &str, head: Option<(usize, usize)>) -> Option<(u64, u32)> {
    crate::skel::v4::route::weight_slot(kind, head)
}
#[cfg(not(feature = "skel"))]
pub fn weight_slot(_: &str, _: Option<(usize, usize)>) -> Option<(u64, u32)> {
    None
}

/// Private profile at statement version 4: the committed row-scale and logit-row arms go
/// through 11.4 (c2) and erratum E-18 form C (no port Ligero commitment, opening or root absorb).
#[cfg(feature = "skel")]
pub fn c2_on() -> bool {
    on() && zkml_reduction::skel::private_v4()
}
#[cfg(not(feature = "skel"))]
pub fn c2_on() -> bool {
    false
}

/// The wire stand-in of a replaced port commitment (E-18 (1), (4)): 32 zero bytes, the statement's bit.
pub fn c2_zero_commitment(hide: bool) -> zkml_reduction::hash_pcs::LigeroCommitment {
    zkml_reduction::hash_pcs::LigeroCommitment { root: [0u8; 32], hide }
}

/// S1 (E-18 (2)): the row-scale absorb; form C drops the root under [`c2_on`].
pub fn absorb_row_scale_root(
    t: &mut zkml_reduction::transcript::Transcript,
    rows: usize,
    c: &zkml_reduction::hash_pcs::LigeroCommitment,
) {
    if c2_on() {
        t.absorb_bytes(zkml_reduction::committed_rowscale::ROWSCALE_TAG);
        t.absorb_u64s(&[rows as u64]);
    } else {
        zkml_reduction::committed_rowscale::absorb_row_scale_root(t, rows, c);
    }
}

/// Y9 hand-over: the multiplicity column staged for oracle-6 slot `name`
/// (`rowscale_mult`, `logit_limb_mult`), taken once by the lookup that proves it.
/// Keyed by slot name (1 instance per proof), scrubbed when dropped or cleared.
type Mult = Vec<zkml_reduction::goldilocks::Goldilocks>;
thread_local! {
    static STAGED_MULT: std::cell::RefCell<Vec<(&'static str, Mult)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn stage_mult(name: &'static str, m: Mult) {
    STAGED_MULT.with(|c| {
        let mut c = c.borrow_mut();
        assert!(c.iter().all(|(n, _)| *n != name), "STAGED: a second multiplicity column staged for {name}");
        c.push((name, m));
    });
}

/// Takes the column once; `None` if none is staged.
pub fn take_mult(name: &str) -> Option<Mult> {
    STAGED_MULT.with(|c| {
        let mut c = c.borrow_mut();
        let i = c.iter().position(|(n, _)| *n == name)?;
        Some(c.swap_remove(i).1)
    })
}

/// Scrub and drop every staged column (proof end, clear, refusal).
pub fn clear_staged() {
    STAGED_MULT.with(|c| {
        for (_, m) in c.borrow_mut().iter_mut() {
            zkml_reduction::wipe::scrub_vec(m);
        }
        c.borrow_mut().clear();
    });
}

/// Count of columns still staged (the census row: 0 after a proof).
pub fn staged_count() -> usize {
    STAGED_MULT.with(|c| c.borrow().len())
}

/// 1 single claim on an oracle-6 multiplicity slot (`rowscale_mult`, `logit_limb_mult`).
#[cfg(feature = "skel")]
pub fn claim6(slot: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::route::claim6(slot, point, value)
}
#[cfg(not(feature = "skel"))]
pub fn claim6(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

/// A port joined opening as its (c2) linear claim (`rowscale` or `logit`), from the prover's `(z*, y)`.
#[cfg(feature = "skel")]
pub fn c2_joined(which: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::c2::joined(which, point, value).unwrap_or_else(|e| panic!("statement version 4: {e}"))
}
#[cfg(not(feature = "skel"))]
pub fn c2_joined(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

/// The version-4 guard of the private profile's secret-derived layer values (exp, casts, requant):
/// the new-design layer (`full,c2p`) under the layer gate, its C2' openings in mode 7, and the
/// weight sum-checks in MSC form D. `None` when all hold; else the refusal names the part that is off.
pub fn v4_private_path_refusal(full_c2p: bool, layer_ok: Result<(), String>, mode: u8, msc: bool) -> Option<String> {
    let mode7 = zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    let why = if !full_c2p {
        "the new-design layer (design full,c2p) is off".to_string()
    } else if let Err(e) = layer_ok {
        format!("the layer gate refuses: {e}")
    } else if mode != mode7 {
        format!("the layer's C2' openings are mode {mode}, not mode {mode7}")
    } else if !msc {
        "the weight sum-checks are not in MSC form D".to_string()
    } else {
        return None;
    };
    Some(format!("REFUSED: private weights at statement version 4 need the new-design layer path (full,c2p, C2' mode 7, MSC form D): {why}"))
}

/// [`v4_private_path_refusal`] on this run's state.
pub fn v4_private_path() -> Result<(), String> {
    let st = zkml_reduction::skel::stages();
    match v4_private_path_refusal(
        st.full && st.c2p,
        zkml_reduction::skel::layer_profile_ok(),
        zkml_reduction::skel::c2p_mode(),
        msc_on(),
    ) {
        None => Ok(()),
        Some(e) => Err(e),
    }
}
