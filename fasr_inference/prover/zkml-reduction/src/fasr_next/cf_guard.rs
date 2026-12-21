use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::registration_v4::v6zk::Refusal;

/// Site of a client verifier refusal.
pub const SITE_VERIFIER: &str = "V6Guard";
/// Site of a prover refusal before the field is written.
pub const SITE_PROVER: &str = "V6ProverScreen";

/// CC-18: an E-22 row is DECLARED (a W-dependent refusal stays open).
pub const NAME_CF_ROW_DECLARED: &str = "E-22 row declared as a W-dependent refusal at statement 0xF6";
/// CC-18: a declared E-22 row has no closure record.
pub const NAME_CF_ROW_MISSING: &str = "E-22 declared row has no closure record at statement 0xF6";
/// CC-18: a closure record names a row outside the 12 declared rows.
pub const NAME_CF_ROW_UNKNOWN: &str = "closure record names a row outside the declared E-22 set at statement 0xF6";
/// CC-18: a row is closed twice.
pub const NAME_CF_ROW_DUP: &str = "E-22 row closure recorded twice at statement 0xF6";
/// CC-18: a row is closed by a route its class does not allow.
pub const NAME_CF_ROUTE: &str = "E-22 row closed by a route its class does not allow at statement 0xF6";
/// CC-18: the RMS envelope uses another `ZKML_R_FRAC` than the pin.
pub const NAME_CF_ENVELOPE_PIN: &str = "RMS envelope frac differs from the pin at statement 0xF6";
/// CC-18: the RMS envelope is not below the gate-route bound.
pub const NAME_CF_ENVELOPE_LOOSE: &str = "RMS envelope not below the gate route bound at statement 0xF6";
/// CC-18: the RMS envelope differs from the honest constant `c_r(t)`.
pub const NAME_CF_ENVELOPE_TAMPERED: &str = "RMS envelope differs from the honest constant at statement 0xF6";
/// CC-21: the O1 census has 0 rows (T-E26-9, T-E26-12: 0 rows is FAIL).
pub const NAME_CF_O1_EMPTY: &str = "O1 census has no rows at statement 0xF6";
/// CC-21: the O1 census is not 1 row per (layer, window), or a row has the wrong frac.
pub const NAME_CF_O1_SHAPE: &str = "O1 census is not 16 x 24 rows at the version-6 frac at statement 0xF6";
/// CC-21 CF-3 (row 35): the `mlp.out` spread is above the honest line.
pub const NAME_CF_DELTA: &str = "mlp.out spread above the honest line at statement 0xF6";
/// CC-21 CF-7 (row 36): the X2 operand is outside its cap.
pub const NAME_CF_X2: &str = "X2 residual operand outside its cap at statement 0xF6";
/// CC-21 CF-7 (row 37): the X3 lifted operand is outside its cap.
pub const NAME_CF_X3: &str = "X3 lifted operand outside its cap at statement 0xF6";
/// CC-21 CF-7 (row 38): the V cast output is above `V_cap(avn)`.
pub const NAME_CF_AV_CAP: &str = "attention value above V_cap(avn) at statement 0xF6";
/// CC-21 CF-7 (row 38): `avn` is outside the table, or L14 or L15 is above 27.
pub const NAME_CF_AVN: &str = "avn outside the V_cap table or L14 L15 above 27 at statement 0xF6";

/// `CLIP = 2^62 - 1`, the largest magnitude of a cast or requant output (E-26 notation).
pub const CLIP: i128 = (1 << 62) - 1;
/// Largest honest `mlp.out` spread at frac 10 (T-E26-9; frac 9 allows 18).
pub const DELTA_MAX_F10: u32 = 17;
/// The version-6 operand frac of the O1 census (A_cap `2^28`, frac 10).
pub const O1_FRAC: u32 = 10;
/// Layers and windows of the O1 census (16 x 24 rows; E-26 T-E26-9).
pub const O1_LAYERS: usize = 16;
pub const O1_WINDOWS: usize = 24;
/// `V_cap(avn)` in half units: 30, 15, 7.5 at `avn` 26, 27, 28 (E-26 (7) (iii)).
pub const fn vcap_half(avn: u32) -> Option<u32> {
    match avn {
        26 => Some(60),
        27 => Some(30),
        28 => Some(15),
        _ => None,
    }
}
/// `ZKML_R_FRAC` pin of the private profile (E-22 row 34).
pub const R_FRAC_PIN: u32 = 6;

type Key<'a> = &'a dyn Fn(u8) -> bool;

fn refuse(site: &'static str, name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site, detail: detail.into() }
}

// ---------------------------------------------------------------------------
// CC-18: the 12 declared E-22 rows
// ---------------------------------------------------------------------------

/// Class of a declared row (B13 section 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowClass {
    /// Upper side, a W-only envelope exists.
    U,
    /// Lower side, no W-only envelope: a total rule.
    L,
    /// Both sides.
    UL,
    /// Not data: a code defect or a public shape event.
    N,
}

/// How a row is closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// A registered E(W) proved inside the relation at registration.
    Envelope,
    /// A total rule inside the relation.
    TotalRule,
    /// CANNOT HAPPEN for every W of the registered class, by a derivation.
    CannotHappen,
}

/// Status of one row at the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Closed(Route),
    /// The refusal still depends on W (or on W and the prompt): a leak.
    Declared,
}

/// One closure record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowClosure {
    pub row: u8,
    pub status: Status,
}

/// The 11 declared rows and row 22 (B13 r3 summary table), with their class.
pub const E22_ROWS: [(u8, RowClass); 12] = [
    (1, RowClass::U),
    (2, RowClass::L),
    (3, RowClass::U),
    (4, RowClass::UL),
    (7, RowClass::N),
    (16, RowClass::N),
    (17, RowClass::L),
    (18, RowClass::L),
    (21, RowClass::N),
    (22, RowClass::N),
    (27, RowClass::UL),
    (29, RowClass::L),
];

/// The routes a row may use (B13 r3 summary table, column "route at version F").
/// Rows 17 and 18 are nested in row 2 at `rms.final` (a total rule). Row 29 is a range
/// check of the N3 `r` (total rule) and a public check of the constant table (cannot happen).
pub fn allowed_routes(row: u8) -> &'static [Route] {
    match row {
        1 | 3 => &[Route::Envelope],
        2 | 17 | 18 => &[Route::TotalRule],
        4 | 27 => &[Route::Envelope, Route::TotalRule],
        7 | 16 | 21 | 22 => &[Route::CannotHappen],
        29 => &[Route::TotalRule, Route::CannotHappen],
        _ => &[],
    }
}

fn rows_core(applies: Key, stmt: u8, rows: &[RowClosure], site: &'static str) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Ok(());
    }
    let mut seen = [false; 256];
    for rc in rows {
        if !E22_ROWS.iter().any(|&(r, _)| r == rc.row) {
            return Err(refuse(site, NAME_CF_ROW_UNKNOWN, format!("row {}", rc.row)));
        }
        if std::mem::replace(&mut seen[rc.row as usize], true) {
            return Err(refuse(site, NAME_CF_ROW_DUP, format!("row {}", rc.row)));
        }
        match rc.status {
            Status::Declared => return Err(refuse(site, NAME_CF_ROW_DECLARED, format!("row {}", rc.row))),
            Status::Closed(route) if !allowed_routes(rc.row).contains(&route) => {
                return Err(refuse(site, NAME_CF_ROUTE, format!("row {} route {route:?}", rc.row)));
            }
            Status::Closed(_) => {}
        }
    }
    if let Some(&(r, _)) = E22_ROWS.iter().find(|&&(r, _)| !seen[r as usize]) {
        return Err(refuse(site, NAME_CF_ROW_MISSING, format!("row {r}")));
    }
    Ok(())
}

/// CC-18 verifier: all 12 declared E-22 rows are closed, once each, by an allowed route.
pub fn check_declared_rows(stmt: u8, rows: &[RowClosure]) -> Result<(), Refusal> {
    rows_core(&is_v6zk, stmt, rows, SITE_VERIFIER)
}

/// CC-18 prover screen: the prover writes no field while a row is open.
pub fn screen_declared_rows(stmt: u8, rows: &[RowClosure]) -> Result<(), Refusal> {
    rows_core(&is_v6zk, stmt, rows, SITE_PROVER)
}

/// The honest RMS envelope `c_r = num / den` (B13 section 0, finding A): the built rule
/// `rm = round(2^k / rms) | 1` with `rm >= 2^t` gives `r rms <= 1 + 3 / (2^(t+1) - 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsEnvelope {
    pub t: u32,
    pub num: u64,
    pub den: u64,
}

impl RmsEnvelope {
    /// The honest envelope at `t`: `(2^(t+1) + 2) / (2^(t+1) - 1)` (130 / 127 at the pin).
    pub const fn honest(t: u32) -> RmsEnvelope {
        let m = 1u64 << (t + 1);
        RmsEnvelope { t, num: m + 2, den: m - 1 }
    }
}

fn envelope_core(applies: Key, stmt: u8, env: &RmsEnvelope, site: &'static str) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Ok(());
    }
    if env.t != R_FRAC_PIN {
        return Err(refuse(site, NAME_CF_ENVELOPE_PIN, format!("t {} pin {R_FRAC_PIN}", env.t)));
    }
    // The gate route needs c_r < 1.7215 (B13 B16); compare in u128, `den = 0` reads as loose.
    if env.den == 0 || (env.num as u128) * 10_000 >= 17_215 * (env.den as u128) {
        return Err(refuse(site, NAME_CF_ENVELOPE_LOOSE, format!("c_r {}/{}", env.num, env.den)));
    }
    if *env != RmsEnvelope::honest(R_FRAC_PIN) {
        return Err(refuse(site, NAME_CF_ENVELOPE_TAMPERED, format!("c_r {}/{}", env.num, env.den)));
    }
    Ok(())
}

/// CC-18 verifier: the declared RMS envelope is the honest constant of the pinned `t`.
pub fn check_rms_envelope(stmt: u8, env: &RmsEnvelope) -> Result<(), Refusal> {
    envelope_core(&is_v6zk, stmt, env, SITE_VERIFIER)
}

/// CC-18 prover screen of the same envelope.
pub fn screen_rms_envelope(stmt: u8, env: &RmsEnvelope) -> Result<(), Refusal> {
    envelope_core(&is_v6zk, stmt, env, SITE_PROVER)
}

// ---------------------------------------------------------------------------
// CC-21: the O1 honest margins (CF-3 row 35, CF-7 rows 36 to 38)
// ---------------------------------------------------------------------------

/// One O1 census row: 1 (layer, window). Scaled operand extremes carry both signs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O1Row {
    pub layer: u8,
    pub window: u8,
    /// `Delta_l` of `mlp.out` (CF-3, row 35).
    pub delta: u32,
    /// The frac the row was taken at.
    pub frac: u32,
    /// Extremes of `x_int 2^L` at X2 (row 36).
    pub x2_lo: i128,
    pub x2_hi: i128,
    /// Extremes of the lifted operand `a 2^d` at X3 (row 37).
    pub x3_lo: i128,
    pub x3_hi: i128,
    /// `avn` of the layer and the largest `|c|` of the V cast output in half units (row 38).
    pub avn: u32,
    pub c_max_half: u32,
}

/// What an accepted census shows: the worst values and the headroom to each line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O1Margins {
    pub rows: usize,
    pub max_delta: u32,
    /// Largest `|x2|` and `|x3|` scaled operand over all rows and both signs.
    pub worst_x2: i128,
    pub worst_x3: i128,
}

fn o1_core(applies: Key, stmt: u8, rep: &[O1Row], site: &'static str) -> Result<O1Margins, Refusal> {
    let none = O1Margins { rows: 0, max_delta: 0, worst_x2: 0, worst_x3: 0 };
    if !applies(stmt) {
        return Ok(none);
    }
    if rep.is_empty() {
        return Err(refuse(site, NAME_CF_O1_EMPTY, "0 rows"));
    }
    let mut seen = vec![false; O1_LAYERS * O1_WINDOWS];
    let mut m = O1Margins { rows: rep.len(), ..none };
    for r in rep {
        let (l, w) = (r.layer as usize, r.window as usize);
        if l >= O1_LAYERS || w >= O1_WINDOWS || r.frac != O1_FRAC || std::mem::replace(&mut seen[l * O1_WINDOWS + w], true) {
            return Err(refuse(site, NAME_CF_O1_SHAPE, format!("layer {l} window {w} frac {}", r.frac)));
        }
        if r.delta > DELTA_MAX_F10 {
            return Err(refuse(site, NAME_CF_DELTA, format!("layer {l} window {w} delta {}", r.delta)));
        }
        // Closed interval [-CLIP, CLIP] on both ends (Y1: -(bound + 1) is refused like bound + 1).
        if r.x2_lo < -CLIP || r.x2_hi > CLIP || r.x2_lo > r.x2_hi {
            return Err(refuse(site, NAME_CF_X2, format!("layer {l} window {w}")));
        }
        if r.x3_lo < -CLIP || r.x3_hi > CLIP || r.x3_lo > r.x3_hi {
            return Err(refuse(site, NAME_CF_X3, format!("layer {l} window {w}")));
        }
        let Some(cap) = vcap_half(r.avn) else {
            return Err(refuse(site, NAME_CF_AVN, format!("layer {l} window {w} avn {}", r.avn)));
        };
        if l >= 14 && r.avn > 27 {
            return Err(refuse(site, NAME_CF_AVN, format!("layer {l} window {w} avn {}", r.avn)));
        }
        if r.c_max_half > cap {
            return Err(refuse(site, NAME_CF_AV_CAP, format!("layer {l} window {w} c {} cap {cap}", r.c_max_half)));
        }
        m.max_delta = m.max_delta.max(r.delta);
        m.worst_x2 = m.worst_x2.max(r.x2_lo.abs()).max(r.x2_hi.abs());
        m.worst_x3 = m.worst_x3.max(r.x3_lo.abs()).max(r.x3_hi.abs());
    }
    if seen.iter().any(|&s| !s) {
        return Err(refuse(site, NAME_CF_O1_SHAPE, format!("{} of {} rows", rep.len(), O1_LAYERS * O1_WINDOWS)));
    }
    Ok(m)
}

/// CC-21 verifier: an O1 census with 16 x 24 rows, every row inside the honest lines. Returns
/// the margins (the worst values) so a caller can print the headroom.
pub fn check_o1_margins(stmt: u8, rep: &[O1Row]) -> Result<O1Margins, Refusal> {
    o1_core(&is_v6zk, stmt, rep, SITE_VERIFIER)
}

/// CC-21 prover screen of the same census.
pub fn screen_o1_margins(stmt: u8, rep: &[O1Row]) -> Result<O1Margins, Refusal> {
    o1_core(&is_v6zk, stmt, rep, SITE_PROVER)
}
