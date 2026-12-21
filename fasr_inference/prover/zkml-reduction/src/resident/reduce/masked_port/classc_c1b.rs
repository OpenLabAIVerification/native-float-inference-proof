use super::super::E;
use super::{c1b_listed, formb_layer, statement, statement_byte, ClearPart, Closing, CLOSINGS};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::skel::mask_slot::{OEND_C1B_OWNERS, OEND_SCAL_CELLS_C1B, Q_C0};
use ark_ff::{Field, One};

/// B4 of E-34 r4: a class C home cell is in exactly 1 claim of the `O_end` list (oracle 6, log
/// size 2). 0, 2 or more terms are refused by this name.
pub const NAME_C_HOME_TWICE: &str = "masked port: class C home cell not in exactly 1 claim";
/// The consumer claim of a class C weight sum-check is not the masked final of its unit.
pub const NAME_C_FINAL: &str = "masked port: class C consumer claim is not the masked final of its unit";
/// A class C weight sum-check without the masked unit at its public place, or a unit twice.
pub const NAME_C_UNIT: &str = "masked port: class C consumer has no masked unit at its public place";
/// A masked class C final that is clear, bound as a form (b) input, or has a residual claim.
pub const NAME_C_RESIDUAL: &str = "masked port: class C final is clear, bound or kept in a layer claim";
/// The activation final of a class C weight sum-check is 0: the closing weight `eps` is not derivable.
pub const NAME_C_EPS: &str = "masked port: class C weight sum-check with a zero activation final";
/// A class C home outside the owner band of `OEND_C1B_OWNERS` (a proof of more than 16 layers).
pub const NAME_C_BAND: &str = "masked port: class C home outside the class_c owner band of O_end";

/// Class C finals of 1 layer: 32 `q_rope`, 8 `k_rope`, 1 `swiglu` atom 1.
pub const CLASS_C_PER_LAYER: usize = 41;
/// Heads and kv groups of the record model (Llama 3.2 1B Instruct).
pub const N_Q_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 8;

pub fn classc_masked_at(stmt: u8) -> bool {
    (zkml_verifier::fasr_next::is_c1b(stmt) && !c1b_listed(ClearPart::ClassC)) || super::vf::v6zk_at(stmt)
}

/// [`classc_masked_at`] at the byte in force: the verifier's switch, else the prover's adopted byte.
pub fn classc_masked() -> bool {
    let b = if statement() { Some(statement_byte()) } else { crate::skel::sb13().and_then(|s| s.get(8).copied()) };
    b.is_some_and(classc_masked_at)
}

/// Is final `atom` of a unit of `kind` (the verifier site: `rope`, `hadamard`) a class C final by
/// kind? Used only to COUNT class C shaped finals; the homed set is [`class_c_table`].
fn is_class_c_kind(kind: &str, atom: usize) -> bool {
    matches!((kind, atom), ("rope", 0) | ("hadamard", 1))
}

/// The class C table of 1 layer, explicit and in `j` order: `(place, unit, index, atom)` of each of the
/// 41 finals (`swiglu` atom 1 at place 0, `q_rope` atom 0 of head `h`, `k_rope` atom 0 of group `g`).
/// Nothing is homed that is not in this table, so a new unit cannot fail open (see [`class_c_check`]).
pub fn class_c_table() -> Vec<(usize, &'static str, usize, usize)> {
    let mut t = Vec::with_capacity(CLASS_C_PER_LAYER);
    let mut push = |unit: &'static str, idx: usize, atom: usize| {
        if let Some(place) = home_place(unit, idx) {
            t.push((place, unit, idx, atom));
        }
    };
    push("swiglu", 0, 1);
    (0..N_Q_HEADS).for_each(|h| push("q_rope", h, 0));
    (0..N_KV_HEADS).for_each(|g| push("k_rope", g, 0));
    t
}

/// The table entry `(unit, index)` of final `atom` of the unit of verifier site `kind` at public
/// `place` of a layer, when it is a masked class C final at the byte in force. `None` for every
/// other final, at every byte but 0xF5 and 0xF6, and at 0xF5 while part 8 is listed.
pub fn homed_entry(place: usize, kind: &str, atom: usize) -> Option<(&'static str, usize)> {
    if !classc_masked() {
        return None;
    }
    class_c_table().into_iter().find(|&(p, u, _, a)| p == place && a == atom && super::verifier_site(u) == kind).map(|(_, u, i, _)| (u, i))
}

/// A class C final that is masked and homed at `O_end`: final `atom` of the `kind` unit at `place`.
pub fn homed_at(place: usize, kind: &str, atom: usize) -> bool {
    homed_entry(place, kind, atom).is_some()
}

/// Fail closed (E-34 N3a-C, review P2-4): with part 8 masked, a public layer that holds any class C
/// shaped final must be exactly the table. Each of the 41 places holds its unit (`port_units`) at its
/// verifier site (`formb_layer`), and no other final of the layer has the shape of a class C final (a
/// 2nd `rope` or `hadamard` unit, a new site). Else refused by [`NAME_C_UNIT`]: nothing is dropped or
/// left unbound silently. A layer with no such final homes nothing, so nothing is dropped; the B4 count
/// (41 homes per layer) then refuses the proof at the end.
pub fn class_c_check() -> Result<(), String> {
    if !classc_masked() {
        return Ok(());
    }
    let (units, sites) = (super::port_units(), formb_layer().0);
    let shaped: usize = sites.iter().map(|k| (0..if matches!(*k, "mm" | "hadamard") { 2 } else { 1 }).filter(|&a| is_class_c_kind(k, a)).count()).sum();
    if shaped == 0 {
        return Ok(());
    }
    let table = class_c_table();
    if table.len() != CLASS_C_PER_LAYER {
        return Err(format!("{NAME_C_UNIT}: the class C table holds {} finals, {CLASS_C_PER_LAYER} expected", table.len()));
    }
    for &(place, unit, idx, _) in &table {
        if units.get(place) != Some(&unit) || sites.get(place) != Some(&super::verifier_site(unit)) {
            return Err(format!("{NAME_C_UNIT}: place {place} is {:?} ({:?}), not {unit} {idx}", units.get(place), sites.get(place)));
        }
    }
    if shaped != table.len() {
        return Err(format!("{NAME_C_UNIT}: the layer holds {shaped} class C shaped finals, the table {}", table.len()));
    }
    Ok(())
}

/// Layer-local scalar index `q` (the 417 numbering of the layer slot) of every homed final of
/// the public layer, ascending. Empty unless part 8 is masked.
pub fn homed_qs() -> Vec<u64> {
    if !classc_masked() {
        return Vec::new();
    }
    let mut q = 0u64;
    let mut out = Vec::new();
    // `formb_layer().0` lists the kinds (verifier sites) of the units in public order
    for (place, kind) in formb_layer().0.into_iter().enumerate() {
        let n = if matches!(kind, "mm" | "hadamard") { 2 } else { 1 };
        for a in 0..n {
            if homed_at(place, kind, a) {
                out.push(q);
            }
            q += 1;
        }
    }
    out
}

/// The layer cell of a class C final is not read: is `cell` (oracle 1) the cell of a homed final?
pub fn layer_cell_homed(log_n: u32, cell: u64) -> bool {
    homed_qs().iter().any(|&q| crate::skel::mask_slot::scal_group_cell(log_n, q) == cell)
}

/// `j` of E-34 N7 (iv): the index of a class C final inside its layer (0 swiglu, `1 + h` of
/// `q_rope`, `33 + g` of `k_rope`). `None`: not a class C unit or an index out of the model.
pub fn home_j(unit: &str, idx: usize) -> Option<usize> {
    match unit {
        "swiglu" => (idx == 0).then_some(0),
        "q_rope" => (idx < N_Q_HEADS).then_some(1 + idx),
        "k_rope" => (idx < N_KV_HEADS).then_some(1 + N_Q_HEADS + idx),
        _ => None,
    }
}

/// The public place (index among the units of a full layer) of the unit of class C final
/// `(unit, idx)`: `swiglu` 0, `q_rope` of head `h` at `5 + 7h + 6`, `k_rope` of group `g` at
/// `5 + 7 * 32 + 3 g + 1` (`port_units`, `formb_edge_list_full`).
pub fn home_place(unit: &str, idx: usize) -> Option<usize> {
    home_j(unit, idx)?;
    Some(match unit {
        "swiglu" => 0,
        "q_rope" => 5 + 7 * idx + 6,
        _ => 5 + 7 * N_Q_HEADS + 3 * idx + 1,
    })
}

/// O_end scalar group of the class C final `j` of `layer` (E-34 N7 (iv)): `Q_C0 + 41 layer + j`.
/// Refused by name: past the class_c owner band of the O_end list.
pub fn home_q(layer: u32, j: usize) -> Result<u32, String> {
    let band = OEND_C1B_OWNERS.iter().find(|o| o.name == "class_c").ok_or("class_c owner band is missing")?;
    let q = Q_C0 + CLASS_C_PER_LAYER as u64 * layer as u64 + j as u64;
    if j >= CLASS_C_PER_LAYER || q > band.q_last {
        return Err(format!("{NAME_C_BAND}: layer {layer} j {j} q {q}, band {}..={}", band.q_first, band.q_last));
    }
    u32::try_from(q).map_err(|_| NAME_C_BAND.to_string())
}

/// First cell (oracle 6) of the home group `q` in the top-relative scalar region of the 0xF5
/// O_end slot (`base`, `cells` = the statement layout's MSC slot).
pub fn home_cell(base: u64, cells: u64, q: u32) -> Result<u64, String> {
    let region = OEND_SCAL_CELLS_C1B;
    if cells < region || q as u64 >= region / 4 {
        return Err(format!("O_end mask slot overflow: scalar region of {region} cells, slot {cells}, group {q}"));
    }
    Ok(base + cells - region + 4 * q as u64)
}

/// `(z1, z2, tail)` of a scalar group: the 4 cells `[m0, m1, m2, 0]` of `m = m0 + m1 X + m2 X^2`
/// evaluate to `m / tail` at `(z1, z2)`, `tail = (1 + X)(1 + X^2)`.
pub fn group_point() -> Result<(E, E, E), String> {
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    Ok((z1, z2, (one + x) * (one + x2)))
}

/// `ProdL1(g) = prod_j g_j (2 - g_j)`: how a shift of the claim `mu` of the sum-check reaches its
/// final running claim (the middle-node weight of each degree-2 round). Equal to
/// [`l1_prod_d`] on the all-2 table.
pub fn l1_prod(g: &[E]) -> E {
    let two = E::one() + E::one();
    g.iter().fold(E::one(), |a, r| a * *r * (two - *r))
}

/// `ProdL1(g, degs) = prod_j L1_{d_j}(g_j)`, `L1_d` the weight of node 1 of the interpolation of a
/// degree `d` round on the nodes `0..=d`: `L1_2(r) = r (2 - r)`, `L1_3(r) = r (r - 2) (r - 3) / 2`.
/// Refused by [`NAME_C_UNIT`]: a table of other length than `g`, or a degree off {2, 3}.
pub fn l1_prod_d(g: &[E], degs: &[usize]) -> Result<E, String> {
    if degs.len() != g.len() {
        return Err(format!("{NAME_C_UNIT}: degree table of {} rounds, point of {}", degs.len(), g.len()));
    }
    let (two, three) = (E::from(2u64), E::from(3u64));
    let half = two.inverse().ok_or("2 not invertible")?;
    let mut w = E::one();
    for (&r, &d) in g.iter().zip(degs) {
        w *= match d {
            2 => r * (two - r),
            3 => r * (r - two) * (r - three) * half,
            _ => return Err(format!("{NAME_C_UNIT}: round degree {d} off {{2, 3}}")),
        };
    }
    Ok(w)
}

/// Coefficient of the home term: `eps ProdL1(g, degs) kappa (1 + X)(1 + X^2)`. The group evaluates
/// to `m / tail`, so the term adds `eps ProdL1(g, degs) kappa m` to the closing sum.
pub fn home_coef(eps: E, g: &[E], degs: &[usize], kappa: E) -> Result<E, String> {
    Ok(eps * l1_prod_d(g, degs)? * kappa * group_point()?.2)
}

/// What the home term adds to the closing sum, and the prover adds to the closing value:
/// `eps ProdL1(g, degs) kappa m`.
pub fn value_delta(eps: E, g: &[E], degs: &[usize], kappa: E, m: E) -> Result<E, String> {
    Ok(eps * l1_prod_d(g, degs)? * kappa * m)
}

/// The home term of class C final `q` at oracle-6 cell `cell`.
pub fn home_term(cell: u64, coef: E) -> Result<LinTerm<E>, String> {
    let (z1, z2, _) = group_point()?;
    Ok(LinTerm { oracle: crate::fasr_next::c2p_verify::verify::ORACLE_BOUNDARY, offset: cell, log_size: 2, point: vec![z1, z2], coef })
}

/// The prover's closing claim of a weight sum-check that discharges a masked class C final:
/// the claim `claim` built on the true `x` gets the verifier's value (`+ eps ProdL1(g, degs) kappa m`)
/// and the home term on `cell`. `m` is the secret home scalar (the caller scrubs its own copy).
pub fn home_adjust(claim: LinClaim<E>, eps: E, g: &[E], degs: &[usize], kappa: E, m: E, cell: u64) -> Result<LinClaim<E>, String> {
    let mut claim = claim;
    claim.value += value_delta(eps, g, degs, kappa, m)?;
    claim.terms.push(home_term(cell, home_coef(eps, g, degs, kappa)?)?);
    Ok(claim.canonical())
}

pub fn home_c6_exclusive(stmt: u8, classc: bool, c6: bool, what: &str) -> Result<(), String> {
    if super::vf::v6zk_at(stmt) && classc && c6 {
        return Err(format!("{NAME_C_HOME_TWICE}: {what} takes a class C home and a C6 receiver"));
    }
    Ok(())
}

/// Closing at public place `place` of `layer`, in verify order (the thread's list, no copy of
/// the others). `None`: the layer has fewer closings.
pub fn layer_closing_at(layer: u32, place: usize) -> Option<Closing> {
    CLOSINGS.with(|c| c.borrow().iter().filter(|x| x.layer == Some(layer)).nth(place).cloned())
}

/// How many closings of `layer` the thread holds.
pub fn layer_closing_count(layer: u32) -> usize {
    CLOSINGS.with(|c| c.borrow().iter().filter(|x| x.layer == Some(layer)).count())
}
