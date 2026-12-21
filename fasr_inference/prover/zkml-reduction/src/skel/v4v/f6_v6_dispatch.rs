use super::*;

pub(super) type Dispatched = (
    F6,
    std::collections::BTreeMap<u32, msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
    std::collections::BTreeMap<u32, den_p10_c1b::V6LayerDenWire>,
    Vec<crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>>,
);

pub(super) fn parse(section: &[u8], st: &V4Stmt) -> Result<Dispatched, Refused> {
    if !zkml_verifier::fasr_next::is_v6zk(st.sv.stmt_version) {
        let (f6, full, x7) = parse_f6_with_mu_ts(section, st)?;
        return Ok((f6, full, x7, std::collections::BTreeMap::new(), Vec::new()));
    }
    if st.mode != MODE_H1K3E {
        return no(V4Site::Shape, format!("{NAME_MASK_ROOT}: 0xF6 requires mode-7 private statement"));
    }
    let live_full = msc_ds::form_live_at(st.sv.stmt_version);
    let c = crate::skel::full::parse_f6_v6_t39b(st.sv.stmt_version, section, live_full)?;
    if c.sections.len() != st.layers() as usize {
        return no(
            V4Site::Shape,
            format!("{NAME_COUNT}: {} entries, statement L = {}", c.sections.len(), st.layers()),
        );
    }
    if c.n_g != st.n_g() {
        return no(V4Site::Shape, format!("{NAME_SCHEDULE}: header n_g {}, statement {}", c.n_g, st.n_g()));
    }
    for (l, s) in c.sections.iter().enumerate() {
        if !s.roots.is_empty() || !s.opens.is_empty() {
            return no(V4Site::Shape, format!("{NAME_PORT_LIGERO}: layer {l}"));
        }
    }
    let mut den_wires = std::collections::BTreeMap::new();
    for (l, d) in c.den_wires.into_iter().enumerate() {
        den_wires.insert(l as u32, d);
    }
    let f6 = F6 {
        n_g: c.n_g,
        entries: c.sections,
        model_root: c.model_root,
        boundary_root: c.boundary_root,
        mask_root: Some(c.mask_root),
        end_wire: c.end_wire,
    };
    Ok((f6, c.full_mu_ts, c.x7_fp8_mu_ts, den_wires, c.t39b_wires))
}

pub(super) fn decode_entries_v6(b: &[u8]) -> Option<Result<Vec<FullSection>, String>> {
    let mut peek = Reader::new(b);
    if peek.u32().ok()? != FORMAT_V4 {
        return None;
    }
    let count = peek.u64().ok()?;
    if count == 0 || count > MAX_LAYERS {
        return None;
    }
    peek.take(2).ok()?;
    let l0 = peek.u32().ok()?;
    let ver0 = peek.u32().ok()?;
    let byte = crate::resident::reduce::masked_port::statement_byte();
    let v6_stmt = zkml_verifier::fasr_next::is_v6zk(byte);
    if ver0 != crate::skel::full::FULL_VERSION_V6_DEN {
        if v6_stmt {
            return Some(Err(format!(
                "{}: layer {l0} entry format {ver0}",
                crate::skel::full::NAME_F6_CONTAINER
            )));
        }
        return None;
    }
    let bad = |e: zkml_verifier::wire::WireError| format!("0xF6 container 9: undecodable: {e:?}");
    let live = msc_ds::p13_receivers::full_units::form_live_now();
    let x7_live = live && crate::skel::x7_place::x7_place_live_now();
    let mut r = Reader::new(b);
    let _ = r.u32();
    let _ = r.u64();
    let _ = r.take(2);
    let mut out = Vec::with_capacity(count as usize);
    for want in 0..count as u32 {
        match (r.u32().map_err(bad), r.u32().map_err(bad)) {
            (Ok(l), Ok(v)) if l == want && v == crate::skel::full::FULL_VERSION_V6_DEN => {}
            (Ok(l), Ok(v)) => {
                return Some(Err(format!(
                    "{}: entry {want} layer {l} format {v}",
                    crate::skel::full::NAME_F6_CONTAINER
                )));
            }
            (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
        }
        match crate::skel::full::get_full_v6_body_t39b(&mut r, live, x7_live) {
            Ok((sec, _, _, _, t39b)) => {
                if let Err(e) = t39b.check_record_shape_at(byte, count as usize) {
                    return Some(Err(format!("{}: entry {want}", e.name())));
                }
                out.push(sec)
            }
            Err(e) => return Some(Err(bad(e))),
        }
    }
    Some(Ok(out))
}
