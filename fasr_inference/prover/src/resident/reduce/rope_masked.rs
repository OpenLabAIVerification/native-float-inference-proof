use super::*;
use zkml_reduction::resident::reduce::masked_port::MaskedPort;

/// Rope sites of PORT_ATOMS (1 atom each).
pub const SITES: [&str; 2] = ["q_rope", "k_rope"];

/// Names of the refusals of this unit.
pub const NAME_SITE: &str = "masked rope: site is not q_rope or k_rope";
pub const NAME_CLAIM: &str = "masked rope: claim not discharged by the weights";

/// Calls of the masked rope core (test counter; Part F off never reaches it).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub static ROPE_MASKED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Degree table of the unit: 2 everywhere, 3 at the raised round k - 1.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn rope_masked_degs(k: usize) -> Vec<usize> {
    degs_with_raise(k, 2, &[k.saturating_sub(1)])
}

/// Result of a masked rope unit: the X claim (value masked A(r)) and the wire part.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct RopeMasked {
    pub claim: EvalClaim<E>,
    pub masked: MaskedPort,
    /// The clear x_final at a listed class C site ([D22] scratch), else None.
    pub vf: Option<E>,
}

/// Schedule (`port_next`), home scalar, device masked round, closing record.
/// `x` stays on the device; `c`, `s` are the public tables.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rope_masked_core(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    layer: u32,
    site: &'static str,
) -> Result<RopeMasked, String> {
    if !SITES.contains(&site) {
        return Err(format!("{NAME_SITE}: {site}"));
    }
    if x.len() != 1usize << n_vars || y_claim.point.len() != n_vars || n_vars == 0 {
        return Err("masked rope: shape".to_string());
    }
    ROPE_MASKED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let degs = rope_masked_degs(n_vars);
    let mut it = crate::skel::msc_route::port_next(site, layer, n_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let effs = std::mem::take(&mut it.effs);
    let m = port_home_scalar(&it, 0)?;
    crate::resident::reduce::c6_unit_input_claim(&it, site, y_claim)?;
    let (mut out, run) =
        rope_masked_with(p, x, c, s, n_vars, y_claim, t, effs, m).inspect_err(|_| crate::gpu_ntt::clear_msc_input_claim())?;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[out.claim.value], run.v)?;
    let w = run.b_final.ok_or("masked rope: weight final")?;
    crate::skel::msc_route::port_phi_set(&it, w * out.claim.value);
    if let Some(&(_, vf)) = crate::resident::reduce::port_clear_fold(&it, site, t, &[Some(crate::resident::reduce::clear_of_final("rope", run.f_final, m, run.point[n_vars - 1]))])?.first() {
        (out.vf, out.claim.value) = (Some(vf), vf);
    }
    Ok(out)
}

/// A clear-arm rope input that zeroes its backing buffer on drop (return and unwind).
struct ScrubbedMatrix(crate::matmul::Matrix<B>);

impl Drop for ScrubbedMatrix {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.0.evals);
    }
}

/// Call-site arm (q_rope, k_rope): the clear rope when the masked-port statement is
/// off (bytes unchanged), else the masked core with the proof in the verifier's shape
/// (empty clear rounds, zero x_final, `masked` block). Layer from `cur_layer`.
#[allow(clippy::too_many_arguments)]
pub fn rope_port_arm(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
) -> Result<(EvalClaim<E>, zkml_reduction::stark::attn::ext::GenRopeProofExt), String> {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    let on = super::part_f_now();
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    let on = zkml_reduction::resident::reduce::masked_port::statement();
    if !on {
        // CC-44 prover mirror: refuse clear rope at statement version 6 (0xF6 / 0xF7)
        // under policy 0x07 (private profile) by exact name before any Secret D2H copy.
        let stmt_b = {
            let b = zkml_reduction::resident::reduce::masked_port::statement_byte();
            if b != 0 {
                b
            } else {
                zkml_reduction::skel::sb13().and_then(|s| s.get(8).copied()).unwrap_or(0)
            }
        };
        let priv_0x07 =
            zkml_reduction::privacy_profile::active() != zkml_verifier::profile::Profile::Open;
        if let Err(name) =
            zkml_reduction::stark::attn::ext::check_clear_rope_policy(stmt_b, priv_0x07, false)
        {
            return Err(format!("{name} ({site})"));
        }
        // Private v4 (Part F off): the q_pre/k_pre copy is Secret-class. Scrubbed on
        // return and on unwind (CC-43 interim, P1-A).
        let sec = p.materialize_secret(x);
        assert_eq!(sec.len(), 1usize << (n_row_vars + n_col_vars), "rope clear arm: shape");
        let mat = ScrubbedMatrix(crate::matmul::Matrix::new(sec.into_vec_for_scrubbed_owner(), n_row_vars, n_col_vars));
        return Ok(crate::stark::attn::ext::prove_gen_rope_chained_ext(&mat.0, c, s, y_claim, t));
    }
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    {
        let layer = crate::skel::msc_route::cur_layer()?;
        let out = rope_masked_core(p, x, c, s, n_row_vars + n_col_vars, y_claim, t, layer, site)?;
        Ok(into_proof(out))
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    {
        let _ = site;
        Err("masked rope: needs cuda_kernels + skel".to_string())
    }
}

/// The wire form the verifier arm reads: empty clear rounds, zero x_final, masked block.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn into_proof(out: RopeMasked) -> (EvalClaim<E>, zkml_reduction::stark::attn::ext::GenRopeProofExt) {
    let proof = zkml_reduction::stark::attn::ext::GenRopeProofExt {
        sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
        x_final: out.vf.unwrap_or_else(<E as ark_ff::Zero>::zero),
        masked: Some(out.masked),
    };
    (out.claim, proof)
}

/// The weight vector on the device (public data, no host copy, no upload).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn rope_w_resident(p: &mut GpuPipeline, point: &[E], c: &[B], s: &[B]) -> Result<DeviceResident<E>, String> {
    let _g = crate::profile::scope("port.rope.w_dev");
    let buf = crate::gpu1to1::a6::rope_w_dev_masked(point, c, s).map_err(|e| format!("masked rope: device weight: {e:?}"))?;
    let (ptr, len) = (buf.ptr() as usize, buf.len() * crate::gpu1to1::core::EXT_D);
    let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(buf);
    Ok(p.adopt_device_ext(crate::gpu_ntt::GpuMatrix::borrowed(ptr, len, owner), Vec::new()))
}

/// The prover math for given masks (`effs[j]` has `d'_j + 1` words: 3, and 4 at round k-1).
/// The weight vector is built on the device (public tables, no host copy).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rope_masked_with(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
) -> Result<(RopeMasked, crate::gpu_ntt::MaskedRunD), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let n = 1usize << n_vars;
    if c.len() != n || s.len() != n || x.len() != n || y_claim.point.len() != n_vars {
        return Err("masked rope: shape".to_string());
    }
    let want = rope_masked_degs(n_vars);
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("masked rope: mask degree table off (d' 2..2,3)".to_string());
    }
    let w = rope_w_resident(p, &y_claim.point, c, s)?;
    let fe = p.lift_ext_resident(x);
    // Z-L7: the device atom on x (op 0, t = n-1).
    // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
    // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
    crate::gpu_ntt::set_msc_atoms_at("rope", vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m }]);
    // `w` is public (`gen_rope_weights`); reading folded `w(r)` avoids host `rope_weights_at`.
    let run = p
        .sumcheck_resident_masked_open_d(&fe, &w, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| crate::gpu_ntt::clear_msc_atoms())?;
    if run.mu != y_claim.value {
        return Err(NAME_CLAIM.to_string());
    }
    // The device final already holds A = V + m kappa(r_t); no host add (it would count m twice).
    let a_r = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_r]);
    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds.clone(), finals: vec![a_r] };
    Ok((RopeMasked { claim: EvalClaim { point: run.point.clone(), value: a_r }, masked, vf: None }, run))
}
