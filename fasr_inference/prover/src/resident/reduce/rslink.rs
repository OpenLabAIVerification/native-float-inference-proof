use super::*;
use ark_ff::One;
use zkml_reduction::resident::reduce::masked_port::rsl_c1b::linked_byte;
use zkml_reduction::skel::mask_slot::{HeadGeo, Q_RSL0};

/// The row-weight vector of 1 linked unit as a Secret-class device block.
pub struct LinkSecrets {
    u_dev: DeviceResident<E>,
    r_r: Vec<E>,
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {

    fn zkml_1to1_rsl_u_build(eq_w: *const u64, scale_w: *const u64, n: u64, out: *mut u64, st: *mut std::ffi::c_void) -> i32;
}

/// The rows of the unit: `u = eq * scale` as a sole-owned Secret device block of `n * EXT_D` words.
/// `eq` is public. `scale` is Secret: it goes to the device through the wiped pinned ring and never
/// sits in a host staging buffer. Every device scratch is freed (Secret ones zeroed) before this
/// returns, on `Err` too. `n` need not be a power of 2 here (the caller refuses that by name).
fn build_u_block(eq: &[E], scale: &[B]) -> Result<crate::gpu_ntt::GpuMatrix, String> {
    use crate::gpu1to1::core::EXT_D;
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    let dev = |e: crate::gpu1to1::core::DevErr| format!("linked rowscale: u build refused ({e:?})");
    let n = scale.len();
    if n == 0 || eq.len() != n {
        return Err("linked rowscale: eq and scale lengths differ".to_string());
    }
    let s = Stream::main();
    let eq_dev = DevBuf::<E>::upload_on(eq, Class::Work, s).map_err(dev)?;
    let sc_dev = DevBuf::<B>::upload_on(scale, Class::Secret, s).map_err(dev)?;
    let ptr = crate::gpu1to1::fwdmod::mlpk::alloc_u64(n * EXT_D).map_err(dev)?;
    // The owner is built before anything else can fail: every later path frees and zeroes the block.
    let gm = crate::gpu_ntt::GpuMatrix::from_device_secret(ptr as usize, n * EXT_D);
    // SAFETY: eq_dev holds n ext elements, sc_dev n words, ptr n * EXT_D words, all live until after the sync.
    let rc = unsafe { zkml_1to1_rsl_u_build(eq_dev.ptr(), sc_dev.ptr(), n as u64, ptr, s.raw()) };
    if rc != 0 {
        return Err(format!("linked rowscale: rsl_u_build rc {rc}"));
    }
    s.sync().map_err(dev)?;
    Ok(gm)
}

impl LinkSecrets {
    /// H2D of public `eq(r_r)` and the Secret `scale` only, then 1 device kernel. `scale` is the unit's
    /// row scales, `r_r` the row half of the claim point. Refused by name when the length is not
    /// 2^len(r_r), or when the block is not device-resident and sole-owned. No host `u` is built; the
    /// block is Secret from its allocation and is zeroed on drop, `Err` and unwind.
    pub fn new(p: &mut GpuPipeline, scale: &[B], r_r: &[E]) -> Result<Self, String> {
        use crate::gpu1to1::core::EXT_D;
        if r_r.len() > 32 || scale.len() != 1usize << r_r.len() {
            return Err("linked rowscale: scale length is not 2^len(r_r)".to_string());
        }
        let eq = eq_weights_ext(r_r);
        let gm = build_u_block(&eq, scale)?;
        drop(eq);
        p.note_h2d_bytes(scale.len() * (EXT_D + 1) * 8);
        // An empty mirror is exact: the length comes from the device handle.
        let mut u_dev = p.adopt_device_ext(gm, Vec::new());
        if !u_dev.mark_secret() || !u_dev.is_secret() || !u_dev.on_device() {
            return Err("linked rowscale: the u block is not device-resident and sole-owned".to_string());
        }
        Ok(Self { u_dev, r_r: r_r.to_vec() })
    }

    /// The block (an operand of the masked sum-check, never read back).
    pub fn block(&self) -> &DeviceResident<E> {
        &self.u_dev
    }
}

/// The O_end home scalar `m_u` of vector `v` (space 0, group `Q_RSL0 + v`): from the seed only,
/// the 3 words are zeroed after the conversion. Refused by name outside the band of 32 groups.
pub fn u_home_scalar(v: usize) -> Result<E, String> {
    if v >= 32 {
        return Err(format!("linked rowscale: vector {v} is outside the rsl_u band of 32 groups"));
    }
    let seed = crate::skel::attempt::seed()?;
    let mut words = Vec::new();
    home_scalar_from(seed, 0, Q_RSL0 as u32 + v as u32, &mut words)
}

/// The linked unit for given masks and home scalars (no schedule call, no route). Returns the
/// `x` claim (value `A_x`), the masked body (`finals = [A_x, A_u]`) and the run.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rowscale_linked_with(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    sec: &LinkSecrets,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m_x: E,
    m_u: E,
    bind: &mut dyn FnMut(&[(E, E)]) -> Result<usize, String>,
) -> Result<(EvalClaim<E>, zkml_reduction::resident::reduce::masked_port::MaskedPort, crate::gpu_ntt::MaskedRunD), String> {
    use crate::gpu_ntt::{clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom};
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let n = n_row_vars;
    if n < 2 {
        return Err("linked rowscale: needs 2 row variables for the 2 atom rounds".to_string());
    }
    let want = matmul_masked_degs(n)?;
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("linked rowscale: mask degree table off (d' 2..2,3,3)".to_string());
    }
    let (rows, cols) = (1usize << n, 1usize << n_col_vars);
    if x.len() != rows * cols || sec.u_dev.len() != rows || n_claim.point.len() != n + n_col_vars {
        return Err("linked rowscale: shape".to_string());
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    if sec.r_r != r_r {
        return Err("linked rowscale: u was built for another point".to_string());
    }
    let xr = p.restrict_dev_point(x, r_c, rows, cols, false);
    if bind(&[(n_claim.value, E::one())])? > 0 {
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        set_msc_input_claim(n_claim.value);
    }
    // Z-L7: the device rounds carry A = V + m kappa(r_t): x (op 0) at t = n-1, u (op 1) at t = n-2.
    // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
    set_msc_atoms_at(
        "rowscale_link",
        vec![MscAtom { t: (n - 1) as u32, op: 0, m: m_x }, MscAtom { t: (n - 2) as u32, op: 1, m: m_u }],
    );
    let run = p
        .sumcheck_resident_masked_open_d(&xr, &sec.u_dev, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_atoms();
            clear_msc_input_claim();
        })?;
    let (fx, fu) = match (run.f_final, run.b_final) {
        (fx, Some(fu)) => (fx, fu),
        _ => return Err("linked rowscale: closing values not opened".to_string()),
    };
    // The device finals already hold A = V + m kappa(r_t); no host add (it would count m twice).
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fx, fu]);
    debug_assert_eq!(run.mu, n_claim.value, "linked rowscale must discharge the N claim");
    let x_point: Vec<E> = r_c.iter().chain(&run.point).copied().collect();
    let masked =
        zkml_reduction::resident::reduce::masked_port::MaskedPort { mu_t: run.mu_t, rounds: run.rounds.clone(), finals: vec![fx, fu] };
    Ok((EvalClaim { point: x_point, value: fx }, masked, run))
}

/// `L_u(v)` as the prover forms it, written from the spec (not from the verifier's builder):
/// `A_u = C 2^-k rs_v~(z) + m_u kappa(r_(n-2))`. `slot` is `(offset, log_size)` of
/// `rowscale_vec_v` in oracle 6, `cell` the home group's cell 0.
pub fn l_u_claim(
    slot: (u64, u32),
    cell: u64,
    z: &[E],
    c: E,
    frac: u32,
    kappa: E,
    a_u: E,
) -> Result<zkml_reduction::fasr_next::c2p_verify::verify::LinClaim, String> {
    use ark_ff::Field;
    use zkml_reduction::fasr_next::c2p_verify::verify::{LinClaim as CvClaim, LinTerm as CvTerm};
    use zkml_reduction::fasr_next::field::ChallengeField;
    if slot.1 as usize != z.len() {
        return Err(format!("linked rowscale: slot of {} variables, point of {}", slot.1, z.len()));
    }
    let two_k = lift(zkml_reduction::wide::pow2::<B>(frac as i32));
    let coef = c * two_k.inverse().ok_or("linked rowscale: 2^k not invertible")?;
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let g = crate::skel::v4::c2::to_gf;
    Ok(CvClaim {
        terms: vec![
            CvTerm { oracle: 6, offset: slot.0, log_size: slot.1, point: z.iter().map(|p| g(*p)).collect(), coef: g(coef) },
            CvTerm { oracle: 6, offset: cell, log_size: 2, point: vec![g(z1), g(z2)], coef: g(kappa * tail) },
        ],
        value: g(a_u),
    })
}

/// The linked unit of a port site: schedule (`port_next`), masks and home scalars from the seed,
/// the 2 masked finals, the closing of the `x` final in the layer T2 and `L_u(v)` in the route.
/// Prover twin of `masked_port::rowscale` at the linked arm.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rowscale_linked_port_arm(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    link: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
    layer: u32,
) -> Result<(EvalClaim<E>, RowscaleReduceProof), String> {
    let rs = link.ok_or("linked rowscale: no committed-scale link at the site")?;
    if rs.slot == 0 || rs.slot >= rs.fracs.len() {
        return Err(format!("linked rowscale: slot {} is not a layer norm of {} slots", rs.slot, rs.fracs.len()));
    }
    let v = rs.slot - 1;
    let degs = matmul_masked_degs(n_row_vars)?;
    let mut it = crate::skel::msc_route::port_next(site, layer, n_row_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let m_x = port_home_scalar(&it, 0)?;
    let m_u = u_home_scalar(v)?;
    let (_, r_r) = n_claim.point.split_at(n_col_vars);
    let sec = LinkSecrets::new(p, scale, r_r)?;
    let effs = std::mem::take(&mut it.effs);
    let (claim, masked, run) = rowscale_linked_with(p, x, &sec, n_row_vars, n_col_vars, n_claim, t, effs, m_x, m_u, &mut |ins| {
        crate::skel::msc_route::port_edges_in(&it, site, ins)
    })?;
    drop(sec);
    let (fx, fu) = (masked.finals[0], masked.finals[1]);
    // the layer closing holds the x final only; sigma = v - eps phi, phi = A_x A_u (both masked)
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[fx], run.v)?;
    crate::skel::msc_route::port_phi_set(&it, fx * fu);
    // the u final is homed at O_end: L_u(v) joins the O_end linear claims
    let (c, z) = zkml_reduction::committed_rowscale::fuse_eq_points(r_r, &run.point)
        .ok_or("linked rowscale: the fused point is degenerate (row-scale link point degenerate)")?;
    let lay = crate::skel::v4::end::layout().ok_or("linked rowscale: no proof-end layout")?;
    let slot = lay
        .slot(&format!("rowscale_vec_{v}"), 6)
        .map(|s| (s.offset, s.log_size))
        .ok_or_else(|| format!("linked rowscale: no oracle-6 slot rowscale_vec_{v}"))?;
    let geo = crate::skel::msc_route::head_geo()?;
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let cell = geo.scal_cell_at(stmt, HEAD_END_MAX, Q_RSL0 + v as u64, 0)?;
    let kappa = run.point[n_row_vars - 2] * (E::one() - run.point[n_row_vars - 2]);
    let c_u = l_u_claim(slot, cell, &z, c, rs.fracs[rs.slot], kappa, fu)?;
    crate::skel::v4::route::lin_claim(c_u);
    let proof = RowscaleReduceProof {
        sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: Some(masked),
    };
    Ok((claim, proof))
}

/// Head frame bound in rounds (`HEAD_CELLS / 16`), as the verifier's binder: the scalar region
/// must clear the largest head frame whatever the shape.
pub const HEAD_END_MAX: u64 = zkml_reduction::skel::mask_slot::HEAD_CELLS / zkml_reduction::skel::mask_slot::OEND_FRAME;

/// Per-site row-scale claims the linked arm does not raise: the `2 L` layer norms (the head
/// row-scale claim stays).
pub fn linked_claims_less(n_layers: usize) -> usize {
    if zkml_reduction::skel::sb13().is_some_and(linked_stmt) {
        2 * n_layers
    } else {
        0
    }
}

/// Is the linked arm in force for the statement `stmt` (SB13/SB14 bytes) of the prover?
pub fn linked_stmt(stmt: &[u8]) -> bool {
    stmt.get(8).copied().is_some_and(linked_byte)
}

/// True when the layer scales ride in clear at this proof (0xF4, or 0xF5 while part 5 is on
/// `CLEAR_AT_C1B`): Part F and not the linked arm. The proof ships empty vectors otherwise.
pub fn rs_clear_now() -> bool {
    part_f_now() && !zkml_reduction::skel::sb13().is_some_and(linked_stmt)
}

/// The `u` home groups of the O_end MSC slot buffer `cells` (the whole slot): for each of the
/// `2 L` norm vectors, the 4 words of its home scalar group `Q_RSL0 + v` from `scal(v)` (Secret-class,
/// each held in a `HostSecret`). No-op outside the linked arm. Refused by name: a buffer that is not
/// the whole slot (the head units must be masked so the buffer is allocated at the full size).
pub fn rsl_fill_cells(
    layers: u32,
    stmt: u8,
    geo: &HeadGeo,
    cells: &mut [u64],
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use crate::skel::msc_route::HostSecret;
    if !linked_byte(stmt) {
        return Ok(());
    }
    if cells.len() as u64 != geo.cells {
        return Err(format!("linked rowscale: the slot buffer has {} cells, the MSC slot {}", cells.len(), geo.cells));
    }
    for v in 0..2 * layers {
        let sw = HostSecret::new(scal(v)?);
        if sw.len() < 4 {
            return Err(format!("linked rowscale: home scalar {v}: {} words, 4 wanted", sw.len()));
        }
        let at = (geo.scal_cell_at(stmt, HEAD_END_MAX, Q_RSL0 + v as u64, 0)? - geo.base) as usize;
        cells[at..at + 4].copy_from_slice(&sw[..4]);
    }
    Ok(())
}

/// [`rsl_fill_cells`] with the seed of the attempt: the O_end mask cells of the `u` home groups.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn rsl_slot_fill(layers: u32, cells: &mut [u64]) -> Result<(), String> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    if !linked_byte(stmt) {
        return Ok(());
    }
    let geo = crate::skel::msc_route::head_geo()?;
    let seed = crate::skel::attempt::seed()?;
    rsl_fill_cells(layers, stmt, &geo, cells, |v| {
        seed.scal_words(0, Q_RSL0 as u32 + v, 1).map_err(|e| format!("linked rowscale home scalar: {e:?}"))
    })
}
