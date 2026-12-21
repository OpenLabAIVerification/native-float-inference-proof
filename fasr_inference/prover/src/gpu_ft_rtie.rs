use std::ffi::c_void;

use ark_ff::Zero;
use zkml_reduction::fasr_next::field::{B, ChallengeField, canon};
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;
use zkml_reduction::fasr_next::fs::{FsChain, absorb_ext};
use zkml_reduction::fasr_next::ft::{NAME_RTIE_STMT_INERT, RtieHomePlan};
use zkml_reduction::fasr_next::ft_stack::{
    MASKED_ROUND_A, RTIE_ROUND_LAST, RtieDeepLevel, RtieMaskedProof, RtieRaggedLevel, RtieSideProof,
};
use zkml_reduction::fasr_next::tags::{
    FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND,
};

use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};

pub const RTIE_ERR_NON_CANON: u32 = 1 << 0;
pub const RTIE_ERR_WIT_RANGE: u32 = 1 << 1;
pub const RTIE_ERR_DEN_ZERO: u32 = 1 << 2;
pub const RTIE_ERR_KAP_ZERO: u32 = 1 << 3;

const RTIE_MAX_DEPTH: usize = 20;
const ROUND_TPB: usize = 128;
const MAX_ROUND_BLOCKS: usize = 256;

unsafe extern "C" {
    fn zkml_1to1_rtie_build_leaves(
        col_in: *const u64,
        p_dst: *mut u64,
        q_dst: *mut u64,
        err_flag: *mut u32,
        alpha0: u64,
        alpha1: u64,
        alpha2: u64,
        n_real: u32,
        is_tab: u32,
        max_mag_bits: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_merge_level(
        p_src: *const u64,
        q_src: *const u64,
        p_dst: *mut u64,
        q_dst: *mut u64,
        err_flag: *mut u32,
        n_out: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_unit_root(
        p_top: *const u64,
        q_top: *const u64,
        blind_cd: *const u64,
        an_ad_buf: *mut u64,
        unit_out: *mut u64,
        err_flag: *mut u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_ragged_round(
        x_arr: *const u64,
        y_arr: *const u64,
        z_arr: *const u64,
        u_mask: *const u64,
        m_poly: *const u64,
        prev_off_p: *const u64,
        prev_off_q: *const u64,
        out_msg: *mut u64,
        err_flag: *mut u32,
        z0_0: u64,
        z0_1: u64,
        z0_2: u64,
        lam0: u64,
        lam1: u64,
        lam2: u64,
        eps0: u64,
        eps1: u64,
        eps2: u64,
        is_b: u32,
        phase: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_ragged_children(
        x_arr: *const u64,
        y_arr: *const u64,
        z_arr: *const u64,
        u_mask: *const u64,
        m_poly: *const u64,
        out_ch: *mut u64,
        off_p_buf: *mut u64,
        off_q_buf: *mut u64,
        outer_eval_buf: *mut u64,
        err_flag: *mut u32,
        rho0: u64,
        rho1: u64,
        rho2: u64,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_split_pairs(
        p_in: *const u64,
        q_in: *const u64,
        p0_dst: *mut u64,
        q0_dst: *mut u64,
        p1_dst: *mut u64,
        q1_dst: *mut u64,
        n_par: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_deep_prep(
        z_coords: *const u64,
        prev_off_p: *const u64,
        prev_off_q: *const u64,
        m_polys: *const u64,
        off_in_buf: *mut u64,
        prefix_buf: *mut u64,
        suffix_buf: *mut u64,
        mu_out: *mut u64,
        err_flag: *mut u32,
        lam0: u64,
        lam1: u64,
        lam2: u64,
        j_vars: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_eq_table(
        z_coords: *const u64,
        eq_buf: *mut u64,
        err_flag: *mut u32,
        n_vars: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_deep_round(
        p0_src: *const u64,
        q0_src: *const u64,
        p1_src: *const u64,
        q1_src: *const u64,
        eq_buf: *const u64,
        u_mask: *const u64,
        part_buf: *mut u64,
        err_flag: *mut u32,
        lam0: u64,
        lam1: u64,
        lam2: u64,
        pairs: u32,
        n_blocks: u32,
        is_last: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_deep_finish_msg(
        part_buf: *const u64,
        off_in_buf: *const u64,
        prefix_buf: *mut u64,
        suffix_buf: *const u64,
        m_polys: *const u64,
        out_msg: *mut u64,
        outer_eval_buf: *mut u64,
        err_flag: *mut u32,
        eps_or_r0: u64,
        eps_or_r1: u64,
        eps_or_r2: u64,
        n_blocks: u32,
        round_idx: u32,
        is_last: u32,
        phase: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_deep_fold(
        p0_src: *const u64,
        q0_src: *const u64,
        p1_src: *const u64,
        q1_src: *const u64,
        u_mask: *const u64,
        p0_dst: *mut u64,
        q0_dst: *mut u64,
        p1_dst: *mut u64,
        q1_dst: *mut u64,
        out_ch: *mut u64,
        err_flag: *mut u32,
        r0: u64,
        r1: u64,
        r2: u64,
        pairs: u32,
        is_last: u32,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_deep_update_off(
        u_mask: *const u64,
        off_p_buf: *mut u64,
        off_q_buf: *mut u64,
        err_flag: *mut u32,
        rlast0: u64,
        rlast1: u64,
        rlast2: u64,
        xi0: u64,
        xi1: u64,
        xi2: u64,
        stream: *mut c_void,
    ) -> i32;

    fn zkml_1to1_rtie_pack_oend_homes(
        scalars_in: *const u64,
        homes_out: *mut u64,
        err_flag: *mut u32,
        n_scalars: u32,
        stream: *mut c_void,
    ) -> i32;
}

/// Secret mask bundle for one RTIE side (W or T), sampled independently of the transcript.
/// Non-cloneable and non-Debug; every field is scrubbed via volatile writes on drop.
pub struct RtieSideMasks {
    pub blind_c: Gl3,
    pub blind_d: Gl3,
    pub u_rag_a: [Gl3; 3],
    pub u_rag_b: [Gl3; 3],
    /// Degree-4 outer round mask polynomial `m0..m4` for Ragged A.
    pub m_rag_a: [Gl3; 5],
    /// Degree-4 outer round mask polynomial `m0..m4` for Ragged B.
    pub m_rag_b: [Gl3; 5],
    /// 4 child mask scalars `[u_p0, u_q0, u_p1, u_q1]` per deep level `idx = 0..depth`.
    pub u_deep: Vec<[Gl3; 4]>,
    /// Outer round mask polynomials per deep level: `m_deep[idx]` has length `idx + 1`,
    /// each padded to 5 coefficients (coeff 4 is ignored on regular degree-3 rounds).
    pub m_deep: Vec<Vec<[Gl3; 5]>>,
}

impl Drop for RtieSideMasks {
    fn drop(&mut self) {
        self.scrub_in_place();
    }
}

impl RtieSideMasks {
    /// Volatile-zero every secret scalar and vector capacity in place (called by `Drop`).
    pub fn scrub_in_place(&mut self) {
        use zkml_reduction::wipe::{scrub_bytes, scrub_vec};
        fn scrub_slice<T: Copy>(s: &mut [T]) {
            let n = std::mem::size_of_val(s);
            // SAFETY: `T: Copy` has no drop glue; volatile zeroing its byte span is valid.
            let b = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, n) };
            scrub_bytes(b);
        }
        scrub_slice(std::slice::from_mut(&mut self.blind_c));
        scrub_slice(std::slice::from_mut(&mut self.blind_d));
        scrub_slice(&mut self.u_rag_a);
        scrub_slice(&mut self.u_rag_b);
        scrub_slice(&mut self.m_rag_a);
        scrub_slice(&mut self.m_rag_b);
        scrub_vec(&mut self.u_deep);
        for v in &mut self.m_deep {
            scrub_vec(v);
        }
    }

    /// Collect all `6 + 4*depth` child mask scalars in exact `RtieHomePlan` order,
    /// inside a `SecretVec` that scrubs on drop.
    pub fn home_scalars(&self) -> zkml_reduction::wipe::SecretVec<Gl3> {
        let mut out = zkml_reduction::wipe::SecretVec::with_capacity(6 + 4 * self.u_deep.len());
        for &u in &self.u_rag_a {
            out.push(u);
        }
        for &u in &self.u_rag_b {
            out.push(u);
        }
        for u in &self.u_deep {
            for &x in u {
                out.push(x);
            }
        }
        out
    }
}

pub struct RtieGpuOut {
    pub proof: RtieMaskedProof<Gl3>,
    pub homes_dev: DevBuf<u64>,
    pub outer_evals_w_dev: DevBuf<u64>,
    pub outer_evals_t_dev: DevBuf<u64>,
}

pub(crate) fn gl3_words(v: Gl3) -> [u64; 3] {
    let c = v.coords();
    [canon(c[0]), canon(c[1]), canon(c[2])]
}

pub(crate) fn words_to_gl3(w: &[u64]) -> Result<Gl3, String> {
    if w.len() < 3 {
        return Err("rtie: short ext3 buffer".into());
    }
    let p = zkml_reduction::fasr_next::field::P;
    if w[0] >= p || w[1] >= p || w[2] >= p {
        return Err("rtie: non-canonical GPU ext3 word".into());
    }
    Gl3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])])
        .ok_or_else(|| "rtie: invalid ext3 coords".into())
}

fn pack_gl3_slice(vs: &[Gl3]) -> zkml_reduction::wipe::SecretVec<u64> {
    let mut out = zkml_reduction::wipe::SecretVec::with_capacity(vs.len() * 3);
    for &v in vs {
        for w in gl3_words(v) {
            out.push(w);
        }
    }
    out
}

fn check_rc(name: &str, rc: i32) -> Result<(), String> {
    if rc != 0 {
        Err(format!("rtie CUDA launch {name} failed: rc={rc}"))
    } else {
        Ok(())
    }
}

fn check_err_flag(stage: &str, err_buf: &DevBuf<u32>, s: Stream) -> Result<(), String> {
    let v = err_buf.download_on(s).map_err(|e| format!("rtie err download ({stage}): {e:?}"))?;
    let bits = v[0];
    if bits == 0 {
        return Ok(());
    }
    let mut reasons = Vec::new();
    if bits & RTIE_ERR_NON_CANON != 0 {
        reasons.push("NON_CANON");
    }
    if bits & RTIE_ERR_WIT_RANGE != 0 {
        reasons.push("WIT_RANGE_OR_EVEN");
    }
    if bits & RTIE_ERR_DEN_ZERO != 0 {
        reasons.push("DEN_ZERO");
    }
    if bits & RTIE_ERR_KAP_ZERO != 0 {
        reasons.push("KAPPA_ZERO");
    }
    Err(format!("rtie device refusal at {stage}: bits=0x{bits:x} ({})", reasons.join("|")))
}

pub fn pack_oend_homes_gpu(scalars: &[Gl3], s: Stream) -> Result<DevBuf<u64>, String> {
    if scalars.is_empty() || scalars.len() > 168 {
        return Err(format!("rtie pack_oend_homes: bad scalar count {}", scalars.len()));
    }
    let raw = pack_gl3_slice(scalars);
    let in_dev = DevBuf::<u64>::upload_on(&raw, Class::Secret, s)
        .map_err(|e| format!("rtie pack upload: {e:?}"))?;
    let mut out_dev = DevBuf::<u64>::uninit_on(scalars.len() * 4, Class::Secret, s)
        .map_err(|e| format!("rtie pack alloc: {e:?}"))?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, s)
        .map_err(|e| format!("rtie err alloc: {e:?}"))?;
    // the .cu entry takes at most 160 scalars per launch; 0xF6 packs 168
    let mut done = 0usize;
    while done < scalars.len() {
        let chunk = (scalars.len() - done).min(160);
        let rc = unsafe {
            zkml_1to1_rtie_pack_oend_homes(
                in_dev.ptr().add(done * 3),
                out_dev.ptr_mut().add(done * 4),
                err_buf.ptr_mut() as *mut u32,
                chunk as u32,
                s.raw(),
            )
        };
        check_rc("pack_oend_homes", rc)?;
        done += chunk;
    }
    check_err_flag("pack_oend_homes", &err_buf, s)?;
    Ok(out_dev)
}

#[allow(clippy::too_many_arguments)]
fn prove_rtie_side_gpu_dev<F: FsChain>(
    is_tab: bool,
    depth: usize,
    alpha: Gl3,
    col_dev: &DevBuf<u64>,
    masks: &RtieSideMasks,
    max_mag_bits: u32,
    raw_limb: bool,
    s: Stream,
    ch: &mut F,
) -> Result<(RtieSideProof<Gl3>, DevBuf<u64>), String> {
    if depth == 0 || depth > 20 {
        return Err(format!("rtie side depth {depth} out of 1..=20"));
    }
    let n_real = 1usize << depth;
    if col_dev.len() != n_real {
        return Err(format!("rtie side len {} != 2^{depth}", col_dev.len()));
    }
    if masks.u_deep.len() != depth || masks.m_deep.len() != depth {
        return Err("rtie masks depth mismatch".into());
    }
    for (idx, mp) in masks.m_deep.iter().enumerate() {
        if mp.len() != idx + 1 {
            return Err(format!("rtie m_deep[{idx}] len {} != {}", mp.len(), idx + 1));
        }
    }

    let mut err_buf =
        DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| format!("err alloc: {e:?}"))?;

    // Build all tree layers in Class::Secret memory: layers[depth] = leaves (2*n_real), ..., layers[0] = size 2.
    let mut p_layers: Vec<DevBuf<u64>> = Vec::with_capacity(depth + 1);
    let mut q_layers: Vec<DevBuf<u64>> = Vec::with_capacity(depth + 1);
    for lv in 0..=depth {
        let elems = 1usize << (lv + 1);
        p_layers.push(
            DevBuf::<u64>::uninit_on(elems * 3, Class::Secret, s)
                .map_err(|e| format!("p_layer[{lv}] alloc: {e:?}"))?,
        );
        q_layers.push(
            DevBuf::<u64>::uninit_on(elems * 3, Class::Secret, s)
                .map_err(|e| format!("q_layer[{lv}] alloc: {e:?}"))?,
        );
    }

    let aw = gl3_words(alpha);
    let rc = unsafe {
        crate::gpu1to1::n3_mode_t_v2_ffi::zkml_1to1_rtie_build_leaves_v2(
            col_dev.ptr(),
            p_layers[depth].ptr_mut(),
            q_layers[depth].ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            aw[0],
            aw[1],
            aw[2],
            n_real as u32,
            u32::from(is_tab),
            max_mag_bits,
            u32::from(raw_limb),
            s.raw(),
        )
    };
    check_rc("build_leaves", rc)?;
    check_err_flag("build_leaves", &err_buf, s)?;

    for lv in (0..depth).rev() {
        let n_out = 1usize << (lv + 1);
        let p_src_ptr = p_layers[lv + 1].ptr();
        let q_src_ptr = q_layers[lv + 1].ptr();
        let rc = unsafe {
            zkml_1to1_rtie_merge_level(
                p_src_ptr,
                q_src_ptr,
                p_layers[lv].ptr_mut(),
                q_layers[lv].ptr_mut(),
                err_buf.ptr_mut() as *mut u32,
                n_out as u32,
                s.raw(),
            )
        };
        check_rc("merge_level", rc)?;
    }
    check_err_flag("merge_level", &err_buf, s)?;

    let blind_dev = DevBuf::<u64>::upload_on(
        &pack_gl3_slice(&[masks.blind_c, masks.blind_d]),
        Class::Secret,
        s,
    )
    .map_err(|e| format!("blind upload: {e:?}"))?;
    let mut an_ad_buf = DevBuf::<u64>::uninit_on(8 * 3, Class::Secret, s)
        .map_err(|e| format!("an_ad alloc: {e:?}"))?;
    let mut unit_pub = DevBuf::<u64>::uninit_on(2 * 3, Class::Work, s)
        .map_err(|e| format!("unit_out alloc: {e:?}"))?;
    let rc = unsafe {
        zkml_1to1_rtie_unit_root(
            p_layers[0].ptr(),
            q_layers[0].ptr(),
            blind_dev.ptr(),
            an_ad_buf.ptr_mut(),
            unit_pub.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            s.raw(),
        )
    };
    check_rc("unit_root", rc)?;
    check_err_flag("unit_root", &err_buf, s)?;
    let unit_host = unit_pub.download_on(s).map_err(|e| format!("unit dl: {e:?}"))?;
    let unit_root = [words_to_gl3(&unit_host[0..3])?, words_to_gl3(&unit_host[3..6])?];

    // Secret device buffer collecting outer mask evaluations for all 2 + depth levels.
    let mut outer_evals_dev = DevBuf::<u64>::zeroed_on((2 + depth) * 3, Class::Secret, s)
        .map_err(|e| format!("outer_evals alloc: {e:?}"))?;
    let mut prev_off_p = DevBuf::<u64>::zeroed_on(3, Class::Secret, s)
        .map_err(|e| format!("off_p alloc: {e:?}"))?;
    let mut prev_off_q = DevBuf::<u64>::zeroed_on(3, Class::Secret, s)
        .map_err(|e| format!("off_q alloc: {e:?}"))?;
    let mut pub_msg = DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s)
        .map_err(|e| format!("pub_msg alloc: {e:?}"))?;
    let mut pub_ch = DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s)
        .map_err(|e| format!("pub_ch alloc: {e:?}"))?;

    // O5 / O8: absorb blinded unit root and squeeze zeta0.
    absorb_ext(ch, FT_ROOTS, &unit_root);
    let zeta0 = Gl3::challenge(ch, FT_STACK);

    // ---- Ragged A (is_b = 0) ----
    let ua_dev = DevBuf::<u64>::upload_on(&pack_gl3_slice(&masks.u_rag_a), Class::Secret, s)
        .map_err(|e| format!("ua upload: {e:?}"))?;
    let ma_dev = DevBuf::<u64>::upload_on(&pack_gl3_slice(&masks.m_rag_a), Class::Secret, s)
        .map_err(|e| format!("ma upload: {e:?}"))?;
    let lam_a = Gl3::challenge(ch, FT_STACK_LAM);
    let z0w = gl3_words(zeta0);
    let lam_aw = gl3_words(lam_a);
    let an_ptr = an_ad_buf.ptr();
    let ad_ptr = unsafe { an_ad_buf.ptr().add(6) };
    let d_ptr = unsafe { an_ad_buf.ptr().add(12) };
    let c_ptr = unsafe { an_ad_buf.ptr().add(18) };

    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            an_ptr,
            ad_ptr,
            d_ptr,
            ua_dev.ptr(),
            ma_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            z0w[0],
            z0w[1],
            z0w[2],
            lam_aw[0],
            lam_aw[1],
            lam_aw[2],
            0,
            0,
            0,
            0,
            0,
            s.raw(),
        )
    };
    check_rc("rag_a_mu", rc)?;
    check_err_flag("rag_a_mu", &err_buf, s)?;
    let mu_a = words_to_gl3(&pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("{e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[mu_a]);
    let eps_a = Gl3::challenge(ch, MSC_EPS);
    let eps_aw = gl3_words(eps_a);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            an_ptr,
            ad_ptr,
            d_ptr,
            ua_dev.ptr(),
            ma_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            z0w[0],
            z0w[1],
            z0w[2],
            lam_aw[0],
            lam_aw[1],
            lam_aw[2],
            eps_aw[0],
            eps_aw[1],
            eps_aw[2],
            0,
            1,
            s.raw(),
        )
    };
    check_rc("rag_a_eval", rc)?;
    check_err_flag("rag_a_eval", &err_buf, s)?;
    let ga_w = pub_msg.download_on(s).map_err(|e| format!("{e:?}"))?;
    let round_a = [
        words_to_gl3(&ga_w[0..3])?,
        words_to_gl3(&ga_w[3..6])?,
        words_to_gl3(&ga_w[6..9])?,
        words_to_gl3(&ga_w[9..12])?,
    ];
    absorb_ext(ch, SC_ROUND, &round_a);
    let rho_a = Gl3::challenge(ch, SC_CH);
    let rho_aw = gl3_words(rho_a);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_children(
            an_ptr,
            ad_ptr,
            d_ptr,
            ua_dev.ptr(),
            ma_dev.ptr(),
            pub_ch.ptr_mut(),
            prev_off_p.ptr_mut(),
            prev_off_q.ptr_mut(),
            outer_evals_dev.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rho_aw[0],
            rho_aw[1],
            rho_aw[2],
            s.raw(),
        )
    };
    check_rc("rag_a_children", rc)?;
    check_err_flag("rag_a_children", &err_buf, s)?;
    let cha_w = pub_ch.download_slice_on(0, 9, s).map_err(|e| format!("{e:?}"))?;
    let children_a = [
        words_to_gl3(&cha_w[0..3])?,
        words_to_gl3(&cha_w[3..6])?,
        words_to_gl3(&cha_w[6..9])?,
    ];
    absorb_ext(ch, FT_CHILDREN, &children_a);
    let rag_a = RtieRaggedLevel { mu_t: mu_a, round: round_a, children: children_a };

    // ---- Ragged B (is_b = 1) ----
    let ub_dev = DevBuf::<u64>::upload_on(&pack_gl3_slice(&masks.u_rag_b), Class::Secret, s)
        .map_err(|e| format!("ub upload: {e:?}"))?;
    let mb_dev = DevBuf::<u64>::upload_on(&pack_gl3_slice(&masks.m_rag_b), Class::Secret, s)
        .map_err(|e| format!("mb upload: {e:?}"))?;
    let lam_b = Gl3::challenge(ch, FT_STACK_LAM);
    let lam_bw = gl3_words(lam_b);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            p_layers[0].ptr(),
            q_layers[0].ptr(),
            c_ptr,
            ub_dev.ptr(),
            mb_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rho_aw[0],
            rho_aw[1],
            rho_aw[2],
            lam_bw[0],
            lam_bw[1],
            lam_bw[2],
            0,
            0,
            0,
            1,
            0,
            s.raw(),
        )
    };
    check_rc("rag_b_mu", rc)?;
    check_err_flag("rag_b_mu", &err_buf, s)?;
    let mu_b = words_to_gl3(&pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("{e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[mu_b]);
    let eps_b = Gl3::challenge(ch, MSC_EPS);
    let eps_bw = gl3_words(eps_b);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            p_layers[0].ptr(),
            q_layers[0].ptr(),
            c_ptr,
            ub_dev.ptr(),
            mb_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rho_aw[0],
            rho_aw[1],
            rho_aw[2],
            lam_bw[0],
            lam_bw[1],
            lam_bw[2],
            eps_bw[0],
            eps_bw[1],
            eps_bw[2],
            1,
            1,
            s.raw(),
        )
    };
    check_rc("rag_b_eval", rc)?;
    check_err_flag("rag_b_eval", &err_buf, s)?;
    let gb_w = pub_msg.download_on(s).map_err(|e| format!("{e:?}"))?;
    let round_b = [
        words_to_gl3(&gb_w[0..3])?,
        words_to_gl3(&gb_w[3..6])?,
        words_to_gl3(&gb_w[6..9])?,
        words_to_gl3(&gb_w[9..12])?,
    ];
    absorb_ext(ch, SC_ROUND, &round_b);
    let rho_b = Gl3::challenge(ch, SC_CH);
    let rho_bw = gl3_words(rho_b);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_children(
            p_layers[0].ptr(),
            q_layers[0].ptr(),
            c_ptr,
            ub_dev.ptr(),
            mb_dev.ptr(),
            pub_ch.ptr_mut(),
            prev_off_p.ptr_mut(),
            prev_off_q.ptr_mut(),
            outer_evals_dev.ptr_mut().add(3),
            err_buf.ptr_mut() as *mut u32,
            rho_bw[0],
            rho_bw[1],
            rho_bw[2],
            s.raw(),
        )
    };
    check_rc("rag_b_children", rc)?;
    check_err_flag("rag_b_children", &err_buf, s)?;
    let chb_w = pub_ch.download_slice_on(0, 9, s).map_err(|e| format!("{e:?}"))?;
    let children_b = [
        words_to_gl3(&chb_w[0..3])?,
        words_to_gl3(&chb_w[3..6])?,
        words_to_gl3(&chb_w[6..9])?,
    ];
    absorb_ext(ch, FT_CHILDREN, &children_b);
    let rag_b = RtieRaggedLevel { mu_t: mu_b, round: round_b, children: children_b };

    // ---- Deep levels idx = 0..depth (j = idx + 1 variables) ----
    let max_par = 1usize << depth;
    let mut p0_a = DevBuf::<u64>::uninit_on(max_par * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0_a = DevBuf::<u64>::uninit_on(max_par * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1_a = DevBuf::<u64>::uninit_on(max_par * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1_a = DevBuf::<u64>::uninit_on(max_par * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p0_b = DevBuf::<u64>::uninit_on((max_par / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0_b = DevBuf::<u64>::uninit_on((max_par / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1_b = DevBuf::<u64>::uninit_on((max_par / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1_b = DevBuf::<u64>::uninit_on((max_par / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut eq_buf = DevBuf::<u64>::uninit_on((max_par / 2).max(1) * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let z_dev = DevBuf::<u64>::uninit_on((depth + 1) * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut off_in_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut prefix_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut suffix_buf = DevBuf::<u64>::zeroed_on((depth + 2) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut part_buf = DevBuf::<u64>::uninit_on(4 * MAX_ROUND_BLOCKS * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;

    let mut z = vec![rho_b];
    let mut deep = Vec::with_capacity(depth);

    for idx in 0..depth {
        let j = idx + 1;
        let n_par = 1usize << j;
        let lam = Gl3::challenge(ch, FT_STACK_LAM);
        let lam_w = gl3_words(lam);

        let u_dev = DevBuf::<u64>::upload_on(&pack_gl3_slice(&masks.u_deep[idx]), Class::Secret, s)
            .map_err(|e| format!("u_deep[{idx}] upload: {e:?}"))?;
        let mut mp_flat = zkml_reduction::wipe::SecretVec::with_capacity(j * 15);
        for poly in &masks.m_deep[idx] {
            for &v in poly {
                for w in gl3_words(v) {
                    mp_flat.push(w);
                }
            }
        }
        let mp_dev = DevBuf::<u64>::upload_on(&mp_flat, Class::Secret, s)
            .map_err(|e| format!("m_deep[{idx}] upload: {e:?}"))?;
        drop(mp_flat);

        let mut z_pad = Vec::with_capacity((depth + 1) * 3);
        for &v in &z {
            z_pad.extend_from_slice(&gl3_words(v));
        }
        z_pad.resize((depth + 1) * 3, 0u64);
        z_dev.write_on(&z_pad, s).map_err(|e| format!("z upload: {e:?}"))?;
        let rc = unsafe {
            zkml_1to1_rtie_deep_prep(
                z_dev.ptr(),
                prev_off_p.ptr(),
                prev_off_q.ptr(),
                mp_dev.ptr(),
                off_in_buf.ptr_mut(),
                prefix_buf.ptr_mut(),
                suffix_buf.ptr_mut(),
                pub_msg.ptr_mut(),
                err_buf.ptr_mut() as *mut u32,
                lam_w[0],
                lam_w[1],
                lam_w[2],
                j as u32,
                s.raw(),
            )
        };
        check_rc("deep_prep", rc)?;
        check_err_flag("deep_prep", &err_buf, s)?;
        let mu_t = words_to_gl3(&pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("{e:?}"))?)?;
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        let eps_w = gl3_words(eps);

        // Split child layer idx + 1 into (p0_a, q0_a, p1_a, q1_a) of length 2^j.
        let rc = unsafe {
            zkml_1to1_rtie_split_pairs(
                p_layers[idx + 1].ptr(),
                q_layers[idx + 1].ptr(),
                p0_a.ptr_mut(),
                q0_a.ptr_mut(),
                p1_a.ptr_mut(),
                q1_a.ptr_mut(),
                n_par as u32,
                s.raw(),
            )
        };
        check_rc("split_pairs", rc)?;

        let mut rounds_mid = Vec::with_capacity(j - 1);
        let mut round_last = [Gl3::zero(); RTIE_ROUND_LAST];
        let mut y = Vec::with_capacity(j);
        let mut use_a_as_src = true;

        for round_i in 0..j {
            let is_last = round_i + 1 == j;
            let pairs = 1usize << (j - 1 - round_i);
            let rem_vars = j - 1 - round_i;
            let z_rem_ptr = unsafe { z_dev.ptr().add((round_i + 1) * 3) };
            let rc = unsafe {
                zkml_1to1_rtie_eq_table(
                    z_rem_ptr,
                    eq_buf.ptr_mut(),
                    err_buf.ptr_mut() as *mut u32,
                    rem_vars as u32,
                    s.raw(),
                )
            };
            check_rc("eq_table", rc)?;

            let n_blocks = pairs.div_ceil(ROUND_TPB).clamp(1, MAX_ROUND_BLOCKS);
            let (p0_s, q0_s, p1_s, q1_s, p0_d, q0_d, p1_d, q1_d) = if use_a_as_src {
                (
                    p0_a.ptr(),
                    q0_a.ptr(),
                    p1_a.ptr(),
                    q1_a.ptr(),
                    p0_b.ptr_mut(),
                    q0_b.ptr_mut(),
                    p1_b.ptr_mut(),
                    q1_b.ptr_mut(),
                )
            } else {
                (
                    p0_b.ptr(),
                    q0_b.ptr(),
                    p1_b.ptr(),
                    q1_b.ptr(),
                    p0_a.ptr_mut(),
                    q0_a.ptr_mut(),
                    p1_a.ptr_mut(),
                    q1_a.ptr_mut(),
                )
            };

            let rc = unsafe {
                zkml_1to1_rtie_deep_round(
                    p0_s,
                    q0_s,
                    p1_s,
                    q1_s,
                    eq_buf.ptr(),
                    u_dev.ptr(),
                    part_buf.ptr_mut(),
                    err_buf.ptr_mut() as *mut u32,
                    lam_w[0],
                    lam_w[1],
                    lam_w[2],
                    pairs as u32,
                    n_blocks as u32,
                    u32::from(is_last),
                    s.raw(),
                )
            };
            check_rc("deep_round", rc)?;

            let outer_slot = unsafe { outer_evals_dev.ptr_mut().add((2 + idx) * 3) };
            let rc = unsafe {
                zkml_1to1_rtie_deep_finish_msg(
                    part_buf.ptr(),
                    off_in_buf.ptr(),
                    prefix_buf.ptr_mut(),
                    suffix_buf.ptr(),
                    mp_dev.ptr(),
                    pub_msg.ptr_mut(),
                    outer_slot,
                    err_buf.ptr_mut() as *mut u32,
                    eps_w[0],
                    eps_w[1],
                    eps_w[2],
                    n_blocks as u32,
                    round_i as u32,
                    u32::from(is_last),
                    0,
                    s.raw(),
                )
            };
            check_rc("deep_finish_msg", rc)?;
            check_err_flag("deep_round_msg", &err_buf, s)?;

            let n_pts = if is_last { RTIE_ROUND_LAST } else { MASKED_ROUND_A };
            let msg_w = pub_msg.download_slice_on(0, n_pts * 3, s).map_err(|e| format!("{e:?}"))?;
            let mut msg_gl3 = Vec::with_capacity(n_pts);
            for slot in 0..n_pts {
                msg_gl3.push(words_to_gl3(&msg_w[slot * 3..slot * 3 + 3])?);
            }
            absorb_ext(ch, SC_ROUND, &msg_gl3);
            let r = Gl3::challenge(ch, SC_CH);
            let rw = gl3_words(r);
            y.push(r);
            if is_last {
                round_last = [msg_gl3[0], msg_gl3[1], msg_gl3[2], msg_gl3[3]];
            } else {
                rounds_mid.push([msg_gl3[0], msg_gl3[1], msg_gl3[2]]);
            }

            // Update secret prefix_m on device (phase = 1).
            let rc = unsafe {
                zkml_1to1_rtie_deep_finish_msg(
                    part_buf.ptr(),
                    off_in_buf.ptr(),
                    prefix_buf.ptr_mut(),
                    suffix_buf.ptr(),
                    mp_dev.ptr(),
                    pub_msg.ptr_mut(),
                    outer_slot,
                    err_buf.ptr_mut() as *mut u32,
                    rw[0],
                    rw[1],
                    rw[2],
                    n_blocks as u32,
                    round_i as u32,
                    u32::from(is_last),
                    1,
                    s.raw(),
                )
            };
            check_rc("deep_prefix_update", rc)?;

            // Fold (p0, q0, p1, q1) by r; at is_last emits masked children [a0', b0', a1', b1'].
            let rc = unsafe {
                zkml_1to1_rtie_deep_fold(
                    p0_s,
                    q0_s,
                    p1_s,
                    q1_s,
                    u_dev.ptr(),
                    p0_d,
                    q0_d,
                    p1_d,
                    q1_d,
                    pub_ch.ptr_mut(),
                    err_buf.ptr_mut() as *mut u32,
                    rw[0],
                    rw[1],
                    rw[2],
                    pairs as u32,
                    u32::from(is_last),
                    s.raw(),
                )
            };
            check_rc("deep_fold", rc)?;
            use_a_as_src = !use_a_as_src;
        }

        check_err_flag("deep_fold_last", &err_buf, s)?;
        let ch_w = pub_ch.download_on(s).map_err(|e| format!("{e:?}"))?;
        let children = [
            words_to_gl3(&ch_w[0..3])?,
            words_to_gl3(&ch_w[3..6])?,
            words_to_gl3(&ch_w[6..9])?,
            words_to_gl3(&ch_w[9..12])?,
        ];
        absorb_ext(ch, FT_CHILDREN, &children);
        let xi = Gl3::challenge(ch, FT_LAYER);
        let xiw = gl3_words(xi);
        let rlast_w = gl3_words(y[j - 1]);
        let rc = unsafe {
            zkml_1to1_rtie_deep_update_off(
                u_dev.ptr(),
                prev_off_p.ptr_mut(),
                prev_off_q.ptr_mut(),
                err_buf.ptr_mut() as *mut u32,
                rlast_w[0],
                rlast_w[1],
                rlast_w[2],
                xiw[0],
                xiw[1],
                xiw[2],
                s.raw(),
            )
        };
        check_rc("deep_update_off", rc)?;
        check_err_flag("deep_update_off", &err_buf, s)?;

        deep.push(RtieDeepLevel { mu_t, rounds_mid, round_last, children });
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }

    Ok((RtieSideProof { unit_root, rag_a, rag_b, deep }, outer_evals_dev))
}

#[cfg(feature = "field_k3")]
fn prove_rtie_side_dispatch_tiled<F: FsChain>(
    is_tab: bool,
    depth: usize,
    alpha: Gl3,
    col_dev: &DevBuf<u64>,
    masks: &RtieSideMasks,
    max_mag_bits: u32,
    ch: &mut F,
) -> Result<(RtieSideProof<Gl3>, DevBuf<u64>), String> {
    let eng = crate::gpu1to1::ak3::Eng::new().map_err(|e| format!("rtie tiled eng: {e:?}"))?;
    let src = RtieColTileSource { col_dev, alpha, is_tab, max_mag_bits };
    prove_rtie_side_gpu_tiled(&eng, is_tab, depth, W6_TILE_DEPTH_V6, &src, masks, ch)
}

/// Without `field_k3` there is no W6 tiled path: a depth over `RTIE_MAX_DEPTH` is refused.
#[cfg(not(feature = "field_k3"))]
fn prove_rtie_side_dispatch_tiled<F: FsChain>(
    _is_tab: bool,
    depth: usize,
    _alpha: Gl3,
    _col_dev: &DevBuf<u64>,
    _masks: &RtieSideMasks,
    _max_mag_bits: u32,
    _ch: &mut F,
) -> Result<(RtieSideProof<Gl3>, DevBuf<u64>), String> {
    Err(format!("rtie side depth {depth} over RTIE_MAX_DEPTH needs the field_k3 W6 tiled path"))
}

/// Core GPU prover for masked RTIE / head FT taking pre-uploaded `Class::Secret`
/// device columns `u_dev` (`2^n_w`, odd values `< 2^max_mag_bits`) and `m_dev` (`2^n_t`)
/// with statement gate `key`.
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_gpu_with_key_dev_bits<F: FsChain>(
    key: &dyn Fn(u8) -> bool,
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: Gl3,
    u_dev: &DevBuf<u64>,
    m_dev: &DevBuf<u64>,
    wit_masks: &RtieSideMasks,
    tab_masks: &RtieSideMasks,
    max_mag_bits: u32,
    ch: &mut F,
) -> Result<RtieGpuOut, String> {
    if !key(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }

    let tiled_t = zkml_verifier::fasr_next::is_v6_exact(stmt) && n_t > RTIE_MAX_DEPTH && n_t < 2 * W6_TILE_DEPTH_V6;
    if n_w > RTIE_MAX_DEPTH || (n_t > RTIE_MAX_DEPTH && !tiled_t) {
        return Err(format!("rtie/headft depth ({n_w}, {n_t}) exceeds RTIE_MAX_DEPTH (20)"));
    }
    let plan = RtieHomePlan::new_at(stmt, n_w, n_t).map_err(str::to_string)?;
    let s = Stream::compute();

    let w_sc = wit_masks.home_scalars();
    let t_sc = tab_masks.home_scalars();
    let mut all_scalars = zkml_reduction::wipe::SecretVec::with_capacity(w_sc.len() + t_sc.len());
    for &v in w_sc.iter() {
        all_scalars.push(v);
    }
    for &v in t_sc.iter() {
        all_scalars.push(v);
    }
    drop(w_sc);
    drop(t_sc);
    if all_scalars.len() != plan.total() {
        return Err(format!("rtie home scalar count {} != {}", all_scalars.len(), plan.total()));
    }
    let homes_dev = pack_oend_homes_gpu(&all_scalars, s)?;
    drop(all_scalars);

    // O5..O7: W side whole, then O8..O10: T side whole (same order as verify_rtie_masked_*).
    let (wit, outer_evals_w_dev) =
        prove_rtie_side_gpu_dev(false, n_w, alpha, u_dev, wit_masks, max_mag_bits, false, s, ch)?;
    let (tab, outer_evals_t_dev) = if tiled_t {
        prove_rtie_side_dispatch_tiled(true, n_t, alpha, m_dev, tab_masks, max_mag_bits, ch)?
    } else {
        prove_rtie_side_gpu_dev(true, n_t, alpha, m_dev, tab_masks, max_mag_bits, false, s, ch)?
    };

    Ok(RtieGpuOut {
        proof: RtieMaskedProof { wit, tab, m_at_present: false },
        homes_dev,
        outer_evals_w_dev,
        outer_evals_t_dev,
    })
}

/// Core GPU prover for Parts 9 & 11 masked RTIE taking pre-uploaded `Class::Secret`
/// device columns `u_dev` (`2^n_w`) and `m_dev` (`2^n_t`) with statement gate `key`.
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_gpu_with_key_dev<F: FsChain>(
    key: &dyn Fn(u8) -> bool,
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: Gl3,
    u_dev: &DevBuf<u64>,
    m_dev: &DevBuf<u64>,
    wit_masks: &RtieSideMasks,
    tab_masks: &RtieSideMasks,
    ch: &mut F,
) -> Result<RtieGpuOut, String> {
    prove_rtie_gpu_with_key_dev_bits(
        key,
        stmt,
        n_w,
        n_t,
        alpha,
        u_dev,
        m_dev,
        wit_masks,
        tab_masks,

        zkml_reduction::committed_rowscale::row_scale_mag_bits_at(stmt),
        ch,
    )
}

/// Prove Parts 9 & 11 single-limb masked RTIE fraction trees strictly on GPU at exact `0xF6` (`is_v6_exact`).
/// Refuses every byte other than `0xF6` (`0x04`, `0xF4`, `0xF5`, `0xF7` inert/refused).
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_gpu_v6<F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: Gl3,
    u_col: &[u64],
    m_col: &[u64],
    wit_masks: &RtieSideMasks,
    tab_masks: &RtieSideMasks,
    ch: &mut F,
) -> Result<RtieGpuOut, String> {
    if !zkml_verifier::fasr_next::is_v6_exact(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    let s = Stream::compute();
    let u_dev = DevBuf::<u64>::upload_on(u_col, Class::Secret, s).map_err(|e| format!("u upload: {e:?}"))?;
    let m_dev = DevBuf::<u64>::upload_on(m_col, Class::Secret, s).map_err(|e| format!("m upload: {e:?}"))?;
    prove_rtie_gpu_with_key_dev(
        &zkml_verifier::fasr_next::is_v6_exact,
        stmt,
        n_w,
        n_t,
        alpha,
        &u_dev,
        &m_dev,
        wit_masks,
        tab_masks,
        ch,
    )
}

/// Prove Parts 9 & 11 single-limb masked RTIE fraction trees on GPU keyed on
/// `rtie_c1b::rtie_single_masked_at` (`0xF5` when Parts 9 & 11 are off `CLEAR_AT_C1B`, and exact
/// `0xF6`; refuses `0xF7` and all other 254 bytes).
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_gpu_c1b<F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: Gl3,
    u_col: &[u64],
    m_col: &[u64],
    wit_masks: &RtieSideMasks,
    tab_masks: &RtieSideMasks,
    ch: &mut F,
) -> Result<RtieGpuOut, String> {
    if !zkml_reduction::skel::v4v::rtie_c1b::rtie_single_masked_at(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    let s = Stream::compute();
    let u_dev = DevBuf::<u64>::upload_on(u_col, Class::Secret, s).map_err(|e| format!("u upload: {e:?}"))?;
    let m_dev = DevBuf::<u64>::upload_on(m_col, Class::Secret, s).map_err(|e| format!("m upload: {e:?}"))?;
    prove_rtie_gpu_with_key_dev(
        &zkml_reduction::skel::v4v::rtie_c1b::rtie_single_masked_at,
        stmt,
        n_w,
        n_t,
        alpha,
        &u_dev,
        &m_dev,
        wit_masks,
        tab_masks,
        ch,
    )
}

/// Prove `0xF7` raw-limb masked RTIE (`raw_limb = true`, `w_dev` holds raw limbs in `[0, 2^n_t)`,
/// `m_dev` holds table multiplicities of length `2^n_t`, strictly `n_w <= 20` and `n_t <= 20` with
/// zero W6 tiled fallback). Refuses every statement byte outside `is_v7zk(stmt)`.
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_gpu_raw_limb_dev<F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: Gl3,
    w_dev: &DevBuf<u64>,
    m_dev: &DevBuf<u64>,
    wit_masks: &RtieSideMasks,
    tab_masks: &RtieSideMasks,
    ch: &mut F,
) -> Result<RtieGpuOut, String> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    if n_w == 0 || n_w > RTIE_MAX_DEPTH || n_t == 0 || n_t > RTIE_MAX_DEPTH {
        return Err(format!(
            "rtie raw_limb depth ({n_w}, {n_t}) out of 1..={RTIE_MAX_DEPTH}"
        ));
    }
    if w_dev.len() != (1usize << n_w) || m_dev.len() != (1usize << n_t) {
        return Err(format!(
            "rtie raw_limb len ({}, {}) != (2^{n_w}, 2^{n_t})",
            w_dev.len(),
            m_dev.len()
        ));
    }
    let plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
    let s = Stream::compute();

    let w_sc = wit_masks.home_scalars();
    let t_sc = tab_masks.home_scalars();
    let mut all_scalars = zkml_reduction::wipe::SecretVec::with_capacity(w_sc.len() + t_sc.len());
    for &v in w_sc.iter() {
        all_scalars.push(v);
    }
    for &v in t_sc.iter() {
        all_scalars.push(v);
    }
    drop(w_sc);
    drop(t_sc);
    if all_scalars.len() != plan.total() {
        return Err(format!("rtie raw_limb home scalar count {} != {}", all_scalars.len(), plan.total()));
    }
    let homes_dev = pack_oend_homes_gpu(&all_scalars, s)?;
    drop(all_scalars);

    let max_mag_bits = n_t as u32;
    let (wit, outer_evals_w_dev) =
        prove_rtie_side_gpu_dev(false, n_w, alpha, w_dev, wit_masks, max_mag_bits, true, s, ch)?;
    let (tab, outer_evals_t_dev) =
        prove_rtie_side_gpu_dev(true, n_t, alpha, m_dev, tab_masks, max_mag_bits, true, s, ch)?;

    Ok(RtieGpuOut {
        proof: RtieMaskedProof { wit, tab, m_at_present: false },
        homes_dev,
        outer_evals_w_dev,
        outer_evals_t_dev,
    })
}

/// Fill the `rtie` homes (`1223..=1382`), `rtie_blind` scalars (`1405..=1408` with `c_W == c_T`),
/// and `OE-X2` round-block cells inside the `O_end` MSC slot buffer `cells` from seed callbacks.
/// At `0xF7` (`is_v7zk`), delegates to [`rtie_fill_cells_v7`] (`OE-X2V7`).
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_fill_cells(
    n_w: usize,
    n_t: usize,
    stmt: u8,
    geo: &zkml_reduction::skel::mask_slot::HeadGeo,
    cells: &mut [u64],
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    use zkml_reduction::skel::v4v::rtie_c1b::{
        check_rtie_pair, rtie_block_cell_big_at, rtie_block_cell_small_at, rtie_degrees, rtie_single_masked_at,
        HEAD_END_MAX, Q_RTIE_C_T, Q_RTIE_C_W, Q_RTIE_D_T, Q_RTIE_D_W, RTIE_INST_T, RTIE_INST_W,
    };

    check_rtie_pair(stmt).map_err(str::to_string)?;
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        return rtie_fill_cells_v7(n_w, stmt, geo, cells, msc);
    }
    if !rtie_single_masked_at(stmt) {
        return Ok(());
    }
    if cells.len() as u64 != geo.cells {
        return Err(format!("rtie slot fill: buffer has {} cells, MSC slot {}", cells.len(), geo.cells));
    }
    let plan = RtieHomePlan::new_at(stmt, n_w, n_t).map_err(str::to_string)?;
    let mut write_scal = |q: u64, sw: &[u64]| -> Result<(), String> {
        if sw.len() < 4 {
            return Err(format!("rtie home scalar {q}: {} words, 4 wanted", sw.len()));
        }
        let at = (geo.scal_cell_at(stmt, HEAD_END_MAX, q, 0)? - geo.base) as usize;
        cells[at..at + 4].copy_from_slice(&sw[..4]);
        Ok(())
    };

    // 1. W and T child-mask homes in RtieHomePlan order.
    let w_len = 6 + 4 * plan.n_w;
    let t_len = 6 + 4 * plan.n_t;
    for q in plan.q_w0..plan.q_w0 + w_len as u64 {
        let sw = HostSecret::new(scal(q as u32)?);
        write_scal(q, &sw)?;
    }
    for q in plan.q_t0..plan.q_t0 + t_len as u64 {
        let sw = HostSecret::new(scal(q as u32)?);
        write_scal(q, &sw)?;
    }

    // 2. 4 blinds (c_W == c_T drawn once from Q_RTIE_C_W; independent d_W, d_T).
    let cw = HostSecret::new(scal(Q_RTIE_C_W as u32)?);
    write_scal(Q_RTIE_C_W, &cw)?;
    write_scal(Q_RTIE_C_T, &cw)?;
    drop(cw);
    let dw = HostSecret::new(scal(Q_RTIE_D_W as u32)?);
    write_scal(Q_RTIE_D_W, &dw)?;
    drop(dw);
    let dt = HostSecret::new(scal(Q_RTIE_D_T as u32)?);
    write_scal(Q_RTIE_D_T, &dt)?;
    drop(dt);

    // 3. OE-X2 round blocks (41 big + 324 small at production depth 18, 19).
    for (side_t, inst, depth) in [(false, RTIE_INST_W, n_w), (true, RTIE_INST_T, n_t)] {
        let degs = rtie_degrees(depth);
        let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
        let words = HostSecret::new(msc(inst, nw)?);
        if words.len() != nw {
            return Err(format!("rtie msc masks: {} words, {nw} wanted", words.len()));
        }
        let mut j = 0usize;
        for lv in 0..(2 + depth) {
            if lv >= 2 {
                let deep_idx = lv - 2;
                for ri in 0..deep_idx {
                    let at = (rtie_block_cell_small_at(stmt, geo, n_w, side_t, deep_idx, ri).map_err(str::to_string)?
                        - geo.base) as usize;
                    for e in 0..=3 {
                        for t in 0..3 {
                            cells[at + cell_in_block(3, e, t)?] = words[mask_counter(&degs, j, e, t)? as usize];
                        }
                    }
                    j += 1;
                }
            }
            let at = (rtie_block_cell_big_at(stmt, geo, n_w, side_t, lv).map_err(str::to_string)? - geo.base) as usize;
            for e in 0..=4 {
                for t in 0..3 {
                    cells[at + cell_in_block(4, e, t)?] = words[mask_counter(&degs, j, e, t)? as usize];
                }
            }
            j += 1;
        }
    }
    Ok(())
}

/// Derive `(wit_masks, tab_masks)` from seed callbacks matching [`rtie_fill_cells`] bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_masks_from_seed_with(
    n_w: usize,
    n_t: usize,
    scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
    msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(RtieSideMasks, RtieSideMasks), String> {
    rtie_masks_from_seed_with_at(0xF5, n_w, n_t, scal, msc)
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_masks_from_seed_with_at(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(RtieSideMasks, RtieSideMasks), String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::msc_prove::{mask_counter, scalar_from_words};
    use zkml_reduction::skel::v4v::rtie_c1b::{
        rtie_degrees, Q_RTIE_C_W, Q_RTIE_D_T, Q_RTIE_D_W, RTIE_INST_T, RTIE_INST_W,
    };

    let plan = RtieHomePlan::new_at(stmt, n_w, n_t).map_err(str::to_string)?;
    let mut draw_gl3 = |q: u64| -> Result<Gl3, String> {
        let sw = HostSecret::new(scal(q as u32)?);
        if sw.len() < 4 {
            return Err(format!("rtie scalar {q}: {} words, 4 wanted", sw.len()));
        }
        Ok(scalar_from_words::<Gl3>(&[sw[0], sw[1], sw[2]]))
    };

    let c_common = draw_gl3(Q_RTIE_C_W)?;
    let d_w = draw_gl3(Q_RTIE_D_W)?;
    let d_t = draw_gl3(Q_RTIE_D_T)?;
    if d_w.is_zero() || d_t.is_zero() {
        return Err("rtie: zero blind d sampled".into());
    }

    let mut build_side = |q0: u64, inst: u32, depth: usize, blind_d: Gl3| -> Result<RtieSideMasks, String> {
        let mut q = q0;
        let u_rag_a = [draw_gl3(q)?, draw_gl3(q + 1)?, draw_gl3(q + 2)?];
        q += 3;
        let u_rag_b = [draw_gl3(q)?, draw_gl3(q + 1)?, draw_gl3(q + 2)?];
        q += 3;
        let mut u_deep = Vec::with_capacity(depth);
        for _ in 0..depth {
            u_deep.push([draw_gl3(q)?, draw_gl3(q + 1)?, draw_gl3(q + 2)?, draw_gl3(q + 3)?]);
            q += 4;
        }
        let degs = rtie_degrees(depth);
        let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
        let words = HostSecret::new(msc(inst, nw)?);
        if words.len() != nw {
            return Err(format!("rtie msc masks: {} words, {nw} wanted", words.len()));
        }
        let poly_of = |j: usize, d: usize| -> Result<[Gl3; 5], String> {
            let mut cs = [Gl3::zero(); 5];
            for e in 0..=d {
                let w = [
                    words[mask_counter(&degs, j, e, 0)? as usize],
                    words[mask_counter(&degs, j, e, 1)? as usize],
                    words[mask_counter(&degs, j, e, 2)? as usize],
                ];
                cs[e] = scalar_from_words::<Gl3>(&w);
            }
            Ok(cs)
        };
        let m_rag_a = poly_of(0, 4)?;
        let m_rag_b = poly_of(1, 4)?;
        let mut j = 2usize;
        let mut m_deep = Vec::with_capacity(depth);
        for idx in 0..depth {
            let mut lvl = Vec::with_capacity(idx + 1);
            for _ in 0..idx {
                lvl.push(poly_of(j, 3)?);
                j += 1;
            }
            lvl.push(poly_of(j, 4)?);
            j += 1;
            m_deep.push(lvl);
        }
        Ok(RtieSideMasks { blind_c: c_common, blind_d, u_rag_a, u_rag_b, m_rag_a, m_rag_b, u_deep, m_deep })
    };

    let wit = build_side(plan.q_w0, RTIE_INST_W, n_w, d_w)?;
    let tab = build_side(plan.q_t0, RTIE_INST_T, n_t, d_t)?;
    Ok((wit, tab))
}

/// Expand `nw` MSC mask words in space 0 under `(oend_seed, inst, 0..nw)`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
fn oend_seed_msc(oend_seed: &[u8; 32], inst: u32, nw: usize) -> Result<Vec<u64>, String> {
    use zkml_reduction::skel::msc_prove::mask_value_in;
    let mut out = Vec::with_capacity(nw);
    for c in 0..nw {
        out.push(mask_value_in(oend_seed, 0, inst, c as u64));
    }
    Ok(out)
}

/// Fill the `0xF7` CC-22 `OE-X2V7` band (`lo` `n_t = 17` and `hi` `n_t = 16`: 77 big blocks,
/// 562 small blocks, 300 home groups, 8 blind groups with `c_W == c_T` per limb in order
/// `[c_W, c_T, d_W, d_T]`) inside the `O_end` MSC slot buffer `cells` from seed callbacks.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_fill_cells_v7(
    n_w: usize,
    stmt: u8,
    geo: &zkml_reduction::skel::mask_slot::HeadGeo,
    cells: &mut [u64],
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::mask_slot::{
        oend_scal_cells, OEX2B_GAP_CELLS, OEX2V7_BAND_CELLS, OEX2V7_BLINDS_PER_LIMB, OEX2V7_HOMES_HI,
        OEX2V7_HOMES_LO, OEX2V7_MAX_NT_HI, OEX2V7_MAX_NT_LO, OEX2V7_MAX_NW, OEX2V7_REL_FIRST,
    };
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    use zkml_reduction::skel::v4v::rtie_c1b::{
        rtie_degrees, rtie_v7_blind_cell, rtie_v7_block_cell_big, rtie_v7_block_cell_small,
        rtie_v7_home_cell, RTIE_V7_BLIND_C_T, RTIE_V7_BLIND_C_W, RTIE_V7_BLIND_D_T,
        RTIE_V7_BLIND_D_W, RTIE_V7_INST_SCAL, RTIE_V7_INST_T, RTIE_V7_INST_W,
    };

    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    if n_w == 0 || n_w > OEX2V7_MAX_NW {
        return Err(format!("rtie_fill_cells_v7: n_w {n_w} outside 1..={OEX2V7_MAX_NW}"));
    }
    let scal_cells = oend_scal_cells(stmt);
    if geo.cells < OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS + OEX2B_GAP_CELLS + scal_cells {
        return Err("rtie_fill_cells_v7: MSC slot too small for OE-X2V7".into());
    }
    if cells.len() as u64 != geo.cells {
        return Err(format!(
            "rtie_fill_cells_v7: buffer has {} cells, MSC slot {}",
            cells.len(),
            geo.cells
        ));
    }

    for (k, n_t, homes_cap) in [
        (0usize, OEX2V7_MAX_NT_LO, OEX2V7_HOMES_LO as usize),
        (1usize, OEX2V7_MAX_NT_HI, OEX2V7_HOMES_HI as usize),
    ] {
        let plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
        let scal_words = (homes_cap + OEX2V7_BLINDS_PER_LIMB as usize) * 3;
        let blind_base = homes_cap * 3;
        let sw = HostSecret::new(msc(RTIE_V7_INST_SCAL[k], scal_words)?);
        if sw.len() != scal_words {
            return Err(format!(
                "rtie_fill_cells_v7 scal[{k}]: {} words, {scal_words} wanted",
                sw.len()
            ));
        }
        for rel in 0..plan.total() {
            let at = (rtie_v7_home_cell(geo, k, rel).map_err(str::to_string)? - geo.base) as usize;
            cells[at] = sw[3 * rel];
            cells[at + 1] = sw[3 * rel + 1];
            cells[at + 2] = sw[3 * rel + 2];
            cells[at + 3] = 0;
        }
        let cw_off = blind_base;
        let dw_off = blind_base + 6;
        let dt_off = blind_base + 9;
        for (blind_idx, src_off) in [
            (RTIE_V7_BLIND_C_W, cw_off),
            (RTIE_V7_BLIND_C_T, cw_off),
            (RTIE_V7_BLIND_D_W, dw_off),
            (RTIE_V7_BLIND_D_T, dt_off),
        ] {
            let at =
                (rtie_v7_blind_cell(geo, k, blind_idx).map_err(str::to_string)? - geo.base) as usize;
            cells[at] = sw[src_off];
            cells[at + 1] = sw[src_off + 1];
            cells[at + 2] = sw[src_off + 2];
            cells[at + 3] = 0;
        }
        drop(sw);

        for (side_t, inst, depth) in [(false, RTIE_V7_INST_W[k], n_w), (true, RTIE_V7_INST_T[k], n_t)] {
            let degs = rtie_degrees(depth);
            let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
            let words = HostSecret::new(msc(inst, nw)?);
            if words.len() != nw {
                return Err(format!(
                    "rtie_fill_cells_v7 msc[{k}]: {} words, {nw} wanted",
                    words.len()
                ));
            }
            let mut j = 0usize;
            for lv in 0..(2 + depth) {
                if lv >= 2 {
                    let deep_idx = lv - 2;
                    for ri in 0..deep_idx {
                        let at = (rtie_v7_block_cell_small(geo, k, side_t, deep_idx, ri)
                            .map_err(str::to_string)?
                            - geo.base) as usize;
                        for e in 0..=3 {
                            for t in 0..3 {
                                cells[at + cell_in_block(3, e, t)?] =
                                    words[mask_counter(&degs, j, e, t)? as usize];
                            }
                        }
                        j += 1;
                    }
                }
                let at = (rtie_v7_block_cell_big(geo, k, side_t, lv).map_err(str::to_string)?
                    - geo.base) as usize;
                for e in 0..=4 {
                    for t in 0..3 {
                        cells[at + cell_in_block(4, e, t)?] =
                            words[mask_counter(&degs, j, e, t)? as usize];
                    }
                }
                j += 1;
            }
        }
    }
    Ok(())
}

/// Derive `[(wit_lo, tab_lo), (wit_hi, tab_hi)]` matching [`rtie_fill_cells_v7`] bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_masks_from_seed_v7(
    n_w: usize,
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<[(RtieSideMasks, RtieSideMasks); 2], String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::mask_slot::{
        OEX2V7_BLINDS_PER_LIMB, OEX2V7_HOMES_HI, OEX2V7_HOMES_LO, OEX2V7_MAX_NT_HI,
        OEX2V7_MAX_NT_LO, OEX2V7_MAX_NW,
    };
    use zkml_reduction::skel::msc_prove::{mask_counter, scalar_from_words};
    use zkml_reduction::skel::v4v::rtie_c1b::{
        rtie_degrees, RTIE_V7_INST_SCAL, RTIE_V7_INST_T, RTIE_V7_INST_W,
    };

    if n_w == 0 || n_w > OEX2V7_MAX_NW {
        return Err(format!("rtie_masks_from_seed_v7: n_w {n_w} outside 1..={OEX2V7_MAX_NW}"));
    }
    let w_len = 6 + 4 * n_w;
    let mut out = Vec::with_capacity(2);
    for (k, n_t, homes_cap) in [
        (0usize, OEX2V7_MAX_NT_LO, OEX2V7_HOMES_LO as usize),
        (1usize, OEX2V7_MAX_NT_HI, OEX2V7_HOMES_HI as usize),
    ] {
        let _plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
        let scal_words = (homes_cap + OEX2V7_BLINDS_PER_LIMB as usize) * 3;
        let blind_base = homes_cap * 3;
        let sw = HostSecret::new(msc(RTIE_V7_INST_SCAL[k], scal_words)?);
        if sw.len() != scal_words {
            return Err(format!(
                "rtie_masks_from_seed_v7 scal[{k}]: {} words, {scal_words} wanted",
                sw.len()
            ));
        }
        let gl3_at = |off: usize| scalar_from_words::<Gl3>(&[sw[off], sw[off + 1], sw[off + 2]]);
        let c_common = gl3_at(blind_base);
        let d_w = gl3_at(blind_base + 6);
        let d_t = gl3_at(blind_base + 9);
        if d_w.is_zero() || d_t.is_zero() {
            return Err(format!("rtie_v7[{k}]: zero blind d sampled"));
        }
        let mut build_side =
            |rel0: usize, inst: u32, depth: usize, blind_d: Gl3| -> Result<RtieSideMasks, String> {
                let mut rel = rel0;
                let u_rag_a = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
                rel += 3;
                let u_rag_b = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
                rel += 3;
                let mut u_deep = Vec::with_capacity(depth);
                for _ in 0..depth {
                    u_deep.push([
                        gl3_at(3 * rel),
                        gl3_at(3 * (rel + 1)),
                        gl3_at(3 * (rel + 2)),
                        gl3_at(3 * (rel + 3)),
                    ]);
                    rel += 4;
                }
                let degs = rtie_degrees(depth);
                let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
                let words = HostSecret::new(msc(inst, nw)?);
                if words.len() != nw {
                    return Err(format!(
                        "rtie_masks_from_seed_v7 msc[{k}]: {} words, {nw} wanted",
                        words.len()
                    ));
                }
                let poly_of = |j: usize, d: usize| -> Result<[Gl3; 5], String> {
                    let mut cs = [Gl3::zero(); 5];
                    for e in 0..=d {
                        let w = [
                            words[mask_counter(&degs, j, e, 0)? as usize],
                            words[mask_counter(&degs, j, e, 1)? as usize],
                            words[mask_counter(&degs, j, e, 2)? as usize],
                        ];
                        cs[e] = scalar_from_words::<Gl3>(&w);
                    }
                    Ok(cs)
                };
                let m_rag_a = poly_of(0, 4)?;
                let m_rag_b = poly_of(1, 4)?;
                let mut j = 2usize;
                let mut m_deep = Vec::with_capacity(depth);
                for idx in 0..depth {
                    let mut lvl = Vec::with_capacity(idx + 1);
                    for _ in 0..idx {
                        lvl.push(poly_of(j, 3)?);
                        j += 1;
                    }
                    lvl.push(poly_of(j, 4)?);
                    j += 1;
                    m_deep.push(lvl);
                }
                Ok(RtieSideMasks {
                    blind_c: c_common,
                    blind_d,
                    u_rag_a,
                    u_rag_b,
                    m_rag_a,
                    m_rag_b,
                    u_deep,
                    m_deep,
                })
            };
        let wit = build_side(0, RTIE_V7_INST_W[k], n_w, d_w)?;
        let tab = build_side(w_len, RTIE_V7_INST_T[k], n_t, d_t)?;
        out.push((wit, tab));
    }
    let [p0, p1]: [(RtieSideMasks, RtieSideMasks); 2] =
        out.try_into().map_err(|_| "rtie_masks_from_seed_v7: expected 2 limbs".to_string())?;
    Ok([p0, p1])
}

/// Blind group indices inside `OE-X0RTIE` (`n3_oend_c1b.rs:1156-1159`: `[c_W, d_W, c_T, d_T]`).
#[cfg(all(feature = "skel", feature = "field_k3"))]
const X0_RTIE_BLIND_C_W: usize = 0;
#[cfg(all(feature = "skel", feature = "field_k3"))]
const X0_RTIE_BLIND_D_W: usize = 1;
#[cfg(all(feature = "skel", feature = "field_k3"))]
const X0_RTIE_BLIND_C_T: usize = 2;
#[cfg(all(feature = "skel", feature = "field_k3"))]
const X0_RTIE_BLIND_D_T: usize = 3;

/// Fill the `0xF7` Oracle-6 `x0` `OE-X0RTIE` band (Inst 0 `(ns + 6, 17)` and Inst 1 `(ns + 5, 20)`:
/// 80 big blocks, 615 small blocks, 312 home groups, 8 blind groups in `n3_oend_c1b` order
/// `[c_W, d_W, c_T, d_T]` with `c_W == c_T`) inside the `O_end` MSC slot buffer `cells`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn x0_rtie_fill_cells_v7(
    ns: usize,
    stmt: u8,
    geo: &zkml_reduction::skel::mask_slot::HeadGeo,
    cells: &mut [u64],
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT,
    };
    use zkml_reduction::skel::mask_slot::{
        oex0_rtie_inst_rel_bases, OEX0_RTIE_BIG_INST0, OEX0_RTIE_BIG_INST1, OEX0_RTIE_HOMES_INST0,
        OEX0_RTIE_HOMES_INST1, OEX0_RTIE_REL_END, OEX0_RTIE_SMALL_INST0, OEX0_RTIE_SMALL_INST1,
        X0_RTIE_INST_SCAL, X0_RTIE_INST_T, X0_RTIE_INST_W,
    };
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    use zkml_reduction::skel::v4v::rtie_c1b::rtie_degrees;

    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    if ns == 0 || ns > 12 {
        return Err(format!("x0_rtie_fill_cells_v7: ns {ns} outside 1..=12"));
    }
    if geo.cells < OEX0_RTIE_REL_END || (cells.len() as u64) != geo.cells {
        return Err(format!(
            "x0_rtie_fill_cells_v7: cells len {} / geo.cells {} too small for OE-X0RTIE",
            cells.len(),
            geo.cells
        ));
    }

    let specs = [
        (
            0usize,
            ns + X0_RANGE17_LOG_SLOTS,
            X0_RANGE17_NT,
            OEX0_RTIE_BIG_INST0 as usize,
            OEX0_RTIE_SMALL_INST0 as usize,
            OEX0_RTIE_HOMES_INST0 as usize,
        ),
        (
            1usize,
            ns + X0_RANGE20_LOG_SLOTS,
            X0_RANGE20_NT,
            OEX0_RTIE_BIG_INST1 as usize,
            OEX0_RTIE_SMALL_INST1 as usize,
            OEX0_RTIE_HOMES_INST1 as usize,
        ),
    ];

    for (inst, n_w, n_t, big_cap, small_cap, homes_cap) in specs {
        let plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
        if plan.total() > homes_cap {
            return Err(format!(
                "x0_rtie_fill_cells_v7[{inst}]: homes {} > {homes_cap}",
                plan.total()
            ));
        }
        let (big_rel, small_rel, homes_rel, blinds_rel) = oex0_rtie_inst_rel_bases(inst)
            .ok_or_else(|| format!("x0_rtie_fill_cells_v7: bad inst {inst}"))?;
        let scal_words = (homes_cap + 4) * 3;
        let blind_base = homes_cap * 3;
        let sw = HostSecret::new(msc(X0_RTIE_INST_SCAL[inst], scal_words)?);
        if sw.len() != scal_words {
            return Err(format!(
                "x0_rtie_fill_cells_v7 scal[{inst}]: {} words, {scal_words} wanted",
                sw.len()
            ));
        }
        for rel in 0..plan.total() {
            let at = (homes_rel + 4 * rel as u64) as usize;
            cells[at] = sw[3 * rel];
            cells[at + 1] = sw[3 * rel + 1];
            cells[at + 2] = sw[3 * rel + 2];
            cells[at + 3] = 0;
        }
        // Match n3_oend_c1b.rs:1156-1159 blind order: [0 = c_W, 1 = d_W, 2 = c_T, 3 = d_T].
        let cw_off = blind_base;
        let dw_off = blind_base + 6;
        let dt_off = blind_base + 9;
        for (blind_idx, src_off) in [
            (X0_RTIE_BLIND_C_W, cw_off),
            (X0_RTIE_BLIND_D_W, dw_off),
            (X0_RTIE_BLIND_C_T, cw_off),
            (X0_RTIE_BLIND_D_T, dt_off),
        ] {
            let at = (blinds_rel + 4 * blind_idx as u64) as usize;
            cells[at] = sw[src_off];
            cells[at + 1] = sw[src_off + 1];
            cells[at + 2] = sw[src_off + 2];
            cells[at + 3] = 0;
        }
        drop(sw);

        let base_t_small = n_w * n_w.saturating_sub(1) / 2;
        for (side_t, seed_inst, depth) in
            [(false, X0_RTIE_INST_W[inst], n_w), (true, X0_RTIE_INST_T[inst], n_t)]
        {
            let degs = rtie_degrees(depth);
            let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
            let words = HostSecret::new(msc(seed_inst, nw)?);
            if words.len() != nw {
                return Err(format!(
                    "x0_rtie_fill_cells_v7 msc[{inst}]: {} words, {nw} wanted",
                    words.len()
                ));
            }
            let mut j = 0usize;
            for lv in 0..(2 + depth) {
                if lv >= 2 {
                    let deep_idx = lv - 2;
                    for ri in 0..deep_idx {
                        let idx = (if side_t { base_t_small } else { 0 })
                            + deep_idx * (deep_idx - 1) / 2
                            + ri;
                        if idx >= small_cap {
                            return Err(format!(
                                "x0_rtie_fill_cells_v7[{inst}]: small idx {idx} >= {small_cap}"
                            ));
                        }
                        let at = (small_rel + 16 * idx as u64) as usize;
                        for e in 0..=3 {
                            for t in 0..3 {
                                cells[at + cell_in_block(3, e, t)?] =
                                    words[mask_counter(&degs, j, e, t)? as usize];
                            }
                        }
                        j += 1;
                    }
                }
                let big_idx = if side_t { (2 + n_w) + lv } else { lv };
                if big_idx >= big_cap {
                    return Err(format!(
                        "x0_rtie_fill_cells_v7[{inst}]: big idx {big_idx} >= {big_cap}"
                    ));
                }
                let at = (big_rel + 32 * big_idx as u64) as usize;
                for e in 0..=4 {
                    for t in 0..3 {
                        cells[at + cell_in_block(4, e, t)?] =
                            words[mask_counter(&degs, j, e, t)? as usize];
                    }
                }
                j += 1;
            }
        }
    }
    Ok(())
}

/// Derive `[(wit17, tab17), (wit20, tab20)]` matching [`x0_rtie_fill_cells_v7`] bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn x0_rtie_masks_from_seed_v7(
    ns: usize,
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<[(RtieSideMasks, RtieSideMasks); 2], String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT,
    };
    use zkml_reduction::skel::mask_slot::{
        OEX0_RTIE_HOMES_INST0, OEX0_RTIE_HOMES_INST1, X0_RTIE_INST_SCAL, X0_RTIE_INST_T,
        X0_RTIE_INST_W,
    };
    use zkml_reduction::skel::msc_prove::{mask_counter, scalar_from_words};
    use zkml_reduction::skel::v4v::rtie_c1b::rtie_degrees;

    if ns == 0 || ns > 12 {
        return Err(format!("x0_rtie_masks_from_seed_v7: ns {ns} outside 1..=12"));
    }
    let mut out = Vec::with_capacity(2);
    for (inst, n_w, n_t, homes_cap) in [
        (0usize, ns + X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, OEX0_RTIE_HOMES_INST0 as usize),
        (1usize, ns + X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT, OEX0_RTIE_HOMES_INST1 as usize),
    ] {
        let _plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
        let w_len = 6 + 4 * n_w;
        let scal_words = (homes_cap + 4) * 3;
        let blind_base = homes_cap * 3;
        let sw = HostSecret::new(msc(X0_RTIE_INST_SCAL[inst], scal_words)?);
        if sw.len() != scal_words {
            return Err(format!(
                "x0_rtie_masks_from_seed_v7 scal[{inst}]: {} words, {scal_words} wanted",
                sw.len()
            ));
        }
        let gl3_at = |off: usize| scalar_from_words::<Gl3>(&[sw[off], sw[off + 1], sw[off + 2]]);
        let c_common = gl3_at(blind_base);
        let d_w = gl3_at(blind_base + 6);
        let d_t = gl3_at(blind_base + 9);
        if d_w.is_zero() || d_t.is_zero() {
            return Err(format!("x0_rtie[{inst}]: zero blind d sampled"));
        }
        let mut build_side = |rel0: usize,
                              seed_inst: u32,
                              depth: usize,
                              blind_d: Gl3|
         -> Result<RtieSideMasks, String> {
            let mut rel = rel0;
            let u_rag_a = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
            rel += 3;
            let u_rag_b = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
            rel += 3;
            let mut u_deep = Vec::with_capacity(depth);
            for _ in 0..depth {
                u_deep.push([
                    gl3_at(3 * rel),
                    gl3_at(3 * (rel + 1)),
                    gl3_at(3 * (rel + 2)),
                    gl3_at(3 * (rel + 3)),
                ]);
                rel += 4;
            }
            let degs = rtie_degrees(depth);
            let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
            let words = HostSecret::new(msc(seed_inst, nw)?);
            if words.len() != nw {
                return Err(format!(
                    "x0_rtie_masks_from_seed_v7 msc[{inst}]: {} words, {nw} wanted",
                    words.len()
                ));
            }
            let poly_of = |j: usize, d: usize| -> Result<[Gl3; 5], String> {
                let mut cs = [Gl3::zero(); 5];
                for e in 0..=d {
                    let w = [
                        words[mask_counter(&degs, j, e, 0)? as usize],
                        words[mask_counter(&degs, j, e, 1)? as usize],
                        words[mask_counter(&degs, j, e, 2)? as usize],
                    ];
                    cs[e] = scalar_from_words::<Gl3>(&w);
                }
                Ok(cs)
            };
            let m_rag_a = poly_of(0, 4)?;
            let m_rag_b = poly_of(1, 4)?;
            let mut j = 2usize;
            let mut m_deep = Vec::with_capacity(depth);
            for idx in 0..depth {
                let mut lvl = Vec::with_capacity(idx + 1);
                for _ in 0..idx {
                    lvl.push(poly_of(j, 3)?);
                    j += 1;
                }
                lvl.push(poly_of(j, 4)?);
                j += 1;
                m_deep.push(lvl);
            }
            Ok(RtieSideMasks {
                blind_c: c_common,
                blind_d,
                u_rag_a,
                u_rag_b,
                m_rag_a,
                m_rag_b,
                u_deep,
                m_deep,
            })
        };
        let wit = build_side(0, X0_RTIE_INST_W[inst], n_w, d_w)?;
        let tab = build_side(w_len, X0_RTIE_INST_T[inst], n_t, d_t)?;
        out.push((wit, tab));
    }
    let [p0, p1]: [(RtieSideMasks, RtieSideMasks); 2] =
        out.try_into().map_err(|_| "x0_rtie_masks_from_seed_v7: expected 2 instances".to_string())?;
    Ok([p0, p1])
}

/// [`rtie_fill_cells`] using the active attempt seed during `commit_boundary`.
/// At `0xF7` (`is_v7zk`), fills both `OE-X2V7` (CC-22 2-limb) and `OE-X0RTIE` (`x0` range).
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn rtie_slot_fill(seq: u32, layers: u32, cells: &mut [u64]) -> Result<(), String> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    zkml_reduction::skel::v4v::rtie_c1b::check_rtie_pair(stmt).map_err(str::to_string)?;
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let n_w = zkml_reduction::skel::v4v::rtie_c1b::rowscale_n_w(seq, layers)
            .map_err(str::to_string)?;
        if !seq.is_power_of_two() {
            return Err(format!("rtie_slot_fill(0xF7): seq {seq} is not a power of 2"));
        }
        let ns = seq.trailing_zeros() as usize;
        let geo = crate::skel::msc_route::head_geo()?;
        let seed = crate::skel::attempt::seed()?;
        rtie_fill_cells_v7(n_w, stmt, &geo, cells, |inst, nw| {
            seed.msc_masks_in(0, inst, 0, nw)
                .map_err(|e| format!("rtie v7 msc masks: {e:?}"))
        })?;
        let oend_seed_vec = crate::gpu1to1::n3_mode_t_gpu::oend_v7_mask_seed(seed)?;
        let oend_seed: &[u8; 32] = (&oend_seed_vec[..])
            .try_into()
            .map_err(|_| "rtie_slot_fill(0xF7): oend_seed len != 32".to_string())?;
        return x0_rtie_fill_cells_v7(ns, stmt, &geo, cells, |inst, nw| {
            oend_seed_msc(oend_seed, inst, nw)
        });
    }
    if !zkml_reduction::skel::v4v::rtie_c1b::rtie_single_masked_at(stmt) {
        return Ok(());
    }
    let n_w = zkml_reduction::skel::v4v::rtie_c1b::rowscale_n_w(seq, layers).map_err(str::to_string)?;
    let n_t = zkml_reduction::committed_rowscale::range_table_vars_at(stmt);
    let geo = crate::skel::msc_route::head_geo()?;
    let seed = crate::skel::attempt::seed()?;
    rtie_fill_cells(
        n_w,
        n_t,
        stmt,
        &geo,
        cells,
        |q| seed.scal_words(0, q, 1).map_err(|e| format!("rtie home scalar: {e:?}")),
        |inst, nw| seed.msc_masks_in(0, inst, 0, nw).map_err(|e| format!("rtie msc masks: {e:?}")),
    )
}

/// Records public transcript events (`absorb` / `squeeze_coords`) on `inner` so the prover
/// can replay exact public challenges into `verify_rtie_masked_*` without cloning `Transcript`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub(crate) struct RecordReplay<'a, F: FsChain> {
    inner: F,
    absorbs: Vec<(&'static [u8], Vec<u8>)>,
    squeezes: Vec<(&'static [u8], u32, Vec<B>)>,
    _ph: std::marker::PhantomData<&'a ()>,
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
impl<'a, F: FsChain> RecordReplay<'a, F> {
    pub(crate) fn new(inner: F) -> Self {
        Self { inner, absorbs: Vec::new(), squeezes: Vec::new(), _ph: std::marker::PhantomData }
    }
    pub(crate) fn into_reader(self) -> ReadReplay {
        ReadReplay { absorbs: self.absorbs, squeezes: self.squeezes, a_pos: 0, s_pos: 0, mismatch: None }
    }
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
impl<F: FsChain> FsChain for RecordReplay<'_, F> {
    fn absorb(&mut self, tag: zkml_reduction::fasr_next::fs::Tag, payload: &[u8]) {
        self.absorbs.push((tag.bytes(), payload.to_vec()));
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: zkml_reduction::fasr_next::fs::Tag, k: u32) -> Vec<B> {
        let out = self.inner.squeeze_coords(tag, k);
        self.squeezes.push((tag.bytes(), k, out.clone()));
        out
    }
    fn index(&mut self, tag: zkml_reduction::fasr_next::fs::Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
pub(crate) struct ReadReplay {
    absorbs: Vec<(&'static [u8], Vec<u8>)>,
    squeezes: Vec<(&'static [u8], u32, Vec<B>)>,
    a_pos: usize,
    s_pos: usize,
    mismatch: Option<String>,
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
impl ReadReplay {
    pub(crate) fn check_exhausted(&self, label: &str) -> Result<(), String> {
        if let Some(m) = &self.mismatch {
            return Err(m.clone());
        }
        if self.a_pos != self.absorbs.len() || self.s_pos != self.squeezes.len() {
            return Err(format!(
                "{label} replay length mismatch: absorbs {}/{}, squeezes {}/{}",
                self.a_pos,
                self.absorbs.len(),
                self.s_pos,
                self.squeezes.len()
            ));
        }
        Ok(())
    }
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
impl FsChain for ReadReplay {
    fn absorb(&mut self, tag: zkml_reduction::fasr_next::fs::Tag, payload: &[u8]) {
        match self.absorbs.get(self.a_pos) {
            Some((t, p)) if *t == tag.bytes() && p.as_slice() == payload => self.a_pos += 1,
            _ => {
                if self.mismatch.is_none() {
                    self.mismatch = Some(format!(
                        "rtie replay absorb mismatch at {} ({})",
                        self.a_pos,
                        String::from_utf8_lossy(tag.bytes())
                    ));
                }
            }
        }
    }
    fn squeeze_coords(&mut self, tag: zkml_reduction::fasr_next::fs::Tag, k: u32) -> Vec<B> {
        match self.squeezes.get(self.s_pos) {
            Some((t, rk, out)) if *t == tag.bytes() && *rk == k => {
                self.s_pos += 1;
                out.clone()
            }
            _ => {
                if self.mismatch.is_none() {
                    self.mismatch = Some(format!(
                        "rtie replay squeeze mismatch at {} ({})",
                        self.s_pos,
                        String::from_utf8_lossy(tag.bytes())
                    ));
                }
                vec![B::from(0u64); k as usize]
            }
        }
    }
    fn index(&mut self, _tag: zkml_reduction::fasr_next::fs::Tag, _n: u64) -> u64 {
        0
    }
    fn digest(&self) -> [u8; 32] {
        [0u8; 32]
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        None
    }
}

/// Live prover entry for Parts 9 & 11 masked RTIE row-scale range proof (`0xF5` / `0xF6`):
/// uploads `rs_msg` and staged `rowscale_mult` as `Class::Secret` device buffers (scrubbed host
/// staging via `SecretVec`), proves on GPU with masks derived from the attempt seed matching
/// [`rtie_slot_fill`], derives the exact `13 + n_w + n_t` (`50` at `1x4096x16`) `O_end` linear
/// claims via `rtie_c1b::build_rtie_oend_claims`, and pushes them into `v4::route::lin_claim`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn prove_rowscale_range_masked(
    shape: (u32, u32, u32),
    rs_msg: &[B],
    t: &mut zkml_reduction::transcript::Transcript,
) -> Result<RtieMaskedProof<Gl3>, String> {
    use zkml_reduction::committed_rowscale::{range_table_vars_at, row_scale_mag_bits_at, ROWSCALE_RANGE_TAG};
    use zkml_reduction::fasr_next::ft_stack::verify_rtie_masked_c1b;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::rtie_c1b::{
        build_rtie_oend_claims, check_rtie_pair, rowscale_n_w, rtie_single_masked_at,
    };
    use zkml_reduction::wipe::SecretVec;

    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    check_rtie_pair(stmt).map_err(str::to_string)?;
    if !rtie_single_masked_at(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    let (_, seq, layers) = shape;
    let n_w = rowscale_n_w(seq, layers).map_err(str::to_string)?;
    let n_t = range_table_vars_at(stmt);
    if rs_msg.len() != (1usize << n_w) {
        return Err(format!("rtie: rs_msg len {} != 2^{n_w}", rs_msg.len()));
    }

    let s = Stream::compute();
    let u_dev = {
        let mut u_sec = SecretVec::with_capacity(rs_msg.len());
        for &x in rs_msg {
            u_sec.push(canon(x));
        }
        DevBuf::<u64>::upload_on(&u_sec, Class::Secret, s).map_err(|e| format!("rtie u upload: {e:?}"))?
    };
    let m_dev = {
        let m_raw = SecretVec::new(
            crate::v4_route::take_mult("rowscale_mult")
                .ok_or_else(|| "rtie: staged rowscale_mult missing".to_string())?,
        );
        if m_raw.len() != (1usize << n_t) {
            return Err(format!("rtie: rowscale_mult len {} != 2^{n_t}", m_raw.len()));
        }
        let mut m_sec = SecretVec::with_capacity(m_raw.len());
        for &x in m_raw.iter() {
            m_sec.push(canon(x));
        }
        DevBuf::<u64>::upload_on(&m_sec, Class::Secret, s).map_err(|e| format!("rtie m upload: {e:?}"))?
    };

    let seed = crate::skel::attempt::seed()?;
    let (wit_masks, tab_masks) = rtie_masks_from_seed_with_at(
        stmt,
        n_w,
        n_t,
        |q| seed.scal_words(0, q, 1).map_err(|e| format!("rtie home scalar: {e:?}")),
        |inst, nw| seed.msc_masks_in(0, inst, 0, nw).map_err(|e| format!("rtie msc masks: {e:?}")),
    )?;

    // V2 + V3: exact legacy absorbs then alpha challenge, matching `verify_rowscale_range_arm`.
    t.absorb_bytes(ROWSCALE_RANGE_TAG);
    t.absorb_u64s(&[row_scale_mag_bits_at(stmt) as u64]);
    let alpha = zkml_reduction::goldilocks::challenge_goldilocks2(t);

    let mut rec = RecordReplay::new(TView::new(t));
    let out = prove_rtie_gpu_with_key_dev(
        &rtie_single_masked_at,
        stmt,
        n_w,
        n_t,
        alpha,
        &u_dev,
        &m_dev,
        &wit_masks,
        &tab_masks,
        &mut rec,
    )?;
    drop(wit_masks);
    drop(tab_masks);
    drop(u_dev);
    drop(m_dev);

    // Self-verify and derive the exact verifier O_end linear claims over public messages only.
    let mut reader = rec.into_reader();
    let rv = verify_rtie_masked_c1b(stmt, n_w, n_t, alpha, &out.proof, &mut reader)
        .map_err(|(w, _)| format!("rtie prover self-verify failed: {w}"))?;
    if let Some(m) = reader.mismatch {
        return Err(m);
    }
    if reader.a_pos != reader.absorbs.len() || reader.s_pos != reader.squeezes.len() {
        return Err(format!(
            "rtie replay length mismatch: absorbs {}/{}, squeezes {}/{}",
            reader.a_pos,
            reader.absorbs.len(),
            reader.s_pos,
            reader.squeezes.len()
        ));
    }
    let geo = crate::skel::msc_route::head_geo()?;
    let claims = build_rtie_oend_claims(&geo, stmt, shape, &rv).map_err(|r| r.why)?;
    for c in claims {
        crate::skel::v4::route::lin_claim(c);
    }
    Ok(out.proof)
}

/// Live prover entry for `0xF7` CC-22 2-limb raw-limb masked RTIE row-scale range proof (`lo` 17b
/// + `hi` 16b + `rowscale_recomb_claim`). Matches `committed_rowscale.rs:897-950` verbatim, proves
/// both limbs strictly on GPU (`raw_limb = true`, zero W6 tiled fallback), self-verifies both via
/// `verify_rtie_masked_v7`, and pushes all `build_rtie_v7_oend_claims` (`96` at `1x4096x16`) into
/// `v4::route::lin_claim`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn prove_rowscale_range_masked_v7(
    shape: (u32, u32, u32),
    rs_msg: &[B],
    t: &mut zkml_reduction::transcript::Transcript,
) -> Result<(RtieMaskedProof<Gl3>, RtieMaskedProof<Gl3>), String> {
    use zkml_reduction::committed_rowscale::{
        range_table_vars_v7, range_witness_2limb_u64, ROWSCALE_RANGE_TAG, ROWSCALE_RECOMB_TAG,
        ROW_SCALE_HI_BITS_V7, ROW_SCALE_LO_BITS_V7, ROW_SCALE_MAG_BITS_V7,
    };
    use zkml_reduction::fasr_next::ft_stack::verify_rtie_masked_v7;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::rtie_c1b::{
        build_rtie_v7_oend_claims, check_rtie_pair, rowscale_n_w, RtieV7Verified,
    };
    use zkml_reduction::wipe::SecretVec;

    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    check_rtie_pair(stmt).map_err(str::to_string)?;
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    let (_, seq, layers) = shape;
    let n_w = rowscale_n_w(seq, layers).map_err(str::to_string)?;
    let (n_t_lo, n_t_hi) = range_table_vars_v7();
    if rs_msg.len() != (1usize << n_w) {
        return Err(format!("rtie_v7: rs_msg len {} != 2^{n_w}", rs_msg.len()));
    }

    let s = Stream::compute();
    let (lo_dev, hi_dev) = {
        let (lo_raw, hi_raw) = range_witness_2limb_u64(rs_msg).map_err(str::to_string)?;
        let lo_sec = SecretVec::new(lo_raw);
        let hi_sec = SecretVec::new(hi_raw);
        let lo_d = DevBuf::<u64>::upload_on(&lo_sec, Class::Secret, s)
            .map_err(|e| format!("rtie_v7 lo upload: {e:?}"))?;
        let hi_d = DevBuf::<u64>::upload_on(&hi_sec, Class::Secret, s)
            .map_err(|e| format!("rtie_v7 hi upload: {e:?}"))?;
        (lo_d, hi_d)
    };
    let upload_mult = |name: &str, want_nt: usize| -> Result<DevBuf<u64>, String> {
        let m_raw = SecretVec::new(
            crate::v4_route::take_mult(name)
                .ok_or_else(|| format!("rtie_v7: staged {name} missing"))?,
        );
        if m_raw.len() != (1usize << want_nt) {
            return Err(format!("rtie_v7: {name} len {} != 2^{want_nt}", m_raw.len()));
        }
        let mut m_sec = SecretVec::with_capacity(m_raw.len());
        for &x in m_raw.iter() {
            m_sec.push(canon(x));
        }
        DevBuf::<u64>::upload_on(&m_sec, Class::Secret, s)
            .map_err(|e| format!("rtie_v7 {name} upload: {e:?}"))
    };
    let m_lo_dev = upload_mult("rowscale_mult_lo", n_t_lo)?;
    let m_hi_dev = upload_mult("rowscale_mult_hi", n_t_hi)?;

    let seed = crate::skel::attempt::seed()?;
    let [(wit_lo, tab_lo), (wit_hi, tab_hi)] = rtie_masks_from_seed_v7(n_w, |inst, nw| {
        seed.msc_masks_in(0, inst, 0, nw)
            .map_err(|e| format!("rtie_v7 msc masks: {e:?}"))
    })?;

    // Exact committed_rowscale.rs:905-946 FS schedule.
    t.absorb_bytes(ROWSCALE_RANGE_TAG);
    t.absorb_u64s(&[
        ROW_SCALE_MAG_BITS_V7 as u64,
        ROW_SCALE_LO_BITS_V7 as u64,
        ROW_SCALE_HI_BITS_V7 as u64,
    ]);
    let alpha_lo = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    let mut rec_lo = RecordReplay::new(TView::new(t));
    let out_lo = prove_rtie_gpu_raw_limb_dev(
        stmt,
        n_w,
        n_t_lo,
        alpha_lo,
        &lo_dev,
        &m_lo_dev,
        &wit_lo,
        &tab_lo,
        &mut rec_lo,
    )?;
    let mut reader_lo = rec_lo.into_reader();

    let alpha_hi = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    let mut rec_hi = RecordReplay::new(TView::new(t));
    let out_hi = prove_rtie_gpu_raw_limb_dev(
        stmt,
        n_w,
        n_t_hi,
        alpha_hi,
        &hi_dev,
        &m_hi_dev,
        &wit_hi,
        &tab_hi,
        &mut rec_hi,
    )?;
    let mut reader_hi = rec_hi.into_reader();

    t.absorb_bytes(ROWSCALE_RECOMB_TAG);
    t.absorb_u64s(&[n_w as u64]);
    let r_recomb: Vec<Gl3> = (0..n_w)
        .map(|_| zkml_reduction::goldilocks::challenge_goldilocks2(t))
        .collect();

    drop(wit_lo);
    drop(tab_lo);
    drop(wit_hi);
    drop(tab_hi);
    drop(lo_dev);
    drop(hi_dev);
    drop(m_lo_dev);
    drop(m_hi_dev);

    let rv_lo = verify_rtie_masked_v7(stmt, n_w, n_t_lo, alpha_lo, &out_lo.proof, &mut reader_lo)
        .map_err(|(w, _)| format!("rtie_v7 lo self-verify failed: {w}"))?;
    reader_lo.check_exhausted("rtie_v7 lo")?;
    let rv_hi = verify_rtie_masked_v7(stmt, n_w, n_t_hi, alpha_hi, &out_hi.proof, &mut reader_hi)
        .map_err(|(w, _)| format!("rtie_v7 hi self-verify failed: {w}"))?;
    reader_hi.check_exhausted("rtie_v7 hi")?;

    let geo = crate::skel::msc_route::head_geo()?;
    let claims = build_rtie_v7_oend_claims(
        &geo,
        stmt,
        shape,
        &RtieV7Verified { lo: rv_lo, hi: rv_hi, r_recomb },
    )
    .map_err(|r| r.why)?;
    for c in claims {
        crate::skel::v4::route::lin_claim(c);
    }
    Ok((out_lo.proof, out_hi.proof))
}

/// Build the exact `OE-X0RTIE` `O_end` linear claims matching
/// `zkml_reduction::skel::v4v::n3_oend_c1b::build_x0_oend_claims` Part B bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
fn build_x0_rtie_oend_claims(
    geo: zkml_reduction::skel::mask_slot::HeadGeo,
    stmt: u8,
    seq: u32,
    layers: u32,
    ns: usize,
    rv_17: &zkml_reduction::fasr_next::ft_stack::RtieVerified<Gl3>,
    rv_20: &zkml_reduction::fasr_next::ft_stack::RtieVerified<Gl3>,
) -> Result<Vec<zkml_reduction::fasr_next::msc::LinClaim<Gl3>>, String> {
    use ark_ff::{Field, One};
    use zkml_reduction::fasr_next::c2p::oend::{
        x0_col_name, X0_N3_NCOLS, X0_RANGE_MULT_17_NAME, X0_RANGE_MULT_20_NAME,
    };
    use zkml_reduction::fasr_next::c2p_verify::v4 as cv4;
    use zkml_reduction::fasr_next::ft_stack::RtieLevelClosing;
    use zkml_reduction::fasr_next::msc::{self, ORACLE_BOUNDARY};
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        X0_RANGE17_EXACT_COLS, X0_RANGE17_EXACT_COUNT, X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT,
        X0_RANGE17_SUB_COUNT, X0_RANGE17_SUB_SPECS, X0_RANGE20_COLS, X0_RANGE20_LOG_SLOTS,
        X0_RANGE20_NT,
    };
    use zkml_reduction::skel::mask_slot::{
        oex0_rtie_inst_rel_bases, OEX0_RTIE_BIG_INST0, OEX0_RTIE_BIG_INST1, OEX0_RTIE_HOMES_INST0,
        OEX0_RTIE_HOMES_INST1, OEX0_RTIE_SMALL_INST0, OEX0_RTIE_SMALL_INST1,
    };

    let btab = cv4::boundary_slot_table_at(seq, layers, stmt)
        .ok_or_else(|| "prove_x0_rtie_v7: missing boundary slot table".to_string())?;
    let find_slot = |name: &str| {
        btab.iter()
            .find(|s| s.name == name)
            .ok_or_else(|| format!("prove_x0_rtie_v7: missing boundary slot {name}"))
    };
    let mut x0_col_slots = Vec::with_capacity(X0_N3_NCOLS);
    for c in 0..X0_N3_NCOLS {
        x0_col_slots.push(find_slot(&x0_col_name(c))?);
    }
    let mult17_slot = find_slot(X0_RANGE_MULT_17_NAME)?;
    let mult20_slot = find_slot(X0_RANGE_MULT_20_NAME)?;

    let one = Gl3::one();
    let x = Gl3::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let scalar_term = |offset: u64, coef: Gl3| msc::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * tail,
    };
    let round_block = |g: Gl3, d: usize, offset: u64| -> Result<Vec<msc::LinTerm<Gl3>>, String> {
        let ne = match d {
            1..=3 => 2usize,
            4..=7 => 3usize,
            _ => return Err(format!("prove_x0_rtie_v7: unsupported round degree {d}")),
        };
        let mut raw: Vec<(Vec<Gl3>, Gl3)> = vec![(Vec::new(), Gl3::one())];
        for i in 0..ne {
            let xi = (0..i).fold(g, |a, _| a * a);
            let one_p = Gl3::one() + xi;
            let inv = if one_p.is_zero() { None } else { one_p.inverse() };
            let mut next = Vec::with_capacity(raw.len() * if inv.is_none() { 2 } else { 1 });
            for (p, c) in &raw {
                match inv {
                    None => {
                        for bit in 0..2u64 {
                            let mut q = p.clone();
                            q.push(Gl3::from_base(B::from(bit)));
                            next.push((q, if bit == 0 { *c } else { *c * xi }));
                        }
                    }
                    Some(inv_v) => {
                        let mut q = p.clone();
                        q.push(xi * inv_v);
                        next.push((q, *c * one_p));
                    }
                }
            }
            raw = next;
        }
        Ok(raw
            .into_iter()
            .map(|(mut pt, coef)| {
                pt.push(z1);
                pt.push(z2);
                msc::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset,
                    log_size: (ne + 2) as u32,
                    point: pt,
                    coef: coef * tail,
                }
            })
            .collect())
    };
    let split_big_block = |g: Gl3, at: u64| -> Result<Vec<msc::LinTerm<Gl3>>, String> {
        let raw = round_block(g, 4, at)?;
        let mut out = Vec::with_capacity(raw.len() * 2);
        for t in raw {
            if t.log_size != 5 || t.point.len() != 5 {
                return Err("prove_x0_rtie_v7: unexpected big-block shape".into());
            }
            let p4 = t.point[4];
            let p_lo = t.point[..4].to_vec();
            out.push(msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at,
                log_size: 4,
                point: p_lo.clone(),
                coef: t.coef * (Gl3::one() - p4),
            });
            out.push(msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at + 16,
                log_size: 4,
                point: p_lo,
                coef: t.coef * p4,
            });
        }
        Ok(out)
    };
    let eq_table_lsb = |point: &[Gl3]| -> Vec<Gl3> {
        let mut tbl = vec![Gl3::one()];
        for &b in point {
            let hi: Vec<Gl3> = tbl.iter().map(|&v| v * b).collect();
            let mut next = Vec::with_capacity(2 * tbl.len());
            next.extend(tbl.iter().zip(&hi).map(|(&v, &h)| v - h));
            next.extend(hi);
            tbl = next;
        }
        tbl
    };

    let mut rtie_claims = Vec::new();
    let specs = [
        (
            0usize,
            rv_17,
            ns + X0_RANGE17_LOG_SLOTS,
            X0_RANGE17_NT,
            mult17_slot,
            OEX0_RTIE_BIG_INST0,
            OEX0_RTIE_SMALL_INST0,
            OEX0_RTIE_HOMES_INST0 as usize,
        ),
        (
            1usize,
            rv_20,
            ns + X0_RANGE20_LOG_SLOTS,
            X0_RANGE20_NT,
            mult20_slot,
            OEX0_RTIE_BIG_INST1,
            OEX0_RTIE_SMALL_INST1,
            OEX0_RTIE_HOMES_INST1 as usize,
        ),
    ];
    for (inst_idx, rv, want_nw, want_nt, mult_slot, big_cap, small_cap, homes_cap) in specs {
        let (big_rel, small_rel, homes_rel, blinds_rel) = oex0_rtie_inst_rel_bases(inst_idx)
            .ok_or_else(|| format!("prove_x0_rtie_v7: bad inst {inst_idx}"))?;
        let total_homes = rv.plan.total();
        let home_term = |q: u64, coef: Gl3| -> Result<msc::LinTerm<Gl3>, String> {
            let rel = q
                .checked_sub(rv.plan.q_w0)
                .ok_or_else(|| format!("prove_x0_rtie_v7[{inst_idx}]: home q {q} < q_w0"))?
                as usize;
            if rel >= total_homes || rel >= homes_cap {
                return Err(format!("prove_x0_rtie_v7[{inst_idx}]: home rel {rel} out of bounds"));
            }
            Ok(scalar_term(geo.base + homes_rel + 4 * rel as u64, coef))
        };
        let blind_term = |blind_idx: usize, coef: Gl3| -> Result<msc::LinTerm<Gl3>, String> {
            if blind_idx >= 4 {
                return Err(format!("prove_x0_rtie_v7[{inst_idx}]: blind_idx {blind_idx} >= 4"));
            }
            Ok(scalar_term(geo.base + blinds_rel + 4 * blind_idx as u64, coef))
        };

        // 1. L_tieQ
        {
            let z_row = rv.l_tie_q.zeta_leaf[..ns].to_vec();
            let z_col = &rv.l_tie_q.zeta_leaf[ns..];
            let col_w = eq_table_lsb(z_col);
            let mut terms = Vec::new();
            let mut rhs = rv.l_tie_q.rhs;
            if inst_idx == 0 {
                for (slot, &c) in X0_RANGE17_EXACT_COLS.iter().enumerate() {
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * col_w[slot],
                    });
                }
                for (k, &(c, width)) in X0_RANGE17_SUB_SPECS.iter().enumerate() {
                    let slot_raw = X0_RANGE17_EXACT_COUNT + k;
                    let slot_shift = X0_RANGE17_EXACT_COUNT + X0_RANGE17_SUB_COUNT + k;
                    let delta_w = Gl3::from_base(B::from((1u64 << 17) - (1u64 << width)));
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * (col_w[slot_raw] + col_w[slot_shift]),
                    });
                    rhs -= rv.l_tie_q.col_coef * col_w[slot_shift] * delta_w;
                }
            } else {
                for (slot, &c) in X0_RANGE20_COLS.iter().enumerate() {
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * col_w[slot],
                    });
                }
            }
            for ht in &rv.l_tie_q.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            rtie_claims.push(msc::LinClaim { terms, value: rhs });
        }

        // 2. L_tieP
        {
            let terms = rv
                .l_tie_p
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_tie_p.rhs });
        }

        // 3. L_T on x0_range_mult_{17,20}
        {
            let mut terms = vec![msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: mult_slot.offset,
                log_size: mult_slot.log_size,
                point: rv.l_t.zeta_leaf.clone(),
                coef: rv.l_t.col_coef,
            }];
            for ht in &rv.l_t.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_t.rhs });
        }

        // 4. L_TQ
        {
            let terms = rv
                .l_tq
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_tq.rhs });
        }

        // 5. L_CB for W (2 + want_nw) and T (2 + want_nt)
        let base_t_small = want_nw * want_nw.saturating_sub(1) / 2;
        let big_cell = |side_t: bool, level_idx: usize| -> Result<u64, String> {
            let idx = (if side_t { (2 + want_nw) + level_idx } else { level_idx }) as u64;
            if idx >= big_cap {
                return Err(format!("prove_x0_rtie_v7[{inst_idx}]: big idx {idx} >= {big_cap}"));
            }
            Ok(geo.base + big_rel + 32 * idx)
        };
        let small_cell = |side_t: bool, deep_idx: usize, ri: usize| -> Result<u64, String> {
            let idx = ((if side_t { base_t_small } else { 0 })
                + deep_idx * (deep_idx - 1) / 2
                + ri) as u64;
            if idx >= small_cap {
                return Err(format!("prove_x0_rtie_v7[{inst_idx}]: small idx {idx} >= {small_cap}"));
            }
            Ok(geo.base + small_rel + 16 * idx)
        };
        let mut push_cb = |side_t: bool, cb_list: &[RtieLevelClosing<Gl3>]| -> Result<(), String> {
            for (lv_idx, lv) in cb_list.iter().enumerate() {
                let mut terms = Vec::new();
                for ht in &lv.off_terms {
                    terms.push(home_term(ht.q, ht.coef)?);
                }
                if lv_idx == 0 {
                    terms.extend(split_big_block(lv.point[0], big_cell(side_t, 0)?)?);
                } else if lv_idx == 1 {
                    terms.extend(round_block(lv.point[0], 4, big_cell(side_t, 1)?)?);
                } else {
                    let deep_idx = lv_idx - 2;
                    let j = deep_idx + 1;
                    for i in 0..deep_idx {
                        terms.extend(round_block(lv.point[i], 3, small_cell(side_t, deep_idx, i)?)?);
                    }
                    terms.extend(round_block(lv.point[j - 1], 4, big_cell(side_t, 2 + deep_idx)?)?);
                }
                rtie_claims.push(msc::LinClaim { terms, value: lv.sigma });
            }
            Ok(())
        };
        let _ = want_nt;
        push_cb(false, &rv.cb_w)?;
        push_cb(true, &rv.cb_t)?;

        // 6. 4 blind ties in exact n3_oend_c1b order: d_W, c_W, d_T, c_T
        for (blind_idx, bt) in [
            (X0_RTIE_BLIND_D_W, &rv.blind_w_d),
            (X0_RTIE_BLIND_C_W, &rv.blind_w_c),
            (X0_RTIE_BLIND_D_T, &rv.blind_t_d),
            (X0_RTIE_BLIND_C_T, &rv.blind_t_c),
        ] {
            rtie_claims.push(msc::LinClaim {
                terms: vec![blind_term(blind_idx, bt.blind_coef)?, home_term(bt.home.q, bt.home.coef)?],
                value: bt.rhs,
            });
        }

        // 7. L_R7: c_W - c_T = 0
        rtie_claims.push(msc::LinClaim {
            terms: vec![
                blind_term(X0_RTIE_BLIND_C_W, Gl3::one())?,
                blind_term(X0_RTIE_BLIND_C_T, -Gl3::one())?,
            ],
            value: Gl3::zero(),
        });
    }
    Ok(rtie_claims)
}

/// Live GPU prover for `0xF7` Oracle-6 `x0(gather)` dual raw-limb RTIE instances:
/// Inst 0 `(ns + 6, 17)` (`64 * 2^ns` packed witness) and Inst 1 `(ns + 5, 20)` (`32 * 2^ns`
/// packed witness). Packs witnesses purely on GPU via `n3_mode_t_v2_ffi::pack_x0_rtie_wit`,
/// draws `alpha_17` (`T_X0_ALPHA17`) -> proves Inst 0 -> draws `alpha_20` (`T_X0_ALPHA20`) ->
/// proves Inst 1, self-verifies both via `verify_rtie_masked_v7`, and pushes all `OE-X0RTIE`
/// claims into `v4::route::lin_claim` matching `n3_oend_c1b::build_x0_oend_claims` bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_x0_rtie_v7<F: FsChain>(
    stmt: u8,
    seq: u32,
    layers: u32,
    ns: usize,
    cols_102_dev: &DevBuf<u64>,
    mult17_dev: &DevBuf<u64>,
    mult20_dev: &DevBuf<u64>,
    oend_seed: &[u8; 32],
    ch: &mut F,
    stream: Stream,
) -> Result<(RtieMaskedProof<Gl3>, RtieMaskedProof<Gl3>), String> {
    use zkml_reduction::fasr_next::ft_stack::verify_rtie_masked_v7;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        T_X0_ALPHA17, T_X0_ALPHA20, X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, X0_RANGE20_LOG_SLOTS,
        X0_RANGE20_NT,
    };

    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    if ns == 0 || ns > 12 || seq != (1u32 << ns) {
        return Err(format!("prove_x0_rtie_v7: bad ns={ns} seq={seq}"));
    }
    let rows = 1usize << ns;
    let n_w17 = ns + X0_RANGE17_LOG_SLOTS;
    let n_w20 = ns + X0_RANGE20_LOG_SLOTS;

    let mut wit17_dev = DevBuf::<u64>::uninit_on(64 * rows, Class::Secret, stream)
        .map_err(|e| format!("prove_x0_rtie_v7 wit17 alloc: {e:?}"))?;
    let mut wit20_dev = DevBuf::<u64>::uninit_on(32 * rows, Class::Secret, stream)
        .map_err(|e| format!("prove_x0_rtie_v7 wit20 alloc: {e:?}"))?;
    crate::gpu1to1::n3_mode_t_v2_ffi::pack_x0_rtie_wit(
        cols_102_dev,
        &mut wit17_dev,
        &mut wit20_dev,
        ns as u32,
        stream,
    )?;
    if stream.raw() != Stream::compute().raw() {
        stream
            .sync("prove_x0_rtie_v7 pack->compute")
            .map_err(|e| format!("prove_x0_rtie_v7 sync: {e:?}"))?;
    }

    let [(wit17_m, tab17_m), (wit20_m, tab20_m)] =
        x0_rtie_masks_from_seed_v7(ns, |inst, nw| oend_seed_msc(oend_seed, inst, nw))?;

    let alpha_17 = Gl3::challenge(ch, T_X0_ALPHA17);
    let mut rec_17 = RecordReplay::new(&mut *ch);
    let out_17 = prove_rtie_gpu_raw_limb_dev(
        stmt,
        n_w17,
        X0_RANGE17_NT,
        alpha_17,
        &wit17_dev,
        mult17_dev,
        &wit17_m,
        &tab17_m,
        &mut rec_17,
    )?;
    let mut reader_17 = rec_17.into_reader();

    let alpha_20 = Gl3::challenge(ch, T_X0_ALPHA20);
    let mut rec_20 = RecordReplay::new(&mut *ch);
    let out_20 = prove_rtie_gpu_raw_limb_dev(
        stmt,
        n_w20,
        X0_RANGE20_NT,
        alpha_20,
        &wit20_dev,
        mult20_dev,
        &wit20_m,
        &tab20_m,
        &mut rec_20,
    )?;
    let mut reader_20 = rec_20.into_reader();

    drop(wit17_m);
    drop(tab17_m);
    drop(wit20_m);
    drop(tab20_m);
    drop(wit17_dev);
    drop(wit20_dev);

    let rv_17 = verify_rtie_masked_v7(stmt, n_w17, X0_RANGE17_NT, alpha_17, &out_17.proof, &mut reader_17)
        .map_err(|(w, _)| format!("prove_x0_rtie_v7 inst0 self-verify failed: {w}"))?;
    reader_17.check_exhausted("prove_x0_rtie_v7 inst0")?;
    let rv_20 = verify_rtie_masked_v7(stmt, n_w20, X0_RANGE20_NT, alpha_20, &out_20.proof, &mut reader_20)
        .map_err(|(w, _)| format!("prove_x0_rtie_v7 inst1 self-verify failed: {w}"))?;
    reader_20.check_exhausted("prove_x0_rtie_v7 inst1")?;

    let geo = crate::skel::msc_route::head_geo()?;
    let claims = build_x0_rtie_oend_claims(geo, stmt, seq, layers, ns, &rv_17, &rv_20)?;
    crate::skel::v4::c2::push_head_live_lin(&claims);
    Ok((out_17.proof, out_20.proof))
}

/// Fill the `OE-X1H` band (78 big blocks, 590 small blocks, 304 home groups, 8 blind groups
/// with `c_W == c_T` per instance) inside the `O_end` MSC slot buffer `cells` from a seed callback.
/// Every temporary secret host buffer is scrubbed via `HostSecret` on drop and unwind.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn headft_fill_cells(
    n_w: usize,
    n_t: usize,
    stmt: u8,
    geo: &zkml_reduction::skel::mask_slot::HeadGeo,
    cells: &mut [u64],
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::mask_slot::{
        oend_scal_cells, OEX1H_BAND_CELLS, OEX1H_BLINDS_PER_INST, OEX1H_HOMES_PER_INST,
        OEX1H_REL_FIRST,
    };
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    use zkml_reduction::skel::v4v::rtie_c1b::head_ft::{
        headft_blind_cell, headft_block_cell_big, headft_block_cell_small, headft_home_cell,
        HEADFT_BLIND_C_T, HEADFT_BLIND_C_W, HEADFT_BLIND_D_T, HEADFT_BLIND_D_W, HEADFT_INST_SCAL,
        HEADFT_INST_T, HEADFT_INST_W, HEAD_FT_INSTANCES,
    };
    use zkml_reduction::skel::v4v::rtie_c1b::rtie_degrees;

    let plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
    let scal_cells = oend_scal_cells(stmt);
    if geo.cells < OEX1H_REL_FIRST + OEX1H_BAND_CELLS + scal_cells {
        return Err("headft_fill_cells: MSC slot too small for OE-X1H".into());
    }
    let need_end = (OEX1H_REL_FIRST + OEX1H_BAND_CELLS) as usize;
    if cells.len() < need_end {
        return Err(format!("headft_fill_cells: cells len {} < {need_end}", cells.len()));
    }

    let scal_words_per_inst = ((OEX1H_HOMES_PER_INST + OEX1H_BLINDS_PER_INST) * 3) as usize;
    let blind_base = (OEX1H_HOMES_PER_INST * 3) as usize;

    for k in 0..HEAD_FT_INSTANCES {
        // 1. Homes (rel in 0..plan.total()) and 4 blinds [c_W, c_T=c_W, d_W, d_T].
        let sw = HostSecret::new(msc(HEADFT_INST_SCAL[k], scal_words_per_inst)?);
        if sw.len() != scal_words_per_inst {
            return Err(format!(
                "headft scal masks[{k}]: {} words, {scal_words_per_inst} wanted",
                sw.len()
            ));
        }
        for rel in 0..plan.total() {
            let at = (headft_home_cell(geo, k, rel).map_err(str::to_string)? - geo.base) as usize;
            cells[at] = sw[3 * rel];
            cells[at + 1] = sw[3 * rel + 1];
            cells[at + 2] = sw[3 * rel + 2];
            cells[at + 3] = 0;
        }
        let cw_off = blind_base;
        let dw_off = blind_base + 6;
        let dt_off = blind_base + 9;
        for (blind_idx, src_off) in [
            (HEADFT_BLIND_C_W, cw_off),
            (HEADFT_BLIND_C_T, cw_off),
            (HEADFT_BLIND_D_W, dw_off),
            (HEADFT_BLIND_D_T, dt_off),
        ] {
            let at = (headft_blind_cell(geo, k, blind_idx).map_err(str::to_string)? - geo.base) as usize;
            cells[at] = sw[src_off];
            cells[at + 1] = sw[src_off + 1];
            cells[at + 2] = sw[src_off + 2];
            cells[at + 3] = 0;
        }
        drop(sw);

        // 2. OE-X1H round blocks (W side then T side).
        for (side_t, inst, depth) in [(false, HEADFT_INST_W[k], n_w), (true, HEADFT_INST_T[k], n_t)] {
            let degs = rtie_degrees(depth);
            let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
            let words = HostSecret::new(msc(inst, nw)?);
            if words.len() != nw {
                return Err(format!("headft msc masks[{k}]: {} words, {nw} wanted", words.len()));
            }
            let mut j = 0usize;
            for lv in 0..(2 + depth) {
                if lv >= 2 {
                    let deep_idx = lv - 2;
                    for ri in 0..deep_idx {
                        let at = (headft_block_cell_small(geo, k, side_t, deep_idx, ri)
                            .map_err(str::to_string)?
                            - geo.base) as usize;
                        for e in 0..=3 {
                            for t in 0..3 {
                                cells[at + cell_in_block(3, e, t)?] =
                                    words[mask_counter(&degs, j, e, t)? as usize];
                            }
                        }
                        j += 1;
                    }
                }
                let at = (headft_block_cell_big(geo, k, side_t, lv).map_err(str::to_string)? - geo.base)
                    as usize;
                for e in 0..=4 {
                    for t in 0..3 {
                        cells[at + cell_in_block(4, e, t)?] =
                            words[mask_counter(&degs, j, e, t)? as usize];
                    }
                }
                j += 1;
            }
        }
    }
    Ok(())
}

/// Derive `[(wit_masks, tab_masks); 2]` matching [`headft_fill_cells`] bit-for-bit.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn headft_masks_from_seed_with(
    n_w: usize,
    n_t: usize,
    mut msc: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<[(RtieSideMasks, RtieSideMasks); 2], String> {
    use crate::skel::msc_route::HostSecret;
    use zkml_reduction::skel::mask_slot::{OEX1H_BLINDS_PER_INST, OEX1H_HOMES_PER_INST};
    use zkml_reduction::skel::msc_prove::{mask_counter, scalar_from_words};
    use zkml_reduction::skel::v4v::rtie_c1b::head_ft::{
        HEADFT_INST_SCAL, HEADFT_INST_T, HEADFT_INST_W, HEAD_FT_INSTANCES,
    };
    use zkml_reduction::skel::v4v::rtie_c1b::rtie_degrees;

    let _plan = RtieHomePlan::new(n_w, n_t).map_err(str::to_string)?;
    let scal_words_per_inst = ((OEX1H_HOMES_PER_INST + OEX1H_BLINDS_PER_INST) * 3) as usize;
    let blind_base = (OEX1H_HOMES_PER_INST * 3) as usize;
    let w_len = 6 + 4 * n_w;

    let mut out = Vec::with_capacity(HEAD_FT_INSTANCES);
    for k in 0..HEAD_FT_INSTANCES {
        let sw = HostSecret::new(msc(HEADFT_INST_SCAL[k], scal_words_per_inst)?);
        if sw.len() != scal_words_per_inst {
            return Err(format!(
                "headft scal masks[{k}]: {} words, {scal_words_per_inst} wanted",
                sw.len()
            ));
        }
        let gl3_at = |off: usize| scalar_from_words::<Gl3>(&[sw[off], sw[off + 1], sw[off + 2]]);
        let c_common = gl3_at(blind_base);
        let d_w = gl3_at(blind_base + 6);
        let d_t = gl3_at(blind_base + 9);
        if d_w.is_zero() || d_t.is_zero() {
            return Err(format!("headft[{k}]: zero blind d sampled"));
        }

        let mut build_side =
            |rel0: usize, inst: u32, depth: usize, blind_d: Gl3| -> Result<RtieSideMasks, String> {
                let mut rel = rel0;
                let u_rag_a = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
                rel += 3;
                let u_rag_b = [gl3_at(3 * rel), gl3_at(3 * (rel + 1)), gl3_at(3 * (rel + 2))];
                rel += 3;
                let mut u_deep = Vec::with_capacity(depth);
                for _ in 0..depth {
                    u_deep.push([
                        gl3_at(3 * rel),
                        gl3_at(3 * (rel + 1)),
                        gl3_at(3 * (rel + 2)),
                        gl3_at(3 * (rel + 3)),
                    ]);
                    rel += 4;
                }
                let degs = rtie_degrees(depth);
                let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
                let words = HostSecret::new(msc(inst, nw)?);
                if words.len() != nw {
                    return Err(format!("headft msc masks[{k}]: {} words, {nw} wanted", words.len()));
                }
                let poly_of = |j: usize, d: usize| -> Result<[Gl3; 5], String> {
                    let mut cs = [Gl3::zero(); 5];
                    for e in 0..=d {
                        let w = [
                            words[mask_counter(&degs, j, e, 0)? as usize],
                            words[mask_counter(&degs, j, e, 1)? as usize],
                            words[mask_counter(&degs, j, e, 2)? as usize],
                        ];
                        cs[e] = scalar_from_words::<Gl3>(&w);
                    }
                    Ok(cs)
                };
                let m_rag_a = poly_of(0, 4)?;
                let m_rag_b = poly_of(1, 4)?;
                let mut j = 2usize;
                let mut m_deep = Vec::with_capacity(depth);
                for idx in 0..depth {
                    let mut lvl = Vec::with_capacity(idx + 1);
                    for _ in 0..idx {
                        lvl.push(poly_of(j, 3)?);
                        j += 1;
                    }
                    lvl.push(poly_of(j, 4)?);
                    j += 1;
                    m_deep.push(lvl);
                }
                Ok(RtieSideMasks { blind_c: c_common, blind_d, u_rag_a, u_rag_b, m_rag_a, m_rag_b, u_deep, m_deep })
            };

        let wit = build_side(0, HEADFT_INST_W[k], n_w, d_w)?;
        let tab = build_side(w_len, HEADFT_INST_T[k], n_t, d_t)?;
        drop(sw);
        out.push((wit, tab));
    }
    out.try_into().map_err(|_| "headft: instance count mismatch".to_string())
}

/// [`headft_fill_cells`] using the active attempt seed during `commit_boundary`.
#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn headft_slot_fill(_seq: u32, _layers: u32, cells: &mut [u64]) -> Result<(), String> {
    use zkml_reduction::committed_logit_row::range_table_vars;
    use zkml_reduction::skel::mask_slot::OEX1H_MAX_NW;
    use zkml_reduction::skel::v4v::rtie_c1b::{self, head_ft};

    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    rtie_c1b::check_rtie_pair(stmt).map_err(str::to_string)?;
    if !head_ft::headft_masked_at(stmt) {
        return Ok(());
    }
    let n_w = OEX1H_MAX_NW;
    let n_t = range_table_vars();
    let geo = crate::skel::msc_route::head_geo()?;
    let seed = crate::skel::attempt::seed()?;
    headft_fill_cells(n_w, n_t, stmt, &geo, cells, |inst, nw| {
        seed.msc_masks_in(0, inst, 0, nw).map_err(|e| format!("headft msc masks: {e:?}"))
    })
}

#[cfg(all(feature = "skel", feature = "field_k3"))]
pub fn prove_logit_range_masked(
    shape: (u32, u32, u32),
    dims: zkml_reduction::committed_logit_row::LogitRowDims,
    limb_msg: &[B],
    t: &mut zkml_reduction::transcript::Transcript,
) -> Result<[RtieMaskedProof<Gl3>; 2], String> {
    use zkml_reduction::committed_logit_row::{
        range_table_vars, HEAD_FT_INSTANCES_V6, LOGIT_LIMB_BITS, LOGIT_RANGE_TAG,
    };
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::mask_slot::OEX1H_MAX_NW;
    use zkml_reduction::skel::v4v::rtie_c1b::{self, head_ft};
    use zkml_reduction::wipe::SecretVec;

    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    rtie_c1b::check_rtie_pair(stmt).map_err(str::to_string)?;
    if !head_ft::headft_masked_at(stmt) {
        return Err(NAME_RTIE_STMT_INERT.into());
    }
    let n_w = dims.n_witness_vars();
    let n_t = range_table_vars();
    if n_w != OEX1H_MAX_NW {
        return Err(format!("headft: witness depth {n_w} != {OEX1H_MAX_NW} filled in OE-X1H"));
    }
    if limb_msg.len() != (1usize << n_w) {
        return Err(format!("headft: limb_msg len {} != 2^{n_w}", limb_msg.len()));
    }

    let s = Stream::compute();
    let limit = 1u64 << LOGIT_LIMB_BITS;
    let u_dev = {
        let mut u_sec = SecretVec::with_capacity(limb_msg.len());
        for &x in limb_msg {
            let v = canon(x);
            if v >= limit {
                return Err(format!("headft: limb value out of {LOGIT_LIMB_BITS}-bit range"));
            }
            u_sec.push((v << 1) | 1u64);
        }
        DevBuf::<u64>::upload_on(&u_sec, Class::Secret, s)
            .map_err(|e| format!("headft u upload: {e:?}"))?
    };
    let m_dev = {
        let m_raw = SecretVec::new(
            crate::v4_route::take_mult("logit_limb_mult")
                .ok_or_else(|| "headft: staged logit_limb_mult missing".to_string())?,
        );
        if m_raw.len() != (1usize << n_t) {
            return Err(format!("headft: logit_limb_mult len {} != 2^{n_t}", m_raw.len()));
        }
        let mut m_sec = SecretVec::with_capacity(m_raw.len());
        for &x in m_raw.iter() {
            m_sec.push(canon(x));
        }
        DevBuf::<u64>::upload_on(&m_sec, Class::Secret, s)
            .map_err(|e| format!("headft m upload: {e:?}"))?
    };

    let seed = crate::skel::attempt::seed()?;
    let mask_pairs = headft_masks_from_seed_with(n_w, n_t, |inst, nw| {
        seed.msc_masks_in(0, inst, 0, nw).map_err(|e| format!("headft msc masks: {e:?}"))
    })?;

    // Exact legacy absorbs matching `verify_committed_logit_rows`.
    t.absorb_bytes(LOGIT_RANGE_TAG);
    t.absorb_u64s(&[LOGIT_LIMB_BITS as u64]);

    let mut proofs = Vec::with_capacity(HEAD_FT_INSTANCES_V6);
    let mut verified = Vec::with_capacity(HEAD_FT_INSTANCES_V6);
    for (k, (wit_masks, tab_masks)) in mask_pairs.into_iter().enumerate() {
        let alpha = zkml_reduction::goldilocks::challenge_goldilocks2(t);
        let mut rec = RecordReplay::new(TView::new(t));
        let out = prove_rtie_gpu_with_key_dev_bits(
            &head_ft::headft_masked_at,
            stmt,
            n_w,
            n_t,
            alpha,
            &u_dev,
            &m_dev,
            &wit_masks,
            &tab_masks,
            LOGIT_LIMB_BITS + 1,
            &mut rec,
        )?;
        drop(wit_masks);
        drop(tab_masks);

        let mut reader = rec.into_reader();
        let rv = head_ft::verify_headft_instance(stmt, n_w, n_t, alpha, &out.proof, &mut reader)
            .map_err(|(w, _)| format!("headft[{k}] prover self-verify failed: {w}"))?;
        if let Some(m) = reader.mismatch {
            return Err(format!("headft[{k}] {m}"));
        }
        if reader.a_pos != reader.absorbs.len() || reader.s_pos != reader.squeezes.len() {
            return Err(format!(
                "headft[{k}] replay length mismatch: absorbs {}/{}, squeezes {}/{}",
                reader.a_pos,
                reader.absorbs.len(),
                reader.s_pos,
                reader.squeezes.len()
            ));
        }
        proofs.push(out.proof);
        verified.push(rv);
    }
    drop(u_dev);
    drop(m_dev);

    let rv_arr: [zkml_reduction::fasr_next::ft_stack::RtieVerified<Gl3>; 2] =
        verified.try_into().map_err(|_| "headft: verified count mismatch".to_string())?;
    let geo = crate::skel::msc_route::head_geo()?;
    let claims = head_ft::build_headft_oend_claims(&geo, stmt, shape, dims, &rv_arr)
        .map_err(|r| r.why)?;
    for c in claims {
        crate::skel::v4::route::lin_claim(c);
    }
    proofs.try_into().map_err(|_| "headft: proof count mismatch".to_string())
}

// =================================================================================================
// T38-2 / T38-17: W6 GPU masked X4/X5 LogUp* device twin on existing `ft_rtie_masked.cu` (0 .cu!)
// =================================================================================================

pub const W6_TILE_DEPTH: usize = 15;

pub const W6_TILE_DEPTH_V6: usize = 21;

pub const NAME_W6_TILE_DEPTH_V6: &str = "w6 tile depth at 0xF6 must be W6_TILE_DEPTH_V6 = 21 (15 refused)";
/// S4_WB: refusal text for tile depth 21 at `0x04`, `0xF4` or `0xF5` (these keep 15, byte-identical).
pub const NAME_W6_TILE_DEPTH_OFF_V6: &str = "w6 tile depth 21 is exact 0xF6 only (0x04/0xF4/0xF5 keep 15)";

/// The tile depth a W6/ExpLs/RangeTab caller passes at statement byte `version`: 21 at exact
/// `0xF6`, 15 elsewhere.
pub fn w6_tile_depth_for(version: u8) -> usize {
    if zkml_verifier::fasr_next::is_v6zk(version) { W6_TILE_DEPTH_V6 } else { W6_TILE_DEPTH }
}

/// Census check of every production caller: `tile_depth` must equal [`w6_tile_depth_for`].
pub fn w6_check_tile_depth(version: u8, tile_depth: usize) -> Result<(), String> {
    if tile_depth == w6_tile_depth_for(version) {
        Ok(())
    } else if zkml_verifier::fasr_next::is_v6zk(version) {
        Err(format!("{NAME_W6_TILE_DEPTH_V6}: got {tile_depth}"))
    } else {
        Err(format!("{NAME_W6_TILE_DEPTH_OFF_V6}: stmt {version:#04x} got {tile_depth}"))
    }
}

thread_local! {
    static W6_LAUNCH_LOG: std::cell::RefCell<Option<Vec<(&'static str, u32, u32)>>> =
        const { std::cell::RefCell::new(None) };
    #[cfg(feature = "c2p_test_seed")]
    static W6_PLANT_SECRET_D2H: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Start recording W6 GPU kernel launches on this thread (for T-SC1 two-witness invariance).
pub fn w6_launch_log_start() {
    W6_LAUNCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
}

pub fn w6_launch_log_take() -> Vec<(&'static str, u32, u32)> {
    W6_LAUNCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default())
}

#[inline]
fn w6_log(name: &'static str, arg1: u32, arg2: u32) {
    W6_LAUNCH_LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            v.push((name, arg1, arg2));
        }
    });
}

/// Test-only positive control guard (W5 M6: gated strictly under `feature = "c2p_test_seed"`,
/// absent from DEV/record builds): plants a 1-word `Class::Secret` D2H download inside
/// `prove_exp_ls_pair_masked_gpu_dev` to verify the D2H probe detects secret host copies.
#[cfg(feature = "c2p_test_seed")]
pub struct W6PlantSecretD2hGuard(bool);

#[cfg(feature = "c2p_test_seed")]
pub fn plant_w6_secret_d2h_for_test() -> W6PlantSecretD2hGuard {
    W6PlantSecretD2hGuard(W6_PLANT_SECRET_D2H.with(|c| c.replace(true)))
}

#[cfg(feature = "c2p_test_seed")]
impl Drop for W6PlantSecretD2hGuard {
    fn drop(&mut self) {
        W6_PLANT_SECRET_D2H.with(|c| c.set(self.0));
    }
}

/// Secret mask bundle for one W6 masked X4/X5 LogUp* pair (`lo` or `hi`) on GPU.
/// Non-cloneable and non-Debug; every field is volatile-zeroed on `Drop` (normal return,
/// error return, and panic unwind).
pub struct GpuExpLsPairMasks {
    pub c_blind: Gl3,
    pub d_w: Gl3,
    pub d_t: Gl3,
    pub w_rag_a_u: [Gl3; 3],
    pub w_rag_b_u: [Gl3; 3],
    pub w_rag_a_m: [Gl3; 5],
    pub w_rag_b_m: [Gl3; 5],
    pub w_split_u: Vec<[Gl3; 4]>,
    pub w_split_m: Vec<[Gl3; 5]>,
    pub w_deep_u: Vec<Vec<[Gl3; 4]>>,
    pub w_deep_m: Vec<Vec<Vec<[Gl3; 5]>>>,
    pub t_rag_a_u: [Gl3; 3],
    pub t_rag_b_u: [Gl3; 3],
    pub t_rag_a_m: [Gl3; 5],
    pub t_rag_b_m: [Gl3; 5],
    pub t_deep_u: Vec<[Gl3; 4]>,
    pub t_deep_m: Vec<Vec<[Gl3; 5]>>,
}

impl Drop for GpuExpLsPairMasks {
    fn drop(&mut self) {
        self.scrub_in_place();
    }
}

impl GpuExpLsPairMasks {
    /// Volatile-zero every secret scalar and vector capacity in place (called by `Drop`).
    pub fn scrub_in_place(&mut self) {
        use zkml_reduction::wipe::{scrub_bytes, scrub_vec};
        fn scrub_slice<T: Copy>(s: &mut [T]) {
            let n = std::mem::size_of_val(s);
            // SAFETY: `T: Copy` has no drop glue; volatile zeroing its byte span is valid.
            let b = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, n) };
            scrub_bytes(b);
        }
        scrub_slice(std::slice::from_mut(&mut self.c_blind));
        scrub_slice(std::slice::from_mut(&mut self.d_w));
        scrub_slice(std::slice::from_mut(&mut self.d_t));
        scrub_slice(&mut self.w_rag_a_u);
        scrub_slice(&mut self.w_rag_b_u);
        scrub_slice(&mut self.w_rag_a_m);
        scrub_slice(&mut self.w_rag_b_m);
        scrub_vec(&mut self.w_split_u);
        scrub_vec(&mut self.w_split_m);
        for g in &mut self.w_deep_u {
            scrub_vec(g);
        }
        for g in &mut self.w_deep_m {
            for lv in g {
                scrub_vec(lv);
            }
        }
        scrub_slice(&mut self.t_rag_a_u);
        scrub_slice(&mut self.t_rag_b_u);
        scrub_slice(&mut self.t_rag_a_m);
        scrub_slice(&mut self.t_rag_b_m);
        scrub_vec(&mut self.t_deep_u);
        for lv in &mut self.t_deep_m {
            scrub_vec(lv);
        }
    }

    /// Build from the CPU reference `ExpLsPairMasks` (test/differential KAT helper).
    #[cfg(any(test, feature = "skel"))]
    pub fn from_ref_masks(m: &zkml_reduction::skel::v4v::den_p10_c1b::test_ref::ExpLsPairMasks) -> Self {
        let pad_poly = |p: &[Gl3]| -> [Gl3; 5] {
            let mut out = [Gl3::zero(); 5];
            for (i, &v) in p.iter().take(5).enumerate() {
                out[i] = v;
            }
            out
        };
        Self {
            c_blind: m.c_blind,
            d_w: m.d_w,
            d_t: m.d_t,
            w_rag_a_u: m.w_rag_a_u,
            w_rag_b_u: m.w_rag_b_u,
            w_rag_a_m: m.w_rag_a_m,
            w_rag_b_m: m.w_rag_b_m,
            w_split_u: m.w_split_u.clone(),
            w_split_m: m.w_split_m.clone(),
            w_deep_u: m.w_deep_u.clone(),
            w_deep_m: m
                .w_deep_m
                .iter()
                .map(|g| g.iter().map(|lv| lv.iter().map(|p| pad_poly(p)).collect()).collect())
                .collect(),
            t_rag_a_u: m.t_rag_a_u,
            t_rag_b_u: m.t_rag_b_u,
            t_rag_a_m: m.t_rag_a_m,
            t_rag_b_m: m.t_rag_b_m,
            t_deep_u: m.t_deep_u.clone(),
            t_deep_m: m.t_deep_m.iter().map(|lv| lv.iter().map(|p| pad_poly(p)).collect()).collect(),
        }
    }

    /// True iff all scalar fields are zero (used by scrub canary tests after `scrub_in_place`).
    pub fn scalars_are_zero(&self) -> bool {
        self.c_blind.is_zero()
            && self.d_w.is_zero()
            && self.d_t.is_zero()
            && self.w_rag_a_u.iter().all(|v| v.is_zero())
            && self.w_rag_b_u.iter().all(|v| v.is_zero())
            && self.w_rag_a_m.iter().all(|v| v.is_zero())
            && self.w_rag_b_m.iter().all(|v| v.is_zero())
            && self.t_rag_a_u.iter().all(|v| v.is_zero())
            && self.t_rag_b_u.iter().all(|v| v.is_zero())
            && self.t_rag_a_m.iter().all(|v| v.is_zero())
            && self.t_rag_b_m.iter().all(|v| v.is_zero())
    }

    /// Upload host KAT masks into device-resident `GpuExpLsPairMasksDev` (`Class::Secret`).
    pub fn upload_to_dev(&self, s: Stream) -> Result<GpuExpLsPairMasksDev, String> {
        let up = |sl: &[Gl3]| -> Result<DevBuf<u64>, String> {
            DevBuf::<u64>::upload_on(&pack_gl3_slice(sl), Class::Secret, s)
                .map_err(|e| format!("w6 mask upload: {e:?}"))
        };
        let up_deep_m = |lv: &[Vec<[Gl3; 5]>]| -> Result<Vec<DevBuf<u64>>, String> {
            lv.iter()
                .map(|polys| {
                    let mut flat = zkml_reduction::wipe::SecretVec::with_capacity(polys.len() * 15);
                    for p in polys {
                        for &v in p {
                            for w in gl3_words(v) {
                                flat.push(w);
                            }
                        }
                    }
                    let buf = DevBuf::<u64>::upload_on(&flat, Class::Secret, s)
                        .map_err(|e| format!("w6 deep_m upload: {e:?}"))?;
                    drop(flat);
                    Ok(buf)
                })
                .collect()
        };
        Ok(GpuExpLsPairMasksDev {
            blind_w: up(&[self.c_blind, self.d_w])?,
            blind_t: up(&[self.c_blind, self.d_t])?,
            w_rag_a_u: up(&self.w_rag_a_u)?,
            w_rag_b_u: up(&self.w_rag_b_u)?,
            w_rag_a_m: up(&self.w_rag_a_m)?,
            w_rag_b_m: up(&self.w_rag_b_m)?,
            w_split_u: self.w_split_u.iter().map(|u| up(u)).collect::<Result<_, _>>()?,
            w_split_m: self.w_split_m.iter().map(|m| up(m)).collect::<Result<_, _>>()?,
            w_deep_u: self
                .w_deep_u
                .iter()
                .map(|g| g.iter().map(|u| up(u)).collect::<Result<Vec<_>, _>>())
                .collect::<Result<_, _>>()?,
            w_deep_m: self.w_deep_m.iter().map(|g| up_deep_m(g)).collect::<Result<_, _>>()?,
            t_rag_a_u: up(&self.t_rag_a_u)?,
            t_rag_b_u: up(&self.t_rag_b_u)?,
            t_rag_a_m: up(&self.t_rag_a_m)?,
            t_rag_b_m: up(&self.t_rag_b_m)?,
            t_deep_u: self.t_deep_u.iter().map(|u| up(u)).collect::<Result<_, _>>()?,
            t_deep_m: up_deep_m(&self.t_deep_m)?,
        })
    }
}

/// W5 M-L6: pure device-resident secret mask bundle for one W6 masked X4/X5 LogUp* pair (`lo` or
/// `hi`), derived directly from `GpuSeed` on device with ZERO host `Gl3` copies and ZERO Secret
/// D2H. Every buffer is `Class::Secret` and scrubbed on drop.
pub struct GpuExpLsPairMasksDev {
    pub blind_w: DevBuf<u64>,
    pub blind_t: DevBuf<u64>,
    pub w_rag_a_u: DevBuf<u64>,
    pub w_rag_b_u: DevBuf<u64>,
    pub w_rag_a_m: DevBuf<u64>,
    pub w_rag_b_m: DevBuf<u64>,
    pub w_split_u: Vec<DevBuf<u64>>,
    pub w_split_m: Vec<DevBuf<u64>>,
    pub w_deep_u: Vec<Vec<DevBuf<u64>>>,
    pub w_deep_m: Vec<Vec<DevBuf<u64>>>,
    pub t_rag_a_u: DevBuf<u64>,
    pub t_rag_b_u: DevBuf<u64>,
    pub t_rag_a_m: DevBuf<u64>,
    pub t_rag_b_m: DevBuf<u64>,
    pub t_deep_u: Vec<DevBuf<u64>>,
    pub t_deep_m: Vec<DevBuf<u64>>,
}

/// W5 M-L6: pure device-resident secret mask bundles for BOTH W6 masked X4/X5 pairs (`lo` and `hi`)
/// derived directly from the SAME `GpuSeed` `(space, rs_inst, rb_inst)` stream as
/// `ak3_v6den::fill_v6_den_cells_dev`, with ZERO host `Gl3` copies and ZERO Secret D2H.
pub struct GpuExpLsMasksDev {
    pub plan: zkml_reduction::fasr_next::exp::ExpLsSlotPlan,
    pub lo: GpuExpLsPairMasksDev,
    pub hi: GpuExpLsPairMasksDev,
}

impl GpuExpLsMasksDev {
    /// Construct both `lo` and `hi` W6 device mask bundles directly from `seed` at the exact same
    /// `(space, rs_inst, 0)` and `(space, rb_inst, 0)` offsets written into `O_l` by
    /// `fill_v6_den_cells_dev` (zero host `Gl3` copies, zero Secret D2H).
    pub fn from_gpu_seed(
        plan: zkml_reduction::fasr_next::exp::ExpLsSlotPlan,
        seed: &crate::c2p_gpu::GpuSeed,
        space: u32,
        rs_inst: u32,
        rb_inst: u32,
        s: Stream,
    ) -> Result<Self, String> {
        let count_rb = |p: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan| -> usize {
            let mut w = 3 * 5 + 3 * 5 + p.w_split_rb.len() * (3 * 5);
            for wg in &p.wit_groups {
                for idx in 0..wg.total_depth {
                    let j = idx + 1;
                    w += 3 * ((j - 1) * 4 + 5);
                }
            }
            w += 3 * 5 + 3 * 5;
            for idx in 0..p.tab_depth {
                let j = idx + 1;
                w += 3 * ((j - 1) * 4 + 5);
            }
            w
        };
        let rs_count = plan.rs_end.saturating_sub(plan.rs_start) as usize;
        let rb_words_total = count_rb(&plan.lo) + count_rb(&plan.hi);
        let rs_dev = crate::gpu1to1::ak3_mem::SyncedSecDev::new(
            seed.msc_masks_dev(space, rs_inst, 0, 3 * rs_count)
                .map_err(|e| format!("w6 dev masks rs seed: {e:?}"))?,
            s,
        );
        let rb_dev = crate::gpu1to1::ak3_mem::SyncedSecDev::new(
            seed.msc_masks_dev(space, rb_inst, 0, rb_words_total)
                .map_err(|e| format!("w6 dev masks rb seed: {e:?}"))?,
            s,
        );
        s.wait_main()
            .map_err(|e| format!("w6 dev masks wait_main: {e:?}"))?;

        let rs_base = plan.rs_start;
        let slice_rs = |qs: &[u32]| -> Result<DevBuf<u64>, String> {
            let mut out = DevBuf::<u64>::uninit_on(3 * qs.len(), Class::Secret, s)
                .map_err(|e| format!("w6 slice_rs alloc: {e:?}"))?;
            for (i, &q) in qs.iter().enumerate() {
                let rel = q
                    .checked_sub(rs_base)
                    .ok_or_else(|| format!("w6 slice_rs q {q} < rs_start {rs_base}"))? as usize;
                w6_d2d(
                    unsafe { out.ptr_mut().add(3 * i) },
                    unsafe { rs_dev.ptr().add(3 * rel) },
                    3,
                    s,
                )?;
            }
            Ok(out)
        };
        let rb_cur = std::cell::Cell::new(0usize);
        let slice_rb_frame = |deg: usize| -> Result<DevBuf<u64>, String> {
            let cur = rb_cur.get();
            let words = 3 * (deg + 1);
            let mut out = DevBuf::<u64>::zeroed_on(15, Class::Secret, s)
                .map_err(|e| format!("w6 slice_rb alloc: {e:?}"))?;
            w6_d2d(out.ptr_mut(), unsafe { rb_dev.ptr().add(cur) }, words, s)?;
            rb_cur.set(cur + words);
            Ok(out)
        };
        let slice_rb_deep_level = |j: usize| -> Result<DevBuf<u64>, String> {
            let mut cur = rb_cur.get();
            let mut out = DevBuf::<u64>::zeroed_on(j * 15, Class::Secret, s)
                .map_err(|e| format!("w6 slice_rb_deep alloc: {e:?}"))?;
            for r in 0..j {
                let deg = if r + 1 == j { 4 } else { 3 };
                let words = 3 * (deg + 1);
                w6_d2d(
                    unsafe { out.ptr_mut().add(r * 15) },
                    unsafe { rb_dev.ptr().add(cur) },
                    words,
                    s,
                )?;
                cur += words;
            }
            rb_cur.set(cur);
            Ok(out)
        };

        let mut build_pair = |p: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan| -> Result<GpuExpLsPairMasksDev, String> {
            let blind_w = slice_rs(&[p.q_c, p.q_dw])?;
            let blind_t = slice_rs(&[p.q_c, p.q_dt])?;
            let w_rag_a_u = slice_rs(&p.w_rag_a_q)?;
            let w_rag_b_u = slice_rs(&p.w_rag_b_q)?;
            let w_rag_a_m = slice_rb_frame(4)?;
            let w_rag_b_m = slice_rb_frame(4)?;
            let mut w_split_u = Vec::with_capacity(p.w_split_q.len());
            let mut w_split_m = Vec::with_capacity(p.w_split_rb.len());
            for q4 in &p.w_split_q {
                w_split_u.push(slice_rs(q4)?);
            }
            for _ in &p.w_split_rb {
                w_split_m.push(slice_rb_frame(4)?);
            }
            let mut w_deep_u = Vec::with_capacity(p.wit_groups.len());
            let mut w_deep_m = Vec::with_capacity(p.wit_groups.len());
            for (g, wg) in p.wit_groups.iter().enumerate() {
                let mut gu = Vec::with_capacity(wg.total_depth);
                let mut gm = Vec::with_capacity(wg.total_depth);
                for idx in 0..wg.total_depth {
                    gu.push(slice_rs(&p.w_deep_q[g][idx])?);
                    gm.push(slice_rb_deep_level(idx + 1)?);
                }
                w_deep_u.push(gu);
                w_deep_m.push(gm);
            }
            let t_rag_a_u = slice_rs(&p.t_rag_a_q)?;
            let t_rag_b_u = slice_rs(&p.t_rag_b_q)?;
            let t_rag_a_m = slice_rb_frame(4)?;
            let t_rag_b_m = slice_rb_frame(4)?;
            let mut t_deep_u = Vec::with_capacity(p.tab_depth);
            let mut t_deep_m = Vec::with_capacity(p.tab_depth);
            for idx in 0..p.tab_depth {
                t_deep_u.push(slice_rs(&p.t_deep_q[idx])?);
                t_deep_m.push(slice_rb_deep_level(idx + 1)?);
            }
            Ok(GpuExpLsPairMasksDev {
                blind_w,
                blind_t,
                w_rag_a_u,
                w_rag_b_u,
                w_rag_a_m,
                w_rag_b_m,
                w_split_u,
                w_split_m,
                w_deep_u,
                w_deep_m,
                t_rag_a_u,
                t_rag_b_u,
                t_rag_a_m,
                t_rag_b_m,
                t_deep_u,
                t_deep_m,
            })
        };

        let lo = build_pair(&plan.lo)?;
        let hi = build_pair(&plan.hi)?;
        debug_assert_eq!(rb_cur.get(), rb_words_total);
        s.sync("w6_dev_masks_stream")
            .map_err(|e| format!("w6 dev masks sync: {e:?}"))?;
        drop(rs_dev);
        drop(rb_dev);
        Ok(Self { plan, lo, hi })
    }
}

/// Paired W6 GPU masks (`lo` and `hi`) matching [`zkml_reduction::fasr_next::exp::ExpLsSlotPlan`].
pub struct GpuExpLsMasks {
    pub plan: zkml_reduction::fasr_next::exp::ExpLsSlotPlan,
    pub lo: GpuExpLsPairMasks,
    pub hi: GpuExpLsPairMasks,
}

impl GpuExpLsMasks {
    /// Build from the CPU reference `ExpLsMasks` (test/differential KAT helper).
    #[cfg(any(test, feature = "skel"))]
    pub fn from_ref_masks(m: &zkml_reduction::skel::v4v::den_p10_c1b::test_ref::ExpLsMasks) -> Self {
        Self {
            plan: m.plan.clone(),
            lo: GpuExpLsPairMasks::from_ref_masks(&m.lo),
            hi: GpuExpLsPairMasks::from_ref_masks(&m.hi),
        }
    }
}

/// GPU output of one W6 masked X4/X5 LogUp* pair (`lo` or `hi`).
pub struct GpuExpLsPairOut {
    pub proof: zkml_reduction::fasr_next::exp::ExpLsPairMaskedProof<Gl3>,
    pub secret_d2h_delta: usize,
    pub ak3_peak_bytes: usize,
}

pub(crate) fn w6_d2d(dst: *mut u64, src: *const u64, words: usize, s: Stream) -> Result<(), String> {
    if words == 0 {
        return Ok(());
    }
    let rc = unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, words, s.raw()) };
    check_rc("w6_d2d", rc)
}

pub(crate) fn w6_zero(dst: *mut u64, words: usize, s: Stream) -> Result<(), String> {
    if words == 0 {
        return Ok(());
    }
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(
            dst as *mut c_void,
            0,
            words * std::mem::size_of::<u64>(),
            s.raw(),
        )
    };
    check_rc("w6_zero", rc)
}

pub(crate) fn w6_eval_eq_host(z: &[Gl3], idx: usize) -> Gl3 {
    use ark_ff::One;
    let one = Gl3::one();
    let mut w = one;
    for (b, &zb) in z.iter().enumerate() {
        w *= if ((idx >> b) & 1) != 0 { zb } else { one - zb };
    }
    w
}

#[cfg(feature = "field_k3")]
/// Side-agnostic GPU leaf tile builder for masked W6-form LogUp* pairs (0 `.cu` edits).
/// Writes `tile_len = 1 << tile_d` contiguous `GF(p^3)` leaf pairs `(p, q)` starting at
/// `leaf_start` into `Class::Secret` device pointers `p_dst`, `q_dst` (`3 * tile_len` u64 each).
/// Caller supplies scratch pointers `col_scratch` (`>= tile_len` u64) and `eq_scratch`
/// (`>= 3 * tile_len` u64) on the same compute stream.
pub trait LeafTileSource {
    /// Returns true iff every leaf in `[leaf_start .. leaf_start + tile_len)` is a public pad `(0, 1)`.
    /// Must depend ONLY on public plan geometry (never on secret witness values: T-SC1).
    fn is_all_pad(&self, _leaf_start: usize, _tile_len: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tile(
        &self,
        eng: &crate::gpu1to1::ak3::Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        col_scratch: *mut u64,
        eq_scratch: *mut u64,
    ) -> Result<(), String>;
}

#[cfg(feature = "field_k3")]
/// W6 ExpLs witness group leaf tile source (`p = beta_j * eq(rho_j, x)`, `q = gamma_ls - col_j[x]`).
struct ExpWitTileSource<'a> {
    wg: &'a zkml_reduction::fasr_next::exp::ExpLsWitGroup,
    nb: usize,
    wit_cols_dev: &'a [&'a DevBuf<u64>],
    rhos: &'a [&'a [Gl3]],
    beta: &'a [Gl3],
    gamma_ls: Gl3,
}

#[cfg(feature = "field_k3")]
impl LeafTileSource for ExpWitTileSource<'_> {
    fn is_all_pad(&self, leaf_start: usize, _tile_len: usize) -> bool {
        (leaf_start >> self.wg.leaf_depth) >= self.wg.pairs.len()
    }

    fn build_tile(
        &self,
        eng: &crate::gpu1to1::ak3::Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let s = eng.stream();
        let tile_len = 1usize << tile_d;
        let leaf_len = 1usize << self.wg.leaf_depth;
        let one_e3 = [1u64, 0, 0];
        let zero_e3 = [0u64, 0, 0];
        let neg_one_e3 = [zkml_reduction::fasr_next::field::P - 1, 0, 0];
        let gam_e3 = gl3_words(self.gamma_ls);

        if tile_len >= leaf_len {
            let n_pairs_in_tile = tile_len >> self.wg.leaf_depth;
            let t0 = leaf_start >> self.wg.leaf_depth;
            let mut dt = 0usize;
            while dt < n_pairs_in_tile {
                let t = t0 + dt;
                let elem_off = dt << self.wg.leaf_depth;
                let p_out = unsafe { p_dst.add(elem_off * 3) };
                let q_out = unsafe { q_dst.add(elem_off * 3) };
                if t < self.wg.pairs.len() {
                    let (h, b) = self.wg.pairs[t];
                    let j = h * self.nb + b;
                    let rho_e3: Vec<[u64; 3]> = self.rhos[j].iter().map(|&v| gl3_words(v)).collect();
                    eng.eq_into(&rho_e3, eq_scratch)
                        .map_err(|e| format!("w6 eq_into: {e:?}"))?;
                    eng.lincomb_into(&[(eq_scratch as *const u64, gl3_words(self.beta[j]))], leaf_len, p_out)
                        .map_err(|e| format!("w6 p_leaf lincomb: {e:?}"))?;
                    unsafe {
                        eng.affine_ptr_into(
                            gam_e3, neg_one_e3, self.wit_cols_dev[j].ptr(), zero_e3, std::ptr::null(), leaf_len, q_out,
                        )
                    }
                    .map_err(|e| format!("w6 q_leaf affine: {e:?}"))?;
                    dt += 1;
                } else {
                    let rem_elems = (n_pairs_in_tile - dt) << self.wg.leaf_depth;
                    w6_zero(p_out, rem_elems * 3, s)?;
                    eng.affine_into(one_e3, zero_e3, None, zero_e3, None, rem_elems, q_out)
                        .map_err(|e| format!("w6 pad q_leaf affine: {e:?}"))?;
                    break;
                }
            }
        } else {
            let t = leaf_start >> self.wg.leaf_depth;
            let x_start = leaf_start & (leaf_len - 1);
            if t < self.wg.pairs.len() {
                let (h, b) = self.wg.pairs[t];
                let j = h * self.nb + b;
                let rho = self.rhos[j];
                let rho_lo: Vec<[u64; 3]> = rho[..tile_d].iter().map(|&v| gl3_words(v)).collect();
                let hi_scale = w6_eval_eq_host(&rho[tile_d..], x_start >> tile_d);
                let coef = self.beta[j] * hi_scale;
                eng.eq_into(&rho_lo, eq_scratch)
                    .map_err(|e| format!("w6 sub-tile eq_into: {e:?}"))?;
                eng.lincomb_into(&[(eq_scratch as *const u64, gl3_words(coef))], tile_len, p_dst)
                    .map_err(|e| format!("w6 sub-tile p lincomb: {e:?}"))?;
                let src_ptr = unsafe { self.wit_cols_dev[j].ptr().add(x_start) };
                unsafe {
                    eng.affine_ptr_into(gam_e3, neg_one_e3, src_ptr, zero_e3, std::ptr::null(), tile_len, q_dst)
                }
                .map_err(|e| format!("w6 sub-tile q affine: {e:?}"))?;
            } else {
                w6_zero(p_dst, tile_len * 3, s)?;
                eng.affine_into(one_e3, zero_e3, None, zero_e3, None, tile_len, q_dst)
                    .map_err(|e| format!("w6 sub-tile pad q affine: {e:?}"))?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "field_k3")]

struct YTabDirectSource<'a> {
    y_dev: &'a DevBuf<u64>,
    gamma_ls: Gl3,
}

#[cfg(feature = "field_k3")]
impl LeafTileSource for YTabDirectSource<'_> {
    fn build_tile(
        &self,
        eng: &crate::gpu1to1::ak3::Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        _eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let s = eng.stream();
        let tile_len = 1usize << tile_d;
        let zero_e3 = [0u64, 0, 0];
        let neg_one_e3 = [zkml_reduction::fasr_next::field::P - 1, 0, 0];
        let a = self.gamma_ls - Gl3::from_base(B::from(leaf_start as u64));
        w6_d2d(p_dst, unsafe { self.y_dev.ptr().add(leaf_start * 3) }, tile_len * 3, s)?;
        eng.affine_into(gl3_words(a), neg_one_e3, None, zero_e3, None, tile_len, q_dst)
            .map_err(|e| format!("w6 tab q affine: {e:?}"))?;
        Ok(())
    }
}

#[cfg(feature = "field_k3")]
/// Merge `n_start` contiguous ext3 pairs `(p_in, q_in)` upward by `steps` levels into `(p_out_ptr, q_out_ptr)`.
#[allow(clippy::too_many_arguments)]
fn w6_merge_up_steps_ptr(
    p_in: *const u64,
    q_in: *const u64,
    p_tmp0: *mut u64,
    q_tmp0: *mut u64,
    p_tmp1: *mut u64,
    q_tmp1: *mut u64,
    p_out_ptr: *mut u64,
    q_out_ptr: *mut u64,
    n_start: usize,
    steps: usize,
    err_buf: &mut DevBuf<u32>,
    s: Stream,
) -> Result<(), String> {
    if steps == 0 {
        w6_d2d(p_out_ptr, p_in, n_start * 3, s)?;
        w6_d2d(q_out_ptr, q_in, n_start * 3, s)?;
        return Ok(());
    }
    let mut cur_n = n_start;
    for step in 0..steps {
        let next_n = cur_n >> 1;
        let (ps, qs) = if step == 0 {
            (p_in, q_in)
        } else if step % 2 == 1 {
            (p_tmp0 as *const u64, q_tmp0 as *const u64)
        } else {
            (p_tmp1 as *const u64, q_tmp1 as *const u64)
        };
        let (pd, qd) = if step + 1 == steps {
            (p_out_ptr, q_out_ptr)
        } else if step % 2 == 0 {
            (p_tmp0, q_tmp0)
        } else {
            (p_tmp1, q_tmp1)
        };
        w6_log("rtie_merge_level", next_n as u32, 0);
        let rc = unsafe {
            zkml_1to1_rtie_merge_level(ps, qs, pd, qd, err_buf.ptr_mut() as *mut u32, next_n as u32, s.raw())
        };
        check_rc("w6_merge_up", rc)?;
        cur_n = next_n;
    }
    Ok(())
}

#[cfg(feature = "field_k3")]

#[allow(clippy::too_many_arguments)]
fn w6_build_real_top_only(
    eng: &crate::gpu1to1::ak3::Eng,
    depth: usize,
    tile_depth: usize,
    src: &dyn LeafTileSource,
    root_p_dst: *mut u64,
    root_q_dst: *mut u64,
    err_buf: &mut DevBuf<u32>,
) -> Result<(DevBuf<u64>, DevBuf<u64>), String> {
    let s = eng.stream();
    let cache_d = depth.min(tile_depth + 1);
    let cache_len = 1usize << cache_d;
    let one_e3 = [1u64, 0, 0];
    let zero_e3 = [0u64, 0, 0];

    let mut real_top_p = DevBuf::<u64>::uninit_on(cache_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut real_top_q = DevBuf::<u64>::uninit_on(cache_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;

    if depth <= tile_depth {
        let mut col_scr = DevBuf::<u64>::uninit_on(cache_len, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut eq_scr = DevBuf::<u64>::uninit_on(cache_len * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
        src.build_tile(eng, 0, depth, real_top_p.ptr_mut(), real_top_q.ptr_mut(), col_scr.ptr_mut(), eq_scr.ptr_mut())?;
    } else if depth == cache_d {
        // depth == tile_depth + 1: build 2 leaf tiles directly into real_top_p/q (0 merges).
        let tile_len = 1usize << tile_depth;
        let mut col_scr = DevBuf::<u64>::uninit_on(tile_len, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut eq_scr = DevBuf::<u64>::uninit_on(tile_len * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
        for ti in 0..2usize {
            let leaf_st = ti << tile_depth;
            let dst_off = leaf_st * 3;
            if src.is_all_pad(leaf_st, tile_len) {
                w6_zero(unsafe { real_top_p.ptr_mut().add(dst_off) }, tile_len * 3, s)?;
                eng.affine_into(
                    one_e3, zero_e3, None, zero_e3, None, tile_len,
                    unsafe { real_top_q.ptr_mut().add(dst_off) },
                )
                .map_err(|e| format!("w6 build_real_top pad2: {e:?}"))?;
            } else {
                src.build_tile(
                    eng, leaf_st, tile_depth,
                    unsafe { real_top_p.ptr_mut().add(dst_off) },
                    unsafe { real_top_q.ptr_mut().add(dst_off) },
                    col_scr.ptr_mut(), eq_scr.ptr_mut(),
                )?;
            }
        }
    } else {
        let merge_steps = depth - cache_d;
        if merge_steps > tile_depth {
            return Err(format!("w6 build_real_top: depth {depth} exceeds 2 * tile_depth + 1 ({})", 2 * tile_depth + 1));
        }
        let tile_len = 1usize << tile_depth;
        let n_tiles = 1usize << (depth - tile_depth);
        let out_per_tile = tile_len >> merge_steps;

        let mut p_tile = DevBuf::<u64>::uninit_on(tile_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut q_tile = DevBuf::<u64>::uninit_on(tile_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut p_t0 = DevBuf::<u64>::uninit_on((tile_len / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut q_t0 = DevBuf::<u64>::uninit_on((tile_len / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut p_t1 = DevBuf::<u64>::uninit_on((tile_len / 4).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut q_t1 = DevBuf::<u64>::uninit_on((tile_len / 4).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut col_scr = DevBuf::<u64>::uninit_on(tile_len, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut eq_scr = DevBuf::<u64>::uninit_on(tile_len * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;

        for ti in 0..n_tiles {
            let leaf_st = ti << tile_depth;
            let dst_off = (ti * out_per_tile) * 3;
            if src.is_all_pad(leaf_st, tile_len) {
                w6_zero(unsafe { real_top_p.ptr_mut().add(dst_off) }, out_per_tile * 3, s)?;
                eng.affine_into(
                    one_e3, zero_e3, None, zero_e3, None, out_per_tile,
                    unsafe { real_top_q.ptr_mut().add(dst_off) },
                )
                .map_err(|e| format!("w6 build_real_top pad: {e:?}"))?;
            } else {
                src.build_tile(
                    eng, leaf_st, tile_depth, p_tile.ptr_mut(), q_tile.ptr_mut(), col_scr.ptr_mut(), eq_scr.ptr_mut(),
                )?;
                w6_merge_up_steps_ptr(
                    p_tile.ptr(), q_tile.ptr(),
                    p_t0.ptr_mut(), q_t0.ptr_mut(),
                    p_t1.ptr_mut(), q_t1.ptr_mut(),
                    unsafe { real_top_p.ptr_mut().add(dst_off) },
                    unsafe { real_top_q.ptr_mut().add(dst_off) },
                    tile_len, merge_steps, err_buf, s,
                )?;
            }
        }
    }

    if !root_p_dst.is_null() && !root_q_dst.is_null() {
        let mut p_t0 = DevBuf::<u64>::uninit_on((cache_len / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut q_t0 = DevBuf::<u64>::uninit_on((cache_len / 2).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut p_t1 = DevBuf::<u64>::uninit_on((cache_len / 4).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut q_t1 = DevBuf::<u64>::uninit_on((cache_len / 4).max(1) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        w6_merge_up_steps_ptr(
            real_top_p.ptr(), real_top_q.ptr(),
            p_t0.ptr_mut(), q_t0.ptr_mut(),
            p_t1.ptr_mut(), q_t1.ptr_mut(),
            root_p_dst, root_q_dst,
            cache_len, cache_d, err_buf, s,
        )?;
    }
    Ok((real_top_p, real_top_q))
}

#[cfg(feature = "field_k3")]
/// Prepare `off_in_buf`, `prefix_buf = 0`, `suffix_buf[0..=j]`, and public `mu_t` for a deep level
/// of ANY `j >= 1` (calls `zkml_1to1_rtie_deep_prep` directly for `j <= 20`, and uses device
/// `Eng::lincomb_into` strictly in `Class::Secret` memory for `j > 20`: zero partial mask D2H!).
#[allow(clippy::too_many_arguments)]
fn w6_deep_prep_any_depth(
    eng: &crate::gpu1to1::ak3::Eng,
    z: &[Gl3],
    z_dev: &DevBuf<u64>,
    prev_off_p: &DevBuf<u64>,
    prev_off_q: &DevBuf<u64>,
    mp_dev: &DevBuf<u64>,
    off_in_buf: &mut DevBuf<u64>,
    prefix_buf: &mut DevBuf<u64>,
    suffix_buf: &mut DevBuf<u64>,
    pub_msg: &mut DevBuf<u64>,
    err_buf: &mut DevBuf<u32>,
    lam: Gl3,
    j: usize,
) -> Result<Gl3, String> {
    let s = eng.stream();
    let lam_w = gl3_words(lam);
    if j <= 20 {
        let mut z_pad = Vec::with_capacity(z_dev.len());
        for &v in z {
            z_pad.extend_from_slice(&gl3_words(v));
        }
        z_pad.resize(z_dev.len(), 0u64);
        z_dev.write_on(&z_pad, s).map_err(|e| format!("w6 z upload: {e:?}"))?;
        w6_log("rtie_deep_prep", j as u32, 0);
        let rc = unsafe {
            zkml_1to1_rtie_deep_prep(
                z_dev.ptr(),
                prev_off_p.ptr(),
                prev_off_q.ptr(),
                mp_dev.ptr(),
                off_in_buf.ptr_mut(),
                prefix_buf.ptr_mut(),
                suffix_buf.ptr_mut(),
                pub_msg.ptr_mut(),
                err_buf.ptr_mut() as *mut u32,
                lam_w[0],
                lam_w[1],
                lam_w[2],
                j as u32,
                s.raw(),
            )
        };
        check_rc("w6_deep_prep", rc)?;
        check_err_flag("w6_deep_prep", err_buf, s)?;
        let mu_w = pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("w6 mu dl: {e:?}"))?;
        return words_to_gl3(&mu_w);
    }

    w6_log("ak3_deep_prep_gt20", j as u32, 0);
    let one_e3 = [1u64, 0, 0];
    eng.lincomb_into(&[(prev_off_p.ptr(), one_e3), (prev_off_q.ptr(), lam_w)], 1, off_in_buf.ptr_mut())
        .map_err(|e| format!("w6 deep_prep>20 off_in: {e:?}"))?;
    w6_zero(prefix_buf.ptr_mut(), 3, s)?;
    w6_zero(unsafe { suffix_buf.ptr_mut().add(j * 3) }, 3, s)?;
    for i in (0..j).rev() {
        let zi = gl3_words(z[i]);
        let mp_base = unsafe { mp_dev.ptr().add(i * 15) };
        let next_suf = unsafe { suffix_buf.ptr().add((i + 1) * 3) };
        let cur_suf = unsafe { suffix_buf.ptr_mut().add(i * 3) };

        let parts = [
            (next_suf, one_e3),
            (mp_base, one_e3),
            (unsafe { mp_base.add(3) }, zi),
            (unsafe { mp_base.add(6) }, zi),
            (unsafe { mp_base.add(9) }, zi),
            (unsafe { mp_base.add(12) }, zi),
        ];
        eng.lincomb_into(&parts, 1, cur_suf)
            .map_err(|e| format!("w6 deep_prep>20 suffix[{i}]: {e:?}"))?;
    }
    w6_d2d(pub_msg.ptr_mut(), suffix_buf.ptr(), 3, s)?;
    let mu_w = pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("w6 mu>20 dl: {e:?}"))?;
    words_to_gl3(&mu_w)
}

#[cfg(feature = "field_k3")]
/// GPU ragged A (`is_b = false`) or ragged B (`is_b = true`) level on `ft_rtie_masked.cu`
/// consuming device-resident Secret mask buffers directly (zero host `Gl3` copies).
#[allow(clippy::too_many_arguments)]
fn w6_prove_ragged_gpu_dev<F: FsChain>(
    is_b: bool,
    z_in: Gl3,
    x_ptr: *const u64,
    y_ptr: *const u64,
    z_ptr: *const u64,
    u_dev: &DevBuf<u64>,
    m_dev: &DevBuf<u64>,
    prev_off_p: &mut DevBuf<u64>,
    prev_off_q: &mut DevBuf<u64>,
    outer_slot: *mut u64,
    pub_msg: &mut DevBuf<u64>,
    pub_ch: &mut DevBuf<u64>,
    err_buf: &mut DevBuf<u32>,
    s: Stream,
    ch: &mut F,
) -> Result<(zkml_reduction::fasr_next::exp::ExpLsRaggedLevel<Gl3>, Gl3), String> {
    let lam = Gl3::challenge(ch, FT_STACK_LAM);
    let zw = gl3_words(z_in);
    let lw = gl3_words(lam);
    let is_b_u = u32::from(is_b);

    w6_log("rtie_ragged_round", 0, is_b_u);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            x_ptr,
            y_ptr,
            z_ptr,
            u_dev.ptr(),
            m_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            zw[0],
            zw[1],
            zw[2],
            lw[0],
            lw[1],
            lw[2],
            0,
            0,
            0,
            is_b_u,
            0,
            s.raw(),
        )
    };
    check_rc("w6_rag_mu", rc)?;
    check_err_flag("w6_rag_mu", err_buf, s)?;
    let mu_t = words_to_gl3(&pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("{e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(ch, MSC_EPS);
    let ew = gl3_words(eps);

    w6_log("rtie_ragged_round", 1, is_b_u);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_round(
            x_ptr,
            y_ptr,
            z_ptr,
            u_dev.ptr(),
            m_dev.ptr(),
            prev_off_p.ptr(),
            prev_off_q.ptr(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            zw[0],
            zw[1],
            zw[2],
            lw[0],
            lw[1],
            lw[2],
            ew[0],
            ew[1],
            ew[2],
            is_b_u,
            1,
            s.raw(),
        )
    };
    check_rc("w6_rag_eval", rc)?;
    check_err_flag("w6_rag_eval", err_buf, s)?;
    let gw = pub_msg.download_on(s).map_err(|e| format!("{e:?}"))?;
    let round = [
        words_to_gl3(&gw[0..3])?,
        words_to_gl3(&gw[3..6])?,
        words_to_gl3(&gw[6..9])?,
        words_to_gl3(&gw[9..12])?,
    ];
    absorb_ext(ch, SC_ROUND, &round);
    let rho = Gl3::challenge(ch, SC_CH);
    let rw = gl3_words(rho);

    w6_log("rtie_ragged_children", 0, is_b_u);
    let rc = unsafe {
        zkml_1to1_rtie_ragged_children(
            x_ptr,
            y_ptr,
            z_ptr,
            u_dev.ptr(),
            m_dev.ptr(),
            pub_ch.ptr_mut(),
            prev_off_p.ptr_mut(),
            prev_off_q.ptr_mut(),
            outer_slot,
            err_buf.ptr_mut() as *mut u32,
            rw[0],
            rw[1],
            rw[2],
            s.raw(),
        )
    };
    check_rc("w6_rag_children", rc)?;
    check_err_flag("w6_rag_children", err_buf, s)?;
    let chw = pub_ch.download_slice_on(0, 9, s).map_err(|e| format!("{e:?}"))?;
    let children = [words_to_gl3(&chw[0..3])?, words_to_gl3(&chw[3..6])?, words_to_gl3(&chw[6..9])?];
    absorb_ext(ch, FT_CHILDREN, &children);
    Ok((zkml_reduction::fasr_next::exp::ExpLsRaggedLevel { mu_t, round, children }, rho))
}

#[cfg(feature = "field_k3")]
/// GPU binary split level (`prove_ls_split` twin on `ft_rtie_masked.cu`: zero secret D2H, 0 new `.cu`!)
/// consuming device-resident Secret mask buffers directly (zero host `Gl3` copies).
/// Writes `(kap_s * u[0], kap_s * u[1])` into `(grp_off_p, grp_off_q)` (`xi = 0`) and
/// `(kap_s * u[2], kap_s * u[3])` into `(cur_off_p, cur_off_q)` (`xi = 1`) strictly on GPU.
#[allow(clippy::too_many_arguments)]
fn w6_prove_split_gpu_dev<F: FsChain>(
    z_in: Gl3,
    p_left_ptr: *const u64,
    q_left_ptr: *const u64,
    p_right_ptr: *const u64,
    q_right_ptr: *const u64,
    cur_off_p: &mut DevBuf<u64>,
    cur_off_q: &mut DevBuf<u64>,
    grp_off_p: &mut DevBuf<u64>,
    grp_off_q: &mut DevBuf<u64>,
    u_dev: &DevBuf<u64>,
    m_dev: &DevBuf<u64>,
    outer_slot: *mut u64,
    pub_msg: &mut DevBuf<u64>,
    pub_ch: &mut DevBuf<u64>,
    err_buf: &mut DevBuf<u32>,
    s: Stream,
    ch: &mut F,
) -> Result<(zkml_reduction::fasr_next::exp::ExpLsSplitLevel<Gl3>, Gl3), String> {
    let one_w = [1u64, 0, 0];
    let zero_w = [0u64, 0, 0];
    let mut p0 = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0 = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1 = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1 = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let one_dev = DevBuf::<u64>::upload_on(&one_w, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    w6_d2d(p0.ptr_mut(), p_left_ptr, 3, s)?;
    w6_d2d(q0.ptr_mut(), q_left_ptr, 3, s)?;
    w6_d2d(unsafe { q0.ptr_mut().add(3) }, one_dev.ptr(), 3, s)?;
    w6_d2d(p1.ptr_mut(), p_right_ptr, 3, s)?;
    w6_d2d(q1.ptr_mut(), q_right_ptr, 3, s)?;
    w6_d2d(unsafe { q1.ptr_mut().add(3) }, one_dev.ptr(), 3, s)?;

    let z_dev = DevBuf::<u64>::upload_on(&gl3_words(z_in), Class::Work, s)
        .map_err(|e| format!("{e:?}"))?;
    let mut off_in_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut prefix_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut suffix_buf = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut eq_buf = DevBuf::<u64>::uninit_on(3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut part_buf = DevBuf::<u64>::uninit_on(12, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p0_d = DevBuf::<u64>::uninit_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0_d = DevBuf::<u64>::uninit_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1_d = DevBuf::<u64>::uninit_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1_d = DevBuf::<u64>::uninit_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;

    let lam = Gl3::challenge(ch, FT_STACK_LAM);
    let lw = gl3_words(lam);
    w6_log("rtie_deep_prep", 1, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_prep(
            z_dev.ptr(),
            cur_off_p.ptr(),
            cur_off_q.ptr(),
            m_dev.ptr(),
            off_in_buf.ptr_mut(),
            prefix_buf.ptr_mut(),
            suffix_buf.ptr_mut(),
            pub_msg.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            lw[0],
            lw[1],
            lw[2],
            1,
            s.raw(),
        )
    };
    check_rc("w6_split_prep", rc)?;
    check_err_flag("w6_split_prep", err_buf, s)?;
    let mu_t = words_to_gl3(&pub_msg.download_slice_on(0, 3, s).map_err(|e| format!("{e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(ch, MSC_EPS);
    let ew = gl3_words(eps);

    w6_log("rtie_eq_table", 0, 1);
    let rc = unsafe {
        zkml_1to1_rtie_eq_table(z_dev.ptr(), eq_buf.ptr_mut(), err_buf.ptr_mut() as *mut u32, 0, s.raw())
    };
    check_rc("w6_split_eq", rc)?;

    w6_log("rtie_deep_round", 1, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_round(
            p0.ptr(),
            q0.ptr(),
            p1.ptr(),
            q1.ptr(),
            eq_buf.ptr(),
            u_dev.ptr(),
            part_buf.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            lw[0],
            lw[1],
            lw[2],
            1,
            1,
            1,
            s.raw(),
        )
    };
    check_rc("w6_split_round", rc)?;

    w6_log("rtie_deep_finish_msg", 0, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_finish_msg(
            part_buf.ptr(),
            off_in_buf.ptr(),
            prefix_buf.ptr_mut(),
            suffix_buf.ptr(),
            m_dev.ptr(),
            pub_msg.ptr_mut(),
            outer_slot,
            err_buf.ptr_mut() as *mut u32,
            ew[0],
            ew[1],
            ew[2],
            1,
            0,
            1,
            0,
            s.raw(),
        )
    };
    check_rc("w6_split_msg", rc)?;
    check_err_flag("w6_split_msg", err_buf, s)?;
    let gw = pub_msg.download_on(s).map_err(|e| format!("{e:?}"))?;
    let round = [
        words_to_gl3(&gw[0..3])?,
        words_to_gl3(&gw[3..6])?,
        words_to_gl3(&gw[6..9])?,
        words_to_gl3(&gw[9..12])?,
    ];
    absorb_ext(ch, SC_ROUND, &round);
    let r_s = Gl3::challenge(ch, SC_CH);
    let rw = gl3_words(r_s);

    w6_log("rtie_deep_finish_msg", 1, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_finish_msg(
            part_buf.ptr(),
            off_in_buf.ptr(),
            prefix_buf.ptr_mut(),
            suffix_buf.ptr(),
            m_dev.ptr(),
            pub_msg.ptr_mut(),
            outer_slot,
            err_buf.ptr_mut() as *mut u32,
            rw[0],
            rw[1],
            rw[2],
            1,
            0,
            1,
            1,
            s.raw(),
        )
    };
    check_rc("w6_split_prefix", rc)?;

    w6_log("rtie_deep_fold", 1, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_fold(
            p0.ptr(),
            q0.ptr(),
            p1.ptr(),
            q1.ptr(),
            u_dev.ptr(),
            p0_d.ptr_mut(),
            q0_d.ptr_mut(),
            p1_d.ptr_mut(),
            q1_d.ptr_mut(),
            pub_ch.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rw[0],
            rw[1],
            rw[2],
            1,
            1,
            s.raw(),
        )
    };
    check_rc("w6_split_fold", rc)?;
    check_err_flag("w6_split_fold", err_buf, s)?;
    let chw = pub_ch.download_on(s).map_err(|e| format!("{e:?}"))?;
    let children = [
        words_to_gl3(&chw[0..3])?,
        words_to_gl3(&chw[3..6])?,
        words_to_gl3(&chw[6..9])?,
        words_to_gl3(&chw[9..12])?,
    ];
    absorb_ext(ch, FT_CHILDREN, &children);

    // xi = 0 -> left group offset (kap_s * u[0], kap_s * u[1]); xi = 1 -> right suffix offset (kap_s * u[2], kap_s * u[3]).
    w6_log("rtie_deep_update_off", 0, 0);
    let rc = unsafe {
        zkml_1to1_rtie_deep_update_off(
            u_dev.ptr(),
            grp_off_p.ptr_mut(),
            grp_off_q.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rw[0],
            rw[1],
            rw[2],
            zero_w[0],
            zero_w[1],
            zero_w[2],
            s.raw(),
        )
    };
    check_rc("w6_split_off_l", rc)?;

    w6_log("rtie_deep_update_off", 0, 1);
    let rc = unsafe {
        zkml_1to1_rtie_deep_update_off(
            u_dev.ptr(),
            cur_off_p.ptr_mut(),
            cur_off_q.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            rw[0],
            rw[1],
            rw[2],
            one_w[0],
            one_w[1],
            one_w[2],
            s.raw(),
        )
    };
    check_rc("w6_split_off_r", rc)?;
    check_err_flag("w6_split_off", err_buf, s)?;

    Ok((zkml_reduction::fasr_next::exp::ExpLsSplitLevel { mu_t, round, children }, r_s))
}

#[cfg(feature = "field_k3")]

#[allow(clippy::too_many_arguments)]
fn w6_prove_deep_subtree_gpu_generic<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    depth: usize,
    tile_depth: usize,
    real_top_opt: Option<(DevBuf<u64>, DevBuf<u64>)>,
    src: &dyn LeafTileSource,
    z_init: Gl3,
    prev_off_p: &mut DevBuf<u64>,
    prev_off_q: &mut DevBuf<u64>,
    us: &[DevBuf<u64>],
    ms: &[DevBuf<u64>],
    pub_msg: &mut DevBuf<u64>,
    pub_ch: &mut DevBuf<u64>,
    err_buf: &mut DevBuf<u32>,
    ch: &mut F,
) -> Result<Vec<zkml_reduction::fasr_next::exp::ExpLsDeepLevel<Gl3>>, String> {
    if tile_depth == 0 || depth == 0 || depth > 2 * tile_depth - 1 {
        return Err(format!(
            "w6 deep subtree depth {depth} out of 1..={} (tile_depth={tile_depth})",
            2 * tile_depth.saturating_sub(1) + 1
        ));
    }
    if us.len() != depth || ms.len() != depth {
        return Err("w6 deep subtree masks depth mismatch".into());
    }
    let s = eng.stream();
    let one_e3 = [1u64, 0, 0];
    let zero_e3 = [0u64, 0, 0];
    let cache_d = depth.min(tile_depth + 1);

    // Build real half layers [0..=cache_d] (2^lv real elems per level; pad is handled analytically).
    let (rt_p, rt_q) = match real_top_opt {
        Some(rt) => rt,
        None => w6_build_real_top_only(
            eng, depth, tile_depth, src, std::ptr::null_mut(), std::ptr::null_mut(), err_buf,
        )?,
    };
    let mut real_layers_p: Vec<Option<DevBuf<u64>>> = (0..=cache_d).map(|_| None).collect();
    let mut real_layers_q: Vec<Option<DevBuf<u64>>> = (0..=cache_d).map(|_| None).collect();
    real_layers_p[cache_d] = Some(rt_p);
    real_layers_q[cache_d] = Some(rt_q);
    for lv in (0..cache_d).rev() {
        let n_out = 1usize << lv;
        let mut np = DevBuf::<u64>::uninit_on(n_out * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let mut nq = DevBuf::<u64>::uninit_on(n_out * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
        let prev_p = real_layers_p[lv + 1].as_ref().unwrap();
        let prev_q = real_layers_q[lv + 1].as_ref().unwrap();
        w6_log("rtie_merge_level", n_out as u32, 0);
        let rc = unsafe {
            zkml_1to1_rtie_merge_level(
                prev_p.ptr(), prev_q.ptr(), np.ptr_mut(), nq.ptr_mut(),
                err_buf.ptr_mut() as *mut u32, n_out as u32, s.raw(),
            )
        };
        check_rc("w6_real_layer_merge", rc)?;
        real_layers_p[lv] = Some(np);
        real_layers_q[lv] = Some(nq);
    }
    let mut real_layers = Some((real_layers_p, real_layers_q));

    let init_a = (1usize << cache_d.saturating_sub(1)).max(2);
    let init_b = (init_a >> 1).max(2);
    let mut p0_a = DevBuf::<u64>::uninit_on(init_a * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0_a = DevBuf::<u64>::uninit_on(init_a * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1_a = DevBuf::<u64>::uninit_on(init_a * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1_a = DevBuf::<u64>::uninit_on(init_a * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p0_b = DevBuf::<u64>::uninit_on(init_b * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q0_b = DevBuf::<u64>::uninit_on(init_b * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut p1_b = DevBuf::<u64>::uninit_on(init_b * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut q1_b = DevBuf::<u64>::uninit_on(init_b * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut eq_buf = DevBuf::<u64>::uninit_on(init_b * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let z_dev = DevBuf::<u64>::uninit_on((depth + 2).max(21) * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut off_in_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut prefix_buf = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut suffix_buf = DevBuf::<u64>::zeroed_on((depth + 2) * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut part_buf = DevBuf::<u64>::uninit_on(4 * MAX_ROUND_BLOCKS * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut outer_dummy = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let pad_dev = DevBuf::<u64>::zeroed_on(3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let one_dev = DevBuf::<u64>::upload_on(&one_e3, Class::Work, s).map_err(|e| format!("{e:?}"))?;

    let mut stream_aux: Option<(DevBuf<u64>, DevBuf<u64>)> = None;
    let mut phase2_resized = false;

    let mut z = vec![z_init];
    let mut deep = Vec::with_capacity(depth);

    for idx in 0..depth {
        let j = idx + 1;
        let lam = Gl3::challenge(ch, FT_STACK_LAM);
        let lw = gl3_words(lam);

        let u_dev = &us[idx];
        let mp_dev = &ms[idx];

        let mu_t = w6_deep_prep_any_depth(
            eng, &z, &z_dev, prev_off_p, prev_off_q, mp_dev,
            &mut off_in_buf, &mut prefix_buf, &mut suffix_buf, pub_msg, err_buf, lam, j,
        )?;
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        let ew = gl3_words(eps);

        let mut rounds_mid = Vec::with_capacity(j - 1);
        let mut round_last = [Gl3::zero(); RTIE_ROUND_LAST];
        let mut y = Vec::with_capacity(j);

        let resident_start_round: usize;
        let mut use_a_as_src = true;

        if j <= cache_d {
            // Level j is directly resident in real_layers[j] (2^j real nodes -> 2^(j-1) real entries; pad is analytical!).
            let (rl_p, rl_q) = real_layers.as_ref().ok_or_else(|| "w6 missing real_layers".to_string())?;
            let lp = rl_p[j].as_ref().unwrap();
            let lq = rl_q[j].as_ref().unwrap();
            let n_real_pairs = 1usize << (j - 1);
            w6_log("rtie_split_pairs", n_real_pairs as u32, 0);
            let rc = unsafe {
                zkml_1to1_rtie_split_pairs(
                    lp.ptr(), lq.ptr(),
                    p0_a.ptr_mut(), q0_a.ptr_mut(), p1_a.ptr_mut(), q1_a.ptr_mut(),
                    n_real_pairs as u32, s.raw(),
                )
            };
            check_rc("w6_split_pairs", rc)?;
            resident_start_round = 0;
            if j == cache_d {

                real_layers = None;
            }
        } else {

            let st_depth = tile_depth.saturating_sub(1).max(2);
            let st_len = 1usize << st_depth;
            let mat_real_len = 1usize << (tile_depth + 1);
            let half_mat = 1usize << tile_depth;
            if !phase2_resized {
                // Reuse Phase-1 p0_a..q1_a (already size half_mat = 2^tile_depth) directly as Phase-2 p0_b..q1_b!
                p0_b = p0_a;
                q0_b = q0_a;
                p1_b = p1_a;
                q1_b = q1_a;
                eng.flush_scrubs();
                p0_a = DevBuf::<u64>::uninit_on(mat_real_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
                q0_a = DevBuf::<u64>::uninit_on(mat_real_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
                p1_a = DevBuf::<u64>::uninit_on(mat_real_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
                q1_a = DevBuf::<u64>::uninit_on(mat_real_len * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
                eq_buf = DevBuf::<u64>::uninit_on(half_mat * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
                phase2_resized = true;
            }
            let alt_q = (st_len / 2).max(1);
            if stream_aux.is_none() {
                stream_aux = Some((
                    DevBuf::<u64>::uninit_on(4 * alt_q * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?,
                    DevBuf::<u64>::zeroed_on(4 * MAX_ROUND_BLOCKS * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?,
                ));
            }
            let (sp_alt, tot_part) = stream_aux.as_mut().unwrap();
            let child_p_ptr = p0_b.ptr_mut();
            let child_q_ptr = q0_b.ptr_mut();
            let sp0_a_ptr = p1_b.ptr_mut();
            let sq0_a_ptr = unsafe { p1_b.ptr_mut().add(st_len * 3) };
            let sp1_a_ptr = q1_b.ptr_mut();
            let sq1_a_ptr = unsafe { q1_b.ptr_mut().add(st_len * 3) };
            let sp0_b_ptr = sp_alt.ptr_mut();
            let sq0_b_ptr = unsafe { sp_alt.ptr_mut().add(alt_q * 3) };
            let sp1_b_ptr = unsafe { sp_alt.ptr_mut().add(2 * alt_q * 3) };
            let sq1_b_ptr = unsafe { sp_alt.ptr_mut().add(3 * alt_q * 3) };

            let hi_vars = j - cache_d;
            let real_blks = 1usize << (j - 1 - st_depth);
            let blk_len = st_len;
            let merge_steps = depth - j;
            let n_sub_tiles = 2usize << merge_steps;
            let child_per_tile = st_len >> merge_steps;
            if child_per_tile == 0 {
                return Err(format!("w6 stream: merge_steps {merge_steps} >= st_depth {st_depth}"));
            }

            for round_i in 0..hi_vars {
                let local_rem = st_depth - 1 - round_i;
                let pairs_blk = 1usize << local_rem;
                let l_cur = pairs_blk << 1;
                let n_blocks = pairs_blk.div_ceil(ROUND_TPB).clamp(1, MAX_ROUND_BLOCKS);
                let z_local_e3: Vec<[u64; 3]> =
                    z[(round_i + 1)..st_depth].iter().map(|&v| gl3_words(v)).collect();
                if local_rem == 0 {
                    w6_d2d(eq_buf.ptr_mut(), one_dev.ptr(), 3, s)?;
                } else {
                    eng.eq_into(&z_local_e3, eq_buf.ptr_mut())
                        .map_err(|e| format!("w6 stream eq_local: {e:?}"))?;
                }
                w6_zero(tot_part.ptr_mut(), 3 * n_blocks * 3, s)?;

                let is_last_stream_round = round_i + 1 == hi_vars;
                for blk in 0..real_blks {

                    let base_leaf = (blk * 2 * blk_len) << merge_steps;
                    for ti in 0..n_sub_tiles {
                        let leaf_st = base_leaf + (ti << st_depth);
                        let dst_off = (ti * child_per_tile) * 3;
                        if src.is_all_pad(leaf_st, st_len) {
                            w6_zero(unsafe { child_p_ptr.add(dst_off) }, child_per_tile * 3, s)?;
                            eng.affine_into(
                                one_e3, zero_e3, None, zero_e3, None, child_per_tile,
                                unsafe { child_q_ptr.add(dst_off) },
                            )
                            .map_err(|e| format!("w6 stream tile pad: {e:?}"))?;
                        } else if merge_steps == 0 {
                            src.build_tile(
                                eng, leaf_st, st_depth,
                                unsafe { child_p_ptr.add(dst_off) },
                                unsafe { child_q_ptr.add(dst_off) },
                                sq1_a_ptr, sp1_a_ptr,
                            )?;
                        } else {
                            src.build_tile(
                                eng, leaf_st, st_depth,
                                sp0_a_ptr, sq0_a_ptr,
                                sq1_a_ptr, sp1_a_ptr,
                            )?;
                            w6_merge_up_steps_ptr(
                                sp0_a_ptr as *const u64, sq0_a_ptr as *const u64,
                                sp0_b_ptr, sq0_b_ptr,
                                sp1_b_ptr, sq1_b_ptr,
                                unsafe { child_p_ptr.add(dst_off) },
                                unsafe { child_q_ptr.add(dst_off) },
                                st_len, merge_steps, err_buf, s,
                            )?;
                        }
                    }
                    w6_log("rtie_split_pairs", blk_len as u32, 1);
                    let rc = unsafe {
                        zkml_1to1_rtie_split_pairs(
                            child_p_ptr as *const u64, child_q_ptr as *const u64,
                            sp0_a_ptr, sq0_a_ptr, sp1_a_ptr, sq1_a_ptr,
                            blk_len as u32, s.raw(),
                        )
                    };
                    check_rc("w6_stream_split_pairs", rc)?;

                    // 2. Fold block `round_i` times by prior challenges y[0..round_i] between sp*_a and sp*_b.
                    let mut sa = true;
                    for (fi, &rf) in y.iter().enumerate() {
                        let fpairs = 1usize << (st_depth - 1 - fi);
                        let rfw = gl3_words(rf);
                        let (p0s, q0s, p1s, q1s, p0d, q0d, p1d, q1d) = if sa {
                            (sp0_a_ptr as *const u64, sq0_a_ptr as *const u64,
                             sp1_a_ptr as *const u64, sq1_a_ptr as *const u64,
                             sp0_b_ptr, sq0_b_ptr, sp1_b_ptr, sq1_b_ptr)
                        } else {
                            (sp0_b_ptr as *const u64, sq0_b_ptr as *const u64,
                             sp1_b_ptr as *const u64, sq1_b_ptr as *const u64,
                             sp0_a_ptr, sq0_a_ptr, sp1_a_ptr, sq1_a_ptr)
                        };
                        w6_log("rtie_deep_fold", fpairs as u32, 2);
                        let rc = unsafe {
                            zkml_1to1_rtie_deep_fold(
                                p0s, q0s, p1s, q1s, u_dev.ptr(),
                                p0d, q0d, p1d, q1d, pub_ch.ptr_mut(),
                                err_buf.ptr_mut() as *mut u32,
                                rfw[0], rfw[1], rfw[2], fpairs as u32, 0, s.raw(),
                            )
                        };
                        check_rc("w6_stream_prefold", rc)?;
                        sa = !sa;
                    }

                    // 3. Multi-block deep_round over pairs_blk and weighted accumulate into tot_part.
                    let (p0s, q0s, p1s, q1s) = if sa {
                        (sp0_a_ptr as *const u64, sq0_a_ptr as *const u64,
                         sp1_a_ptr as *const u64, sq1_a_ptr as *const u64)
                    } else {
                        (sp0_b_ptr as *const u64, sq0_b_ptr as *const u64,
                         sp1_b_ptr as *const u64, sq1_b_ptr as *const u64)
                    };
                    w6_log("rtie_deep_round", pairs_blk as u32, 2);
                    let rc = unsafe {
                        zkml_1to1_rtie_deep_round(
                            p0s, q0s, p1s, q1s, eq_buf.ptr(), u_dev.ptr(),
                            part_buf.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                            lw[0], lw[1], lw[2], pairs_blk as u32, n_blocks as u32, 0, s.raw(),
                        )
                    };
                    check_rc("w6_stream_round", rc)?;
                    let w_blk = gl3_words(w6_eval_eq_host(&z[st_depth..j], blk));
                    eng.lincomb_into(
                        &[(tot_part.ptr(), one_e3), (part_buf.ptr(), w_blk)],
                        3 * n_blocks,
                        tot_part.ptr_mut(),
                    )
                    .map_err(|e| format!("w6 stream accum: {e:?}"))?;

                    // 4. On final streamed round, stash folded real block (2^(tile_depth+1) total) into p0_a..q1_a.
                    if is_last_stream_round {
                        let dst_off = (blk * l_cur) * 3;
                        w6_d2d(unsafe { p0_a.ptr_mut().add(dst_off) }, p0s, l_cur * 3, s)?;
                        w6_d2d(unsafe { q0_a.ptr_mut().add(dst_off) }, q0s, l_cur * 3, s)?;
                        w6_d2d(unsafe { p1_a.ptr_mut().add(dst_off) }, p1s, l_cur * 3, s)?;
                        w6_d2d(unsafe { q1_a.ptr_mut().add(dst_off) }, q1s, l_cur * 3, s)?;
                    }
                }

                // 5. Analytical pad-block sum for blk in [real_blks .. n_blks): exact z[j - 1] * lam per slot.
                let pad_e3 = gl3_words(z[j - 1] * lam);
                pad_dev.write_on(&pad_e3, s).map_err(|e| format!("w6 pad_dev write: {e:?}"))?;
                for slot in 0..3 {
                    let tp = unsafe { tot_part.ptr_mut().add(slot * n_blocks * 3) };
                    eng.lincomb_into(&[(tp as *const u64, one_e3), (pad_dev.ptr(), one_e3)], 1, tp)
                        .map_err(|e| format!("w6 stream pad add: {e:?}"))?;
                }

                // 6. Finish round message for round_i (n_blocks, is_last = 0).
                w6_log("rtie_deep_finish_msg", round_i as u32, 0);
                let rc = unsafe {
                    zkml_1to1_rtie_deep_finish_msg(
                        tot_part.ptr(), off_in_buf.ptr(), prefix_buf.ptr_mut(),
                        suffix_buf.ptr(), mp_dev.ptr(), pub_msg.ptr_mut(),
                        outer_dummy.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                        ew[0], ew[1], ew[2], n_blocks as u32, round_i as u32, 0, 0, s.raw(),
                    )
                };
                check_rc("w6_stream_msg", rc)?;
                check_err_flag("w6_stream_msg", err_buf, s)?;
                let mw = pub_msg.download_slice_on(0, MASKED_ROUND_A * 3, s).map_err(|e| format!("{e:?}"))?;
                let msg = [words_to_gl3(&mw[0..3])?, words_to_gl3(&mw[3..6])?, words_to_gl3(&mw[6..9])?];
                absorb_ext(ch, SC_ROUND, &msg);
                let r = Gl3::challenge(ch, SC_CH);
                let rw = gl3_words(r);
                y.push(r);
                rounds_mid.push(msg);

                w6_log("rtie_deep_finish_msg", round_i as u32, 1);
                let rc = unsafe {
                    zkml_1to1_rtie_deep_finish_msg(
                        tot_part.ptr(), off_in_buf.ptr(), prefix_buf.ptr_mut(),
                        suffix_buf.ptr(), mp_dev.ptr(), pub_msg.ptr_mut(),
                        outer_dummy.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                        rw[0], rw[1], rw[2], n_blocks as u32, round_i as u32, 0, 1, s.raw(),
                    )
                };
                check_rc("w6_stream_prefix", rc)?;
            }

            // Fold stashed p0_a..q1_a (2^(tile_depth+1) real entries) by r_last directly into p0_b..q1_b
            // (2^tile_depth real entries) with zero pad writes and zero copy-back!
            let rlw = gl3_words(y[hi_vars - 1]);
            w6_log("rtie_deep_fold", half_mat as u32, 2);
            let rc = unsafe {
                zkml_1to1_rtie_deep_fold(
                    p0_a.ptr(), q0_a.ptr(), p1_a.ptr(), q1_a.ptr(), u_dev.ptr(),
                    p0_b.ptr_mut(), q0_b.ptr_mut(), p1_b.ptr_mut(), q1_b.ptr_mut(),
                    pub_ch.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                    rlw[0], rlw[1], rlw[2], half_mat as u32, 0, s.raw(),
                )
            };
            check_rc("w6_mat_fold", rc)?;
            use_a_as_src = false;
            resident_start_round = hi_vars;
        }

        // Resident tail rounds [resident_start_round .. j) using analytical pad for all round_i < j - 1!
        let one_m_zj_e3 = gl3_words(Gl3::from(1u64) - z[j - 1]);
        let pad_res_e3 = gl3_words(z[j - 1] * lam);
        pad_dev.write_on(&pad_res_e3, s).map_err(|e| format!("w6 res pad_dev write: {e:?}"))?;

        for round_i in resident_start_round..j {
            let is_last = round_i + 1 == j;
            let (p0_s_mut, q0_s_mut, p1_s_mut, q1_s_mut, p0_d, q0_d, p1_d, q1_d) = if use_a_as_src {
                (p0_a.ptr_mut(), q0_a.ptr_mut(), p1_a.ptr_mut(), q1_a.ptr_mut(),
                 p0_b.ptr_mut(), q0_b.ptr_mut(), p1_b.ptr_mut(), q1_b.ptr_mut())
            } else {
                (p0_b.ptr_mut(), q0_b.ptr_mut(), p1_b.ptr_mut(), q1_b.ptr_mut(),
                 p0_a.ptr_mut(), q0_a.ptr_mut(), p1_a.ptr_mut(), q1_a.ptr_mut())
            };
            let (p0_s, q0_s, p1_s, q1_s) = (
                p0_s_mut as *const u64, q0_s_mut as *const u64,
                p1_s_mut as *const u64, q1_s_mut as *const u64,
            );

            let (pairs, n_blocks) = if !is_last {
                // Only fold the real half (2^(j - 1 - round_i) entries -> real_pairs = 2^(j - 2 - round_i)).
                let rem_real_vars = j - 2 - round_i;
                let real_pairs = 1usize << rem_real_vars;
                if rem_real_vars == 0 {
                    w6_d2d(eq_buf.ptr_mut(), one_dev.ptr(), 3, s)?;
                } else if rem_real_vars <= RTIE_MAX_DEPTH {
                    let mut z_rem_flat = Vec::with_capacity((rem_real_vars + 1) * 3);
                    for &v in &z[(round_i + 1)..(j - 1)] {
                        z_rem_flat.extend_from_slice(&gl3_words(v));
                    }
                    z_rem_flat.resize(z_dev.len(), 0u64);
                    z_dev.write_on(&z_rem_flat, s).map_err(|e| format!("w6 z_rem upload: {e:?}"))?;
                    w6_log("rtie_eq_table", rem_real_vars as u32, 0);
                    let rc = unsafe {
                        zkml_1to1_rtie_eq_table(z_dev.ptr(), eq_buf.ptr_mut(), err_buf.ptr_mut() as *mut u32, rem_real_vars as u32, s.raw())
                    };
                    check_rc("w6_eq_table", rc)?;
                } else {
                    let z_rem_e3: Vec<[u64; 3]> = z[(round_i + 1)..(j - 1)].iter().map(|&v| gl3_words(v)).collect();
                    eng.eq_into(&z_rem_e3, eq_buf.ptr_mut())
                        .map_err(|e| format!("w6 eq_into rem: {e:?}"))?;
                }
                let nb = real_pairs.div_ceil(ROUND_TPB).clamp(1, MAX_ROUND_BLOCKS);
                w6_log("rtie_deep_round", real_pairs as u32, 0);
                let rc = unsafe {
                    zkml_1to1_rtie_deep_round(
                        p0_s, q0_s, p1_s, q1_s, eq_buf.ptr(), u_dev.ptr(),
                        part_buf.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                        lw[0], lw[1], lw[2], real_pairs as u32, nb as u32, 0, s.raw(),
                    )
                };
                check_rc("w6_deep_round", rc)?;
                // Scale real partial sums by (1 - z[j - 1]) and add analytical pad z[j - 1] * lam!
                eng.lincomb_into(&[(part_buf.ptr(), one_m_zj_e3)], 3 * nb, part_buf.ptr_mut())
                    .map_err(|e| format!("w6 res real scale: {e:?}"))?;
                for slot in 0..3 {
                    let tp = unsafe { part_buf.ptr_mut().add(slot * nb * 3) };
                    eng.lincomb_into(&[(tp as *const u64, one_e3), (pad_dev.ptr(), one_e3)], 1, tp)
                        .map_err(|e| format!("w6 res pad add: {e:?}"))?;
                }
                (real_pairs, nb)
            } else {
                // Final variable X_{j-1}: index 0 is folded real scalar, index 1 is pad (0, 1, 0, 1).
                w6_zero(unsafe { p0_s_mut.add(3) }, 3, s)?;
                w6_d2d(unsafe { q0_s_mut.add(3) }, one_dev.ptr(), 3, s)?;
                w6_zero(unsafe { p1_s_mut.add(3) }, 3, s)?;
                w6_d2d(unsafe { q1_s_mut.add(3) }, one_dev.ptr(), 3, s)?;
                w6_d2d(eq_buf.ptr_mut(), one_dev.ptr(), 3, s)?;
                w6_log("rtie_deep_round", 1, 1);
                let rc = unsafe {
                    zkml_1to1_rtie_deep_round(
                        p0_s, q0_s, p1_s, q1_s, eq_buf.ptr(), u_dev.ptr(),
                        part_buf.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                        lw[0], lw[1], lw[2], 1, 1, 1, s.raw(),
                    )
                };
                check_rc("w6_deep_round_last", rc)?;
                (1usize, 1usize)
            };

            w6_log("rtie_deep_finish_msg", round_i as u32, u32::from(is_last));
            let rc = unsafe {
                zkml_1to1_rtie_deep_finish_msg(
                    part_buf.ptr(), off_in_buf.ptr(), prefix_buf.ptr_mut(),
                    suffix_buf.ptr(), mp_dev.ptr(), pub_msg.ptr_mut(),
                    outer_dummy.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                    ew[0], ew[1], ew[2], n_blocks as u32, round_i as u32, u32::from(is_last), 0, s.raw(),
                )
            };
            check_rc("w6_deep_finish_msg", rc)?;
            check_err_flag("w6_deep_finish_msg", err_buf, s)?;

            let n_pts = if is_last { RTIE_ROUND_LAST } else { MASKED_ROUND_A };
            let mw = pub_msg.download_slice_on(0, n_pts * 3, s).map_err(|e| format!("{e:?}"))?;
            let mut msg_gl3 = Vec::with_capacity(n_pts);
            for slot in 0..n_pts {
                msg_gl3.push(words_to_gl3(&mw[slot * 3..slot * 3 + 3])?);
            }
            absorb_ext(ch, SC_ROUND, &msg_gl3);
            let r = Gl3::challenge(ch, SC_CH);
            let rw = gl3_words(r);
            y.push(r);
            if is_last {
                round_last = [msg_gl3[0], msg_gl3[1], msg_gl3[2], msg_gl3[3]];
            } else {
                rounds_mid.push([msg_gl3[0], msg_gl3[1], msg_gl3[2]]);
            }

            w6_log("rtie_deep_finish_msg", round_i as u32, 2 | u32::from(is_last));
            let rc = unsafe {
                zkml_1to1_rtie_deep_finish_msg(
                    part_buf.ptr(), off_in_buf.ptr(), prefix_buf.ptr_mut(),
                    suffix_buf.ptr(), mp_dev.ptr(), pub_msg.ptr_mut(),
                    outer_dummy.ptr_mut(), err_buf.ptr_mut() as *mut u32,
                    rw[0], rw[1], rw[2], n_blocks as u32, round_i as u32, u32::from(is_last), 1, s.raw(),
                )
            };
            check_rc("w6_deep_prefix", rc)?;

            w6_log("rtie_deep_fold", pairs as u32, u32::from(is_last));
            let rc = unsafe {
                zkml_1to1_rtie_deep_fold(
                    p0_s, q0_s, p1_s, q1_s, u_dev.ptr(),
                    p0_d, q0_d, p1_d, q1_d, pub_ch.ptr_mut(),
                    err_buf.ptr_mut() as *mut u32,
                    rw[0], rw[1], rw[2], pairs as u32, u32::from(is_last), s.raw(),
                )
            };
            check_rc("w6_deep_fold", rc)?;
            use_a_as_src = !use_a_as_src;
        }

        check_err_flag("w6_deep_fold_last", err_buf, s)?;
        let chw = pub_ch.download_on(s).map_err(|e| format!("{e:?}"))?;
        let children = [
            words_to_gl3(&chw[0..3])?,
            words_to_gl3(&chw[3..6])?,
            words_to_gl3(&chw[6..9])?,
            words_to_gl3(&chw[9..12])?,
        ];
        absorb_ext(ch, FT_CHILDREN, &children);
        let xi = Gl3::challenge(ch, FT_LAYER);
        let xiw = gl3_words(xi);
        let rlw = gl3_words(y[j - 1]);

        w6_log("rtie_deep_update_off", j as u32, 0);
        let rc = unsafe {
            zkml_1to1_rtie_deep_update_off(
                u_dev.ptr(),
                prev_off_p.ptr_mut(),
                prev_off_q.ptr_mut(),
                err_buf.ptr_mut() as *mut u32,
                rlw[0], rlw[1], rlw[2], xiw[0], xiw[1], xiw[2], s.raw(),
            )
        };
        check_rc("w6_deep_update_off", rc)?;
        check_err_flag("w6_deep_update_off", err_buf, s)?;

        deep.push(zkml_reduction::fasr_next::exp::ExpLsDeepLevel { mu_t, rounds_mid, round_last, children });
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }

    Ok(deep)
}

#[cfg(feature = "field_k3")]
struct RtieColTileSource<'a> {
    col_dev: &'a DevBuf<u64>,
    alpha: Gl3,
    is_tab: bool,
    max_mag_bits: u32,
}

#[cfg(feature = "field_k3")]
impl LeafTileSource for RtieColTileSource<'_> {
    fn build_tile(
        &self,
        eng: &crate::gpu1to1::ak3::Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        _eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let s = eng.stream();
        let tile_len = 1usize << tile_d;
        if leaf_start + tile_len > self.col_dev.len() {
            return Err(format!(
                "rtie tile [{leaf_start}, +{tile_len}) past column of {} entries",
                self.col_dev.len()
            ));
        }
        // The kernel writes `2 * n_real` leaves (real half + pad unit): stage them, keep the real half.
        let mut p_tmp = SecTileTmp::new(
            DevBuf::<u64>::uninit_on(2 * tile_len * 3, Class::Secret, s).map_err(|e| format!("rtie tile p alloc: {e:?}"))?,
            s,
        );
        let mut q_tmp = SecTileTmp::new(
            DevBuf::<u64>::uninit_on(2 * tile_len * 3, Class::Secret, s).map_err(|e| format!("rtie tile q alloc: {e:?}"))?,
            s,
        );
        let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| format!("rtie tile err: {e:?}"))?;
        let a = if self.is_tab { self.alpha - Gl3::from_base(B::from(leaf_start as u64)) } else { self.alpha };
        let aw = gl3_words(a);
        let col_ptr = unsafe { self.col_dev.ptr().add(leaf_start) };
        let rc = unsafe {
            zkml_1to1_rtie_build_leaves(
                col_ptr,
                p_tmp.ptr_mut(),
                q_tmp.ptr_mut(),
                err.ptr_mut() as *mut u32,
                aw[0],
                aw[1],
                aw[2],
                tile_len as u32,
                u32::from(self.is_tab),
                self.max_mag_bits,
                s.raw(),
            )
        };
        check_rc("rtie_tile_build_leaves", rc)?;
        check_err_flag("rtie_tile_build_leaves", &err, s)?;
        w6_d2d(p_dst, p_tmp.ptr(), tile_len * 3, s)?;
        w6_d2d(q_dst, q_tmp.ptr(), tile_len * 3, s)?;
        Ok(())
    }
}

/// Secret tile temp of the W6 tiled RTIE source: the stream is drained, then the block is scrub-freed
/// on every path (`?` and unwind). A plain `DevBuf` drop frees a Secret block unscrubbed (P1-1).
#[cfg(feature = "field_k3")]
struct SecTileTmp {
    buf: Option<DevBuf<u64>>,
    s: Stream,
}

#[cfg(feature = "field_k3")]
impl SecTileTmp {
    fn new(buf: DevBuf<u64>, s: Stream) -> Self {
        Self { buf: Some(buf), s }
    }
    fn ptr(&self) -> *const u64 {
        self.buf.as_ref().map_or(std::ptr::null(), |b| b.ptr())
    }
    fn ptr_mut(&mut self) -> *mut u64 {
        self.buf.as_mut().map_or(std::ptr::null_mut(), |b| b.ptr_mut())
    }
}

#[cfg(feature = "field_k3")]
impl Drop for SecTileTmp {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            let _ = self.s.sync("rtie tile tmp scrub");
            b.drop_synced(true);
        }
    }
}

#[cfg(feature = "field_k3")]
#[allow(clippy::too_many_arguments)]
pub fn prove_rtie_side_gpu_tiled<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    is_tab: bool,
    depth: usize,
    tile_depth: usize,
    src: &dyn LeafTileSource,
    masks: &RtieSideMasks,
    ch: &mut F,
) -> Result<(RtieSideProof<Gl3>, DevBuf<u64>), String> {
    let _ = is_tab;
    let s = eng.stream();
    if tile_depth == 0 || depth == 0 || depth > 2 * tile_depth - 1 {
        return Err(format!("rtie tiled side depth {depth} out of 1..={} (tile_depth={tile_depth})", 2 * tile_depth.max(1) - 1));
    }
    if masks.u_deep.len() != depth || masks.m_deep.len() != depth {
        return Err("rtie tiled masks depth mismatch".into());
    }
    for (idx, mp) in masks.m_deep.iter().enumerate() {
        if mp.len() != idx + 1 {
            return Err(format!("rtie tiled m_deep[{idx}] len {} != {}", mp.len(), idx + 1));
        }
    }
    let up = |sl: &[Gl3]| -> Result<DevBuf<u64>, String> {
        DevBuf::<u64>::upload_on(&pack_gl3_slice(sl), Class::Secret, s).map_err(|e| format!("rtie tiled mask upload: {e:?}"))
    };
    let ua = up(&masks.u_rag_a)?;
    let ub = up(&masks.u_rag_b)?;
    let ma = up(&masks.m_rag_a)?;
    let mb = up(&masks.m_rag_b)?;
    let u_deep: Vec<DevBuf<u64>> = masks.u_deep.iter().map(|u| up(u)).collect::<Result<_, _>>()?;
    let m_deep: Vec<DevBuf<u64>> = masks
        .m_deep
        .iter()
        .map(|polys| {
            let mut flat = zkml_reduction::wipe::SecretVec::with_capacity(polys.len() * 15);
            for poly in polys {
                for &v in poly {
                    for w in gl3_words(v) {
                        flat.push(w);
                    }
                }
            }
            let buf = DevBuf::<u64>::upload_on(&flat, Class::Secret, s)
                .map_err(|e| format!("rtie tiled deep_m upload: {e:?}"))?;
            drop(flat);
            Ok(buf)
        })
        .collect::<Result<_, String>>()?;
    let blind_dev = up(&[masks.blind_c, masks.blind_d])?;

    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| format!("rtie tiled err: {e:?}"))?;
    let mut pub_msg = DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut pub_ch = DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut outer_evals_dev = DevBuf::<u64>::zeroed_on((2 + depth) * 3, Class::Secret, s)
        .map_err(|e| format!("outer_evals alloc: {e:?}"))?;
    let one_dev = DevBuf::<u64>::upload_on(&[1u64, 0, 0], Class::Work, s).map_err(|e| format!("{e:?}"))?;

    // Root of the real half: top = [(P, 0), (Q, 1)] with the pad unit (0, 1).
    let mut top_p = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut top_q = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    w6_d2d(unsafe { top_q.ptr_mut().add(3) }, one_dev.ptr(), 3, s)?;
    let real_top = w6_build_real_top_only(eng, depth, tile_depth, src, top_p.ptr_mut(), top_q.ptr_mut(), &mut err_buf)?;
    check_err_flag("rtie_tiled_trees", &err_buf, s)?;

    let mut an_ad = DevBuf::<u64>::uninit_on(8 * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut unit_pub = DevBuf::<u64>::uninit_on(2 * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let rc = unsafe {
        zkml_1to1_rtie_unit_root(
            top_p.ptr(),
            top_q.ptr(),
            blind_dev.ptr(),
            an_ad.ptr_mut(),
            unit_pub.ptr_mut(),
            err_buf.ptr_mut() as *mut u32,
            s.raw(),
        )
    };
    check_rc("rtie_tiled_unit_root", rc)?;
    check_err_flag("rtie_tiled_unit_root", &err_buf, s)?;
    let uh = unit_pub.download_on(s).map_err(|e| format!("rtie tiled unit dl: {e:?}"))?;
    let unit_root = [words_to_gl3(&uh[0..3])?, words_to_gl3(&uh[3..6])?];
    absorb_ext(ch, FT_ROOTS, &unit_root);
    let zeta0 = Gl3::challenge(ch, FT_STACK);

    let mut cur_off_p = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut cur_off_q = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let (rag_a_e, rho_a) = w6_prove_ragged_gpu_dev(
        false,
        zeta0,
        an_ad.ptr(),
        unsafe { an_ad.ptr().add(6) },
        unsafe { an_ad.ptr().add(12) },
        &ua,
        &ma,
        &mut cur_off_p,
        &mut cur_off_q,
        outer_evals_dev.ptr_mut(),
        &mut pub_msg,
        &mut pub_ch,
        &mut err_buf,
        s,
        ch,
    )?;
    let (rag_b_e, rho_b) = w6_prove_ragged_gpu_dev(
        true,
        rho_a,
        top_p.ptr(),
        top_q.ptr(),
        unsafe { an_ad.ptr().add(18) },
        &ub,
        &mb,
        &mut cur_off_p,
        &mut cur_off_q,
        unsafe { outer_evals_dev.ptr_mut().add(3) },
        &mut pub_msg,
        &mut pub_ch,
        &mut err_buf,
        s,
        ch,
    )?;
    let deep_e = w6_prove_deep_subtree_gpu_generic(
        eng,
        depth,
        tile_depth,
        Some(real_top),
        src,
        rho_b,
        &mut cur_off_p,
        &mut cur_off_q,
        &u_deep,
        &m_deep,
        &mut pub_msg,
        &mut pub_ch,
        &mut err_buf,
        ch,
    )?;
    let rag_a = RtieRaggedLevel { mu_t: rag_a_e.mu_t, round: rag_a_e.round, children: rag_a_e.children };
    let rag_b = RtieRaggedLevel { mu_t: rag_b_e.mu_t, round: rag_b_e.round, children: rag_b_e.children };
    let deep = deep_e
        .into_iter()
        .map(|d| RtieDeepLevel { mu_t: d.mu_t, rounds_mid: d.rounds_mid, round_last: d.round_last, children: d.children })
        .collect();
    Ok((RtieSideProof { unit_root, rag_a, rag_b, deep }, outer_evals_dev))
}

#[cfg(feature = "field_k3")]
/// Generic side-agnostic GPU masked LogUp* pair prover taking HOST KAT masks (tests and legacy
/// callers): uploads them once to [`GpuExpLsPairMasksDev`] and delegates to
/// [`prove_ls_pair_masked_gpu_generic_dev`].
#[allow(clippy::too_many_arguments)]
pub fn prove_ls_pair_masked_gpu_generic<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    wit_depths: &[usize],
    tab_depth: usize,
    masks: &GpuExpLsPairMasks,
    wit_sources: &[&dyn LeafTileSource],
    tab_source: &dyn LeafTileSource,
    tile_depth: usize,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    let dev_masks = masks.upload_to_dev(eng.stream())?;
    prove_ls_pair_masked_gpu_generic_dev(
        eng, wit_depths, tab_depth, &dev_masks, wit_sources, tab_source, tile_depth, ch,
    )
}

#[cfg(feature = "field_k3")]
/// Generic side-agnostic GPU masked LogUp* pair prover (`0 .cu` edits) supporting arbitrary
/// `tile_depth` AND host-tiled streaming on BOTH witness groups AND the table side
/// (`wit_depths[g] <= 2 * tile_depth - 1` and `tab_depth <= 2 * tile_depth - 1`), consuming
/// device-resident Secret masks directly. The one engine under W6 ExpLs and the T39b
/// `RP`/`CP8`/`CP16` LogUp* trees (zero host `Gl3` mask copies, zero Secret D2H).
#[allow(clippy::too_many_arguments)]
pub fn prove_ls_pair_masked_gpu_generic_dev<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    wit_depths: &[usize],
    tab_depth: usize,
    masks: &GpuExpLsPairMasksDev,
    wit_sources: &[&dyn LeafTileSource],
    tab_source: &dyn LeafTileSource,
    tile_depth: usize,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    use zkml_reduction::fasr_next::exp::{
        ExpLsPairMaskedProof, ExpLsTabMaskedProof, ExpLsWitMaskedProof,
    };
    let s = eng.stream();
    let sec_d2h_0 = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let g_cnt = wit_depths.len();
    if g_cnt == 0 || wit_sources.len() != g_cnt {
        return Err("w6 gpu: wit_depths/wit_sources mismatch or empty".into());
    }
    if tile_depth == 0 {
        return Err("w6 gpu: tile_depth must be >= 1".into());
    }
    let max_depth = 2 * tile_depth - 1;
    if masks.w_split_u.len() + 1 != g_cnt || masks.w_deep_u.len() != g_cnt {
        return Err("w6 gpu: witness masks count mismatch".into());
    }
    if tab_depth == 0 || tab_depth > max_depth {
        return Err(format!("w6 gpu: tab_depth {tab_depth} out of 1..={max_depth} (tile_depth={tile_depth})"));
    }
    for (g, &d) in wit_depths.iter().enumerate() {
        if d == 0 || d > max_depth {
            return Err(format!("w6 gpu: group {g} depth {d} out of 1..={max_depth} (tile_depth={tile_depth})"));
        }
    }

    let mut err_buf =
        DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| format!("w6 err alloc: {e:?}"))?;
    let mut pub_msg =
        DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s).map_err(|e| format!("w6 pub_msg: {e:?}"))?;
    let mut pub_ch =
        DevBuf::<u64>::uninit_on(4 * 3, Class::Work, s).map_err(|e| format!("w6 pub_ch: {e:?}"))?;
    let mut outer_dummy =
        DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("w6 outer: {e:?}"))?;
    let one_e3 = [1u64, 0, 0];

    let mut grp_roots_p = DevBuf::<u64>::uninit_on(g_cnt * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut grp_roots_q = DevBuf::<u64>::uninit_on(g_cnt * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut grp0_real_top: Option<(DevBuf<u64>, DevBuf<u64>)> = None;

    for g in (0..g_cnt).rev() {
        let rt = w6_build_real_top_only(
            eng,
            wit_depths[g],
            tile_depth,
            wit_sources[g],
            unsafe { grp_roots_p.ptr_mut().add(g * 3) },
            unsafe { grp_roots_q.ptr_mut().add(g * 3) },
            &mut err_buf,
        )?;
        if g == 0 {
            grp0_real_top = Some(rt);
        }
    }
    check_err_flag("w6_wit_trees", &err_buf, s)?;

    // 2. Right-leaning suffix sums (suf_p, suf_q) strictly on GPU via rtie_merge_level(n_out = 1).
    let mut suf_p = DevBuf::<u64>::uninit_on(g_cnt * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut suf_q = DevBuf::<u64>::uninit_on(g_cnt * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    w6_d2d(unsafe { suf_p.ptr_mut().add((g_cnt - 1) * 3) }, unsafe { grp_roots_p.ptr().add((g_cnt - 1) * 3) }, 3, s)?;
    w6_d2d(unsafe { suf_q.ptr_mut().add((g_cnt - 1) * 3) }, unsafe { grp_roots_q.ptr().add((g_cnt - 1) * 3) }, 3, s)?;
    let mut pair_p = DevBuf::<u64>::uninit_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut pair_q = DevBuf::<u64>::uninit_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    for idx in (0..(g_cnt - 1)).rev() {
        w6_d2d(pair_p.ptr_mut(), unsafe { grp_roots_p.ptr().add(idx * 3) }, 3, s)?;
        w6_d2d(unsafe { pair_p.ptr_mut().add(3) }, unsafe { suf_p.ptr().add((idx + 1) * 3) }, 3, s)?;
        w6_d2d(pair_q.ptr_mut(), unsafe { grp_roots_q.ptr().add(idx * 3) }, 3, s)?;
        w6_d2d(unsafe { pair_q.ptr_mut().add(3) }, unsafe { suf_q.ptr().add((idx + 1) * 3) }, 3, s)?;
        w6_log("rtie_merge_level", 1, 1);
        let rc = unsafe {
            zkml_1to1_rtie_merge_level(
                pair_p.ptr(), pair_q.ptr(),
                unsafe { suf_p.ptr_mut().add(idx * 3) },
                unsafe { suf_q.ptr_mut().add(idx * 3) },
                err_buf.ptr_mut() as *mut u32, 1, s.raw(),
            )
        };
        check_rc("w6_suf_merge", rc)?;
    }
    check_err_flag("w6_suf_merge", &err_buf, s)?;
    drop(pair_p);
    drop(pair_q);

    // Optional positive control: planted Secret D2H copy (test-only!).
    #[cfg(feature = "c2p_test_seed")]
    if W6_PLANT_SECRET_D2H.with(|c| c.get()) {
        let _leaked = suf_p.download_slice_on(0, 1, s).map_err(|e| format!("planted leak: {e:?}"))?;
    }

    // 3. Witness side unit_root -> rag_a -> rag_b -> splits -> deep groups.
    let one_dev = DevBuf::<u64>::upload_on(&one_e3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    let mut w_top_p = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut w_top_q = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    w6_d2d(w_top_p.ptr_mut(), suf_p.ptr(), 3, s)?;
    w6_d2d(w_top_q.ptr_mut(), suf_q.ptr(), 3, s)?;
    w6_d2d(unsafe { w_top_q.ptr_mut().add(3) }, one_dev.ptr(), 3, s)?;

    let blind_w = &masks.blind_w;
    let mut an_ad_w = DevBuf::<u64>::uninit_on(8 * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut unit_pub = DevBuf::<u64>::uninit_on(2 * 3, Class::Work, s).map_err(|e| format!("{e:?}"))?;
    w6_log("rtie_unit_root", 0, 0);
    let rc = unsafe {
        zkml_1to1_rtie_unit_root(
            w_top_p.ptr(), w_top_q.ptr(), blind_w.ptr(),
            an_ad_w.ptr_mut(), unit_pub.ptr_mut(), err_buf.ptr_mut() as *mut u32, s.raw(),
        )
    };
    check_rc("w6_unit_root_w", rc)?;
    check_err_flag("w6_unit_root_w", &err_buf, s)?;
    let uw_h = unit_pub.download_on(s).map_err(|e| format!("{e:?}"))?;
    let w_unit_root = [words_to_gl3(&uw_h[0..3])?, words_to_gl3(&uw_h[3..6])?];
    absorb_ext(ch, FT_ROOTS, &w_unit_root);
    let zeta0_w = Gl3::challenge(ch, FT_STACK);

    let mut cur_off_p = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut cur_off_q = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut grp_off_p = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut grp_off_q = DevBuf::<u64>::zeroed_on(3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;

    let (w_rag_a, rho_a_w) = w6_prove_ragged_gpu_dev(
        false, zeta0_w,
        an_ad_w.ptr(), unsafe { an_ad_w.ptr().add(6) }, unsafe { an_ad_w.ptr().add(12) },
        &masks.w_rag_a_u, &masks.w_rag_a_m,
        &mut cur_off_p, &mut cur_off_q, outer_dummy.ptr_mut(),
        &mut pub_msg, &mut pub_ch, &mut err_buf, s, ch,
    )?;
    let (w_rag_b, rho_b_w) = w6_prove_ragged_gpu_dev(
        true, rho_a_w,
        w_top_p.ptr(), w_top_q.ptr(), unsafe { an_ad_w.ptr().add(18) },
        &masks.w_rag_b_u, &masks.w_rag_b_m,
        &mut cur_off_p, &mut cur_off_q, outer_dummy.ptr_mut(),
        &mut pub_msg, &mut pub_ch, &mut err_buf, s, ch,
    )?;

    let mut cur_z = rho_b_w;
    let mut splits = Vec::with_capacity(g_cnt.saturating_sub(1));
    let mut groups = Vec::with_capacity(g_cnt);
    for g in 0..g_cnt {
        let gz = if g + 1 < g_cnt {
            let (sp, r_s) = w6_prove_split_gpu_dev(
                cur_z,
                unsafe { grp_roots_p.ptr().add(g * 3) },
                unsafe { grp_roots_q.ptr().add(g * 3) },
                unsafe { suf_p.ptr().add((g + 1) * 3) },
                unsafe { suf_q.ptr().add((g + 1) * 3) },
                &mut cur_off_p,
                &mut cur_off_q,
                &mut grp_off_p,
                &mut grp_off_q,
                &masks.w_split_u[g],
                &masks.w_split_m[g],
                outer_dummy.ptr_mut(),
                &mut pub_msg,
                &mut pub_ch,
                &mut err_buf,
                s,
                ch,
            )?;
            splits.push(sp);
            cur_z = r_s;
            r_s
        } else {
            w6_d2d(grp_off_p.ptr_mut(), cur_off_p.ptr(), 3, s)?;
            w6_d2d(grp_off_q.ptr_mut(), cur_off_q.ptr(), 3, s)?;
            cur_z
        };
        let rt_opt = if g == 0 { grp0_real_top.take() } else { None };
        let deep_g = w6_prove_deep_subtree_gpu_generic(
            eng,
            wit_depths[g],
            tile_depth,
            rt_opt,
            wit_sources[g],
            gz,
            &mut grp_off_p,
            &mut grp_off_q,
            &masks.w_deep_u[g],
            &masks.w_deep_m[g],
            &mut pub_msg,
            &mut pub_ch,
            &mut err_buf,
            ch,
        )?;
        groups.push(deep_g);
    }
    drop(grp_roots_p);
    drop(grp_roots_q);
    drop(suf_p);
    drop(suf_q);
    drop(w_top_p);
    drop(w_top_q);
    drop(an_ad_w);
    drop(blind_w);

    // 4. Table side: build real_top + root (resident if tab_depth <= tile_depth, else tiled!),
    //    then unit_root -> rag_a -> rag_b -> deep.
    let mut t_top_p = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    let mut t_top_q = DevBuf::<u64>::zeroed_on(6, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    w6_d2d(unsafe { t_top_q.ptr_mut().add(3) }, one_dev.ptr(), 3, s)?;
    let t_real_top = w6_build_real_top_only(
        eng,
        tab_depth,
        tile_depth,
        tab_source,
        t_top_p.ptr_mut(),
        t_top_q.ptr_mut(),
        &mut err_buf,
    )?;
    check_err_flag("w6_tab_trees", &err_buf, s)?;

    let blind_t = &masks.blind_t;
    let mut an_ad_t = DevBuf::<u64>::uninit_on(8 * 3, Class::Secret, s).map_err(|e| format!("{e:?}"))?;
    w6_log("rtie_unit_root", 0, 1);
    let rc = unsafe {
        zkml_1to1_rtie_unit_root(
            t_top_p.ptr(), t_top_q.ptr(), blind_t.ptr(),
            an_ad_t.ptr_mut(), unit_pub.ptr_mut(), err_buf.ptr_mut() as *mut u32, s.raw(),
        )
    };
    check_rc("w6_unit_root_t", rc)?;
    check_err_flag("w6_unit_root_t", &err_buf, s)?;
    let ut_h = unit_pub.download_on(s).map_err(|e| format!("{e:?}"))?;
    let t_unit_root = [words_to_gl3(&ut_h[0..3])?, words_to_gl3(&ut_h[3..6])?];
    absorb_ext(ch, FT_ROOTS, &t_unit_root);
    let zeta0_t = Gl3::challenge(ch, FT_STACK);

    w6_zero(cur_off_p.ptr_mut(), 3, s)?;
    w6_zero(cur_off_q.ptr_mut(), 3, s)?;
    let (t_rag_a, rho_a_t) = w6_prove_ragged_gpu_dev(
        false, zeta0_t,
        an_ad_t.ptr(), unsafe { an_ad_t.ptr().add(6) }, unsafe { an_ad_t.ptr().add(12) },
        &masks.t_rag_a_u, &masks.t_rag_a_m,
        &mut cur_off_p, &mut cur_off_q, outer_dummy.ptr_mut(),
        &mut pub_msg, &mut pub_ch, &mut err_buf, s, ch,
    )?;
    let (t_rag_b, rho_b_t) = w6_prove_ragged_gpu_dev(
        true, rho_a_t,
        t_top_p.ptr(), t_top_q.ptr(), unsafe { an_ad_t.ptr().add(18) },
        &masks.t_rag_b_u, &masks.t_rag_b_m,
        &mut cur_off_p, &mut cur_off_q, outer_dummy.ptr_mut(),
        &mut pub_msg, &mut pub_ch, &mut err_buf, s, ch,
    )?;
    let t_deep = w6_prove_deep_subtree_gpu_generic(
        eng,
        tab_depth,
        tile_depth,
        Some(t_real_top),
        tab_source,
        rho_b_t,
        &mut cur_off_p,
        &mut cur_off_q,
        &masks.t_deep_u,
        &masks.t_deep_m,
        &mut pub_msg,
        &mut pub_ch,
        &mut err_buf,
        ch,
    )?;

    let sec_d2h_1 = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let ak3_peak_bytes = crate::gpu1to1::ak3_mem::peak_bytes();
    Ok(GpuExpLsPairOut {
        proof: ExpLsPairMaskedProof {
            wit: ExpLsWitMaskedProof {
                unit_root: w_unit_root,
                rag_a: w_rag_a,
                rag_b: w_rag_b,
                splits,
                groups,
            },
            tab: ExpLsTabMaskedProof {
                unit_root: t_unit_root,
                rag_a: t_rag_a,
                rag_b: t_rag_b,
                deep: t_deep,
            },
        },
        secret_d2h_delta: sec_d2h_1.saturating_sub(sec_d2h_0) as usize,
        ak3_peak_bytes,
    })
}

#[cfg(feature = "field_k3")]
/// T38-2 / T38-17 / T39b: GPU device twin for one W6 masked X4/X5 LogUp* pair with per-call
/// `tile_depth`, taking host KAT masks (uploads to `GpuExpLsPairMasksDev`, then delegates to
/// [`prove_exp_ls_pair_masked_gpu_dev_with_tile`]).
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_ls_pair_masked_gpu_with_tile<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    plan: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan,
    masks: &GpuExpLsPairMasks,
    nb: usize,
    wit_cols_dev: &[&DevBuf<u64>],
    rhos: &[&[Gl3]],
    beta: &[Gl3],
    y_dev: &DevBuf<u64>,
    gamma_ls: Gl3,
    tile_depth: usize,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    let dev_masks = masks.upload_to_dev(eng.stream())?;
    prove_exp_ls_pair_masked_gpu_dev_with_tile(
        eng, plan, &dev_masks, nb, wit_cols_dev, rhos, beta, y_dev, gamma_ls, tile_depth, ch,
    )
}

#[cfg(feature = "field_k3")]
/// W5 M-L6 / T39b: pure device-resident GPU twin for one W6 masked X4/X5 LogUp* pair with
/// per-call `tile_depth` (`W6_TILE_DEPTH_V6 = 21` at `0xF6`), consuming [`GpuExpLsPairMasksDev`]
/// directly (zero host `Gl3` copies, zero Secret D2H).
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_ls_pair_masked_gpu_dev_with_tile<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    plan: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan,
    masks: &GpuExpLsPairMasksDev,
    nb: usize,
    wit_cols_dev: &[&DevBuf<u64>],
    rhos: &[&[Gl3]],
    beta: &[Gl3],
    y_dev: &DevBuf<u64>,
    gamma_ls: Gl3,
    tile_depth: usize,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    if plan.tab_depth == 0 || y_dev.len() != (1usize << plan.tab_depth) * 3 {
        return Err(format!("w6 gpu: bad tab_depth {} or y_dev len {}", plan.tab_depth, y_dev.len()));
    }
    let wit_depths: Vec<usize> = plan.wit_groups.iter().map(|wg| wg.total_depth).collect();
    let wit_objs: Vec<ExpWitTileSource<'_>> = plan
        .wit_groups
        .iter()
        .map(|wg| ExpWitTileSource { wg, nb, wit_cols_dev, rhos, beta, gamma_ls })
        .collect();
    let wit_refs: Vec<&dyn LeafTileSource> = wit_objs.iter().map(|s| s as &dyn LeafTileSource).collect();
    let tab_src = YTabDirectSource { y_dev, gamma_ls };
    prove_ls_pair_masked_gpu_generic_dev(eng, &wit_depths, plan.tab_depth, masks, &wit_refs, &tab_src, tile_depth, ch)
}

#[cfg(feature = "field_k3")]
/// W5 M-L6 / T38-2 / T38-17: device-resident GPU twin for one W6 masked X4/X5 LogUp* pair at the
/// default `W6_TILE_DEPTH = 15` (`0x04`/`0xF4`/`0xF5` and legacy tests). `0xF6` callers use
/// [`prove_exp_ls_pair_masked_gpu_dev_with_tile`] with [`W6_TILE_DEPTH_V6`].
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_ls_pair_masked_gpu_dev<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    plan: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan,
    masks: &GpuExpLsPairMasksDev,
    nb: usize,
    wit_cols_dev: &[&DevBuf<u64>],
    rhos: &[&[Gl3]],
    beta: &[Gl3],
    y_dev: &DevBuf<u64>,
    gamma_ls: Gl3,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    if plan.tab_depth > W6_TILE_DEPTH {
        return Err(format!("w6 gpu: bad tab_depth {} > W6_TILE_DEPTH {}", plan.tab_depth, W6_TILE_DEPTH));
    }
    prove_exp_ls_pair_masked_gpu_dev_with_tile(
        eng, plan, masks, nb, wit_cols_dev, rhos, beta, y_dev, gamma_ls, W6_TILE_DEPTH, ch,
    )
}

#[cfg(feature = "field_k3")]
/// T38-2 / T38-17: GPU device twin for one W6 masked X4/X5 LogUp* pair (`lo` or `hi`) taking
/// host KAT masks (uploads to `GpuExpLsPairMasksDev` and delegates to
/// [`prove_exp_ls_pair_masked_gpu_dev`]) at default `W6_TILE_DEPTH = 15`.
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_ls_pair_masked_gpu<F: FsChain>(
    eng: &crate::gpu1to1::ak3::Eng,
    plan: &zkml_reduction::fasr_next::exp::ExpLsPairSlotPlan,
    masks: &GpuExpLsPairMasks,
    nb: usize,
    wit_cols_dev: &[&DevBuf<u64>],
    rhos: &[&[Gl3]],
    beta: &[Gl3],
    y_dev: &DevBuf<u64>,
    gamma_ls: Gl3,
    ch: &mut F,
) -> Result<GpuExpLsPairOut, String> {
    if plan.tab_depth > W6_TILE_DEPTH {
        return Err(format!("w6 gpu: bad tab_depth {} > W6_TILE_DEPTH {}", plan.tab_depth, W6_TILE_DEPTH));
    }
    let dev_masks = masks.upload_to_dev(eng.stream())?;
    prove_exp_ls_pair_masked_gpu_dev(eng, plan, &dev_masks, nb, wit_cols_dev, rhos, beta, y_dev, gamma_ls, ch)
}

/// Pack `n` secret `GF(p^3)` scalars already on GPU (`3 * n` canonical u64 words) into aligned
/// 4-cell `[c0, c1, c2, 0]` `R-S` home groups in `dst_ptr` (`4 * n` u64 words) using existing
/// `zkml_1to1_rtie_pack_oend_homes` in `<= 160`-scalar chunks (zero Secret D2H, 0 new `.cu`).
pub(crate) fn pack_rs_homes_dev_to_dev(
    scalars_dev_ptr: *const u64,
    dst_ptr: *mut u64,
    n_scalars: usize,
    s: Stream,
) -> Result<(), String> {
    if n_scalars == 0 {
        return Ok(());
    }
    let mut err_buf =
        DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| format!("pack_rs err alloc: {e:?}"))?;
    let mut done = 0usize;
    while done < n_scalars {
        let chunk = (n_scalars - done).min(160);
        let rc = unsafe {
            zkml_1to1_rtie_pack_oend_homes(
                scalars_dev_ptr.add(done * 3),
                dst_ptr.add(done * 4),
                err_buf.ptr_mut() as *mut u32,
                chunk as u32,
                s.raw(),
            )
        };
        check_rc("pack_rs_homes_dev_to_dev", rc)?;
        done += chunk;
    }
    check_err_flag("pack_rs_homes_dev_to_dev", &err_buf, s)
}
