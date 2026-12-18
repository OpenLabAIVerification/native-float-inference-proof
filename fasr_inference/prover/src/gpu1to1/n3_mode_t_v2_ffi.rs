use std::ffi::c_void;

use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Exact `2^-14 mod p` for computing `r = u * 2^-14 mod p`.
pub const INV_2_14: u64 = 0xFFFB_FFFF_0004_0001;
/// Default canonical `DeviceResident<B>` integer recovery factor `2^21 mod p`.
pub const P2_SCALE_21: u64 = 1u64 << 21;

/// Mode T v2 kernel error bit positions in `err_flag`.
pub const N3V2_ERR_NON_CANON: u32 = 1 << 0;
pub const N3V2_ERR_BIG: u32 = 1 << 1;
pub const N3V2_ERR_SCARRY: u32 = 1 << 2;
pub const N3V2_ERR_U_OVF: u32 = 1 << 3;
pub const N3V2_ERR_CONV_OVF: u32 = 1 << 4;
pub const N3V2_ERR_BRW_UDF: u32 = 1 << 5;

pub const N3V2_O1_COLS: usize = 107;
pub const N3V2_X0_COLS: usize = 102;
pub const N3V2_UB_ATOMS: usize = 108;
pub const N3V2_UB_EQS: usize = 110;

const N3V2_TPB: u64 = 256;
const N3V2_UB_TPB: u32 = 128;
const N3V2_X0_ROUND_MAX_BLOCKS: u64 = 512;
const N3V2_UB_ROUND_MAX_BLOCKS: u32 = 128;

pub fn ut_x0_col_round_blocks(rows: u32, cur_cols: u32) -> u32 {
    let total_pairs = u64::from(rows) * u64::from(cur_cols >> 1);
    let blocks = total_pairs.div_ceil(N3V2_TPB).clamp(1, N3V2_X0_ROUND_MAX_BLOCKS);
    blocks as u32
}

pub fn ub_round_blocks(cur_len: u32) -> u32 {
    let pairs = cur_len >> 1;
    pairs.div_ceil(N3V2_UB_TPB).clamp(1, N3V2_UB_ROUND_MAX_BLOCKS)
}

unsafe extern "C" {
    pub fn zkml_1to1_rtie_build_leaves_v2(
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
        raw_limb: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_bf16_sq_reduce(
        codes: *const u16,
        s_digs_out: *mut u64,
        s_carries_out: *mut u64,
        err_flag: *mut u32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_field_sq_reduce(
        vals: *const u64,
        s_digs_out: *mut u64,
        s_carries_out: *mut u64,
        err_flag: *mut u32,
        p2_scale: u64,
        rows: u32,
        cols: u32,
        max_abs_bits: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_row_witness(
        s_digs_in: *const u64,
        s_carries_in: *const u64,
        cols_out: *mut u64,
        u_out: *mut u64,
        lo_out: *mut u64,
        hi_out: *mut u64,
        r_out: *mut u64,
        err_flag: *mut u32,
        rows: u32,
        is_x0: u32,
        inv_2_14: u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ut_bf16_contract(
        codes: *const u16,
        eq_e3: *const u64,
        lam5_e3: *const u64,
        out_e3: *mut u64,
        err_flag: *mut u32,
        nd: u32,
        ns: u32,
        phase: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ut_x0_col_round(
        x0_cur: *const u64,
        eq_tau_e3: *const u64,
        partials_e3: *mut u64,
        err_flag: *mut u32,
        p2_scale: u64,
        rows: u32,
        cur_cols: u32,
        is_base_u64: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ut_x0_col_fold(
        x0_cur: *const u64,
        x0_next: *mut u64,
        p2_scale: u64,
        r0: u64,
        r1: u64,
        r2: u64,
        rows: u32,
        cur_cols: u32,
        is_base_u64: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ub_init_e3(
        u_col: *const u64,
        cols_in: *const u64,
        eq_zeta_msb: *const u64,
        tabs_e3: *mut u64,
        eq_lsb_e3: *mut u64,
        ns: u32,
        is_x0: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ub_round(
        tabs_e3: *const u64,
        eq_e3: *const u64,
        m_cols_e3: *const u64,
        delta_e3: *const u64,
        partials_e3: *mut u64,
        cur_len: u32,
        round_j: u32,
        deg: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_ub_fold(
        tabs_in: *const u64,
        eq_in: *const u64,
        m_cols_e3: *const u64,
        tabs_out: *mut u64,
        eq_out: *mut u64,
        r0: u64,
        r1: u64,
        r2: u64,
        cur_len: u32,
        round_j: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_reduce_partials(
        partials_e3: *const u64,
        out_e3: *mut u64,
        n_blocks: u32,
        n_pts: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn zkml_1to1_n3v2_pack_x0_rtie_wit(
        cols_102_dev: *const u64,
        wit17_out: *mut u64,
        wit20_out: *mut u64,
        ns: u32,
        stream: *mut c_void,
    ) -> i32;
}

fn check_rc(op: &str, rc: i32) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("n3_mode_t_v2_ffi::{op}: cuda rc={rc}"))
    }
}

fn check_canon_e3(v: [u64; 3], what: &str) -> Result<(), String> {
    if v[0] < GL_P && v[1] < GL_P && v[2] < GL_P {
        Ok(())
    } else {
        Err(format!("n3_mode_t_v2_ffi: non-canonical {what}"))
    }
}

/// Download the 4-byte public `err_flag` word (`Class::Work` only).
pub fn read_err_flag(err_flag: &DevBuf<u32>, stream: Stream) -> Result<u32, String> {
    if err_flag.class() != Class::Work || err_flag.is_empty() {
        return Err("n3_mode_t_v2_ffi::read_err_flag: requires non-empty Class::Work buffer".into());
    }
    let words = err_flag
        .download_slice_on(0, 1, stream)
        .map_err(|e| format!("n3_mode_t_v2_ffi::read_err_flag: {e:?}"))?;
    Ok(words[0])
}

/// Launch `k_n3v2_bf16_sq_reduce` over a row-major device pointer to `rows * cols` `u16` BF16 codes.
///
/// # Safety
/// `codes_ptr` must point to at least `rows * cols` readable device `u16` codes valid on `stream`.
pub unsafe fn bf16_sq_reduce_ptr(
    codes_ptr: *const u16,
    s_digs_out: &mut DevBuf<u64>,
    s_carries_out: Option<&mut DevBuf<u64>>,
    err_flag: &mut DevBuf<u32>,
    rows: u32,
    cols: u32,
    stream: Stream,
) -> Result<(), String> {
    let r = rows as usize;
    if codes_ptr.is_null() || rows == 0 || cols == 0 {
        return Err("n3_mode_t_v2_ffi::bf16_sq_reduce: bad shape".into());
    }
    if s_digs_out.len() < 5 * r || err_flag.is_empty() {
        return Err("n3_mode_t_v2_ffi::bf16_sq_reduce: output buffer too short".into());
    }
    let carries_ptr = match s_carries_out {
        Some(c) => {
            if c.len() < 4 * r {
                return Err("n3_mode_t_v2_ffi::bf16_sq_reduce: s_carries_out too short".into());
            }
            c.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        zkml_1to1_n3v2_bf16_sq_reduce(
            codes_ptr,
            s_digs_out.ptr_mut(),
            carries_ptr,
            err_flag.ptr_mut() as *mut u32,
            rows,
            cols,
            stream.raw(),
        )
    };
    check_rc("bf16_sq_reduce", rc)
}

/// Launch `k_n3v2_field_sq_reduce` over canonical row-major field activations `vals[rows * cols]`.
#[allow(clippy::too_many_arguments)]
pub fn field_sq_reduce(
    vals: &DevBuf<u64>,
    s_digs_out: &mut DevBuf<u64>,
    s_carries_out: Option<&mut DevBuf<u64>>,
    err_flag: &mut DevBuf<u32>,
    p2_scale: u64,
    rows: u32,
    cols: u32,
    max_abs_bits: u32,
    stream: Stream,
) -> Result<(), String> {
    let r = rows as usize;
    let c = cols as usize;
    if rows == 0 || cols == 0 || max_abs_bits == 0 || max_abs_bits > 35 || p2_scale >= GL_P {
        return Err("n3_mode_t_v2_ffi::field_sq_reduce: bad params".into());
    }
    if vals.len() < r.saturating_mul(c) || s_digs_out.len() < 5 * r || err_flag.is_empty() {
        return Err("n3_mode_t_v2_ffi::field_sq_reduce: buffer too short".into());
    }
    let carries_ptr = match s_carries_out {
        Some(buf) => {
            if buf.len() < 4 * r {
                return Err("n3_mode_t_v2_ffi::field_sq_reduce: s_carries_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        zkml_1to1_n3v2_field_sq_reduce(
            vals.ptr(),
            s_digs_out.ptr_mut(),
            carries_ptr,
            err_flag.ptr_mut() as *mut u32,
            p2_scale,
            rows,
            cols,
            max_abs_bits,
            stream.raw(),
        )
    };
    check_rc("field_sq_reduce", rc)
}

/// Launch `k_n3v2_row_witness` to compute exact 34-bit unshifted `u`, `lo`, `hi`, `r`,
/// and (when `cols_out` is `Some`) all `107` layer columns or `102` `x0` columns on device.
#[allow(clippy::too_many_arguments)]
pub fn row_witness(
    s_digs_in: &DevBuf<u64>,
    s_carries_in: Option<&DevBuf<u64>>,
    cols_out: Option<&mut DevBuf<u64>>,
    u_out: Option<&mut DevBuf<u64>>,
    lo_out: Option<&mut DevBuf<u64>>,
    hi_out: Option<&mut DevBuf<u64>>,
    r_out: Option<&mut DevBuf<u64>>,
    err_flag: &mut DevBuf<u32>,
    rows: u32,
    is_x0: bool,
    inv_2_14: u64,
    stream: Stream,
) -> Result<(), String> {
    let r = rows as usize;
    if rows == 0 || inv_2_14 >= GL_P || s_digs_in.len() < 5 * r || err_flag.is_empty() {
        return Err("n3_mode_t_v2_ffi::row_witness: bad shape or params".into());
    }
    let carries_ptr = match s_carries_in {
        Some(buf) => {
            if buf.len() < 4 * r {
                return Err("n3_mode_t_v2_ffi::row_witness: s_carries_in too short".into());
            }
            buf.ptr()
        }
        None => std::ptr::null(),
    };
    let want_cols = if is_x0 { N3V2_X0_COLS } else { N3V2_O1_COLS };
    let cols_ptr = match cols_out {
        Some(buf) => {
            if !is_x0 && carries_ptr.is_null() {
                return Err("n3_mode_t_v2_ffi::row_witness: is_x0=false requires s_carries_in".into());
            }
            if buf.len() < want_cols * r {
                return Err("n3_mode_t_v2_ffi::row_witness: cols_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let u_ptr = match u_out {
        Some(buf) => {
            if buf.len() < r {
                return Err("n3_mode_t_v2_ffi::row_witness: u_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let lo_ptr = match lo_out {
        Some(buf) => {
            if buf.len() < r {
                return Err("n3_mode_t_v2_ffi::row_witness: lo_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let hi_ptr = match hi_out {
        Some(buf) => {
            if buf.len() < r {
                return Err("n3_mode_t_v2_ffi::row_witness: hi_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let r_ptr = match r_out {
        Some(buf) => {
            if buf.len() < r {
                return Err("n3_mode_t_v2_ffi::row_witness: r_out too short".into());
            }
            buf.ptr_mut()
        }
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        zkml_1to1_n3v2_row_witness(
            s_digs_in.ptr(),
            carries_ptr,
            cols_ptr,
            u_ptr,
            lo_ptr,
            hi_ptr,
            r_ptr,
            err_flag.ptr_mut() as *mut u32,
            rows,
            u32::from(is_x0),
            inv_2_14,
            stream.raw(),
        )
    };
    check_rc("row_witness", rc)
}

/// Launch `k_n3v2_ut_bf16_contract` for Phase 0 (`M_lsb`) or Phase 1 (`G_row_lsb`).
///
/// # Safety
/// `codes_ptr` must point to at least `(1 << (nd + ns))` readable device `u16` BF16 codes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ut_bf16_contract_ptr(
    codes_ptr: *const u16,
    eq_e3: &DevBuf<u64>,
    lam5_e3: &DevBuf<u64>,
    out_e3: &mut DevBuf<u64>,
    err_flag: &mut DevBuf<u32>,
    nd: u32,
    ns: u32,
    phase: u32,
    stream: Stream,
) -> Result<(), String> {
    if codes_ptr.is_null() || nd == 0 || nd > 16 || ns == 0 || ns > 24 || phase > 1 {
        return Err("n3_mode_t_v2_ffi::ut_bf16_contract: bad params".into());
    }
    let eq_len = if phase == 0 { 1usize << ns } else { 1usize << nd };
    let out_len = if phase == 0 { 1usize << nd } else { 1usize << ns };
    if eq_e3.len() < 3 * eq_len
        || lam5_e3.len() < 15
        || out_e3.len() < 3 * out_len
        || err_flag.is_empty()
    {
        return Err("n3_mode_t_v2_ffi::ut_bf16_contract: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_ut_bf16_contract(
            codes_ptr,
            eq_e3.ptr(),
            lam5_e3.ptr(),
            out_e3.ptr_mut(),
            err_flag.ptr_mut() as *mut u32,
            nd,
            ns,
            phase,
            stream.raw(),
        )
    };
    check_rc("ut_bf16_contract", rc)
}

/// Launch `k_n3v2_ut_x0_col_round` for one `U_T_x0` Phase 1 quadratic column round.
#[allow(clippy::too_many_arguments)]
pub fn ut_x0_col_round(
    x0_cur: &DevBuf<u64>,
    eq_tau_e3: &DevBuf<u64>,
    partials_e3: &mut DevBuf<u64>,
    err_flag: &mut DevBuf<u32>,
    p2_scale: u64,
    rows: u32,
    cur_cols: u32,
    is_base_u64: bool,
    stream: Stream,
) -> Result<u32, String> {
    if rows == 0 || cur_cols < 2 || !cur_cols.is_power_of_two() || p2_scale >= GL_P {
        return Err("n3_mode_t_v2_ffi::ut_x0_col_round: bad params".into());
    }
    let elems = (rows as usize).saturating_mul(cur_cols as usize);
    let need_x0 = if is_base_u64 { elems } else { 3 * elems };
    let blocks = ut_x0_col_round_blocks(rows, cur_cols);
    if x0_cur.len() < need_x0
        || eq_tau_e3.len() < 3 * rows as usize
        || partials_e3.len() < 9 * blocks as usize
        || err_flag.is_empty()
    {
        return Err("n3_mode_t_v2_ffi::ut_x0_col_round: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_ut_x0_col_round(
            x0_cur.ptr(),
            eq_tau_e3.ptr(),
            partials_e3.ptr_mut(),
            err_flag.ptr_mut() as *mut u32,
            p2_scale,
            rows,
            cur_cols,
            u32::from(is_base_u64),
            stream.raw(),
        )
    };
    check_rc("ut_x0_col_round", rc)?;
    Ok(blocks)
}

#[allow(clippy::too_many_arguments)]
pub fn ut_x0_col_fold(
    x0_cur: &DevBuf<u64>,
    x0_next: &mut DevBuf<u64>,
    p2_scale: u64,
    r: [u64; 3],
    rows: u32,
    cur_cols: u32,
    is_base_u64: bool,
    bitrev_rows: bool,
    stream: Stream,
) -> Result<(), String> {
    check_canon_e3(r, "r")?;
    if rows == 0 || cur_cols < 2 || !cur_cols.is_power_of_two() || p2_scale >= GL_P {
        return Err("n3_mode_t_v2_ffi::ut_x0_col_fold: bad params".into());
    }
    if bitrev_rows && (cur_cols != 2 || !rows.is_power_of_two()) {
        return Err("n3_mode_t_v2_ffi::ut_x0_col_fold: bitrev_rows requires cur_cols==2 and pow2 rows".into());
    }
    let elems = (rows as usize).saturating_mul(cur_cols as usize);
    let need_in = if is_base_u64 { elems } else { 3 * elems };
    let need_out = 3 * (elems / 2);
    if x0_cur.len() < need_in || x0_next.len() < need_out {
        return Err("n3_mode_t_v2_ffi::ut_x0_col_fold: buffer too short".into());
    }
    let mode = u32::from(is_base_u64) | (u32::from(bitrev_rows) << 1);
    let rc = unsafe {
        zkml_1to1_n3v2_ut_x0_col_fold(
            x0_cur.ptr(),
            x0_next.ptr_mut(),
            p2_scale,
            r[0],
            r[1],
            r[2],
            rows,
            cur_cols,
            mode,
            stream.raw(),
        )
    };
    check_rc("ut_x0_col_fold", rc)
}

/// Launch `k_n3v2_ub_init_e3` lifting `u_col`, `cols_in`, and `eq_zeta_msb` into bit-reversed `ext3`.
#[allow(clippy::too_many_arguments)]
pub fn ub_init_e3(
    u_col: &DevBuf<u64>,
    cols_in: &DevBuf<u64>,
    eq_zeta_msb: &DevBuf<u64>,
    tabs_e3: &mut DevBuf<u64>,
    eq_lsb_e3: &mut DevBuf<u64>,
    ns: u32,
    is_x0: bool,
    stream: Stream,
) -> Result<(), String> {
    if ns == 0 || ns > 24 {
        return Err("n3_mode_t_v2_ffi::ub_init_e3: bad ns".into());
    }
    let rows = 1usize << ns;
    let in_cols = if is_x0 { N3V2_X0_COLS } else { N3V2_O1_COLS };
    if u_col.len() < rows
        || cols_in.len() < in_cols * rows
        || eq_zeta_msb.len() < 3 * rows
        || tabs_e3.len() < 3 * N3V2_UB_ATOMS * rows
        || eq_lsb_e3.len() < 3 * rows
    {
        return Err("n3_mode_t_v2_ffi::ub_init_e3: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_ub_init_e3(
            u_col.ptr(),
            cols_in.ptr(),
            eq_zeta_msb.ptr(),
            tabs_e3.ptr_mut(),
            eq_lsb_e3.ptr_mut(),
            ns,
            u32::from(is_x0),
            stream.raw(),
        )
    };
    check_rc("ub_init_e3", rc)
}

/// Launch `k_n3v2_ub_round` for one chromatic `U_B` v2 / `U_B_x0` round, returning `n_blocks`.
#[allow(clippy::too_many_arguments)]
pub fn ub_round(
    tabs_e3: &DevBuf<u64>,
    eq_e3: &DevBuf<u64>,
    m_cols_e3: &DevBuf<u64>,
    delta_e3: &DevBuf<u64>,
    partials_e3: &mut DevBuf<u64>,
    cur_len: u32,
    round_j: u32,
    deg: u32,
    stream: Stream,
) -> Result<u32, String> {
    if cur_len < 2 || !cur_len.is_power_of_two() || deg == 0 || deg > 5 {
        return Err("n3_mode_t_v2_ffi::ub_round: bad params".into());
    }
    let blocks = ub_round_blocks(cur_len);
    let len = cur_len as usize;
    if tabs_e3.len() < 3 * N3V2_UB_ATOMS * len
        || eq_e3.len() < 3 * len
        || m_cols_e3.len() < 3 * N3V2_UB_ATOMS
        || delta_e3.len() < 3 * N3V2_UB_EQS
        || partials_e3.len() < 3 * (deg as usize + 1) * blocks as usize
    {
        return Err("n3_mode_t_v2_ffi::ub_round: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_ub_round(
            tabs_e3.ptr(),
            eq_e3.ptr(),
            m_cols_e3.ptr(),
            delta_e3.ptr(),
            partials_e3.ptr_mut(),
            cur_len,
            round_j,
            deg,
            stream.raw(),
        )
    };
    check_rc("ub_round", rc)?;
    Ok(blocks)
}

/// Launch `k_n3v2_ub_fold` folding `tabs_in`/`eq_in` by public challenge `r` and shifting
/// every atom with `UB_V2_COLORS[a] == round_j` by `+ kappa(r) * m_cols[a]`.
#[allow(clippy::too_many_arguments)]
pub fn ub_fold(
    tabs_in: &DevBuf<u64>,
    eq_in: &DevBuf<u64>,
    m_cols_e3: &DevBuf<u64>,
    tabs_out: &mut DevBuf<u64>,
    eq_out: &mut DevBuf<u64>,
    r: [u64; 3],
    cur_len: u32,
    round_j: u32,
    stream: Stream,
) -> Result<(), String> {
    check_canon_e3(r, "r")?;
    if cur_len < 2 || !cur_len.is_power_of_two() {
        return Err("n3_mode_t_v2_ffi::ub_fold: bad cur_len".into());
    }
    let len = cur_len as usize;
    let next = len / 2;
    if tabs_in.len() < 3 * N3V2_UB_ATOMS * len
        || eq_in.len() < 3 * len
        || m_cols_e3.len() < 3 * N3V2_UB_ATOMS
        || tabs_out.len() < 3 * N3V2_UB_ATOMS * next
        || eq_out.len() < 3 * next
    {
        return Err("n3_mode_t_v2_ffi::ub_fold: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_ub_fold(
            tabs_in.ptr(),
            eq_in.ptr(),
            m_cols_e3.ptr(),
            tabs_out.ptr_mut(),
            eq_out.ptr_mut(),
            r[0],
            r[1],
            r[2],
            cur_len,
            round_j,
            stream.raw(),
        )
    };
    check_rc("ub_fold", rc)
}

/// Launch `k_n3v2_reduce_partials` reducing `[n_pts][n_blocks]` partials into `[n_pts]`.
pub fn reduce_partials(
    partials_e3: &DevBuf<u64>,
    out_e3: &mut DevBuf<u64>,
    n_blocks: u32,
    n_pts: u32,
    stream: Stream,
) -> Result<(), String> {
    if n_blocks == 0 || n_pts == 0 || n_pts > 8 {
        return Err("n3_mode_t_v2_ffi::reduce_partials: bad params".into());
    }
    if partials_e3.len() < 3 * n_blocks as usize * n_pts as usize
        || out_e3.len() < 3 * n_pts as usize
    {
        return Err("n3_mode_t_v2_ffi::reduce_partials: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_reduce_partials(
            partials_e3.ptr(),
            out_e3.ptr_mut(),
            n_blocks,
            n_pts,
            stream.raw(),
        )
    };
    check_rc("reduce_partials", rc)
}

/// Launch `k_n3v2_pack_x0_rtie_wit` packing `cols_102_dev` into Inst 0 (`64 * 2^ns`) and
/// Inst 1 (`32 * 2^ns`) RTIE witness vectors strictly in device memory.
pub fn pack_x0_rtie_wit(
    cols_102_dev: &DevBuf<u64>,
    wit17_out: &mut DevBuf<u64>,
    wit20_out: &mut DevBuf<u64>,
    ns: u32,
    stream: Stream,
) -> Result<(), String> {
    if ns == 0 || ns > 24 {
        return Err("n3_mode_t_v2_ffi::pack_x0_rtie_wit: bad ns".into());
    }
    let rows = 1usize << ns;
    if cols_102_dev.len() < N3V2_X0_COLS * rows
        || wit17_out.len() < 64 * rows
        || wit20_out.len() < 32 * rows
    {
        return Err("n3_mode_t_v2_ffi::pack_x0_rtie_wit: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_n3v2_pack_x0_rtie_wit(
            cols_102_dev.ptr(),
            wit17_out.ptr_mut(),
            wit20_out.ptr_mut(),
            ns,
            stream.raw(),
        )
    };
    check_rc("pack_x0_rtie_wit", rc)
}

/// Launch `zkml_1to1_rtie_build_leaves_v2` supporting both `0xF6` odd-scale (`raw_limb = false`)
/// and `0xF7` raw-limb (`raw_limb = true`) RTIE leaf construction.
#[allow(clippy::too_many_arguments)]
pub fn rtie_build_leaves_v2(
    col_in: &DevBuf<u64>,
    p_dst: &mut DevBuf<u64>,
    q_dst: &mut DevBuf<u64>,
    err_flag: &mut DevBuf<u32>,
    alpha: [u64; 3],
    n_real: u32,
    is_tab: bool,
    max_mag_bits: u32,
    raw_limb: bool,
    stream: Stream,
) -> Result<(), String> {
    check_canon_e3(alpha, "alpha")?;
    let nr = n_real as usize;
    if n_real == 0 || max_mag_bits == 0 || max_mag_bits >= 63 {
        return Err("n3_mode_t_v2_ffi::rtie_build_leaves_v2: bad params".into());
    }
    if col_in.len() < nr || p_dst.len() < 6 * nr || q_dst.len() < 6 * nr || err_flag.is_empty() {
        return Err("n3_mode_t_v2_ffi::rtie_build_leaves_v2: buffer too short".into());
    }
    let rc = unsafe {
        zkml_1to1_rtie_build_leaves_v2(
            col_in.ptr(),
            p_dst.ptr_mut(),
            q_dst.ptr_mut(),
            err_flag.ptr_mut() as *mut u32,
            alpha[0],
            alpha[1],
            alpha[2],
            n_real,
            u32::from(is_tab),
            max_mag_bits,
            u32::from(raw_limb),
            stream.raw(),
        )
    };
    check_rc("rtie_build_leaves_v2", rc)
}
