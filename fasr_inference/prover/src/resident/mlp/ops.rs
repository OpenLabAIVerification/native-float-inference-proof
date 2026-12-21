use crate::goldilocks::Goldilocks;
use ark_ff::PrimeField;

pub fn hadamard_ref(a: &[Goldilocks], b: &[Goldilocks]) -> Vec<Goldilocks> {
    assert_eq!(a.len(), b.len(), "hadamard shape mismatch");
    a.iter().zip(b).map(|(&x, &y)| x * y).collect()
}

pub fn dmul_ref(
    grad_h: &[Goldilocks],
    up: &[Goldilocks],
    silu: &[Goldilocks],
) -> (Vec<Goldilocks>, Vec<Goldilocks>) {
    assert_eq!(grad_h.len(), up.len(), "dmul shape mismatch");
    assert_eq!(grad_h.len(), silu.len(), "dmul shape mismatch");
    let grad_silu = grad_h.iter().zip(up).map(|(&g, &u)| g * u).collect();
    let grad_up = grad_h.iter().zip(silu).map(|(&g, &s)| g * s).collect();
    (grad_silu, grad_up)
}

pub fn gather_ref(table_out: &[Goldilocks], perm: &[usize]) -> Vec<Goldilocks> {
    perm.iter().map(|&p| table_out[p]).collect()
}

/// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]` over Goldilocks, `x` viewed
/// `rows × cols` row-major, `rf` the per-row (host) reciprocal-sqrt scalar. The
/// executable spec of `rmsnorm_kernel`. Bit-identical to
/// `normed[r*dm+c] = x[r*dm+c] * rf` (`stark/mlp/backward_ext.rs`).
pub fn rmsnorm_ref(x: &[Goldilocks], rf: &[Goldilocks], rows: usize, cols: usize) -> Vec<Goldilocks> {
    assert_eq!(x.len(), rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "one rf per row");
    let mut out = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = x[r * cols + c] * rf[r];
        }
    }
    out
}

/// RMSNorm backward VJP over Goldilocks:
///   `dot[r] = Σ_c grad_normed[r,c]·x[r,c]`
///   `cr[r]  = coef[r]·dot[r]`   (`coef[r] = rf[r]³·2^-nm`, host-computed)
///   `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`
/// The executable spec of `drmsnorm_cr_kernel` + `drmsnorm_gx_kernel`.
/// Bit-identical to the CPU drmsnorm loop in `stark/mlp/backward_ext.rs`.
pub fn drmsnorm_ref(
    grad_normed: &[Goldilocks],
    x: &[Goldilocks],
    rf: &[Goldilocks],
    coef: &[Goldilocks],
    rows: usize,
    cols: usize,
) -> Vec<Goldilocks> {
    assert_eq!(grad_normed.len(), rows * cols, "grad_normed shape mismatch");
    assert_eq!(x.len(), rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "one rf per row");
    assert_eq!(coef.len(), rows, "one coef per row");
    let mut grad_x = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let dot: Goldilocks = (0..cols).map(|c| grad_normed[base + c] * x[base + c]).sum();
        let cr = coef[r] * dot;
        for c in 0..cols {
            grad_x[base + c] = rf[r] * grad_normed[base + c] - cr * x[base + c];
        }
    }
    grad_x
}

/// The drmsnorm per-row coefficient `coef[r] = rf[r]³·inv_n` (`inv_n = 2^-nm`) ,
/// the host-side O(seq) scalar the device kernel multiplies the row-dot by. Kept
/// here so the caller and the gate build it identically to the CPU prover
/// (`cr = rf*rf*rf*inv_n*dot`, `stark/mlp/backward_ext.rs`).
pub fn drmsnorm_coef(rf: &[Goldilocks], inv_n: Goldilocks) -> Vec<Goldilocks> {
    rf.iter().map(|&r| r * r * r * inv_n).collect()
}

#[inline]
pub fn canonical(f: Goldilocks) -> u64 {
    f.into_bigint().0[0]
}
