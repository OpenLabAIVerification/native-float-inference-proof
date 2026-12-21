pub mod arena;
pub mod capture;
pub mod refusal;
pub mod scalars;

#[cfg(feature = "cuda_kernels")]
pub mod ffi;
#[cfg(feature = "cuda_kernels")]
pub mod hostref;
#[cfg(feature = "cuda_kernels")]
pub mod silu;
#[cfg(feature = "cuda_kernels")]
pub mod step;
#[cfg(feature = "cuda_kernels")]
pub mod weights;
// Module M (FWD4): MLP half and tail.
#[cfg(feature = "cuda_kernels")]
pub mod cast;
#[cfg(feature = "cuda_kernels")]
pub mod mlp;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_half;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_wire;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_witness;
#[cfg(feature = "cuda_kernels")]
pub mod attn_witness;
#[cfg(feature = "cuda_kernels")]
pub mod tail;
#[cfg(feature = "cuda_kernels")]
pub mod mlpk;
#[cfg(feature = "cuda_kernels")]
pub mod hedge_cf;
#[cfg(feature = "cuda_kernels")]
pub mod red;
#[cfg(feature = "cuda_kernels")]
pub mod attn;

pub use arena::{Alloc, ArenaErr, Elem, Region, Sizer};
#[cfg(feature = "cuda_kernels")]
pub use arena::Arena;
pub use capture::{DevCapture, Field, Fracs, Refused};
pub use refusal::{Fired, RefusalWords, Site};
pub use scalars::{ScalarId, ScalarWords};

/// F0 initial forward (outside PROVE, no capture), F1 the P2 recompute, F2 the
/// P4 recompute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    F0,
    F1,
    F2,
}

/// `ZKML_FWDMOD`: the module replaces the host forward of `faithful_inference.rs`.
pub fn fwdmod_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag("ZKML_FWDMOD"))
}

/// `ZKML_FWDMOD_COMPARE`: gate mode, the module runs beside the host forward and
/// every op output is compared with the host capture.
pub fn compare_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag("ZKML_FWDMOD_COMPARE"))
}

/// The module is open-profile only: lean capture and the SiLU gather branch on
/// values, so a hiding profile refuses it by name.
pub fn fwdmod_allowed(privacy_open: bool) -> Result<(), &'static str> {
    if privacy_open {
        Ok(())
    } else {
        Err("fwdmod: refused under private weights (open profile only)")
    }
}

/// The gate `ForwardRun::new` runs: [`fwdmod_gate_at`] at the adopted statement version.
pub fn fwdmod_gate() -> Result<(), &'static str> {
    fwdmod_gate_at(zkml_reduction::skel::stmt_version())
}

/// [`fwdmod_allowed`] fed by `open_profile_ok_at(stmt)` and `open_only()`.
pub fn fwdmod_gate_at(stmt: u8) -> Result<(), &'static str> {
    fwdmod_allowed(zkml_reduction::skel::open_profile_ok_at(stmt).and_then(|()| crate::v4_route::open_only()).is_ok())
}

/// Free device bytes the guard wants above the arena: ForwardRun::new refuses
/// below `arena + GUARD_BYTES` so the caller falls back to the serial order.
pub const GUARD_BYTES: usize = 2 << 30;

/// Max refusal sites per layer call (one u32 word each).
pub const MAX_SITES: usize = 256;
