//! FT child scalars on the device (d0 D6 `fasr.zf.ftsc.v1`, D17 R-F), written into the layer slot
//! by kernel from the seed (FB-O1 (1): never from the transcript). Child module of `c2p_gpu`: it
//! reaches the private seed and slot handles. The words never reach the host.

use super::{rc, GpuError, GpuSeed, MaskSlot};
use std::ffi::c_void;

unsafe extern "C" {
    fn c2p_gpu_slot_ftsc_scatter(
        seed: *const c_void,
        slot: *mut c_void,
        space: u32,
        f: u32,
        frame: u32,
        n_lev: u32,
        n_rag: u32,
    ) -> i32;
}

/// Most levels one stack may write (R-F spans 2048 groups of 16 cells).
pub const FTSC_MAX_LEVELS: u32 = 2048;

impl GpuSeed {
    /// Write the child scalars of FT stack `f` (`n_lev` levels, the first `n_rag` ragged with 3
    /// children) into the slot: group (v, h) of 3 cells at `frame + 16 v + 4 h`, label
    /// `(space, f, 3 (4 v + h) + t)`; `frame` is the R-F start plus `16 V_f`. Cell 3 of each group
    /// and the 4th child of a ragged level stay as they are (zero). Refused by name: `n_rag` over
    /// `n_lev`, over 2048 levels, a frame past the slot.
    pub fn ftsc_scatter(
        &self,
        slot: &MaskSlot,
        space: u32,
        f: u32,
        frame: u32,
        n_lev: u32,
        n_rag: u32,
    ) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_slot_ftsc_scatter(self.0, slot.0, space, f, frame, n_lev, n_rag) })
    }
}
