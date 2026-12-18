use super::{Refused, V4Verifier};
use crate::skel::mask_slot::{OendOwner, OEND_C1B_UNIFIED};

/// Look up an owner band by name in [`OEND_C1B_UNIFIED`].
pub fn owner_of(name: &str) -> Option<&'static OendOwner> {
    OEND_C1B_UNIFIED.iter().find(|o| o.name == name)
}

/// Dispatch every registered C1b `O_end` lane binder in [`OEND_C1B_UNIFIED`] order, then the
/// Den hook, and return the total linear claims added to `Lambda`.
pub fn bind_all(v: &mut V4Verifier) -> Result<usize, Refused> {
    let mut n = 0usize;
    for owner in &OEND_C1B_UNIFIED {
        n += match owner.name {
            "x0" => super::classa_p7_c1b::bind_oend(v, owner)?,
            "rsl_u" => super::rsl_c1b::bind_oend(v, owner)?,
            "class_c" => super::classc_c1b::bind_oend(v, owner)?,
            "rtie" | "rtie_blind" => super::rtie_c1b::bind_oend(v, owner)?,
            "head_live" => super::head_p312_c1b::bind_oend(v, owner)?,
            "n3" => super::n3_oend_c1b::bind_oend(v, owner)?,
            "unembed" => super::head_p4_c1b::bind_oend(v, owner)?,
            "splits" => super::msc_ds::s4_oend_bind(v.st.sb14().get(8).copied().unwrap_or(0))?,
            _ => 0,
        };
    }
    n += super::rtie_c1b::head_ft::bind_oend(v)?;
    n += super::head_argmax_lc::bind_oend(v)?;
    n += super::den_p10_c1b::bind_den(v)?;
    Ok(n)
}
