//! A2b edge set: the 16-slot cast twin. Classes: params, shapes, exception
//! lists and zero-check lengths, with routing (fp8 f 27-53 land here, fp8 f 18
//! and 26 are the 8-slot guard) and `embed_cases` (re-exported). Value classes,
//! residuals and saturation are `value_cases()`. The bf16 target corner values
//! (k near the FTZ floor, k = 0, a above 2^62, max exponent, fractional) are
//! `bf16_corner` and `bf16_refused` cases.
#![allow(dead_code)]
use super::cast_common;
use super::Route;

pub use super::k6::embed_cases;
pub use super::cast_common::{Kind, ExcPlace, WIT_CHUNK};
pub type Case = cast_common::Case;

/// fp8 `f` not routed to A2b: out of class (f 18, 26; a direct layout).
pub const OUT_FP8_F: [u32; 2] = [18, 26];

pub fn cases() -> Vec<Case> {
    cast_common::cases_for(Route::A2b, &OUT_FP8_F)
}
/// Value classes of `w`, `wide`, residuals and saturation.
pub fn value_cases() -> Vec<cast_common::ValueCase> {
    cast_common::value_cases(Route::A2b)
}
pub fn big_cases() -> Vec<Case> {
    cast_common::big_for(Route::A2b)
}
