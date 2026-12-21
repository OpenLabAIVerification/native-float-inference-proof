//! A2a edge set: the 8-slot cast twin (H22 `build_witness`, H23 `zc`). Classes:
//! routing, lengths, codes, exception places and zero-check lengths, plus
//! `embed_cases` (re-exported, no local copy). Value classes, residuals and
//! saturation are `value_cases()`. Not yet: the blocked cast.
#![allow(dead_code)]
use super::cast_common;
use super::Route;

pub use super::k6::embed_cases;
pub use super::cast_common::{Kind, ExcPlace, WIT_CHUNK};
pub type Case = cast_common::Case;

/// fp8 `f` not routed to A2a: the 16-slot ones.
pub const OUT_FP8_F: [u32; 5] = [27, 38, 40, 43, 53];

pub fn cases() -> Vec<Case> {
    cast_common::cases_for(Route::A2a, &OUT_FP8_F)
}
/// Value classes of `w`, `wide`, residuals and saturation.
pub fn value_cases() -> Vec<cast_common::ValueCase> {
    cast_common::value_cases(Route::A2a)
}
pub fn big_cases() -> Vec<Case> {
    cast_common::big_for(Route::A2a)
}
