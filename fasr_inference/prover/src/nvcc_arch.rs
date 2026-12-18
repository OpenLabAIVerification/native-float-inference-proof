pub fn arch_flags(spec: &str) -> Vec<String> {
    let spec = spec.trim();
    if let Some(cc) = spec.strip_prefix("sm_") {
        if is_capability(cc) {
            // SASS for the exact card, and PTX so a newer one still works.
            return vec![
                format!("-gencode=arch=compute_{cc},code=sm_{cc}"),
                format!("-gencode=arch=compute_{cc},code=compute_{cc}"),
            ];
        }
    }
    if let Some(cc) = spec.strip_prefix("compute_") {
        if is_capability(cc) {
            return vec![format!("-gencode=arch=compute_{cc},code=compute_{cc}")];
        }
    }
    vec![format!("-arch={spec}")]
}

pub fn carries_ptx(flags: &[String]) -> bool {
    flags.iter().any(|f| {
        ptx_target(f).is_some_and(|cc| cc.chars().all(|c| c.is_ascii_digit()))
    }) || flags.iter().any(|f| f.contains("all-major") || f.contains("-arch=all"))
}

/// The virtual capability a `code=compute_XX` gencode embeds PTX for, if any.
fn ptx_target(flag: &str) -> Option<String> {
    let rest = flag.split("code=compute_").nth(1)?;
    let cc: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
    (!cc.is_empty()).then_some(cc)
}

/// A compute capability is digits, optionally with a trailing letter suffix
/// (`90a`, `103a`). Anything else is not ours to rewrite.
fn is_capability(s: &str) -> bool {
    !s.is_empty()
        && s.chars().next().is_some_and(|c| c.is_ascii_digit())
        && s.chars().all(|c| c.is_ascii_alphanumeric())
}

/// The numeric part of a capability spec (`sm_103a` -> 103, `compute_90` -> 90).
/// `None` for a spelling this module does not parse: `all-major`, `native`, a
/// passthrough.
pub fn capability_number(spec: &str) -> Option<u32> {
    let s = spec.trim();
    let cc = s.strip_prefix("sm_").or_else(|| s.strip_prefix("compute_")).unwrap_or(s);
    if !is_capability(cc) {
        return None;
    }
    let digits: String = cc.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub fn arch_serves_device(built: &str, device: u32) -> ArchVerdict {
    let flags = arch_flags(built);
    let exact = capability_number(built) == Some(device);
    let ptx = carries_ptx(&flags);
    match (exact, ptx) {
        (true, _) => ArchVerdict::ExactSass,
        // `all-major` / `-arch=all*` cover every real arch the toolkit knows AND
        // carry PTX for the newest, so a newer card JITs.
        (false, true) if capability_number(built).is_none() => ArchVerdict::PtxJit,
        // `sm_XX` for an XX below the device: the SASS image is wrong but the
        // `compute_XX` PTX JITs forward.
        (false, true) if capability_number(built).is_some_and(|b| b <= device) => ArchVerdict::PtxJit,
        // PTX built for a capability ABOVE the device does not JIT backwards.
        (false, true) => ArchVerdict::NoImage,
        (false, false) => ArchVerdict::NoImage,
    }
}

/// The answer [`arch_serves_device`] gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArchVerdict {
    /// SASS for exactly this capability is in the binary.
    ExactSass,
    /// No exact SASS, but forward-JITable PTX is: the driver compiles at load.
    PtxJit,

    NoImage,
}

impl ArchVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ArchVerdict::ExactSass => "OK (exact SASS)",
            ArchVerdict::PtxJit => "OK (no exact SASS; the driver JITs the embedded PTX)",
            ArchVerdict::NoImage => {
                "NO KERNEL IMAGE: cudaErrorNoKernelImageForDevice, invalid function or missing symbol"
            }
        }
    }
    pub fn is_fatal(self) -> bool {
        self == ArchVerdict::NoImage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_sm_target_still_carries_ptx() {
        let f = arch_flags("sm_90");
        assert_eq!(
            f,
            vec![
                "-gencode=arch=compute_90,code=sm_90".to_string(),
                "-gencode=arch=compute_90,code=compute_90".to_string(),
            ],
            "asking for one card must still embed PTX for newer ones"
        );
        assert!(carries_ptx(&f));
        assert!(
            !f.iter().any(|x| x == "-arch=sm_90"),
            "the single-arch form is the defect; it must not be emitted"
        );
    }

    #[test]
    fn the_b300_case_is_covered_by_ptx_from_an_older_capability() {
        for spec in ["all-major", "sm_90", "compute_90"] {
            assert!(
                carries_ptx(&arch_flags(spec)),
                "{spec} must carry forward-JITable PTX, or sm_103 gets no kernel image"
            );
        }
    }

    #[test]
    fn the_default_is_portable() {
        assert!(carries_ptx(&arch_flags("all-major")));
    }

    #[test]
    fn native_is_reported_as_carrying_no_ptx() {
        let f = arch_flags("native");
        assert_eq!(f, vec!["-arch=native".to_string()]);
        assert!(!carries_ptx(&f), "native embeds no PTX; the caller must warn");
    }

    #[test]
    fn ptx_only_targets_are_honoured() {
        assert_eq!(
            arch_flags("compute_80"),
            vec!["-gencode=arch=compute_80,code=compute_80".to_string()]
        );
    }

    /// Hopper/Blackwell architecture-specific suffixes must survive intact --
    /// `sm_90a` is a different target from `sm_90` and silently dropping the
    /// letter would build the wrong kernels.
    #[test]
    fn capability_suffixes_survive() {
        assert_eq!(
            arch_flags("sm_90a"),
            vec![
                "-gencode=arch=compute_90a,code=sm_90a".to_string(),
                "-gencode=arch=compute_90a,code=compute_90a".to_string(),
            ]
        );

        assert!(
            !carries_ptx(&arch_flags("sm_103a")),
            "`compute_103a` PTX JITs onto sm_103a and nothing else"
        );
        assert!(
            arch_serves_device("sm_90a", 120).is_fatal(),
            "Conditional PTX for sm_90a is not portable to sm_120"
        );
        // The unsuffixed twin still JITs forward: the fix must not condemn it.
        assert!(!arch_serves_device("sm_90", 120).is_fatal());
    }

    #[test]
    fn unknown_specs_pass_through_without_claiming_ptx() {
        assert_eq!(arch_flags("sm_"), vec!["-arch=sm_".to_string()]);
        assert_eq!(arch_flags("weird"), vec!["-arch=weird".to_string()]);
        assert!(!carries_ptx(&arch_flags("weird")));
    }

    #[test]
    fn whitespace_from_an_env_var_does_not_leak_into_a_flag() {
        assert_eq!(arch_flags("  sm_90  "), arch_flags("sm_90"));
    }

    #[test]
    fn the_b300_mismatch_is_named_as_a_no_kernel_image_and_not_merely_a_difference() {

        let v = arch_serves_device("native", 103);
        assert_eq!(v, ArchVerdict::NoImage);
        assert!(v.is_fatal());
        assert!(v.as_str().contains("cudaErrorNoKernelImageForDevice"));
    }

    /// …and the FIX, likewise asserted: today's `sm_100` carries `compute_100`
    /// PTX, which JITs forward onto sm_103.
    #[test]
    fn a_lower_capability_with_ptx_serves_a_newer_device_by_jit() {
        assert_eq!(arch_serves_device("sm_100", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("sm_90", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("all-major", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("sm_103", 103), ArchVerdict::ExactSass);
        assert_eq!(arch_serves_device("sm_103a", 103), ArchVerdict::ExactSass);
    }

    /// PTX does NOT JIT backwards: a compute_103 image on an sm_90 card is still
    /// no kernel image, and calling that "OK" would be the same defect pointing
    /// the other way.
    #[test]
    fn ptx_from_a_higher_capability_does_not_serve_an_older_device() {
        assert_eq!(arch_serves_device("sm_103", 90), ArchVerdict::NoImage);
        assert_eq!(arch_serves_device("compute_103", 90), ArchVerdict::NoImage);
    }

    #[test]
    fn capability_numbers_parse_every_spelling_this_module_rewrites() {
        assert_eq!(capability_number("sm_90"), Some(90));
        assert_eq!(capability_number("sm_103a"), Some(103));
        assert_eq!(capability_number("compute_80"), Some(80));
        assert_eq!(capability_number("all-major"), None);
        assert_eq!(capability_number("native"), None);
        assert_eq!(capability_number("none"), None);
    }
}
