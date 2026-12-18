use zkml_verifier::profile::{normalised, Profile};

pub const PROFILE_VAR: &str = "ZKML_PRIVACY_PROFILE";

/// Resolved ONCE. See the module docs' rayon paragraph.
static ACTIVE: std::sync::OnceLock<Profile> = std::sync::OnceLock::new();

/// **THE ACTIVE PROFILE**, resolving it from the environment on first call.
///
/// **Panics on an unrecognised value**, the same call every other `S`-class
/// reader in this tree makes: silently reading `ZKML_PRIVACY_PROFILE=privte`
/// as `open` would ship an open-weights proof for a run someone asked to be
/// private, which is the failure this module exists to remove.
pub fn active() -> Profile {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(p) = ProfileOverride::get() {
        return p;
    }
    *ACTIVE.get_or_init(from_env)
}

fn from_env() -> Profile {
    match std::env::var(PROFILE_VAR) {
        Err(_) => Profile::Open,
        Ok(v) if normalised(&v).is_empty() => Profile::Open,
        Ok(v) => Profile::from_name(&v).unwrap_or_else(|| {
            panic!(
                "{PROFILE_VAR}={v:?} is not a known profile (expected one of {}). Refused \
                 rather than defaulted: a typo here would silently ship an OPEN proof for a \
                 run you asked to be private.",
                Profile::ALL.map(Profile::name).join(", ")
            )
        }),
    }
}

pub fn var(name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(name) {
        Ok(v) => Ok(v),
        Err(e) if crate::skel::V3_REVEAL_FLAGS.contains(&name) && crate::skel::private_v4() => Err(e),
        Err(e) => match active().default_for(name) {
            "" => Err(e),
            d => Ok(d.to_string()),
        },
    }
}

/// **WHERE THE ENVIRONMENT DISAGREES WITH THE ACTIVE PROFILE**, one
/// `NAME=value (profile `p` wants X)` string per flag.
///
/// Empty means the effective bundle IS exactly the named profile. `0` and the
/// empty string are one setting ([`normalised`]), so `ZKML_COMMITTED_CAST=0`
/// under `open` is not an override: it is the profile, spelled out.
pub fn overrides() -> Vec<String> {
    let p = active();
    Profile::bundle_vars()
        .filter_map(|n| {
            let got = std::env::var(n).ok()?;
            let want = p.default_for(n);
            (normalised(&got) != normalised(want)).then(|| {
                format!(
                    "{n}={got} (`{}` wants {})",
                    p.name(),
                    if want.is_empty() { "<unset>" } else { want }
                )
            })
        })
        .collect()
}

pub fn print_profile_line() {
    if active() == Profile::PrivatePromptOpen {
        println!(
            "[PARKED] `private-prompt-open` DOES NOT HIDE THE PROMPT. \
             The weights are open and the suffix tie uses the whole input."
        );
    }
    let ov = overrides();
    if ov.is_empty() {
        println!("[PROFILE] {}", active().name());
    } else {
        println!(
            "[PROFILE] {} + overrides: {} — THIS IS NOT A NAMED PROFILE. The bundle was \
             changed by hand, so this run's cost and its privacy are both off the profile's \
             table; quote it as `{} + <the overrides>` and never as `{}`.",
            active().name(),
            ov.join(", "),
            active().name(),
            active().name()
        );
    }
}

/// **THE AUDITOR'S DOOR: TAKE THE PROFILE FROM THE EXPECTATION FILE.**
///
/// Which profile a proof is checked under must not be shell hygiene. The
/// expectation carries it ([`zkml_verifier::expectation::ModelExpectation::
/// profile`]), the auditor obtained that file independently of the prover, and
/// so **the file wins over the shell**: but a shell that DISAGREES is refused
/// by name rather than overruled in silence, because an auditor who believes it
/// is checking a closed-weights proof and is not has been told nothing.
///
/// Must be called before any [`var`] read. `Err` is a configuration error (the
/// caller exits 2), never a verdict about the proof.
pub fn adopt(p: Profile) -> Result<(), String> {

    let downgraded: Vec<String> = Profile::bundle_vars()
        .filter_map(|n| {
            let want = p.default_for(n);
            if want.is_empty() {
                return None;
            }
            let got = std::env::var(n).ok()?;
            (normalised(&got) != normalised(want)).then(|| format!("{n}={got:?} (`{}` wants {want:?})", p.name()))
        })
        .collect();
    if !downgraded.is_empty() {
        return Err(format!(
            "the expectation file was produced under `{}`, and this shell contradicts its \
             bundle: {}. A profile is the whole bundle, not just its name — verifying here \
             would check a DIFFERENT protocol from the one the file asks for, and report it as \
             a verdict about the proof. Unset {} in this shell, or verify with the expectation \
             produced for the bundle you are running.",
            p.name(),
            downgraded.join(", "),
            downgraded
                .iter()
                .map(|d| d.split('=').next().unwrap_or(d))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Ok(v) = std::env::var(PROFILE_VAR) {
        if !normalised(&v).is_empty() && Profile::from_name(&v) != Some(p) {
            return Err(format!(
                "{PROFILE_VAR}={v:?} in this shell, but the expectation file was produced \
                 under `{}`. The file wins — it is the input you obtained independently of \
                 the prover — so a shell that disagrees is a configuration error and not a \
                 verdict: unset {PROFILE_VAR}, or set it to `{}`.",
                p.name(),
                p.name()
            ));
        }
    }
    match ACTIVE.set(p) {
        Ok(()) => Ok(()),
        // Already resolved. Equal is a no-op; unequal means a flag was read
        // before the expectation was, which is a bug in the caller's ordering
        // and not something to paper over.
        Err(_) if ACTIVE.get() == Some(&p) => Ok(()),
        Err(_) => Err(format!(
            "the profile was already resolved to `{}` before the expectation asked for `{}` — \
             a flag was read before the expectation file was. Adopt first.",
            ACTIVE.get().map(|q| q.name()).unwrap_or("?"),
            p.name()
        )),
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static PROFILE_OVERRIDE: std::cell::Cell<Option<Profile>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`active`]. RAII, and thread-local
/// for exactly the reason [`crate::committed_requant::CommittedRequantOverride`]
/// records: the suite runs in parallel and `ACTIVE` is process-global, so a
/// profile set by one test would decide what another test proves.
///
/// It sits IN FRONT of the `OnceLock`, so a test may drive both arms in one
/// process; the six per-flag overrides still sit in front of THIS, which is
/// what lets a test pin one family while the profile supplies the rest.
#[cfg(any(test, feature = "test-support"))]
pub struct ProfileOverride(Option<Profile>);

#[cfg(any(test, feature = "test-support"))]
impl ProfileOverride {
    pub fn on(p: Profile) -> Self {
        ProfileOverride(PROFILE_OVERRIDE.with(|c| c.replace(Some(p))))
    }
    pub(crate) fn get() -> Option<Profile> {
        PROFILE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for ProfileOverride {
    fn drop(&mut self) {
        PROFILE_OVERRIDE.with(|c| c.set(self.0));
    }
}
