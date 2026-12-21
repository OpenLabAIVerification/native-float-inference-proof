/// **WHICH MODULE OF THE STACK THIS RUN IS.**
///
/// The first three are ordered by what is hidden, not by cost: each bundle is a
/// superset of the one above it. [`Profile::PrivatePromptOpen`] breaks that
/// chain BY VALUE (it hides `x0` and not the weights) but not BY NAME: every
/// name it sets is one [`Profile::PrivatePrompt`] sets: and names are all
/// [`Self::bundle_vars`] needs to be the union
/// (`the_bundles_nest_so_the_union_is_the_last_one`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// **OPEN WEIGHTS, PUBLIC PROMPT: the default, and it must pay nothing.**
    ///
    /// The bundle is EMPTY, deliberately and not as a placeholder: every flag
    /// in the table is already off-by-default in the code, so `open` resolves
    /// to the process environment unchanged. That is what makes the gate
    /// `the_open_profile_is_byte_identical_to_a_flag_off_run` a `cmp` of two
    /// `.zkp` files rather than an argument, and why the six
    /// `fs_transcript_fingerprint_golden*` digests cannot move under this
    /// change.
    #[default]
    Open,

    PrivateWeights,

    PrivatePrompt,

    PrivatePromptOpen,
}

impl Profile {
    /// The wire/CLI spelling. Kebab-case because it is typed into a shell and
    /// written into a file, and because `private_weights` and `private-weights`
    /// being two names for one thing is a support question nobody needs.
    pub fn name(self) -> &'static str {
        match self {
            Profile::Open => "open",
            Profile::PrivateWeights => "private-weights",
            Profile::PrivatePrompt => "private-prompt",
            Profile::PrivatePromptOpen => "private-prompt-open",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim() {
            "open" => Some(Profile::Open),
            "private-weights" => Some(Profile::PrivateWeights),
            "private-prompt" => Some(Profile::PrivatePrompt),
            "private-prompt-open" => Some(Profile::PrivatePromptOpen),
            _ => None,
        }
    }

    pub const ALL: [Profile; 4] = [
        Profile::Open,
        Profile::PrivateWeights,
        Profile::PrivatePrompt,
        Profile::PrivatePromptOpen,
    ];

    pub fn defaults(self) -> &'static [(&'static str, &'static str)] {
        match self {
            // EMPTY, and that is the requirement. See [`Profile::Open`].
            Profile::Open => &[],
            Profile::PrivateWeights => &[
                ("ZKML_COMMITTED_CAST", "2"),
                ("ZKML_COMMITTED_WIDE_EXP", "1"),
                ("ZKML_COMMITTED_REQUANT", "1"),
                ("ZKML_COMMITTED_MLP_LOOKUP", "2"),
                ("ZKML_COMMITTED_MLP_H", "1"),
                ("ZKML_COMMITTED_BF16", "1"),
                ("ZKML_CAST_FTREE", "1"),
                ("ZKML_REQUANT_FTREE", "1"),
                ("ZKML_WEXP_FTREE", "1"),
                ("ZKML_WEXP_SHARED_ALPHA", "1"),
                ("ZKML_WEXP_FUSED", "1"),
                ("ZKML_HIDE", "weights,x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
            ],
            Profile::PrivatePrompt => &[
                ("ZKML_COMMITTED_CAST", "2"),
                ("ZKML_COMMITTED_WIDE_EXP", "1"),
                ("ZKML_COMMITTED_REQUANT", "1"),
                ("ZKML_COMMITTED_MLP_LOOKUP", "2"),
                ("ZKML_COMMITTED_MLP_H", "1"),
                ("ZKML_COMMITTED_BF16", "1"),
                ("ZKML_CAST_FTREE", "1"),
                ("ZKML_REQUANT_FTREE", "1"),
                ("ZKML_WEXP_FTREE", "1"),
                ("ZKML_WEXP_SHARED_ALPHA", "1"),
                ("ZKML_WEXP_FUSED", "1"),
                ("ZKML_HIDE", "weights,x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
                ("ZKML_PRIVATE_PROMPT", "1"),
            ],
            // `private-prompt` minus the WEIGHT pad, and nothing else: gated by
            // `private_prompt_open_is_private_prompt_minus_the_weight_pad`. Every
            // committed family is here because with public weights a plaintext
            // activation reveal is a function of the PROMPT alone; see the
            // variant's doc.
            Profile::PrivatePromptOpen => &[
                ("ZKML_COMMITTED_CAST", "2"),
                ("ZKML_COMMITTED_WIDE_EXP", "1"),
                ("ZKML_COMMITTED_REQUANT", "1"),
                ("ZKML_COMMITTED_MLP_LOOKUP", "2"),
                ("ZKML_COMMITTED_MLP_H", "1"),
                ("ZKML_COMMITTED_BF16", "1"),
                ("ZKML_CAST_FTREE", "1"),
                ("ZKML_REQUANT_FTREE", "1"),
                ("ZKML_WEXP_FTREE", "1"),
                ("ZKML_WEXP_SHARED_ALPHA", "1"),
                ("ZKML_WEXP_FUSED", "1"),
                ("ZKML_HIDE", "x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
                ("ZKML_PRIVATE_PROMPT", "1"),
            ],
        }
    }

    /// This profile's value for `name`, or `""` when it does not set it.
    ///
    /// `""` and `"0"` are the same answer everywhere in this tree (`runtime::
    /// flag`, every `*_on()` reader's `"" | "0" => off` arm), which is what
    /// [`normalised`] exists to say once.
    pub fn default_for(self, name: &str) -> &'static str {
        self.defaults().iter().find(|(k, _)| *k == name).map(|(_, v)| *v).unwrap_or("")
    }

    /// **EVERY NAME ANY PROFILE SETS**: the scan list for
    /// `zkml_reduction::privacy_profile::overrides`.
    ///
    /// Read off `PrivatePrompt`'s bundle rather than written out again: the
    /// bundles nest, so that IS the union, and a second list would be the same
    /// value in two places: which is the failure `wire::VERSION_BREAKS`'
    /// doc comment names.
    pub fn bundle_vars() -> impl Iterator<Item = &'static str> {
        Profile::PrivatePrompt.defaults().iter().map(|(k, _)| *k)
    }

    /// **WHICH COMMITMENT CLASSES A PROOF UNDER THIS PROFILE HIDES**, as
    /// `(weights, x0)`: the bundle's `ZKML_HIDE`, parsed the same way
    /// `resident::model::sound::hiding_from_env` parses the environment's.
    ///
    /// This is the ONE consequence of a profile that is visible in the
    /// STATEMENT (`SoundInferenceStatement::hiding`), which is why
    /// [`crate::expectation::ModelExpectation::check`] can refuse a
    /// profile mismatch BY NAME. Everything else a profile decides is proof
    /// SHAPE, and the existing arm screens already refuse that: they just
    /// cannot say the word "profile" while doing it.
    pub fn hiding(self) -> (bool, bool) {
        let v = self.default_for("ZKML_HIDE");
        let has = |t: &str| v.split(',').map(str::trim).any(|x| x == t);
        (has("weights"), has("x0"))
    }

    pub fn hides_activations(self) -> bool {
        self.default_for("ZKML_HIDE").split(',').map(str::trim).any(|x| x == "activations")
    }
}

/// `""` and `"0"` are the same setting: OFF / unset: at every reader in this
/// tree. Comparing raw strings without this would report
/// `ZKML_COMMITTED_CAST=0` under `open` as an OVERRIDE of a profile that does
/// not set it, which is a loud line about nothing.
pub fn normalised(v: &str) -> &str {
    let t = v.trim();
    if t == "0" { "" } else { t }
}
