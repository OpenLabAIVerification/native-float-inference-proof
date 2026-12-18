//! **THE STATEMENT VERSION KNOBS** (spec v1.3 10.1, 10.10-10.12), read once
//! by the prover (`zkml_prove_to_file`) and by the auditor's producer
//! (`zkml_expect_from_model`) through the same functions.
//!
//! `ZKML_STMT_VERSION` unset, empty or `3`: the v1.3 statement (the default).
//! `2` is refused ("statement version 2 retired for new proofs"). `4`: the
//! v1.4 statement (`SB14`, spec v1.4.1 11.1): the pins are the version-3 pins, the refusals of
//! [`screen_prover_v14`] run first. `ZKML_STMT_MANIFEST` is then the pin
//! file the Instruct export writes (`key=value` lines: `weights_sha256`,
//! `tokenizer_sha256`, `chat_template_sha256`, `date_string`, and the 5 RoPE
//! values, which must equal the checkpoint's). `ZKML_STMT_ROPE_GRID` = `bf16`
//! (default, spec 10.12) or `fp8` picks the grid of the correctly rounded RoPE table.

use crate::goldilocks::Goldilocks as B;
use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
pub use zkml_verifier::statement_v13::{STMT_V13, STMT_V125, StatementBlock13, StatementVersion};
pub use zkml_verifier::statement_v14::{Facts14, SiluArmFacts, STMT_V14};

pub fn record_from_env(rope: &RopeConfig, silu: &[B]) -> StatementVersion {
    use zkml_verifier::statement_v13::FIELD_BUILD;
    if let Some(why) = field_version_refusal(version_from_env(), FIELD_BUILD) {
        refuse(why);
    }
    let ver = version_from_env();
    let n_g = (zkml_verifier::fasr_next::base_version(ver) == STMT_V14)
        .then(|| check_v6_n_g(ver, n_g_from_env()).unwrap_or_else(|e| refuse(&e)));
    StatementVersion {
        stmt_version: ver,
        field_id: zkml_verifier::statement_v13::FIELD_BUILD,
        sb13: block_from_env(rope, silu),
        n_g,
    }
}

/// The auditor-held layer design (`ZKML_AUDIT_DESIGN`): `None` = the port.
/// A new-design layer under the v1.2.5 statement exits 2.
pub fn design_from_env() -> Option<zkml_verifier::statement_v13::LayerDesign> {
    let s = zkml_reduction::skel::audit_design_from_env().unwrap_or_else(|e| refuse(&e));
    let d = s.design();
    // Version 4 fixes the design (0x18) in the statement: unset means it; any
    // other value is refused by name below.
    if zkml_verifier::fasr_next::base_version(version_from_env()) == STMT_V14 && d.is_port() {
        return Some(zkml_verifier::statement_v13::LayerDesign(zkml_verifier::statement_v14::DESIGN_V14));
    }
    if let Err(why) = d.allowed_at(version_from_env()) {
        refuse(why);
    }
    (!d.is_port()).then_some(d)
}

fn refuse(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2)
}

/// The statement version the knobs ask for: unset or 3, or 4; else exits 2.
pub fn version_from_env() -> u8 {
    match version_from_str(std::env::var("ZKML_STMT_VERSION").ok().as_deref()) {
        Ok(v) => v,
        Err(why) => refuse(&why),
    }
}

/// The pure form of [`version_from_env`]: unset or empty is version 3.
pub fn version_from_str(v: Option<&str>) -> Result<u8, String> {
    match v.map(str::trim) {
        None | Some("") | Some("3") => Ok(STMT_V13),
        Some("2") => Err(format!("REFUSED {}", zkml_verifier::statement_v14::NAME_V2_RETIRED)),
        Some("4") => Ok(STMT_V14),
        Some("dev") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV),
        Some("dev_c1b") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV_C1B),
        Some("dev_v6zk") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV_V6ZK),
        Some("dev_v7zk") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV_V7ZK),
        Some(o) if cfg!(feature = "stmt_dev") => {
            Err(format!("ZKML_STMT_VERSION={o:?}: the statement version is 3, 4, dev, dev_c1b, dev_v6zk or dev_v7zk"))
        }
        Some(o) => Err(format!("ZKML_STMT_VERSION={o:?}: the statement version is 3 or 4")),
    }
}

/// The prover's refusal of a build field that is not legal at its statement
/// version (spec S-V.3 (d): GF(p^3) only at versions 3 and 4).
pub const FIELD_VERSION_REFUSAL: &str =
    "this field_k3 build proves GF(p^3), legal only at ZKML_STMT_VERSION=3 (spec S-V.3 (d))";

/// The same refusal at version 4 (spec v1.4.1 11.1: GF(p^3) only).
pub const FIELD_VERSION_REFUSAL_V14: &str =
    "statement version 4 proves GF(p^3) only (field id 0x474C0307): build with field_k3 (spec 11.1)";

/// [`FIELD_VERSION_REFUSAL`] iff `field` is not legal at statement version `v`.
pub fn field_version_refusal(v: u8, field: u32) -> Option<&'static str> {
    if zkml_verifier::statement_v13::field_allowed(v, field) {
        return None;
    }
    Some(if zkml_verifier::fasr_next::base_version(v) == STMT_V14 { FIELD_VERSION_REFUSAL_V14 } else { FIELD_VERSION_REFUSAL })
}

/// What this build puts in a version-4 proof until V14-E (model and boundary
/// on C2') lands: flip it when its WP merges. The port SiLU lookup is off at
/// version 4 (V14-D, `skel::silu_swap_on`).
pub const BUILD_PORT_SILU_LOOKUP: bool = false;
/// Off with `skel`: `zkml_prove_to_file` starts the claim sink at version 4 and
/// the port commits and opens no Ligero commitment (v4_route).
pub const BUILD_PORT_LIGERO: bool = !cfg!(feature = "skel");

/// `SB14` row 13, the layers per deferred group: `ZKML_STMT_NG`, default 1
/// (per-layer openings). Not a u16 exits 2; 0 is refused by name in the screen.
pub fn n_g_from_env() -> u16 {
    match std::env::var("ZKML_STMT_NG") {
        Err(_) => 1,
        Ok(v) if v.trim().is_empty() => 1,
        Ok(v) => match v.trim().parse::<u16>() {
            Ok(n) => n,
            Err(_) => refuse(&format!("ZKML_STMT_NG={v:?}: layers per group is a number from 0 to 65535")),
        },
    }
}

/// Refusal name for `n_g != 1` at exact `0xF6` (T38-11: deferred groups not wired at 0xF6).
pub const NAME_V6_NG_NOT_ONE: &str =
    "0xF6 statement pins n_g = 1 (deferred layer groups not wired at 0xF6)";

/// Exact `0xF6` `n_g = 1` pin (T38-11): refuses any `n_g != 1` at exact `0xF6`,
/// strictly inert at all other 255 statement bytes (`0x04`, `0xF4`, `0xF5`, etc.).
pub fn check_v6_n_g(version: u8, n_g: u16) -> Result<u16, String> {
    if zkml_verifier::fasr_next::is_v6zk(version) && n_g != 1 {
        return Err(format!("REFUSED {NAME_V6_NG_NOT_ONE} (got n_g={n_g})"));
    }
    Ok(n_g)
}

pub fn prover_facts_v14(
    version: u8,
    design: Option<zkml_verifier::statement_v13::LayerDesign>,
    layers: u32,
) -> Facts14 {
    let hiding = crate::resident::model::sound::hiding_from_env();
    let n_g = n_g_from_env();
    Facts14 {
        version,
        design,
        hiding,
        token_ids: !crate::resident::embed_scatter_sound::private_prompt(),
        n_g,
        layers: if layers == 0 { n_g as u32 } else { layers },
        c2p_mode: zkml_reduction::skel::c2p_mode(),
        silu: SiluArmFacts { port_lookup: BUILD_PORT_SILU_LOOKUP, ..SiluArmFacts::default() },
        port_ligero: BUILD_PORT_LIGERO,
    }
}

/// The auditor-held items of a version-4 statement for the screen: no proof
/// content (SiLU arm, port Ligero), `layers` = `L`, `row6` = `SB14` row 6.
pub fn auditor_facts_v14(
    design: Option<zkml_verifier::statement_v13::LayerDesign>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    token_ids: bool,
    n_g: u16,
    layers: u32,
    c2p_mode: u8,
) -> Facts14 {
    Facts14 {
        version: STMT_V14,
        design,
        hiding,
        token_ids,
        n_g,
        layers,
        c2p_mode,
        silu: SiluArmFacts::default(),
        port_ligero: false,
    }
}

/// `SB14` row 6 for this run (errata 8): at version 4 with private weights
/// the weight-file hash is 32 zero bytes, whatever the manifest holds; the
/// open profile and every other version keep the hash.
pub fn block_row6(version: u8, hiding: zkml_verifier::sound_inference::HidingPolicy, b: &StatementBlock13) -> StatementBlock13 {
    if zkml_verifier::fasr_next::base_version(version) == STMT_V14 && hiding.weights() {
        StatementBlock13 { weights_sha256: [0u8; 32], ..b.clone() }
    } else {
        b.clone()
    }
}

/// Version 4 only: refuse by name, exit 2, before any commit or challenge.
/// Versions 2 and 3 return at once, so their bytes do not move.
pub fn screen_prover_v14(design: Option<zkml_verifier::statement_v13::LayerDesign>) {
    let v = version_from_env();
    if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return;
    }
    if let Err(why) = check_v6_n_g(v, n_g_from_env()) {
        refuse(&why);
    }
    if let Err(r) = zkml_verifier::statement_v14::screen(&prover_facts_v14(v, design, 0)) {
        refuse(&r.line());
    }
}

/// After the model is loaded (exit 2): at version 3 or 4 `L <= 256`
/// (layer index refusal); at version 4 `n_g` must also divide `L`.
pub fn screen_prover_layers_v14(layers: usize) {
    let v = version_from_env();
    if let Some(r) = zkml_verifier::statement_v14::layer_index_refusal(v, layers as u32) {
        refuse(&r.line());
    }
    if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return;
    }
    let ng = check_v6_n_g(v, n_g_from_env()).unwrap_or_else(|e| refuse(&e));
    if let Some(r) = zkml_verifier::statement_v14::schedule_refusal(STMT_V14, ng, layers as u32) {
        refuse(&r.line());
    }
}

/// The bytes absorbed first for a block: `SB13` at version 3, `SB14` at 4.
pub fn statement_bytes(version: u8, b: &StatementBlock13) -> Vec<u8> {
    if zkml_verifier::fasr_next::base_version(version) == STMT_V14 {
        let ng = check_v6_n_g(version, n_g_from_env()).unwrap_or_else(|e| refuse(&e));
        zkml_verifier::statement_v14::sb14_bytes_v(b, ng, version)
    } else {
        b.bytes()
    }
}

/// Set the process fp8 grid from the version: OCP E4M3 at 3 (spec 10.15),
/// PIERRE480 at 2. Call first in `main`, before any quantization. The device
/// cast kernels read the same grid. `prover` keeps the Design L refusal at version 4.
/// A `field_k3` build exits 2 here at version 2, before any commit.
pub fn apply_grid_from_env(prover: bool) -> u8 {
    let v = version_from_env();
    if let Some(why) = field_version_refusal(v, zkml_verifier::statement_v13::FIELD_BUILD) {
        refuse(why);
    }
    if zkml_verifier::fasr_next::base_version(v) >= STMT_V13 {
        if let Err(e) = crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448) {
            refuse(e);
        }
        // The auditor's tool builds no port proof: at version 4 the process
        // cast flag of a private profile is the prover's concern only.
        if v == STMT_V13 || prover {
            if let Some(why) = zkml_reduction::stmt_v13::design_l_refusal(true) {
                refuse(why);
            }
        }
    }
    v
}

/// Version 3: refuse a weight code that is NaN on the OCP grid (`0x7F`, `0xFF`).
pub fn refuse_nan_codes(name: &str, w: &[crate::fp8::Fp8]) {
    use rayon::prelude::*;
    if crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
        && w.par_iter().any(|c| c.exp == 15 && c.mantissa == 7)
    {
        refuse(&format!("{name}: an fp8 code 0x7F/0xFF is NaN on the OCP E4M3 grid (re-export with --fp8-grid ocp448)"));
    }
}

/// The correctly rounded RoPE format of a version-3 run.
pub fn rope_format_v13() -> RopeTableFormat {
    match std::env::var("ZKML_STMT_ROPE_GRID").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("bf16") => RopeTableFormat::Bf16Cr,
        Ok("fp8") => RopeTableFormat::Fp8Cr,
        Ok(o) => refuse(&format!("ZKML_STMT_ROPE_GRID={o:?}: fp8 or bf16")),
    }
}

/// The RoPE config of a run: version 2 keeps `RopeConfig::llama` (theta
/// 10,000, no scaling, libm table); version 3 takes the checkpoint's theta and
/// scaling with a correctly rounded table.
pub fn rope_for(
    n_s_vars: usize,
    n_dim_vars: usize,
    theta: f64,
    scaling: Option<Llama3RopeScaling>,
) -> RopeConfig {
    let base = RopeConfig::llama(n_s_vars, n_dim_vars, 0);
    if zkml_verifier::fasr_next::base_version(version_from_env()) < STMT_V13 {
        return base;
    }
    RopeConfig {
        theta_base: theta,
        llama3_scaling: scaling,
        table_format: rope_format_v13(),
        ..base
    }
}

/// The Llama 3.2 RoPE values (spec 10.10), for a synthetic model at version 3.
pub const LLAMA32_THETA: f64 = 500_000.0;
pub const LLAMA32_SCALING: Llama3RopeScaling = Llama3RopeScaling {
    factor: 32.0,
    low_freq_factor: 1.0,
    high_freq_factor: 4.0,
    original_max_position: 8192,
};

fn hex32(k: &str, v: &str) -> [u8; 32] {
    let v = v.trim();
    if v.len() != 64 {
        refuse(&format!("ZKML_STMT_MANIFEST: {k} is not 64 hex digits"));
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&v[2 * i..2 * i + 2], 16)
            .unwrap_or_else(|_| refuse(&format!("ZKML_STMT_MANIFEST: {k} is not hex")));
    }
    out
}

/// `Ok` iff sha256 of the file at `path` is the manifest's `zkll_sha256`.
pub fn zkll_matches_manifest(path: &str, want_hex: &str) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let digest: [u8; 32] = match crate::stark::weights::loaded_digest(path) {
        Some(d) => d.map_err(|e| format!("SB13 row 6: {e}"))?,
        None => {
            let mut f = std::fs::File::open(path).map_err(|e| format!("ZKML_LLAMA_ZKLL={path}: {e}"))?;
            let mut h = Sha256::new();
            let mut buf = vec![0u8; 1 << 22];
            loop {
                let n = f.read(&mut buf).map_err(|e| format!("ZKML_LLAMA_ZKLL={path}: {e}"))?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
            }
            h.finalize().into()
        }
    };
    let got: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if got == want_hex.trim().to_ascii_lowercase() {
        Ok(())
    } else {
        Err(format!("SB13 row 6: sha256({path}) = {got}, the manifest names zkll_sha256 = {}", want_hex.trim()))
    }
}

/// Parse the pin file: `key=value` per line; later keys do not override.
pub fn parse_manifest(text: &str) -> std::collections::BTreeMap<String, String> {
    let mut m = std::collections::BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            m.entry(k.trim().to_string()).or_insert_with(|| v.to_string());
        }
    }
    m
}

/// `ZKML_TOY_PIN=1` in a `toy_pin` build: the synthetic fixture takes its row 6
/// from the manifest as written, with no checkpoint file to bind. A build
/// without the feature ignores the variable, so a production binary cannot.
fn toy_pin_on() -> bool {
    cfg!(feature = "toy_pin") && std::env::var("ZKML_TOY_PIN").is_ok_and(|v| v.trim() == "1")
}

/// `SB13` (the block of `SB14` at version 4) for this run, or `None` at version 2. Exits 2 (before any commit)
/// on a missing pin, a RoPE value that differs from the checkpoint, or a
/// table entry without a correct-rounding margin.
pub fn block_from_env(rope: &RopeConfig, silu: &[B]) -> Option<StatementBlock13> {
    if zkml_verifier::fasr_next::base_version(version_from_env()) < STMT_V13 {
        return None;
    }
    let path = std::env::var("ZKML_STMT_MANIFEST")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| refuse(&format!("ZKML_STMT_VERSION={} needs ZKML_STMT_MANIFEST (the pin file)", version_from_env())));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| refuse(&format!("ZKML_STMT_MANIFEST={path}: {e}")));
    let m = parse_manifest(&text);
    let get = |k: &str| -> &str {
        m.get(k).map(String::as_str).unwrap_or_else(|| {
            refuse(&format!("ZKML_STMT_MANIFEST={path}: no `{k}=` line"))
        })
    };
    // SB13 row 6 names the weights; bind it to the checkpoint actually loaded.
    let zkll = std::env::var("ZKML_LLAMA_ZKLL").ok().filter(|p| !p.trim().is_empty());
    // The toy pin is for the synthetic fixture only: a loaded checkpoint binds as always.
    if toy_pin_on() && zkll.is_none() {
    } else {
        let Some(zkll) = zkll else {
            refuse(&format!("ZKML_STMT_VERSION={} needs ZKML_LLAMA_ZKLL (SB13 row 6 binds it)", version_from_env()))
        };
        if let Err(why) = zkll_matches_manifest(&zkll, get("zkll_sha256")) {
            refuse(&why);
        }
    }
    let num = |k: &str| -> f64 {
        get(k).trim().parse::<f64>().unwrap_or_else(|_| refuse(&format!("{k} is not a number")))
    };
    let s = rope.llama3_scaling.unwrap_or_else(|| {
        refuse("statement version 3 is the Llama 3.2 RoPE: the config has no llama3 scaling")
    });
    let pinned = (
        num("rope_theta"),
        num("rope_factor"),
        num("rope_low_freq_factor"),
        num("rope_high_freq_factor"),
        num("rope_original_max_position") as usize,
    );
    let cfg = (rope.theta_base, s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position);
    if pinned != cfg {
        refuse(&format!("RoPE: manifest {pinned:?} differs from the checkpoint {cfg:?}"));
    }
    if !zkml_reduction::stmt_v13::rope_format_is_cr(rope.table_format) {
        refuse("statement version 3 needs the correctly rounded RoPE table");
    }
    let spec = rope.spec();
    if spec.cr_unproven > 0 {
        refuse(&format!("RoPE: {} table entries have no correct-rounding margin", spec.cr_unproven));
    }
    let date = get("date_string").as_bytes().to_vec();
    if crate::fp8::grid() != crate::fp8::Fp8Grid::Ocp448 {
        refuse("statement version 3 needs the OCP E4M3 fp8 grid (apply_grid_from_env first)");
    }
    if m.get("fp8_grid").is_some_and(|g| g.trim() != "ocp448") {
        refuse("ZKML_STMT_MANIFEST: the checkpoint was exported on another fp8 grid than ocp448");
    }
    let b = StatementBlock13 {
        fp8_grid: zkml_verifier::statement_v13::GRID_OCP448,
        fp8_tie: zkml_verifier::statement_v13::TIE_EVEN,
        rope_theta: rope.theta_base,
        llama3: Some((s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position as u32)),
        weights_sha256: hex32("weights_sha256", get("weights_sha256")),
        tokenizer_sha256: hex32("tokenizer_sha256", get("tokenizer_sha256")),
        chat_template_sha256: hex32("chat_template_sha256", get("chat_template_sha256")),
        date_string: date,
        rope_table_digest: zkml_reduction::stmt_v13::rope_digest(&spec),
        silu_table_digest: zkml_reduction::stmt_v13::silu_digest(silu),
    };
    if !b.shape_ok() {
        refuse("SB13 fails its registry screen (date_string must be printable ASCII, <= 64 B)");
    }
    Some(block_row6(version_from_env(), crate::resident::model::sound::hiding_from_env(), &b))
}
