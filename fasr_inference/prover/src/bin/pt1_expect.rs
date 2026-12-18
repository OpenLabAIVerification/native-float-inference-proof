//! CPU-only PT1 expectation for a preauthenticated F7 registration.
//! Run in a fresh directory. The auditor supplies the registration digest
//! before the request, its own prompt, and the separately delivered token.
//! The proof and all owner-side files are outside this program's inputs.

use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use zkml_proto::{expect_v14, stmt_v13 as sv};
use zkml_reduction::fasr_next::c2p_verify::joint;
use zkml_reduction::fp8::{self, Fp8, Fp8Grid};
use zkml_reduction::rope::{RopeConfig, RopeTableFormat};
use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, PinMode, V4Pins, leaf_check};
use zkml_verifier::profile::Profile;
use zkml_verifier::registration_v4::{v6zk, wrange::WrangeVerifier};
use zkml_verifier::sound_inference::{Dims, HidingPolicy, LayerRoots, MIN_PCS_QUERIES, RopeStatement};
use zkml_verifier::statement_v13::{self as v13, LayerDesign};
use zkml_verifier::statement_v14::{self as v14, MODE_7, RootKind, RootRecord};

const F7: u8 = 0xf7;
const SHAPE: (u32, u32, u32) = (1, 4096, 16);

const TEMPLATE: &str = "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4";

fn digest(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("PT1_DIGEST_FORMAT".into());
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i*2..i*2+2], 16).map_err(|_| "PT1_DIGEST_FORMAT")?;
    }
    Ok(out)
}

fn authenticate(bytes: &[u8], pin: &str) -> Result<(), String> {
    if Sha256::digest(bytes)[..] != digest(pin)?[..] {
        return Err("PT1_REGISTRATION_DIGEST".into());
    }
    Ok(())
}

fn token(s: &str) -> Result<u32, String> {
    let v = s.trim().parse::<u32>().map_err(|_| "PT1_TOKEN_FORMAT")?;
    if u64::from(v) >= v6zk::N_VOCAB_TOK {
        return Err("PT1_TOKEN_RANGE".into());
    }
    Ok(v)
}

fn prompt(s: &str) -> Result<Vec<u32>, String> {
    let ids = s.trim().split(',').map(token).collect::<Result<Vec<_>, _>>()?;
    if ids.len() != 4096 {
        return Err("PT1_PROMPT_LENGTH".into());
    }
    Ok(ids)
}

fn public_statement(template: &str) -> Result<sv::StatementVersion, String> {
    if digest(template)? != digest(TEMPLATE)? {
        return Err("PT1_TEMPLATE".into());
    }
    if !cfg!(all(feature = "field_k3", feature = "stmt_dev"))
        || cfg!(any(feature = "skel", feature = "cuda", feature = "cuda_kernels", feature = "toy_pin"))
    {
        return Err("PT1_BUILD".into());
    }
    if let Some(reason) = sv::field_version_refusal(F7, v13::FIELD_BUILD) {
        return Err(reason.into());
    }
    fp8::set_grid(Fp8Grid::Ocp448)?;
    let rope = RopeConfig {
        theta_base: sv::LLAMA32_THETA,
        llama3_scaling: Some(sv::LLAMA32_SCALING),
        table_format: RopeTableFormat::Bf16Cr,
        ..RopeConfig::llama(12, 6, 0)
    };
    let spec = rope.spec();
    if spec.cr_unproven != 0 {
        return Err("PT1_ROPE_MARGIN".into());
    }
    let silu = zkml_reduction::resident::mlp::sound::silu_public_table::<Fp8>();
    let block = sv::StatementBlock13 {
        fp8_grid: v13::GRID_OCP448,
        fp8_tie: v13::TIE_EVEN,
        rope_theta: sv::LLAMA32_THETA,
        llama3: Some((32.0, 1.0, 4.0, 8192)),
        weights_sha256: [0; 32],
        tokenizer_sha256: v6zk::TOKENIZER_DIGEST_OF_RECORD,
        chat_template_sha256: digest(TEMPLATE)?,
        date_string: b"26 Jul 2024".to_vec(),
        rope_table_digest: zkml_reduction::stmt_v13::rope_digest(&spec),
        silu_table_digest: zkml_reduction::stmt_v13::silu_digest(&silu),
    };
    if !block.shape_ok() {
        return Err("PT1_STATEMENT".into());
    }
    let facts = sv::auditor_facts_v14(
        Some(LayerDesign(v14::DESIGN_V14)), HidingPolicy(7), true, 1, SHAPE.2, MODE_7,
    );
    v14::screen_with_block(&facts, &block.weights_sha256).map_err(|r| r.line())?;
    Ok(sv::StatementVersion {
        stmt_version: F7, field_id: v13::FIELD_BUILD,
        sb13: Some(block), n_g: Some(sv::check_v6_n_g(F7, 1)?),
    })
}

fn pins() -> Result<V4Pins, String> {
    let (b, s, l) = SHAPE;
    let layout = expect_v14::Layout14::registered_at(b, s, l, F7)?;
    expect_v14::mode7_layout_check(b, s, l)?;
    let root = |kind, (log_n, log_m)| RootRecord {
        kind, root: [0; 32], log_n, log_m, mode: MODE_7,
    };
    Ok(V4Pins {
        mode: MODE_7, shape: SHAPE,
        model: root(RootKind::Model, layout.model),
        boundary: root(RootKind::Boundary, layout.boundary),
    })
}

fn build(bytes: &[u8], stmt: sv::StatementVersion, ids: Vec<u32>, reply: u32)
    -> Result<(Vec<u8>, Vec<u8>), String>
{
    static CHECK: WrangeVerifier = WrangeVerifier::production_with_opening(&joint::C2P_OPENER);
    joint::key_reg_opened_form(F7);
    let acc = v6zk::admit(F7, zkml_verifier::fasr_next::DEV_BUILD, bytes, &CHECK)
        .map_err(|r| r.to_string())?;
    let reg = acc.registration();
    let shape = v6zk::ShapeV6 {
        n_model_vars: 11, n_ff_vars: 13, n_dim_vars: 6,
        n_q_heads: 32, n_kv_heads: 8, n_vocab_vars: 17,
    };
    let rope = v6zk::RopeV6 {
        n_dim_vars: 6, q_base: 0, theta_base: sv::LLAMA32_THETA,
        llama3_scaling: Some((32.0, 1.0, 4.0, 8192)), table_format: 3,
    };
    if reg.n_layers != SHAPE.2 || reg.shape != shape || reg.rope != rope {
        return Err("PT1_REGISTERED_MODEL".into());
    }
    let v4 = pins()?;
    let (n, m) = (v4.model.log_n, v4.model.log_m);
    let z = [0; 32];
    let layers = leaf_check::absent_leaves(SHAPE.2 as usize).into_iter()
        .map(|leaves| LayerExpectation {
            roots: LayerRoots {
                wq: vec![z], wo: vec![z], wk: vec![z], wv: vec![z], gate: z, up: z, down: z,
            },
            leaves,
        }).collect();
    let e = ModelExpectation {
        min_soundness_epoch: zkml_verifier::wire::SOUNDNESS_EPOCH,
        pin: PinMode::Registered, profile: Profile::PrivateWeights,
        dims: Dims {
            n_s_vars: 12, n_model_vars: shape.n_model_vars, n_ff_vars: shape.n_ff_vars,
            n_dim_vars: shape.n_dim_vars, n_q_heads: shape.n_q_heads,
            n_kv_heads: shape.n_kv_heads, n_vocab_vars: shape.n_vocab_vars,
        },
        rope: RopeStatement {
            n_seq_vars: 12, n_dim_vars: rope.n_dim_vars, q_base: rope.q_base,
            theta_base: rope.theta_base, llama3_scaling: rope.llama3_scaling,
            table_format: rope.table_format,
        },
        x0_root: z, x0_frac: leaf_check::ABSENT_FRAC,
        w_unemb_root: z, w_unemb_frac: leaf_check::ABSENT_FRAC, w_embed_root: z,
        token_ids: Some(ids), prompt_len: SHAPE.1, response: vec![reply], eos_ids: vec![],
        min_pcs_queries: MIN_PCS_QUERIES, layers,
        stmt: Some(stmt), design: Some(LayerDesign(v14::DESIGN_V14)),
        v4: Some(v4), reg_mr14: Some(acc.mr14_bytes(n, m)),
    };
    let encoded = e.to_bytes();
    if !ModelExpectation::from_bytes(&encoded).is_ok_and(|decoded| decoded == e) {
        return Err("PT1_EXPECTATION_ROUNDTRIP".into());
    }
    Ok((encoded, acc.mr14_file_bytes(n, m)))
}

fn write_new(path: &str, data: &[u8]) -> std::io::Result<()> {
    let mut f = OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    f.write_all(data)?;
    f.sync_all()
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [reg, pin, template, ids, reply, out] = args.as_slice() else {
        return Err("usage: pt1_expect REG REG_SHA256 TEMPLATE_SHA256 IDS TOKEN OUT".into());
    };
    if std::env::vars_os().any(|(k, _)| k.as_encoded_bytes().starts_with(b"ZKML_")) {
        return Err("PT1_OWNER_ENV".into());
    }
    let bytes = fs::read(reg)?;
    authenticate(&bytes, pin)?;
    let stmt = public_statement(template)?;
    let prompt = prompt(&fs::read_to_string(ids)?)?;
    let reply = token(&fs::read_to_string(reply)?)?;
    let (expect, mr14) = build(&bytes, stmt, prompt, reply)?;
    write_new(&format!("{out}.mr14"), &mr14)?;
    write_new(out, &expect)?;
    println!("PT1_EXPECT_WRITTEN F7");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("REFUSED {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_pin() {
        let pin = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(authenticate(b"abc", pin).is_ok());
        assert!(authenticate(b"abd", pin).is_err());
        assert!(digest("short").is_err());
    }

    #[test]
    fn exact_window_and_vocabulary() {
        let ids = vec!["128255"; 4096].join(",");
        assert_eq!(prompt(&ids).unwrap().len(), 4096);
        assert!(prompt("1").is_err());
        assert!(prompt(&(ids + ",2")).is_err());
        assert!(token("128256").is_err());
        assert!(token("1,2").is_err());
    }

    #[test]
    fn fixed_statement_and_bad_registration() {
        assert!(public_statement(&"0".repeat(64)).is_err());
        if !cfg!(all(feature = "stmt_dev", feature = "field_k3"))
            || cfg!(any(feature = "skel", feature = "cuda", feature = "cuda_kernels", feature = "toy_pin"))
        {
            assert_eq!(public_statement(TEMPLATE).err().as_deref(), Some("PT1_BUILD"));
            return;
        }
        let stmt = public_statement(TEMPLATE).unwrap();
        assert_eq!(stmt.stmt_version, F7);
        assert_eq!(pins().unwrap().shape, SHAPE);
        assert!(build(&[], stmt, vec![1; 4096], 1).is_err());
    }
}
