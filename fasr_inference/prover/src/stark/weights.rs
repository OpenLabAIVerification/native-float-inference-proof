//! STARK bet, chatbot increment 2b: a **curve-free** loader for the `ZKLL3C`
//! Llama-3.2-1B checkpoint (`python/export_llama.py`).
//!
//! `llama_loader::load` decodes the same bytes but is bound to the Hyrax path
//! (`G: CurveGroup`): it commits every weight with an elliptic-curve PCS. The
//! STARK path is curve-free (Goldilocks + Ligero), so this loader does ONLY the
//! byte decode + header parse, handing back the raw FP8/BF16 weights and the
//! config/scales. The STARK prover commits them itself (`LigeroPcs`), and a real
//! forward (increment 4) consumes them to produce the decode witness.
//!
//! Byte format (little-endian): magic `ZKLL3C\0\0` | u32 version | u32 header_len
//! | header JSON | per-tensor raw bytes (FP8 1B/elt, BF16 2B/elt). Tensor names
//! match the loader: `tok_emb`, `w_unemb`, `h{l}.w{q,k,v,o}.{head}`,
//! `h{l}.w_{gate,up,down}`.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::rope::Llama3RopeScaling;
use serde_json::{json, Value};
use std::collections::HashMap;

/// Per-layer FP8 weights (RMSNorm-folded, RoPE-permuted, GQA-split by the
/// exporter) + their per-tensor pow2 scales. `wq`/`wo` are per q-head; `wk`/`wv`
/// per kv-head; the MLP weights are whole matrices.
pub struct StarkLlamaLayer {
    pub wq: Vec<Vec<Fp8>>, // [q_head] of (d_model × head_dim)
    pub wk: Vec<Vec<Fp8>>, // [kv_head] of (d_model × head_dim)
    pub wv: Vec<Vec<Fp8>>,
    pub wo: Vec<Vec<Fp8>>, // [q_head] of (head_dim × d_model)
    pub w_gate: Vec<Fp8>,  // d_model × d_ff
    pub w_up: Vec<Fp8>,
    pub w_down: Vec<Fp8>, // d_ff × d_model
    pub s_wq: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    pub s_wo: i32,
    pub s_gate: i32,
    pub s_up: i32,
    pub s_down: i32,
}

/// Curve-free Llama-3.2-1B config + weights for the STARK prover.
pub struct StarkLlama {
    pub n_layer: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_vocab_vars: usize,
    pub n_seq_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_head_vars: usize,
    pub rope_theta: f64,
    /// Llama-3 "llama3" RoPE frequency remap (public); `None` = plain RoPE.
    pub rope_scaling: Option<Llama3RopeScaling>,
    pub s_unemb: i32,
    pub tok_emb: Vec<Bf16>, // vocab × d_model (BF16 residual grid)
    pub w_unemb: Vec<Fp8>,  // d_model × vocab
    pub layers: Vec<StarkLlamaLayer>,
    pub tokens: Vec<usize>,
    pub real_len: usize,
    pub ref_argmax: usize, // HF next-token argmax: the fidelity oracle
    pub active_vocab: usize,
    /// The header's `fp8_grid` key; the exporter omits it on the retired 480 grid.
    pub fp8_grid: Option<String>,
}

/// Refusal name of a checkpoint whose header does not name the OCP E4M3 grid.
pub const ZKLL_GRID_REFUSED: &str = "ZKLL_GRID_REFUSED";

/// The header grid check: under an OCP448 process grid the header must name
/// `ocp448` (a header check, not a check of the codes themselves).
pub fn grid_ok_at(header_grid: Option<&str>, process_ocp448: bool) -> Result<(), String> {
    if !process_ocp448 || header_grid.map(str::trim) == Some("ocp448") {
        return Ok(());
    }
    Err(format!(
        "{ZKLL_GRID_REFUSED}: the checkpoint header names fp8 grid {}, the statement grid is ocp448 (re-export with --fp8-grid ocp448)",
        header_grid.unwrap_or("none (the retired 480 grid)")
    ))
}

fn log2(n: u64) -> usize {
    assert!(n.is_power_of_two(), "{n} not a power of two");
    n.trailing_zeros() as usize
}

/// FP8 byte -> `Fp8` (matches `llama_loader::Reader::fp8`).
/// **THE ON-DISK fp8 BYTE.** Public because it is the authority the M1 harness's
/// witness dump cites for its packing (`python/m1/witness.py`), and a cited
/// authority that cannot be called is a comment rather than a contract: the
/// harness fixture (`examples/m1_fixture.rs`) now decodes all 256 bytes through
/// it, so a change here is a red gate there.
pub fn fp8_byte(b: u8) -> Fp8 {
    Fp8 { sign: (b >> 7) & 1 == 1, exp: (b >> 3) & 0xF, mantissa: b & 0x7 }
}

/// Decode a little-endian BF16 word with subnormal flush-to-zero.
#[inline]
pub(crate) fn bf16_u16(u: u16) -> Bf16 {
    Bf16 { sign: (u >> 15) & 1 == 1, exp: ((u >> 7) & 0xFF) as u8, mantissa: (u & 0x7F) as u8 }.ftz()
}

/// Raw `.zkll` file buffer that scrubs its bytes before free under private weights.
pub(crate) struct ScrubbingBytes {
    buf: Vec<u8>,
    scrub: bool,
}

impl ScrubbingBytes {
    fn new(buf: Vec<u8>, scrub: bool) -> Self {
        Self { buf, scrub }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    fn scrub_in_place(&mut self) {
        if self.scrub {
            zkml_reduction::wipe::scrub_vec(&mut self.buf);
        }
    }
}

impl Drop for ScrubbingBytes {
    fn drop(&mut self) {
        self.scrub_in_place();
    }
}

/// Read a file into memory, using parallel `pread` chunks for large regular files on Unix.
fn read_file_parallel(path: &str, scrub_on_err: bool) -> std::io::Result<Vec<u8>> {
    #[cfg(unix)]
    {
        use rayon::prelude::*;
        use std::os::unix::fs::FileExt;

        const PAR_MIN: usize = 16 << 20;
        const CHUNK: usize = 16 << 20;
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if meta.is_file() {
            let len = meta.len() as usize;
            if len >= PAR_MIN {
                let mut buf = vec![0u8; len];
                let res: std::io::Result<()> = buf
                    .par_chunks_mut(CHUNK)
                    .enumerate()
                    .try_for_each(|(ci, dst)| {
                        let off = (ci * CHUNK) as u64;
                        file.read_exact_at(dst, off)
                    });
                if let Err(e) = res {
                    if scrub_on_err {
                        zkml_reduction::wipe::scrub_vec(&mut buf);
                    }
                    return Err(e);
                }
                return Ok(buf);
            }
        }
    }
    let _ = scrub_on_err;
    std::fs::read(path)
}

/// Parsed `ZKLL3C` header and tensor byte offsets (zero tensor copies).
pub(crate) struct RawZkllHeader {
    pub n_layer: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_vocab_vars: usize,
    pub n_seq_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_head_vars: usize,
    pub rope_theta: f64,
    pub rope_scaling: Option<Llama3RopeScaling>,
    pub s_unemb: i32,
    pub layer_scales: Vec<[i32; 7]>,
    pub tokens: Vec<usize>,
    pub real_len: usize,
    pub ref_argmax: usize,
    pub active_vocab: usize,
    pub fp8_grid: Option<String>,
    data_start: usize,
    offsets: HashMap<String, usize>,
}

impl RawZkllHeader {
    pub(crate) fn tensor_bytes<'a>(&self, bytes: &'a [u8], name: &str, count: usize) -> &'a [u8] {
        let off = *self.offsets.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let data = &bytes[self.data_start..];
        &data[off..off + count]
    }
}

pub(crate) fn parse_header(bytes: &[u8]) -> RawZkllHeader {
    assert_eq!(&bytes[0..8], b"ZKLL3C\0\0", "bad magic");
    let hlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let header: Value = serde_json::from_slice(&bytes[16..16 + hlen]).expect("header JSON");
    let data_start = 16 + hlen;

    let cfgj = &header["config"];
    let pad = &header["pad"];
    let geti = |v: &Value, k: &str| v[k].as_u64().unwrap();

    let n_model_vars = log2(geti(pad, "d_model"));
    let n_ff_vars = log2(geti(pad, "d_ff"));
    let n_vocab_vars = log2(geti(pad, "vocab"));
    let n_seq_vars = log2(geti(pad, "seq"));
    let n_q_heads = geti(cfgj, "n_q_heads") as usize;
    let n_kv_heads = geti(cfgj, "n_kv_heads") as usize;
    let n_head_vars = log2(geti(cfgj, "head_dim"));
    let n_layer = geti(cfgj, "n_layer") as usize;

    let tensors = header["tensors"].as_array().unwrap();
    let mut offsets = HashMap::with_capacity(tensors.len());
    for t in tensors {
        offsets.insert(t["name"].as_str().unwrap().to_string(), t["offset"].as_u64().unwrap() as usize);
    }

    let gets = |l: usize, k: &str| header["layer_scales"][l][k].as_i64().unwrap() as i32;
    let layer_scales = (0..n_layer)
        .map(|l| [
            gets(l, "wq"),
            gets(l, "wk"),
            gets(l, "wv"),
            gets(l, "wo"),
            gets(l, "gate"),
            gets(l, "up"),
            gets(l, "down"),
        ])
        .collect();

    RawZkllHeader {
        n_layer,
        n_model_vars,
        n_ff_vars,
        n_vocab_vars,
        n_seq_vars,
        n_q_heads,
        n_kv_heads,
        n_head_vars,
        rope_theta: cfgj["rope_theta"].as_f64().unwrap(),
        rope_scaling: cfgj["rope_scaling"].as_object().map(|s| Llama3RopeScaling {
            factor: s["factor"].as_f64().unwrap(),
            low_freq_factor: s["low_freq_factor"].as_f64().unwrap(),
            high_freq_factor: s["high_freq_factor"].as_f64().unwrap(),
            original_max_position: s["original_max_position"].as_u64().unwrap() as usize,
        }),
        s_unemb: header["s_unemb"].as_i64().unwrap() as i32,
        layer_scales,
        tokens: header["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as usize).collect(),
        real_len: header["real_len"].as_u64().unwrap() as usize,
        ref_argmax: header["ref_argmax"].as_u64().unwrap() as usize,
        active_vocab: geti(cfgj, "vocab") as usize,
        fp8_grid: header["fp8_grid"].as_str().map(str::to_string),
        data_start,
        offsets,
    }
}

/// Decode raw FP8 bytes into `Vec<Fp8>` via a 256-entry table.
#[inline]
pub(crate) fn decode_fp8_slice(raw: &[u8]) -> Vec<Fp8> {
    let lut: [Fp8; 256] = std::array::from_fn(|b| fp8_byte(b as u8));
    let n = raw.len();
    let mut out = Vec::<Fp8>::with_capacity(n);
    if n >= (1 << 18) {
        use rayon::prelude::*;
        out.spare_capacity_mut()[..n]
            .par_chunks_mut(1 << 17)
            .zip(raw.par_chunks(1 << 17))
            .for_each(|(dst, src)| {
                for (d, &b) in dst.iter_mut().zip(src.iter()) {
                    d.write(lut[b as usize]);
                }
            });
    } else {
        for (d, &b) in out.spare_capacity_mut()[..n].iter_mut().zip(raw.iter()) {
            d.write(lut[b as usize]);
        }
    }
    // SAFETY: every slot in `0..n` was written above.
    unsafe {
        out.set_len(n);
    }
    out
}

fn decode_from_raw(bytes: &[u8], hdr: &RawZkllHeader) -> StarkLlama {
    use rayon::prelude::*;

    let (model, headd, ff, vocab) = (
        1usize << hdr.n_model_vars,
        1usize << hdr.n_head_vars,
        1usize << hdr.n_ff_vars,
        1usize << hdr.n_vocab_vars,
    );

    let tok_raw = hdr.tensor_bytes(bytes, "tok_emb", vocab * model * 2);
    let mut tok_emb = Vec::<Bf16>::with_capacity(vocab * model);
    tok_emb.spare_capacity_mut()[..vocab * model]
        .par_chunks_mut(1 << 17)
        .zip(tok_raw.par_chunks(1 << 18))
        .for_each(|(dst, src)| {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                d.write(bf16_u16(u16::from_le_bytes([c[0], c[1]])));
            }
        });
    // SAFETY: every slot in `0..vocab*model` was initialized above.
    unsafe {
        tok_emb.set_len(vocab * model);
    }

    let w_unemb = decode_fp8_slice(hdr.tensor_bytes(bytes, "w_unemb", model * vocab));

    let layers: Vec<StarkLlamaLayer> = (0..hdr.n_layer)
        .into_par_iter()
        .map(|l| {
            let sc = hdr.layer_scales[l];
            let fp8 = |name: String, count: usize| decode_fp8_slice(hdr.tensor_bytes(bytes, &name, count));
            StarkLlamaLayer {
                wq: (0..hdr.n_q_heads).map(|h| fp8(format!("h{l}.wq.{h}"), model * headd)).collect(),
                wo: (0..hdr.n_q_heads).map(|h| fp8(format!("h{l}.wo.{h}"), headd * model)).collect(),
                wk: (0..hdr.n_kv_heads).map(|g| fp8(format!("h{l}.wk.{g}"), model * headd)).collect(),
                wv: (0..hdr.n_kv_heads).map(|g| fp8(format!("h{l}.wv.{g}"), model * headd)).collect(),
                w_gate: fp8(format!("h{l}.w_gate"), model * ff),
                w_up: fp8(format!("h{l}.w_up"), model * ff),
                w_down: fp8(format!("h{l}.w_down"), ff * model),
                s_wq: sc[0],
                s_wk: sc[1],
                s_wv: sc[2],
                s_wo: sc[3],
                s_gate: sc[4],
                s_up: sc[5],
                s_down: sc[6],
            }
        })
        .collect();

    StarkLlama {
        n_layer: hdr.n_layer,
        n_model_vars: hdr.n_model_vars,
        n_ff_vars: hdr.n_ff_vars,
        n_vocab_vars: hdr.n_vocab_vars,
        n_seq_vars: hdr.n_seq_vars,
        n_q_heads: hdr.n_q_heads,
        n_kv_heads: hdr.n_kv_heads,
        n_head_vars: hdr.n_head_vars,
        rope_theta: hdr.rope_theta,
        rope_scaling: hdr.rope_scaling,
        s_unemb: hdr.s_unemb,
        tok_emb,
        w_unemb,
        layers,
        tokens: hdr.tokens.clone(),
        real_len: hdr.real_len,
        ref_argmax: hdr.ref_argmax,
        active_vocab: hdr.active_vocab,
        fp8_grid: hdr.fp8_grid.clone(),
    }
}

/// Parse the `ZKLL3C` bytes into curve-free weights. `bytes` is the whole file.
pub fn parse(bytes: &[u8]) -> StarkLlama {
    let hdr = parse_header(bytes);
    decode_from_raw(bytes, &hdr)
}

pub(crate) fn load_raw(path: &str) -> std::io::Result<(std::sync::Arc<ScrubbingBytes>, RawZkllHeader)> {
    let scrub = crate::resident::model::sound::hiding_from_env().weights();
    let bytes = std::sync::Arc::new(ScrubbingBytes::new(read_file_parallel(path, scrub)?, scrub));
    // The SB13 row 6 digest of the bytes parsed here, on a thread; the check
    // that uses it (`stmt_v13::zkll_matches_manifest`) joins it.
    if std::env::var_os("ZKML_STMT_MANIFEST").is_some() {
        use sha2::Digest;
        let b = std::sync::Arc::clone(&bytes);
        let h = std::thread::spawn(move || -> [u8; 32] { sha2::Sha256::digest(b.as_slice()).into() });
        *ZKLL_DIGEST.lock().unwrap() = Some((path.to_string(), h));
    }
    let hdr = parse_header(bytes.as_slice());
    Ok((bytes, hdr))
}

/// Load + parse a `.zkll` file from disk.
pub fn load_file(path: &str) -> std::io::Result<StarkLlama> {
    let (bytes, hdr) = load_raw(path)?;
    Ok(decode_from_raw(bytes.as_slice(), &hdr))
}

type DigestJob = (String, std::thread::JoinHandle<[u8; 32]>);
static ZKLL_DIGEST: std::sync::Mutex<Option<DigestJob>> = std::sync::Mutex::new(None);

/// The sha256 of the bytes `load_file(path)` parsed, joined. `None`: no digest
/// was started for `path` (the caller hashes the file). `Some(Err)`: the digest
/// thread died; the caller refuses (a re-hash would check the file on disk,
/// not the bytes that were parsed).
pub fn loaded_digest(path: &str) -> Option<Result<[u8; 32], String>> {
    let job = {
        let mut g = ZKLL_DIGEST.lock().unwrap();
        if g.as_ref().is_some_and(|(p, _)| p == path) { g.take() } else { None }
    };
    job.map(|(_, h)| h.join().map_err(|_| format!("the sha256 thread of {path} failed")))
}

#[doc(hidden)]
pub fn synthetic_zkll(
    n_layer: usize,
    (model, headd, ff, vocab, seq): (usize, usize, usize, usize, usize),
    (n_q, n_kv): (usize, usize),
    fp8_fill: u8,
    tok_emb_words: &[u16],
) -> Vec<u8> {
    let mut meta = Vec::new();
    let mut blob: Vec<u8> = Vec::new();
    let mut push = |meta: &mut Vec<_>, blob: &mut Vec<u8>, name: String, bytes: Vec<u8>| {
        meta.push(json!({ "name": name, "kind": "", "offset": blob.len() }));
        blob.extend_from_slice(&bytes);
    };
    push(&mut meta, &mut blob, "tok_emb".into(), tok_emb_words.iter().flat_map(|w| w.to_le_bytes()).collect());
    push(&mut meta, &mut blob, "w_unemb".into(), vec![fp8_fill; model * vocab]);
    let mut layer_scales = Vec::new();
    for l in 0..n_layer {
        for h in 0..n_q {
            push(&mut meta, &mut blob, format!("h{l}.wq.{h}"), vec![fp8_fill; model * headd]);
            push(&mut meta, &mut blob, format!("h{l}.wo.{h}"), vec![fp8_fill; headd * model]);
        }
        for g in 0..n_kv {
            push(&mut meta, &mut blob, format!("h{l}.wk.{g}"), vec![fp8_fill; model * headd]);
            push(&mut meta, &mut blob, format!("h{l}.wv.{g}"), vec![fp8_fill; model * headd]);
        }
        push(&mut meta, &mut blob, format!("h{l}.w_gate"), vec![fp8_fill; model * ff]);
        push(&mut meta, &mut blob, format!("h{l}.w_up"), vec![fp8_fill; model * ff]);
        push(&mut meta, &mut blob, format!("h{l}.w_down"), vec![fp8_fill; ff * model]);
        let b = l as i32;
        layer_scales
            .push(json!({"wq": b, "wk": b+1, "wv": b+2, "wo": b+3, "gate": b+4, "up": b+5, "down": b+6}));
    }
    let header = json!({
        "config": {
            "n_q_heads": n_q, "n_kv_heads": n_kv, "head_dim": headd, "n_layer": n_layer,
            "vocab": vocab, "rope_theta": 500000.0,
        },
        "pad": { "d_model": model, "d_ff": ff, "vocab": vocab, "seq": seq },
        "tensors": meta,
        "layer_scales": layer_scales,
        "s_unemb": 7,
        "tokens": (0..seq).collect::<Vec<usize>>(),
        "real_len": seq,
        "ref_argmax": 3,
        "fp8_grid": "ocp448",
    });
    let hbytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(b"ZKLL3C\0\0");
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&(hbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&blob);
    out
}
