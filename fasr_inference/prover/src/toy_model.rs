use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::attn::block::{HeadW, KvW};
use crate::resident::model::faithful_inference::{InferenceDims, LayerWeights};
use crate::resident::model::sound::LayerFieldWeights;
use crate::rope::RopeConfig;
use crate::scale::WeightScales;

pub fn env_or(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// A configuration refusal, BY NAME, with **exit 2**: not a panic. The two
/// binaries this module serves are run from shell scripts (`scripts/box_trip_*`)
/// that branch on the status, and "the shape you asked for is not the shape in
/// the file" is an operator error the operator can fix, not a bug to backtrace.
fn refuse(msg: &str) -> ! {
    eprintln!("REFUSED: {msg}");
    std::process::exit(2)
}

pub fn fp8_field(w: &[Fp8]) -> Vec<B> {
    w.iter().map(|q| q.to_field::<B>()).collect()
}

/// The owned tensors, so [`ToyModel::layer_weights`] can hand out `LayerWeights`
/// borrowing them at whatever lifetime the row scales have. The prover builds the
/// row scales TWICE: once as the all-ones seed the derivation probes with, once
/// as the derived scales the proof uses: and a closure cannot return data
/// borrowed from its own arguments, which is the only reason this is a struct and
/// not a pile of locals.
/// One layer's committed tensors. **Per layer and not shared**, because the real
/// checkpoint's layers differ: the synthetic fixture simply clones one set into
/// every slot, which is exactly what the shared borrow used to do.
pub struct ToyLayer {
    pub wqs: Vec<Vec<Fp8>>,
    pub wos: Vec<Vec<Fp8>>,
    pub wks: Vec<Vec<Fp8>>,
    pub wvs: Vec<Vec<Fp8>>,
    pub wgate: Vec<Fp8>,
    pub wup: Vec<Fp8>,
    pub wdown: Vec<Fp8>,

    pub scales: WeightScales,
}

pub struct ToyModel {
    pub dims: InferenceDims,
    pub rope: RopeConfig,
    /// **THE PROMPT**, one id per sequence position.
    pub token_ids: Vec<usize>,
    /// **THE EMBEDDING TABLE**, `d_model × vocab` row-major: the same layout as
    /// [`Self::w_unemb`], because that is the layout the gather's `A·Bᵀ`
    /// reduction contracts without a transpose. NOT tied to the unembedding:
    /// `tie_word_embeddings` is a per-checkpoint fact and the protocol does not
    /// get to assume it.
    /// ALREADY IN THE FIELD, and scaled: the real checkpoint's embedding table
    /// is **bf16** and its unembedding carries an export scale, so a `Vec<Fp8>`
    /// here could not hold either. For the synthetic fixture this is exactly
    /// `fp8_field(mk(..))`, i.e. the same bytes the callers used to build
    /// themselves.
    pub w_embed: Vec<B>,

    pub x0: Vec<B>,
    /// The gather is an INTEGER equality, so this is the embedding table's own
    /// leaf exponent and not an independent declaration.
    pub x0_frac: u32,
    /// One entry per layer of [`Self::dims`].
    pub layers: Vec<ToyLayer>,
    /// In the field and DESCALED by the checkpoint's `s_unemb`: see
    /// [`Self::w_embed`].
    pub w_unemb: Vec<B>,
    /// THE PUBLIC NONLINEARITY, and it must be a real one. This used to be a
    /// synthetic `0, 0.5, 1.0` staircase and the second process accepted it,
    /// because the statement carried the array and `check_table_spec` held the
    /// gather table to it: two arrays out of one file, self-consistent and jointly
    /// unbound. Synthetic WEIGHTS are fine: they are private committed data. A
    /// synthetic nonlinearity is a public constant with a closed-form definition,
    /// and `statement_of` refuses anything that is not a public SiLU.
    pub silu: Vec<B>,
}

impl ToyModel {
    pub fn dims_from_env() -> InferenceDims {
        InferenceDims {
            n_layers: env_or("ZKML_LAYERS", 1),
            n_s_vars: env_or("ZKML_SEQ_VARS", 2),
            n_model_vars: env_or("ZKML_D_MODEL_VARS", 2),
            n_ff_vars: env_or("ZKML_FF_VARS", 3),
            n_dim_vars: env_or("ZKML_HEAD_VARS", 2),
            n_q_heads: env_or("ZKML_Q_HEADS", 2),
            n_kv_heads: env_or("ZKML_KV_HEADS", 1),
            n_vocab_vars: env_or("ZKML_VOCAB_VARS", 2),
        }
    }

    pub fn from_env() -> Self {
        let dims = Self::dims_from_env();
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        let mk = |n: usize, seed: usize| -> Vec<Fp8> {
            (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
        };
        // THE PROMPT. Deliberately not `i % vocab`: a prompt whose ids are a
        // permutation of the positions makes `public_onehot_eval` degenerate in a
        // way that would hide an index/position transposition in the gather.
        let token_ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % vocab).collect();
        let w_embed = mk(dm * vocab, 98);
        let w_embed_f = fp8_field(&w_embed);

        let x0: Vec<B> = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + token_ids[i]])
            .collect();
        // The gather is an integer equality, so `x0`'s exponent is the table's.
        let x0_frac = crate::scale::leaf_frac(&w_embed_f)
            .expect("the fp8 embedding table is a bounded dyadic leaf by construction")
            .get();
        // Every layer gets the SAME tensors, which is what the one shared borrow
        // used to hand out: so the bytes committed, and every root and
        // Fiat-Shamir image derived from them, are unmoved.
        let layer = || ToyLayer {
            wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, h + 1)).collect(),
            wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, h + 2)).collect(),
            wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 3)).collect(),
            wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 4)).collect(),
            wgate: mk(dm * df, 5),
            wup: mk(dm * df, 6),
            wdown: mk(df * dm, 7),

            scales: WeightScales { gate: 1, ..WeightScales::NONE },
        };
        ToyModel {
            rope: crate::stmt_v13::rope_for(
                dims.n_s_vars,
                dims.n_dim_vars,
                crate::stmt_v13::LLAMA32_THETA,
                Some(crate::stmt_v13::LLAMA32_SCALING),
            ),
            token_ids,
            w_embed: w_embed_f,
            x0,
            x0_frac,
            layers: (0..dims.n_layers).map(|_| layer()).collect(),
            w_unemb: fp8_field(&mk(dm * vocab, 99)),
            silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
            dims,
        }
    }

    /// **WHICH MODEL.** `ZKML_LLAMA_ZKLL` unset is [`Self::from_env`], byte for
    /// byte; set, it is [`Self::from_zkll`] on the real `ZKLL3C` checkpoint.
    /// Both the prover (`zkml_prove_to_file`) and the auditor's producer
    /// (`zkml_expect_from_model`) come through here, so they agree on the model
    /// for the same reason they always did: one recipe, read twice.
    pub fn from_env_or_zkll() -> Self {
        match std::env::var("ZKML_LLAMA_ZKLL") {

            Ok(p) if p.trim().is_empty() => refuse(
                "ZKML_LLAMA_ZKLL is set but EMPTY. That is never an intent: it would have run \
                 the SYNTHETIC FIXTURE while the session believed it was running the real \
                 checkpoint. Unset it for the fixture, or give it the .zkll path.",
            ),
            Ok(p) => Self::from_zkll(&p),
            Err(_) => Self::from_env(),
        }
    }

    pub fn from_zkll(path: &str) -> Self {
        use rayon::prelude::*;

        let (raw_arc, m) = match crate::stark::weights::load_raw(path) {
            Ok(v) => v,
            Err(e) => refuse(&format!("ZKML_LLAMA_ZKLL={path}: {e}")),
        };
        let raw = raw_arc.as_slice();
        // The grid is set from the statement version before this load (apply_grid_from_env).
        let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
        if let Err(why) = crate::stark::weights::grid_ok_at(m.fp8_grid.as_deref(), ocp) {
            refuse(&format!("ZKML_LLAMA_ZKLL={path}: {why}"));
        }
        // `dims_from_env` reads `ZKML_FF_VARS` (the SHORT spelling): see
        // `runtime::SHAPE_SPELLING`. The same spelling is read here, or the
        // refusal below would name a variable the shape does not come from.
        let dims = InferenceDims {
            n_layers: env_or("ZKML_LAYERS", m.n_layer),
            n_s_vars: env_or("ZKML_SEQ_VARS", m.n_seq_vars),
            n_model_vars: env_or("ZKML_D_MODEL_VARS", m.n_model_vars),
            n_ff_vars: env_or("ZKML_FF_VARS", m.n_ff_vars),
            n_dim_vars: env_or("ZKML_HEAD_VARS", m.n_head_vars),
            n_q_heads: env_or("ZKML_Q_HEADS", m.n_q_heads),
            n_kv_heads: env_or("ZKML_KV_HEADS", m.n_kv_heads),
            n_vocab_vars: env_or("ZKML_VOCAB_VARS", m.n_vocab_vars),
        };
        for (name, want, file) in [
            ("ZKML_D_MODEL_VARS", dims.n_model_vars, m.n_model_vars),
            ("ZKML_FF_VARS", dims.n_ff_vars, m.n_ff_vars),
            ("ZKML_HEAD_VARS", dims.n_dim_vars, m.n_head_vars),
        ] {
            if want != file {
                refuse(&format!(
                    "{name}={want} disagrees with {path}, which is {file}. A width is not a knob \
                     on the real checkpoint: slicing it would prove a different GEMM. Unset \
                     {name} to take the file's value."
                ));
            }
        }
        for (name, want, file) in [
            ("ZKML_LAYERS", dims.n_layers, m.n_layer),
            ("ZKML_SEQ_VARS", dims.n_s_vars, m.n_seq_vars),
            ("ZKML_VOCAB_VARS", dims.n_vocab_vars, m.n_vocab_vars),
            ("ZKML_Q_HEADS", dims.n_q_heads, m.n_q_heads),
            ("ZKML_KV_HEADS", dims.n_kv_heads, m.n_kv_heads),
        ] {
            if want > file {
                refuse(&format!(
                    "{name}={want} exceeds {path}, which is {file}. This axis may be TRUNCATED, \
                     never extended — there is nothing in the file to extend it with."
                ));
            }
        }
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        let real_voc = 1usize << m.n_vocab_vars;

        // **WHICH TOKENS.** `ZKML_TOKEN_IDS` (S-class) is the operator's own
        // prompt, comma-separated, padded with the checkpoint's BOS-equivalent
        // (`m.tokens[0]`) and truncated to the window; unset, it is the prompt
        // the export baked in. Read HERE and not in either binary, because the
        // prover and the auditor's producer must derive the same `x0` from the
        // same recipe: one place, read twice (`from_env_or_zkll`'s contract).
        let token_ids: Vec<usize> = match std::env::var("ZKML_TOKEN_IDS") {
            Ok(v) if !v.trim().is_empty() => {
                let mut ids: Vec<usize> = v
                    .split(',')
                    .filter(|t| !t.trim().is_empty())
                    .map(|t| {
                        t.trim().parse::<usize>().unwrap_or_else(|_| {
                            refuse(&format!("ZKML_TOKEN_IDS: {t:?} is not a token id"))
                        })
                    })
                    .collect();
                if ids.len() > s {
                    refuse(&format!(
                        "ZKML_TOKEN_IDS carries {} ids, past the window 2^{} = {s}. The prompt \
                         must fit the sequence it is proved in: raise ZKML_SEQ_VARS or shorten \
                         the message.",
                        ids.len(),
                        dims.n_s_vars
                    ));
                }
                let pad = m.tokens.first().copied().unwrap_or(0);
                ids.resize(s, pad);
                ids
            }
            _ => (0..s).map(|i| m.tokens.get(i).copied().unwrap_or(1)).collect(),
        };
        for (i, &t) in token_ids.iter().enumerate() {
            if t >= vocab {
                refuse(&format!(
                    "token id {t} at position {i} is past the vocabulary 2^{} this run proves. \
                     ZKML_VOCAB_VARS TRUNCATES the checkpoint's table, and a truncated table has \
                     no row for that token — unset it to take the file's own {real_voc}.",
                    dims.n_vocab_vars
                ));
            }
        }

        // Validate every tensor slice exists and refuse OCP E4M3 NaN codes in exact file order.
        let tok_raw = m.tensor_bytes(raw, "tok_emb", real_voc * dm * 2);
        let unemb_raw = m.tensor_bytes(raw, "w_unemb", dm * real_voc);
        let mut nan_checks: Vec<(&'static str, &[u8])> =
            Vec::with_capacity(1 + m.n_layer * (2 * m.n_q_heads + 2 * m.n_kv_heads + 3));
        nan_checks.push(("w_unemb", unemb_raw));
        for l in 0..m.n_layer {
            for h in 0..m.n_q_heads {
                nan_checks.push(("attention weights", m.tensor_bytes(raw, &format!("h{l}.wq.{h}"), dm * dh)));
            }
            for h in 0..m.n_q_heads {
                nan_checks.push(("attention weights", m.tensor_bytes(raw, &format!("h{l}.wo.{h}"), dh * dm)));
            }
            for g in 0..m.n_kv_heads {
                nan_checks.push(("attention weights", m.tensor_bytes(raw, &format!("h{l}.wk.{g}"), dm * dh)));
            }
            for g in 0..m.n_kv_heads {
                nan_checks.push(("attention weights", m.tensor_bytes(raw, &format!("h{l}.wv.{g}"), dm * dh)));
            }
            nan_checks.push(("mlp weights", m.tensor_bytes(raw, &format!("h{l}.w_gate"), dm * df)));
            nan_checks.push(("mlp weights", m.tensor_bytes(raw, &format!("h{l}.w_up"), dm * df)));
            nan_checks.push(("mlp weights", m.tensor_bytes(raw, &format!("h{l}.w_down"), df * dm)));
        }
        if ocp {
            let hits: Vec<bool> = nan_checks
                .par_iter()
                .map(|&(_, slice)| slice.iter().any(|&b| (b & 0x7F) == 0x7F))
                .collect();
            for ((name, _), hit) in nan_checks.iter().zip(hits) {
                if hit {
                    crate::stmt_v13::refuse_nan_codes(name, &[crate::stark::weights::fp8_byte(0x7F)]);
                }
            }
        }

        let bf16_lut: Box<[B]> = (0u32..65536)
            .map(|u| crate::stark::weights::bf16_u16(u as u16).to_field::<B>())
            .collect::<Vec<B>>()
            .into_boxed_slice();

        // **THE WHOLE VOCABULARY'S EMBEDDING TABLE** (`dm x vocab`), built via
        // 64x64 tiled parallel transpose directly from raw BF16 bytes (zero intermediate table).
        let mut w_embed = Vec::<B>::with_capacity(dm * vocab);
        {
            const TILE: usize = 64;
            let band_rows = TILE.min(dm.max(1));
            let row_stride_bytes = dm * 2;
            w_embed.spare_capacity_mut()[..dm * vocab]
                .par_chunks_mut(band_rows * vocab)
                .enumerate()
                .for_each(|(bi, band)| {
                    let k0 = bi * band_rows;
                    let tk = band.len() / vocab;
                    let mut tile = [[B::from(0u64); TILE]; TILE];
                    let mut t0 = 0usize;
                    while t0 < vocab {
                        let tt = TILE.min(vocab - t0);
                        for dt in 0..tt {
                            let row_off = (t0 + dt) * row_stride_bytes + k0 * 2;
                            let src = &tok_raw[row_off..row_off + tk * 2];
                            for dk in 0..tk {
                                let u = u16::from_le_bytes([src[2 * dk], src[2 * dk + 1]]);
                                tile[dk][dt] = bf16_lut[u as usize];
                            }
                        }
                        for dk in 0..tk {
                            let dst = &mut band[dk * vocab + t0..dk * vocab + t0 + tt];
                            for dt in 0..tt {
                                dst[dt].write(tile[dk][dt]);
                            }
                        }
                        t0 += tt;
                    }
                });
            // SAFETY: every `(k, t)` in `(0..dm) x (0..vocab)` was written above.
            unsafe {
                w_embed.set_len(dm * vocab);
            }
        }

        // `x0` IS the real bf16 embedding of those ids, and its exponent is read
        // off the FORMAT (mechanism (1), exact): over the rows the window
        // actually gathers, which is what `validate_exponent_rows` sees.
        let mut emb = Vec::<Bf16>::with_capacity(s * dm);
        {
            let row_stride_bytes = dm * 2;
            emb.spare_capacity_mut()[..s * dm]
                .par_chunks_mut(dm)
                .zip(token_ids.par_iter())
                .for_each(|(dst, &t)| {
                    let src = &tok_raw[t * row_stride_bytes..(t + 1) * row_stride_bytes];
                    for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                        d.write(crate::stark::weights::bf16_u16(u16::from_le_bytes([c[0], c[1]])));
                    }
                });
            // SAFETY: every slot in `0..s*dm` was initialized above.
            unsafe {
                emb.set_len(s * dm);
            }
        }
        let x0_frac = crate::scale::quantized_frac(&emb).get();
        drop(emb);

        let mut x0 = Vec::<B>::with_capacity(s * dm);
        {
            let row_stride_bytes = dm * 2;
            x0.spare_capacity_mut()[..s * dm]
                .par_chunks_mut(dm)
                .zip(token_ids.par_iter())
                .for_each(|(dst, &t)| {
                    let src = &tok_raw[t * row_stride_bytes..(t + 1) * row_stride_bytes];
                    for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                        let u = u16::from_le_bytes([c[0], c[1]]);
                        d.write(bf16_lut[u as usize]);
                    }
                });
            // SAFETY: every slot in `0..s*dm` was initialized above.
            unsafe {
                x0.set_len(s * dm);
            }
        }

        let unemb_lut = fp8_scaled_lut_u8(m.s_unemb);
        let mut w_unemb = Vec::<B>::with_capacity(dm * vocab);
        {
            w_unemb.spare_capacity_mut()[..dm * vocab]
                .par_chunks_mut(vocab)
                .enumerate()
                .for_each(|(c, dst)| {
                    let src = &unemb_raw[c * real_voc..c * real_voc + vocab];
                    for (d, &b) in dst.iter_mut().zip(src.iter()) {
                        d.write(unemb_lut[b as usize]);
                    }
                });
            // SAFETY: every slot in `0..dm*vocab` was initialized above.
            unsafe {
                w_unemb.set_len(dm * vocab);
            }
        }

        // Decode only the active `0..dims.n_layers` directly into `ToyLayer` (zero clone).
        let layers: Vec<ToyLayer> = (0..dims.n_layers)
            .into_par_iter()
            .map(|li| {
                let sc = m.layer_scales[li];
                let fp8 = |name: String, count: usize| {
                    crate::stark::weights::decode_fp8_slice(m.tensor_bytes(raw, &name, count))
                };
                ToyLayer {
                    wqs: (0..dims.n_q_heads).map(|h| fp8(format!("h{li}.wq.{h}"), dm * dh)).collect(),
                    wos: (0..dims.n_q_heads).map(|h| fp8(format!("h{li}.wo.{h}"), dh * dm)).collect(),
                    wks: (0..dims.n_kv_heads).map(|g| fp8(format!("h{li}.wk.{g}"), dm * dh)).collect(),
                    wvs: (0..dims.n_kv_heads).map(|g| fp8(format!("h{li}.wv.{g}"), dm * dh)).collect(),
                    wgate: fp8(format!("h{li}.w_gate"), dm * df),
                    wup: fp8(format!("h{li}.w_up"), dm * df),
                    wdown: fp8(format!("h{li}.w_down"), df * dm),
                    scales: WeightScales {
                        wq: sc[0],
                        wk: sc[1],
                        wv: sc[2],
                        wo: sc[3],
                        gate: sc[4],
                        up: sc[5],
                        down: sc[6],
                    },
                }
            })
            .collect();

        ToyModel {
            // Version 2: `RopeConfig::llama`; version 3: the checkpoint's own.
            rope: crate::stmt_v13::rope_for(dims.n_s_vars, dims.n_dim_vars, m.rope_theta, m.rope_scaling),
            token_ids,
            w_embed,
            x0,
            x0_frac,
            layers,
            w_unemb,
            silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
            dims,
        }
    }

    /// One `LayerWeights` per layer, all sharing the one set of tensors.
    pub fn layer_weights<'a>(
        &'a self,
        attn_r: &'a [Vec<B>],
        mlp_rf: &'a [Vec<B>],
    ) -> Vec<LayerWeights<'a>> {
        self.layers
            .iter()
            .enumerate()
            .map(|(l, w)| LayerWeights {
                heads: (0..self.dims.n_q_heads)
                    .map(|h| HeadW { wq: &w.wqs[h], wo: &w.wos[h] })
                    .collect(),
                kv: (0..self.dims.n_kv_heads)
                    .map(|g| KvW { wk: &w.wks[g], wv: &w.wvs[g] })
                    .collect(),
                wgate: &w.wgate,
                wup: &w.wup,
                wdown: &w.wdown,
                silu_table: &self.silu,
                attn_r: &attn_r[l],
                mlp_rf: &mlp_rf[l],
                scales: w.scales,
            })
            .collect()
    }

    /// The field embeddings the prover commits: and the ones the auditor's
    /// producer commits to derive the roots it expects.
    pub fn field_weights(&self) -> Vec<LayerFieldWeights> {
        use rayon::prelude::*;
        // `scaled_weight_field(_, 0)` IS `fp8_field`: same `to_field`, no
        // multiply on the `s == 0` path: so the synthetic fixture commits the
        // same bytes as before. See `resident::model::sound::layer_field_weights`,
        // which is this same definition on the prover's side.
        self.layers
            .par_iter()
            .map(|w| {
                let lut_wq = fp8_scaled_lut_u8(w.scales.wq);
                let lut_wo = fp8_scaled_lut_u8(w.scales.wo);
                let lut_wk = fp8_scaled_lut_u8(w.scales.wk);
                let lut_wv = fp8_scaled_lut_u8(w.scales.wv);
                let lut_gate = fp8_scaled_lut_u8(w.scales.gate);
                let lut_up = fp8_scaled_lut_u8(w.scales.up);
                let lut_down = fp8_scaled_lut_u8(w.scales.down);
                LayerFieldWeights {
                    wq: w.wqs.iter().map(|t| fp8_to_field_lut(t, &lut_wq, w.scales.wq)).collect(),
                    wo: w.wos.iter().map(|t| fp8_to_field_lut(t, &lut_wo, w.scales.wo)).collect(),
                    wk: w.wks.iter().map(|t| fp8_to_field_lut(t, &lut_wk, w.scales.wk)).collect(),
                    wv: w.wvs.iter().map(|t| fp8_to_field_lut(t, &lut_wv, w.scales.wv)).collect(),
                    gate: fp8_to_field_lut(&w.wgate, &lut_gate, w.scales.gate),
                    up: fp8_to_field_lut(&w.wup, &lut_up, w.scales.up),
                    down: fp8_to_field_lut(&w.wdown, &lut_down, w.scales.down),
                }
            })
            .collect()
    }
}

fn fp8_scaled_lut_u8(s: i32) -> [B; 256] {
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    std::array::from_fn(|b| {
        let f = crate::stark::weights::fp8_byte(b as u8).to_field::<B>();
        match inv {
            Some(i) => f * i,
            None => f,
        }
    })
}

fn fp8_to_field_lut(src: &[Fp8], lut: &[B; 256], s: i32) -> Vec<B> {
    use rayon::prelude::*;

    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    let conv_one = |q: Fp8| -> B {
        if q.exp < 16 && q.mantissa < 8 {
            lut[((q.sign as usize) << 7) | ((q.exp as usize) << 3) | (q.mantissa as usize)]
        } else {
            let f = q.to_field::<B>();
            match inv {
                Some(i) => f * i,
                None => f,
            }
        }
    };
    let n = src.len();
    let mut out = Vec::<B>::with_capacity(n);
    if n >= (1 << 18) {
        out.spare_capacity_mut()[..n]
            .par_chunks_mut(1 << 17)
            .zip(src.par_chunks(1 << 17))
            .for_each(|(dst, chunk)| {
                for (d, &q) in dst.iter_mut().zip(chunk.iter()) {
                    d.write(conv_one(q));
                }
            });
    } else {
        for (d, &q) in out.spare_capacity_mut()[..n].iter_mut().zip(src.iter()) {
            d.write(conv_one(q));
        }
    }
    // SAFETY: every slot in `0..n` was initialized above.
    unsafe {
        out.set_len(n);
    }
    out
}

pub const PROD_R_FRAC: u32 = crate::scale::ROW_SCALE_TARGET_BITS;

pub const REAL_WIDTH_MODEL_VARS: usize = 11;
/// See [`REAL_WIDTH_MODEL_VARS`].
pub const REAL_WIDTH_FF_VARS: usize = 13;

pub const REAL_WIDTH_MAX_R_FRAC: u32 = 9;

/// The one line a run always prints about the row-scale grid: the value taken,
/// the production value, and how many binades of row-RMS SPREAD the committed
/// magnitude bound has left over at that value.
pub fn r_frac_line(n_model_vars: usize, n_ff_vars: usize, r_frac: u32) -> String {
    let mag = zkml_reduction::committed_rowscale::ROW_SCALE_MAG_BITS;
    format!(
        "[RFRAC] r_frac={r_frac} (ZKML_R_FRAC; production ROW_SCALE_TARGET_BITS={PROD_R_FRAC}) \
         d_model=2^{n_model_vars} d_ff=2^{n_ff_vars} -> the committed row-scale mantissa bound \
         2^{mag} (= r_frac + 1 + log2 row-RMS spread) leaves {spread} binades of SPREAD at this \
         r_frac; row-scale limit at d_model>=2^{REAL_WIDTH_MODEL_VARS} d_ff>=2^\
         {REAL_WIDTH_FF_VARS} is r_frac<={REAL_WIDTH_MAX_R_FRAC}",
        spread = (mag as i64) - 1 - (r_frac as i64),
    )
}

pub fn screen_r_frac(n_model_vars: usize, n_ff_vars: usize, r_frac: u32) -> Result<(), String> {
    let real_width =
        n_model_vars >= REAL_WIDTH_MODEL_VARS && n_ff_vars >= REAL_WIDTH_FF_VARS;
    if !real_width || r_frac <= REAL_WIDTH_MAX_R_FRAC {
        return Ok(());
    }
    Err(format!(
        "ZKML_R_FRAC={r_frac} REFUSED: the row-scale limit at d_model=2^{n_model_vars} \
         d_ff=2^{n_ff_vars} is {REAL_WIDTH_MAX_R_FRAC}. Use ZKML_R_FRAC={PROD_R_FRAC}. \
         Do not increase the row-scale magnitude bound."
    ))
}
