#!/usr/bin/env python3
"""Convert a Llama snapshot to the binary layout consumed by zkml-proto.

Use experimental_setup/export_model.sh for the local F7 grid and tokenizer.
"""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

# The legacy grid uses 480. The F7 wrapper selects OCP E4M3 at 448.
BIAS = 7
MAX_EXP = 15
MAX_MANT = 7
FP8_MAX = (8 + MAX_MANT) * 2.0 ** (MAX_EXP - BIAS - 3)  # 480
MIN_NORMAL = 2.0 ** (1 - BIAS)
RESCALE_TARGET = 256.0  # mixed::RESCALE_TARGET

def round_half_away(v):
    """Rust `f64::round`: ties go AWAY from zero. NOT `np.round` (half-even).

    All call sites pass non-negative values (they derive from `abs`), so the
    positive branch suffices; the `r - v > 0.5` correction handles the one fp
    hazard, `v + 0.5` rounding UP for a `v` just below a half-integer.
    """
    r = np.floor(np.asarray(v, np.float64) + 0.5)
    return np.where(r - v > 0.5, r - 1.0, r)

def to_fp8_bytes(arr: np.ndarray, scale_log2: int) -> bytes:
    """Vectorized E4M3-like -> byte (sign<<7|exp<<3|mantissa), matching Rust
    Fp8::quantize (same code as export_gpt2.to_fp8_bytes).

    Raises ValueError on NaN: a NaN weight must abort the export, not be
    written into the checkpoint.
    """
    a = np.asarray(arr, np.float64) * (2.0 ** scale_log2)
    # THE NaN POLICY. Must run BEFORE `~finite` below, which would otherwise
    # lump NaN in with Inf and saturate it. Mirrors Rust
    # `dyadic::nan_is_not_provable`; see that doc comment for the reasoning.
    if np.isnan(a).any():
        raise ValueError(
            "export_llama.to_fp8_bytes: NaN is not a provable value. A NaN weight "
            "means the checkpoint or the pre-quantization arithmetic has already "
            "diverged; it must not be silently written as 480.0 here (nor read "
            "back as 1.0 by Rust). See python/fp8_ref.py."
        )
    sign = (a < 0.0).astype(np.uint8)
    ax = np.abs(a)
    exp = np.zeros(a.shape, np.int64)
    mant = np.zeros(a.shape, np.int64)
    finite = np.isfinite(ax)
    clamp = (~finite) | (ax >= FP8_MAX)
    exp[clamp] = MAX_EXP; mant[clamp] = MAX_MANT
    sub = finite & (~clamp) & (ax > 0) & (ax < MIN_NORMAL)
    if sub.any():
        m = round_half_away(ax[sub] / (2.0 ** (1 - BIAS)) * 8.0)
        promoted = m >= 8
        exp[sub] = np.where(promoted, 1, 0)
        mant[sub] = np.where(promoted, 0, m).astype(np.int64)
    nrm = finite & (~clamp) & (ax >= MIN_NORMAL)
    if nrm.any():
        axn = ax[nrm]
        e = np.clip(np.floor(np.log2(axn)).astype(np.int64) + BIAS, 1, MAX_EXP)
        m = round_half_away((axn / 2.0 ** (e - BIAS) - 1.0) * 8.0)
        carry = m >= 8
        e2 = np.where(carry, e + 1, e)
        overflow = e2 > MAX_EXP
        e2 = np.clip(e2, 1, MAX_EXP)
        m2 = np.where(carry, np.minimum(MAX_MANT, round_half_away((axn / 2.0 ** (e2 - BIAS) - 1.0) * 8.0)), m)
        exp[nrm] = np.where(overflow, MAX_EXP, e2)
        mant[nrm] = np.where(overflow, MAX_MANT, m2).astype(np.int64)
    byte = (sign.astype(np.uint16) << 7) | (exp.astype(np.uint16) << 3) | mant.astype(np.uint16)
    return byte.astype(np.uint8).tobytes()

def to_fp8_bytes_ocp448(arr: np.ndarray, scale_log2: int) -> bytes:
    """OCP E4M3 (statement v1.3): max 448, ties to EVEN, subnormals; codes
    0x7F/0xFF (NaN) are never written. Matches Rust Fp8::quantize_on(Ocp448)."""
    a = np.asarray(arr, np.float64) * (2.0 ** scale_log2)
    if np.isnan(a).any():
        raise ValueError("export_llama.to_fp8_bytes_ocp448: NaN is not a provable value")
    sign = (a < 0.0).astype(np.uint8)
    ax = np.abs(a)
    exp = np.zeros(a.shape, np.int64)
    mant = np.zeros(a.shape, np.int64)
    clamp = (~np.isfinite(ax)) | (ax >= 448.0)
    exp[clamp] = MAX_EXP; mant[clamp] = 6
    sub = (~clamp) & (ax > 0) & (ax < MIN_NORMAL)
    if sub.any():
        m = np.rint(ax[sub] * 512.0)  # exact scaling; rint is ties-to-even
        promoted = m >= 8
        exp[sub] = np.where(promoted, 1, 0)
        mant[sub] = np.where(promoted, 0, m).astype(np.int64)
    nrm = (~clamp) & (ax >= MIN_NORMAL)
    if nrm.any():
        axn = ax[nrm]
        e = np.floor(np.log2(axn)).astype(np.int64)
        e = np.where(2.0 ** e > axn, e - 1, e)
        e = np.where(2.0 ** (e + 1) <= axn, e + 1, e)
        m = np.rint((axn / 2.0 ** e - 1.0) * 8.0)
        carry = m >= 8
        exp[nrm] = np.where(carry, e + 1, e) + BIAS
        mant[nrm] = np.where(carry, 0, m).astype(np.int64)
    assert not ((exp == MAX_EXP) & (mant == 7)).any(), "OCP448 wrote a NaN code"
    byte = (sign.astype(np.uint16) << 7) | (exp.astype(np.uint16) << 3) | mant.astype(np.uint16)
    return byte.astype(np.uint8).tobytes()

def scale_log2_for(max_abs: float) -> int:
    if max_abs == 0.0:
        return 0
    return int(math.floor(math.log2(RESCALE_TARGET / max_abs)))

def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p

def pad2d(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols), np.float64)
    out[: a.shape[0], : a.shape[1]] = a
    return out

def rope_permute_cols(w: np.ndarray) -> np.ndarray:
    """[in, head_dim] half-rotation layout -> interleaved-pair layout:
    new col 2i = old col i, new col 2i+1 = old col i + head_dim/2."""
    hd = w.shape[1]
    perm = np.empty(hd, np.int64)
    perm[0::2] = np.arange(hd // 2)
    perm[1::2] = np.arange(hd // 2) + hd // 2
    return w[:, perm]

def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_manifest(args, tok, rendered, ids, real_len, rope_theta, rope_scaling):
    """The v1.3 statement pins (spec 10.11), 1 key=value per line."""
    import hashlib
    import os
    sd = args.snapshot_dir
    if sd is None:
        raise SystemExit("--manifest-out needs --snapshot-dir: the hashes are of those files")
    tmpl = tok.chat_template or ""
    rs = rope_scaling or {}
    lines = [
        ("model_id", args.model),
        ("weights_sha256", sha256_file(os.path.join(sd, "model.safetensors"))),
        ("tokenizer_sha256", sha256_file(os.path.join(sd, "tokenizer.json"))),
        ("chat_template_sha256", hashlib.sha256(tmpl.encode("utf-8")).hexdigest()),
        ("date_string", args.date_string or ""),
        ("prompt_sha256", hashlib.sha256(args.prompt.encode("utf-8")).hexdigest()),
        ("rendered_sha256", hashlib.sha256((rendered or "").encode("utf-8")).hexdigest()),
        ("token_ids", ",".join(str(i) for i in ids)),
        ("real_len", str(real_len)),
        ("rope_theta", repr(float(rope_theta))),
        ("rope_factor", repr(float(rs.get("factor", 0.0)))),
        ("rope_low_freq_factor", repr(float(rs.get("low_freq_factor", 0.0)))),
        ("rope_high_freq_factor", repr(float(rs.get("high_freq_factor", 0.0)))),
        ("rope_original_max_position", str(int(rs.get("original_max_position", 0)))),
        ("fp8_grid", args.fp8_grid),
    ]
    for k, v in lines:
        assert "\n" not in v and "=" not in k, k
    with open(args.manifest_out, "w") as f:
        f.write("".join(f"{k}={v}\n" for k, v in lines))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct", help="label only")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot-dir", required=True, type=Path, help="authorized local snapshot")
    ap.add_argument("--chat-template", action="store_true",
                    help="render --prompt as 1 user turn through the tokenizer's chat template")
    ap.add_argument("--date-string", default=None,
                    help="pinned date_string for the chat template (required with --chat-template)")
    ap.add_argument("--manifest-out", default=None,
                    help="write the v1.3 statement pins (key=value lines) here")
    ap.add_argument("--fp8-grid", choices=["pierre480", "ocp448"], default="ocp448",
                    help="fp8 grid of the weights: pierre480 (v1.2.5) or ocp448 (v1.3)")
    args = ap.parse_args()
    if not args.snapshot_dir.is_dir():
        ap.error("--snapshot-dir must name a local directory")
    if args.chat_template and not args.date_string:
        print("--chat-template needs --date-string: an unpinned template reads today's date",
              file=sys.stderr)
        return 2

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("need: pip install torch transformers", file=sys.stderr)
        return 1

    local = dict(local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot_dir, torch_dtype=torch.bfloat16, use_safetensors=True, **local
    ).eval()
    tok = AutoTokenizer.from_pretrained(args.snapshot_dir, **local)
    cfg = model.config

    hidden = cfg.hidden_size
    n_layer = cfg.num_hidden_layers
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = hidden // n_q
    d_ff = cfg.intermediate_size
    vocab = cfg.vocab_size
    for d, name in [(hidden, "hidden"), (d_ff, "d_ff"), (n_q, "q heads"), (n_kv, "kv heads"), (hd, "head_dim")]:
        assert d & (d - 1) == 0, f"{name}={d} not a power of two"
    assert (hd.bit_length() - 1) % 2 == 0, f"head_dim={hd} must be a power of 4"

    pv = next_pow2(vocab)
    ps = next_pow2(args.seq)
    sd = model.state_dict()

    def w64(name):  # [out, in] checkpoint layout -> f64 [in, out]
        return sd[name].to(torch.float64).numpy().T

    def gain(name):
        return sd[name].to(torch.float64).numpy()

    per_tensor = []   # (name, np 2d array, scale_log2)
    layer_scales = []  # per layer {wq,wk,wv,wo,gate,up,down}

    for l in range(n_layer):
        p = f"model.layers.{l}"
        g1 = gain(f"{p}.input_layernorm.weight")
        g2 = gain(f"{p}.post_attention_layernorm.weight")

        wq = g1[:, None] * w64(f"{p}.self_attn.q_proj.weight")   # [hidden, n_q*hd]
        wk = g1[:, None] * w64(f"{p}.self_attn.k_proj.weight")   # [hidden, n_kv*hd]
        wv = g1[:, None] * w64(f"{p}.self_attn.v_proj.weight")   # [hidden, n_kv*hd]
        wo = w64(f"{p}.self_attn.o_proj.weight")                  # [n_q*hd, hidden]
        w_gate = g2[:, None] * w64(f"{p}.mlp.gate_proj.weight")  # [hidden, d_ff]
        w_up = g2[:, None] * w64(f"{p}.mlp.up_proj.weight")      # [hidden, d_ff]
        w_down = w64(f"{p}.mlp.down_proj.weight")                 # [d_ff, hidden]

        qs = [rope_permute_cols(wq[:, h * hd:(h + 1) * hd]) for h in range(n_q)]
        ks = [rope_permute_cols(wk[:, g * hd:(g + 1) * hd]) for g in range(n_kv)]
        vs = [wv[:, g * hd:(g + 1) * hd] for g in range(n_kv)]
        os_ = [wo[h * hd:(h + 1) * hd, :] for h in range(n_q)]

        s = {
            "wq": scale_log2_for(max(float(np.abs(a).max()) for a in qs)),
            "wk": scale_log2_for(max(float(np.abs(a).max()) for a in ks)),
            "wv": scale_log2_for(max(float(np.abs(a).max()) for a in vs)),
            "wo": scale_log2_for(max(float(np.abs(a).max()) for a in os_)),
            "gate": scale_log2_for(float(np.abs(w_gate).max())),
            "up": scale_log2_for(float(np.abs(w_up).max())),
            "down": scale_log2_for(float(np.abs(w_down).max())),
        }
        layer_scales.append(s)

        for h, a in enumerate(qs):
            per_tensor.append((f"h{l}.wq.{h}", a, s["wq"]))
        for g, a in enumerate(ks):
            per_tensor.append((f"h{l}.wk.{g}", a, s["wk"]))
        for g, a in enumerate(vs):
            per_tensor.append((f"h{l}.wv.{g}", a, s["wv"]))
        for h, a in enumerate(os_):
            per_tensor.append((f"h{l}.wo.{h}", a, s["wo"]))
        per_tensor.append((f"h{l}.w_gate", w_gate, s["gate"]))
        per_tensor.append((f"h{l}.w_up", w_up, s["up"]))
        per_tensor.append((f"h{l}.w_down", w_down, s["down"]))

    # Unembedding (tied to the embedding in Llama-3.2-1B; use lm_head if
    # the checkpoint carries one) with the final RMSNorm gain folded in.
    emb_bf16 = sd["model.embed_tokens.weight"]                # [vocab, hidden] bf16
    lm_w = sd.get("lm_head.weight", emb_bf16)
    gf = gain("model.norm.weight")
    unemb = gf[:, None] * lm_w.to(torch.float64).numpy().T    # [hidden, vocab]
    s_unemb = scale_log2_for(float(np.abs(unemb).max()))
    per_tensor.append(("w_unemb", pad2d(unemb, hidden, pv), s_unemb))

    # Token embedding: raw checkpoint bf16 bits, zero-padded rows.
    emb_bits = emb_bf16.view(torch.uint16).numpy().astype("<u2")
    tok_emb_bytes = emb_bits.tobytes() + b"\x00" * (2 * (pv - vocab) * hidden)

    # Tokenize + HF reference next-token argmax.
    rendered = None
    if args.chat_template:
        # The template carries <|begin_of_text|>, so no second BOS is added.
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
            tokenize=False, date_string=args.date_string)
        ids = tok(rendered, add_special_tokens=False)["input_ids"][: args.seq]
    else:
        ids = tok(args.prompt)["input_ids"][: args.seq]
    real_len = len(ids)
    padded_ids = ids + [0] * (ps - len(ids))
    with torch.no_grad():
        ref_argmax = int(model(torch.tensor([ids])).logits[0, -1].argmax())

    # transformers 5.x normalizes rope config into `rope_parameters`;
    # older versions expose rope_theta + rope_scaling directly.
    rp = getattr(cfg, "rope_parameters", None)
    if rp is not None:
        rope_theta = rp["rope_theta"]
        rs = rp if rp.get("rope_type", "default") != "default" else None
    else:
        rope_theta = cfg.rope_theta
        rs = getattr(cfg, "rope_scaling", None)
    rope_scaling = None
    if rs is not None:
        assert rs.get("rope_type", rs.get("type")) == "llama3", f"unsupported rope_scaling {rs}"
        rope_scaling = {
            "factor": rs["factor"],
            "low_freq_factor": rs["low_freq_factor"],
            "high_freq_factor": rs["high_freq_factor"],
            "original_max_position": rs["original_max_position_embeddings"],
        }

    header = {
        "config": {
            "model_id": args.model, "n_layer": n_layer, "n_q_heads": n_q, "n_kv_heads": n_kv,
            "head_dim": hd, "hidden": hidden, "d_ff": d_ff, "vocab": vocab,
            "rope_theta": rope_theta, "rope_scaling": rope_scaling,
            "eps": cfg.rms_norm_eps,
        },
        "pad": {"d_model": hidden, "d_ff": d_ff, "vocab": pv, "seq": ps},
        "active": {"vocab": vocab, "seq": args.seq},
        "layer_scales": layer_scales,
        "s_unemb": s_unemb,
        "tokens": padded_ids, "real_len": real_len, "ref_argmax": ref_argmax,
        "tensors": [],
    }

    blobs = []
    offset = 0
    q8 = to_fp8_bytes_ocp448 if args.fp8_grid == "ocp448" else to_fp8_bytes
    header["fp8_grid"] = args.fp8_grid if args.fp8_grid != "pierre480" else None
    if header["fp8_grid"] is None:
        del header["fp8_grid"]
    for (name, arr, scale) in per_tensor:
        b = q8(arr, scale)
        header["tensors"].append({"name": name, "kind": "fp8", "shape": list(arr.shape), "offset": offset})
        offset += len(b); blobs.append(b)
    header["tensors"].append({"name": "tok_emb", "kind": "bf16", "shape": [pv, hidden], "offset": offset})
    offset += len(tok_emb_bytes); blobs.append(tok_emb_bytes)

    hj = json.dumps(header).encode()
    with open(args.out, "xb") as f:
        f.write(b"ZKLL3C\0\0")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<I", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)

    if args.manifest_out:
        write_manifest(args, tok, rendered, ids, real_len, rope_theta, rope_scaling)
    print("Local checkpoint written.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
