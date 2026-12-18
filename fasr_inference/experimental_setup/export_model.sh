#!/bin/sh
set -eu
umask 077
setup=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
exec python3 -I -S -B - "$setup" "$@" <<'PY'
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

here = Path(sys.argv[1])
parser = argparse.ArgumentParser(prog="export_model.sh", allow_abbrev=False)
parser.add_argument("--dry-run", action="store_true", help="check the public config only")
parser.add_argument("--snapshot-dir", help="authorized local snapshot directory")
parser.add_argument("--weights-sha256", help="independently trusted model.safetensors SHA-256")
parser.add_argument("--out", help="new local checkpoint path")
args = parser.parse_args(sys.argv[2:])


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parser.error(f"cannot read {path.name} as JSON")
    if not isinstance(data, dict):
        parser.error(f"expected a JSON object in {path.name}")
    return data


def check_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        parser.error(f"{path.name} SHA-256 mismatch")


cfg = read_json(here / "model_config.json")
fixed = {
    "stmt_version": "0xF7", "model": "meta-llama/Llama-3.2-1B-Instruct",
    "revision_prefix": "5a8abab4a5d6", "batch": 1, "seq": 4096, "layers": 16,
    "response_tokens": 1, "fp8_grid": "ocp448", "fp8_tie": "even",
    "date_string": "26 Jul 2024",
}
for key, value in fixed.items():
    if type(cfg.get(key)) is not type(value) or cfg[key] != value:
        parser.error(f"unsupported F7 {key}")
arch = cfg.get("architecture")
if not isinstance(arch, dict) or arch.get("model_type") != "llama":
    parser.error("expected a Llama architecture")
for key in ("tokenizer_sha256", "chat_template_sha256"):
    if not isinstance(cfg.get(key), str) or not re.fullmatch("[0-9a-f]{64}", cfg[key]):
        parser.error(f"invalid {key}")
if args.dry_run:
    if args.snapshot_dir or args.out or args.weights_sha256:
        parser.error("--dry-run accepts no model inputs")
    print(json.dumps(cfg, indent=2))
    sys.exit(0)

if not args.snapshot_dir or not args.out or not args.weights_sha256:
    parser.error("export requires --snapshot-dir, --weights-sha256 and --out")
if not re.fullmatch("[0-9a-f]{64}", args.weights_sha256):
    parser.error("--weights-sha256 must be 64 lowercase hex digits")
snapshot = Path(args.snapshot_dir).resolve()
out = Path(args.out)
out = out.parent.resolve() / out.name
if not snapshot.is_dir():
    parser.error("--snapshot-dir must be an existing local directory")
if here.parent.parent in out.parents or snapshot in out.parents:
    parser.error("--out must be outside the repository and snapshot")
if not out.parent.is_dir() or os.path.lexists(out):
    parser.error("--out must be a new file in an existing directory")
exporter = here.parent / "prover/python/export_llama.py"
if not exporter.is_file():
    parser.error("missing prover/python/export_llama.py")

with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
    # Limit automatic model discovery to one local safetensors file.
    local = Path(tmp) / "snapshot"
    local.mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        source = snapshot / name
        if not source.is_file():
            parser.error(f"missing local {name}")
        (local / name).symlink_to(source.resolve())

    model = read_json(local / "config.json")
    tok = read_json(local / "tokenizer_config.json")
    if "auto_map" in model or "auto_map" in tok:
        parser.error("custom model or tokenizer code is unsupported")
    for key, value in dict(arch, num_hidden_layers=cfg["layers"]).items():
        if model.get(key) != value:
            parser.error(f"unexpected snapshot {key}")
    template = tok.get("chat_template")
    if not isinstance(template, str):
        parser.error("expected a chat_template string in tokenizer_config.json")
    if hashlib.sha256(template.encode("utf-8")).hexdigest() != cfg["chat_template_sha256"]:
        parser.error("chat template SHA-256 mismatch")
    check_hash(local / "tokenizer.json", cfg["tokenizer_sha256"])
    check_hash(local / "model.safetensors", args.weights_sha256)

    checkpoint = Path(tmp) / "model.zkll"
    cmd = [sys.executable, "-I", "-B", str(exporter),
           "--snapshot-dir", str(local), "--model", cfg["model"],
           "--seq", str(cfg["seq"]), "--fp8-grid", cfg["fp8_grid"],
           "--prompt", "Hello", "--chat-template", "--date-string", cfg["date_string"],
           "--out", str(checkpoint)]
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": str(Path(tmp) / "hf")}
    if subprocess.run(cmd, env=offline, stdout=subprocess.DEVNULL).returncode:
        sys.exit("export failed")
    # Publish a complete file without overwriting an existing destination.
    os.link(checkpoint, out)
    print("Local checkpoint written.")
PY
