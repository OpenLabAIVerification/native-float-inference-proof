# F7 model setup

`model_config.json` describes the development statement for `meta-llama/Llama-3.2-1B-Instruct`: one input of 4,096 real tokens, all 16 layers, and one greedy next token. The FP8 grid is OCP E4M3 (`ocp448`, ties to even).

From `fasr_inference/`, check and print the public settings with `sh` and the Python 3 standard library. This reads no model files and makes no network requests.

```sh
sh experimental_setup/export_model.sh --dry-run
```

For optional offline export, use a Python 3.10+ virtual environment with `requirements.txt` already installed. Supply an authorized local snapshot of revision `5a8abab4a5d6` (prefix) with `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` containing the chat template. Set `WEIGHTS_SHA256` to the independently authenticated SHA-256 of that revision's `model.safetensors`. The wrapper checks it and the public tokenizer and template pins. It cannot authenticate the revision for you.

```sh
sh experimental_setup/export_model.sh --snapshot-dir /path/to/snapshot \
  --weights-sha256 "$WEIGHTS_SHA256" --out /path/to/new-model.zkll
```

Keep the new checkpoint outside the snapshot and the repository. It contains weights. The exporter runs a local reference forward pass on `Hello` and pads the header to `--seq`. That header is not a full F7 request. This step does not register a model or run a prover.
