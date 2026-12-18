"""Offline checks for the source distribution. No model or toolchain required."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROVER = ROOT / "prover"
SETUP = ROOT / "experimental_setup"


class SourcePackage(unittest.TestCase):
    def test_workspace(self):
        for name in (
            "Cargo.toml", "Cargo.lock", "build.rs", "src/lib.rs", "src/nvcc_arch.rs",
            "src/bin/pt1_expect.rs", "src/bin/zkml_register.rs", "src/bin/zkml_prove_to_file.rs",
            "zkml-verifier/Cargo.toml", "zkml-verifier/src/lib.rs",
            "zkml-reduction/Cargo.toml", "zkml-reduction/src/lib.rs",
            "zkml-reduction/src/bin/zkml_verify_file.rs",
            "vendor/ark-ec-0.6.0/Cargo.toml", "vendor/ark-ec-0.6.0/src/lib.rs",
            "vendor/ark-ec-0.6.0/LICENSE-APACHE", "vendor/ark-ec-0.6.0/LICENSE-MIT",
        ):
            self.assertGreater((PROVER / name).stat().st_size, 0, name)
        for path in [*ROOT.joinpath("scripts").glob("*.py"), PROVER / "python/export_llama.py"]:
            compile(path.read_bytes(), str(path), "exec")

    def test_cuda_sources(self):
        cuda = PROVER / "cuda"
        build = (PROVER / "build.rs").read_text()
        names = set(re.findall(r'"(cuda/[\w/]+\.(?:cu|c|h|cuh))"', build))
        watched = {PROVER / path for path in re.findall(r'cargo:rerun-if-changed=(cuda/[\w./]+)"', build)}
        self.assertIn("cuda/c2p/c2p_api.cu", names)
        self.assertIn("cuda/reg/wrange.cu", names)
        units = {PROVER / name for name in names}
        units.update((cuda / "1to1").glob("*.cu"))
        units.update((cuda / "devpool.h", cuda / "1to1/kattn_api.cu"))
        seen = set()
        while units:
            path = units.pop().resolve()
            if path in seen:
                continue
            seen.add(path)
            self.assertIn(cuda, path.parents)
            self.assertTrue(any(path == w or w in path.parents for w in watched),
                            f"Cargo does not watch {path.relative_to(PROVER)} for changes")
            text = path.read_text()
            self.assertTrue(text.strip(), path)
            for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', text, re.M):
                dirs = (path.parent, cuda, cuda / "fasr_gen", cuda / "e1ft")
                target = next((base / name for base in dirs if (base / name).is_file()), None)
                self.assertIsNotNone(target, f"{path}: missing {name}")
                units.add(target)

    def test_model_pins(self):
        raw = subprocess.check_output(["sh", SETUP / "export_model.sh", "--dry-run"])
        cfg = json.loads(raw)
        client = (PROVER / "src/bin/pt1_expect.rs").read_text()
        registration = (PROVER / "zkml-verifier/src/registration_v4/v6zk.rs").read_text()
        self.assertIn(f'const F7: u8 = {cfg["stmt_version"].lower()};', client)
        shape = (cfg["batch"], cfg["seq"], cfg["layers"])
        self.assertIn(f"const SHAPE: (u32, u32, u32) = {shape};", client)
        self.assertIn(f'const TEMPLATE: &str = "{cfg["chat_template_sha256"]}";', client)
        self.assertIn(f'digest_of_hex("{cfg["tokenizer_sha256"]}")', registration)
        self.assertIn(f'date_string: b"{cfg["date_string"]}"', client)
        self.assertEqual(cfg["architecture"]["vocab_size"], 128256)

    def test_incompatible_setup_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = shutil.copy(SETUP / "export_model.sh", tmp)
            cfg = json.loads((SETUP / "model_config.json").read_text())
            for key, other in (("seq", 1), ("stmt_version", "0xF6"), ("fp8_grid", "pierre480")):
                with self.subTest(key=key):
                    (Path(tmp) / "model_config.json").write_text(json.dumps({**cfg, key: other}))
                    check = subprocess.run(["sh", script, "--dry-run"], capture_output=True)
                    self.assertEqual(check.returncode, 2)
                    self.assertIn(f"unsupported F7 {key}".encode(), check.stderr)

    def test_guide_links(self):
        for doc in [ROOT / "README.md", ROOT / "FUTURE_WORK.md", PROVER / "README.md",
                    SETUP / "README.md", ROOT / "deploy/README.md", ROOT / "scripts/README.md",
                    *ROOT.joinpath("docs").rglob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
                if link.startswith(("https://", "#")):
                    continue
                dest = (doc.parent / link.partition("#")[0]).resolve()
                self.assertIn(ROOT, dest.parents)
                self.assertTrue(dest.exists(), f"{doc.name}: missing {link}")


if __name__ == "__main__":
    unittest.main()
