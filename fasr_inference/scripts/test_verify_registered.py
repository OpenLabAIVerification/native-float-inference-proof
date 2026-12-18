"""Exercise the CLI against disposable stand-ins, never the package binaries."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PIN = hashlib.sha256(b"fixture registration").hexdigest()
ARGS = [
    "--registration", "reg file", "--registration-sha256", PIN,
    "--ids", "ids", "--reply", "reply", "--proof=--expect-reject",
]
STATEMENT = f"(247, 0x474c0307, {bytes(32).hex()})"
VERDICT = (
    f"VERIFIED in {0:.3f} s (BOUND to the expectation in request) "
    f"statement={STATEMENT} DEV (private weights, not of record)"
)
OK = (
    f"[PROFILE] private-weights\nstatement version: {STATEMENT}\n"
    f"[VERIFIER-BUILD] stmt_dev=true\n{VERDICT}"
)
COMMON = """
import hashlib, os, sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
work = Path.cwd()
(root / "last").write_text(Path(__file__).name + "\\n" + str(work))
assert work.stat().st_mode & 0o777 == 0o700
assert root not in work.parents
assert not {"PATH", "TMPDIR", "ZKML_SKEL_KILL", "RAYON_NUM_THREADS"} & os.environ.keys()
print("child-only diagnostics", file=sys.stderr)
"""
EXPECT = """
reg, pin, template, ids, reply, out = sys.argv[1:]
assert [Path(p) for p in (reg, ids, reply)] == [root / p for p in ("reg file", "ids", "reply")]
assert pin == hashlib.sha256(Path(reg).read_bytes()).hexdigest()
assert template == "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"
assert out == "request" and not list(work.iterdir())
Path(out).write_bytes(Path(ids).read_bytes() + b":" + Path(reply).read_bytes())
Path(out + ".mr14").write_bytes(Path(reg).read_bytes())
"""
VERIFY = """
assert sys.argv[1:] == [str(root / "--expect-reject"), "--expect", "request",
                        "--registered-mr14", "request.mr14"]
assert Path("request").read_bytes() == b"1,2:3"
assert Path("request.mr14").read_bytes() == b"fixture registration"
"""


class RegisteredClient(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.script = self.root / "scripts" / "verify_registered.py"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).with_name(self.script.name), self.script)
        self.bin = self.root / "artifacts" / "bin"
        self.bin.mkdir(parents=True)
        for name, data in (("reg file", "fixture registration"), ("ids", "1,2"),
                           ("reply", "3"), ("--expect-reject", "fixture")):
            (self.root / name).write_text(data)
        self.stub("pt1_expect", EXPECT, "PT1_EXPECT_WRITTEN F7")
        self.stub("zkml_verify_file", VERIFY, OK)

    def stub(self, name, body, output, status=0):
        exe = self.bin / name
        exe.write_text(f"#!{sys.executable} -I\n" + COMMON + body +
                       f"\nprint({output!r})\nsys.exit({status})\n")
        exe.chmod(0o700)

    def check_cli(self, code, args=ARGS, last="zkml_verify_file"):
        trace = self.root / "last"
        trace.write_text("")
        result = subprocess.run(
            [sys.executable, "-I", self.script, *args], cwd=self.root, capture_output=True,
            env={"PATH": ".", "TMPDIR": str(self.root), "ZKML_SKEL_KILL": "1",
                 "RAYON_NUM_THREADS": "7"},
        )
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertEqual(result.stdout, b"" if code else b"VERIFIED BOUND DEV F7\n")
        self.assertNotIn(b"child-only", result.stderr)
        if code != 2:
            self.assertEqual(result.stderr, b"REFUSED\n" if code else b"")
        if last is None:
            self.assertEqual(trace.read_text(), "")
        else:
            tool, work = trace.read_text().splitlines()
            self.assertEqual(tool, last)
            self.assertFalse(Path(work).exists())

    def test_registered(self):
        self.check_cli(0)

    def test_invalid_options_never_run_tools(self):
        for args in (
            ARGS[:2] + ARGS[4:], ARGS[:-1], ARGS + ["--unbound"],
            ARGS + ["--expect-reject"], ARGS + ["--expect", "ids"],
            ARGS + ["--registered-mr14", "reply"], ARGS + ["--reply", "ids"],
            ARGS + ["--registration-sha256", PIN], [*ARGS[:-1], "--pro=--expect-reject"],
            [*ARGS[:3], "g" * 64, *ARGS[4:]], ARGS + ["--child-only\nVERIFIED"],
        ):
            with self.subTest(args=args):
                self.check_cli(2, args, last=None)

    def test_missing_input_or_package_tool(self):
        self.check_cli(1, [*ARGS[:-1], "--proof=absent"], last=None)
        (self.bin / "pt1_expect").rename(self.root / "pt1_expect")
        self.check_cli(1, last=None)

    def test_changed_registration(self):
        (self.root / "reg file").write_text("other registration")
        self.check_cli(1, last="pt1_expect")

    def test_expectation_failures_stop_before_verification(self):
        for extra, marker, status in (
            ("", "PT1_EXPECT_WRITTEN F7", 1),
            ("", "PT1_EXPECT_WRITTEN F6", 0),
            ('Path("request.mr14").unlink()', "PT1_EXPECT_WRITTEN F7", 0),
            ('Path("request").chmod(0o644)', "PT1_EXPECT_WRITTEN F7", 0),
            ('Path("request").write_bytes(b"")', "PT1_EXPECT_WRITTEN F7", 0),
        ):
            with self.subTest(extra=extra, marker=marker, status=status):
                self.stub("pt1_expect", EXPECT + extra, marker, status)
                self.check_cli(1, last="pt1_expect")

    def test_verdict_requires_success_and_matching_bound_dev_statement(self):
        for output in (
            "VERIFIED", VERDICT, OK.replace("VERIFIED", "NOT VERIFIED"),
            OK.replace("BOUND", "UNBOUND"), OK + " [test-support verifier build]",
            OK.replace("request", "elsewhere"), OK.replace("true", "false"),
            OK.replace("private-weights", "open"), OK.replace(" DEV", ""),
            OK.replace("247", "246"), OK.replace("474c0307", "474c0207"),
            OK.replace("0" * 64, "1" * 64, 1), OK + "\n" + VERDICT,
            "REFUSED\n" + OK, OK + "\nREFUSED", OK + "\nextra",
        ):
            with self.subTest(output=output):
                self.stub("zkml_verify_file", VERIFY, output)
                self.check_cli(1)
        self.stub("zkml_verify_file", VERIFY, OK, status=1)
        self.check_cli(1)
        self.stub("zkml_verify_file", VERIFY + 'print("REFUSED", file=sys.stderr)', OK)
        self.check_cli(1)


if __name__ == "__main__":
    unittest.main()
