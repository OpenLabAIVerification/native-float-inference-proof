"""Check one registered DEV F7 reply with the package's CPU tools."""

import argparse
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile


BIN = Path(__file__).resolve().parents[1] / "artifacts" / "bin"
TEMPLATE_SHA256 = "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"
VERDICT = re.compile(
    rb"^VERIFIED in \d+\.\d{3} s \(BOUND to the expectation in request\) "
    rb"statement=(\(247, 0x474c0307, [0-9a-f]{64}\)) "
    rb"DEV \(private weights, not of record\)\n\Z",
    re.MULTILINE,
)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # Argument errors can contain arbitrary file names.
        self.print_usage(sys.stderr)
        self.exit(2, "REFUSED: supply each option exactly once. See --help.\n")


def arguments():
    parser = Parser(prog="verify_registered.py", description=__doc__, allow_abbrev=False)
    for name, metavar, help_text in (
        ("registration", "PATH", "registration file to check against the pin"),
        ("registration-sha256", "HEX", "SHA-256 trusted independently before the request"),
        ("ids", "PATH", "your 4096 comma-separated prompt token IDs"),
        ("reply", "PATH", "one observed reply token ID"),
        ("proof", "PATH", "proof file"),
    ):
        parser.add_argument("--" + name, required=True, action="append",
                            metavar=metavar, help=help_text)
    args = vars(parser.parse_args())
    if any(len(values) != 1 for values in args.values()):
        parser.error("duplicate option")
    pin = args.pop("registration_sha256")[0]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", pin):
        parser.exit(2, "REFUSED: expected 64 hexadecimal digits for the registration pin.\n")
    return pin, {name: Path(values[0]).absolute() for name, values in args.items()}


def run(work, tool, *args):
    child = subprocess.run(
        [BIN / tool, *args], cwd=work, env={}, umask=0o077, stdin=subprocess.DEVNULL,
        capture_output=True, check=True,
    )
    # The verifier also writes routine diagnostics to stderr.
    if b"VERIFIED" in child.stderr or re.search(
        rb"refus|unbound|test[-_ ]support|test seam|stmt_dev=false",
        child.stdout + b"\n" + child.stderr, re.IGNORECASE,
    ):
        raise ValueError
    return child.stdout


def bound(log):
    match = VERDICT.search(log)
    if not match or log.count(b"VERIFIED") != 1:
        return False
    headers = (b"[PROFILE]", b"statement version:", b"[VERIFIER-BUILD]")
    return [line for line in log.split(b"\n") if line.startswith(headers)] == [
        b"[PROFILE] private-weights",
        b"statement version: " + match[1],
        b"[VERIFIER-BUILD] stmt_dev=true",
    ]


def main():
    try:
        pin, paths = arguments()
        if not all(path.is_file() for path in paths.values()):
            raise ValueError
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="fasr-") as work:
            result = run(work, "pt1_expect", paths["registration"], pin, TEMPLATE_SHA256,
                         paths["ids"], paths["reply"], "request")
            if result != b"PT1_EXPECT_WRITTEN F7\n":
                raise ValueError
            for name in ("request", "request.mr14"):
                info = (Path(work) / name).lstat()
                if info.st_mode != (stat.S_IFREG | 0o600) or not info.st_size:
                    raise ValueError
            log = run(work, "zkml_verify_file", paths["proof"], "--expect", "request",
                      "--registered-mr14", "request.mr14")
            if not bound(log):
                raise ValueError
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("REFUSED", file=sys.stderr)
        return 1
    print("VERIFIED BOUND DEV F7")
    return 0


if __name__ == "__main__":
    sys.exit(main())
