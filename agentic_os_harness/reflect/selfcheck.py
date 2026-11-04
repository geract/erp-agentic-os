import os
import subprocess
from pathlib import Path

from agentic_os_harness.tools.format import ruby_bin

SCRIPT = Path(__file__).resolve().parents[2] / "extract" / "selfcheck.rb"
# self_check turns this prefix back into "the script failed", which is a different answer for the
# model than "your code violates a rule": trace 1dccc65d spent rounds hunting violations it had not made.
COULD_NOT_RUN = "selfcheck could not run on"


def check_paths(paths: list[str]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        # The model sends paths relative to the target repo, as every other tool takes them.
        proc = subprocess.run([ruby_bin(), str(SCRIPT), path], capture_output=True, text=True,
                              cwd=os.environ["ERP_ROOT"])
        if proc.returncode == 0:
            continue
        violations = [line for line in proc.stdout.splitlines() if line and line != "OK"]
        # selfcheck.rb prints its violations and exits 1; an exit with nothing on stdout is the
        # script itself failing, and reporting that as no violations passes unchecked code.
        findings.extend(violations or [f"{COULD_NOT_RUN} {path}: {proc.stderr.strip()[:200]}"])
    return findings
