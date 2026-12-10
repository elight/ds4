#!/usr/bin/env python3
"""Fail only on ruff violations that are NOT in lint-baseline-ruff.txt.

Baseline lines look exactly like `ruff check --output-format concise .`
output (`path:line:col: CODE Message`). When you pay down debt, delete
the matching lines from the baseline so the ratchet can't loosen.

LINT-NEUTRAL BY DESIGN: no print() calls — a fork's own ruff config can
select flake8-print (T201), and the tool that carries the ratchet must
not itself become a new finding. Output goes to stderr.write only.
"""
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
baseline_path = root / "lint-baseline-ruff.txt"
baseline = {ln.strip() for ln in baseline_path.read_text().splitlines() if ln.strip()}

res = subprocess.run(
    ["ruff", "check", "--no-cache", "--quiet", "--output-format", "concise", "."],
    cwd=root, capture_output=True, text=True,
)
current = {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}
new = sorted(current - baseline)
if new:
    sys.stderr.write(f"NEW ruff violations ({len(new)}):\n")
    for n in new[:50]:
        sys.stderr.write("  " + n + "\n")
    sys.exit(1)
if len(current) < len(baseline):
    sys.stderr.write(f"note: {len(baseline) - len(current)} baseline violations are gone;"
                     " shrink lint-baseline-ruff.txt\n")
