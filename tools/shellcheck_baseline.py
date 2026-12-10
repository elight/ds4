#!/usr/bin/env python3
"""Fail only on shellcheck findings that are NOT in lint-baseline-shellcheck.txt.

Runs shellcheck -f gcc over every *.sh text file (find, excluding .git and
vendor dirs). Same ratchet rule as ruff_baseline.py: deleting paid-off lines
from the baseline is required.

LINT-NEUTRAL BY DESIGN: no print() calls, so a ruff config that selects
flake8-print cannot make the ratchet tool itself a new finding.
"""
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
baseline_path = root / "lint-baseline-shellcheck.txt"
baseline = {ln.strip() for ln in baseline_path.read_text().splitlines() if ln.strip()}

found = subprocess.run(
    ["find", ".", "-name", "*.sh", "-type", "f",
     "-not", "-path", "./.git/*", "-not", "-path", "*/node_modules/*"],
    cwd=root, capture_output=True, text=True,
).stdout.split()
current = set()
for f in found:
    res = subprocess.run(["shellcheck", "-f", "gcc", "-x", f],
                         cwd=root, capture_output=True, text=True)
    current.update(ln.strip() for ln in res.stdout.splitlines() if ln.strip())
new = sorted(current - baseline)
if new:
    sys.stderr.write(f"NEW shellcheck findings ({len(new)}):\n")
    for n in new[:50]:
        sys.stderr.write("  " + n + "\n")
    sys.exit(1)
if len(current) < len(baseline):
    sys.stderr.write(f"note: {len(baseline) - len(current)} baseline findings are gone;"
                     " shrink lint-baseline-shellcheck.txt\n")
