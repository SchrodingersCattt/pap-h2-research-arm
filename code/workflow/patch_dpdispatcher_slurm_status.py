#!/usr/bin/env python3
"""Patch DPDispatcher 1.0.3 for Tianhe's transient squeue response."""

import hashlib
import sys
from pathlib import Path

INPUT_SHA256 = "23e54dcd1fc127bb55f10cdf98b8ea65eac033d024819fedf0fa59d9868d551e"
PATCHED_SHA256 = "be6014cee053fa97ce13285f011622204d9674a6214fc4b8d06da4fb9de07940"
OLD = b'''                or "Invalid user for SlurmUser" in err_str\n            ):'''
NEW = b'''                or "Invalid user for SlurmUser" in err_str\n                or "Unexpected message received" in err_str\n            ):'''

if len(sys.argv) != 2:
    raise SystemExit(f"usage: {Path(sys.argv[0]).name} PATH_TO_SLURM_PY")
target = Path(sys.argv[1])
data = target.read_bytes()
current = hashlib.sha256(data).hexdigest()
if current == PATCHED_SHA256:
    print(f"already patched: {target} ({current})")
    raise SystemExit(0)
if current != INPUT_SHA256:
    raise SystemExit(f"refusing unexpected source SHA256: {current}")
if data.count(OLD) != 1:
    raise SystemExit("expected exactly one Slurm status-error block")
updated = data.replace(OLD, NEW, 1)
result = hashlib.sha256(updated).hexdigest()
if result != PATCHED_SHA256:
    raise SystemExit(f"patched SHA256 mismatch: {result}")
target.write_bytes(updated)
print(f"patched: {target} ({current} -> {result})")
