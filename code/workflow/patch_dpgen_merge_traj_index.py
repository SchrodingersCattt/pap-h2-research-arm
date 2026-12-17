#!/usr/bin/env python3
"""Patch DP-GEN d481bfb8 merged-trajectory lookup for sparse task indices."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

UPSTREAM_SHA256 = "525dda45dde418c5eb445a61d85932d1e85e09df4e8e3ea61b90235dde7af7cf"
PATCHED_SHA256 = "500610def34184147ced72b1fed4f9f03ee2d7e41ec5657b20880308bcb52ef6"
REPLACEMENTS = (
    (
        b"        all_sys = []\n        trj_freq = None\n",
        b"        all_sys = {}\n        trj_freq = None\n",
    ),
    (
        b"                all_sys.append(all_sys_per_task)\n",
        b"                all_sys[int(os.path.basename(ii).split(chr(46))[-1])] = all_sys_per_task\n",
    ),
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} PATH_TO_DPGEN_RUN_PY")

    target = Path(sys.argv[1])
    data = target.read_bytes()
    before = digest(data)
    if before == PATCHED_SHA256:
        print(f"already patched: {target} ({before})")
        return 0
    if before != UPSTREAM_SHA256:
        raise SystemExit(f"refusing unexpected source SHA256: {before}")

    patched = data
    for old, new in REPLACEMENTS:
        if patched.count(old) != 1:
            raise SystemExit(f"expected exactly one occurrence of {old!r}")
        patched = patched.replace(old, new, 1)

    after = digest(patched)
    if after != PATCHED_SHA256:
        raise SystemExit(f"patched SHA256 mismatch: {after}")
    target.write_bytes(patched)
    print(f"patched: {target} ({before} -> {after})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
