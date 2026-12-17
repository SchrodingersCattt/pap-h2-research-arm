#!/usr/bin/env python3
"""Validate figure manifests against plot-ready CSV inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _lib.contracts import repository_root, sha256_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure-manifest", required=True)
    args = p.parse_args()
    path = Path(args.figure_manifest).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("files"):
        raise ValueError(f"no rendered files in {path}")
    for item in payload["files"]:
        target = Path(item["path"])
        if not target.is_absolute():
            candidates = (repository_root() / target, path.parent / target)
            target = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError(f"missing rendered file: {target}")
        if item.get("sha256") and sha256_file(target) != item["sha256"]:
            raise ValueError(f"rendered file hash mismatch: {target}")
    print(json.dumps({"status": "valid", "files": len(payload["files"])}, indent=2))


if __name__ == "__main__":
    main()
