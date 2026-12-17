#!/usr/bin/env python3
"""Verify that DOCX manifests reference the current canonical figure bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()

    failed = False
    for manifest_path in args.manifests:
        manifest_failed = False
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        for figure in payload.get("figures", []):
            source = Path(figure["path"])
            expected = figure["sha256"]
            if not source.is_file():
                print(f"FAIL {manifest_path}: missing {figure['label']} source {source}")
                failed = True
                manifest_failed = True
                continue
            actual = sha256(source)
            if actual != expected:
                print(
                    f"FAIL {manifest_path}: stale {figure['label']} source hash "
                    f"{expected} != current {actual} ({source})"
                )
                failed = True
                manifest_failed = True
        if not manifest_failed:
            print(f"PASS {manifest_path}: all recorded figure hashes are current")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())