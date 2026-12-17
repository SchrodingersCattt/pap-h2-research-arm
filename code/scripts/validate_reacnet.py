#!/usr/bin/env python3
"""Validate a ReacNet run manifest and every mapped artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _lib.contracts import sha256_file


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-manifest", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = Path(args.run_manifest).expanduser().resolve()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    required = {"schema_version", "campaign", "model", "variant", "items", "parameters", "records"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"{manifest}: missing fields {sorted(missing)}")
    if not payload["records"]:
        raise ValueError(f"{manifest}: no records")
    if Path(str(payload.get("output_root", manifest.parent))).resolve() != manifest.parent:
        raise ValueError(f"{manifest}: output_root does not match manifest directory")
    items = set(payload["items"])
    required_roles = {"species"}
    if items & {"reactions", "network", "report"}:
        required_roles.update({"reactions", "route", "moname"})
    identities = set()
    root = manifest.parent
    checked = 0
    for record in payload["records"]:
        identity = (
            str(record.get("material")),
            int(record.get("temperature_K")),
            int(record.get("seed")),
        )
        if identity in identities:
            raise ValueError(f"duplicate ReacNet record: {identity}")
        identities.add(identity)
        if not required_roles.issubset(record.get("sidecars", {})):
            raise ValueError(f"missing requested semantic sidecar for {identity}")
        trajectory = record.get("trajectory", {})
        trajectory_path = Path(trajectory.get("path", ""))
        if not trajectory_path.is_absolute():
            trajectory_path = root / trajectory_path
        if not trajectory_path.is_file() or trajectory_path.stat().st_size == 0:
            raise ValueError(f"missing trajectory: {trajectory_path}")
        if trajectory.get("sha256") and sha256_file(trajectory_path) != trajectory["sha256"]:
            raise ValueError(f"trajectory hash mismatch: {trajectory_path}")
        for role, item in record.get("sidecars", {}).items():
            path = Path(item.get("path", ""))
            if path.is_absolute():
                raise ValueError(f"sidecar path must be relative to output root: {path}")
            target = (root / path).resolve()
            if root not in target.parents:
                raise ValueError(f"sidecar escapes output root: {target}")
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"missing sidecar {role}: {target}")
            if item.get("sha256") and sha256_file(target) != item["sha256"]:
                raise ValueError(f"sidecar hash mismatch: {target}")
            checked += 1
        if record.get("returncode", 0) != 0:
            raise ValueError(f"non-zero ReacNet return code: {record}")
    print(json.dumps({"status": "valid", "records": len(payload["records"]), "artifacts": checked}, indent=2))


if __name__ == "__main__":
    main()
