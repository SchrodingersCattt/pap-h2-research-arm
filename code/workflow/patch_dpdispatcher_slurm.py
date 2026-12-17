#!/usr/bin/env python3

"""Patch DPDispatcher 1.0.3 for Tianhe's transient sbatch response."""

import argparse
import hashlib
from pathlib import Path

UPSTREAM_SHA256 = "6bf0bab404ed9699672ff188b41365c56750eb3dc79283c15132fd4e8d182c09"
PATCHED_SHA256 = "23e54dcd1fc127bb55f10cdf98b8ea65eac033d024819fedf0fa59d9868d551e"
OLD = """                or "Slurm temporarily unable to accept job, sleeping and retrying"
                in err_str
            ):"""
NEW = """                or "Slurm temporarily unable to accept job, sleeping and retrying"
                in err_str
                or "Unexpected message received" in err_str
            ):"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "target",
        nargs="?",
        default=".venv/lib/python3.12/site-packages/dpdispatcher/machines/slurm.py",
    )
    args = parser.parse_args()
    target = Path(args.target)
    current = digest(target)

    if current == PATCHED_SHA256:
        print(f"already patched: {target}")
        return
    if current != UPSTREAM_SHA256:
        raise RuntimeError(f"unexpected input hash for {target}: {current}")

    source = target.read_text()
    if source.count(OLD) != 1:
        raise RuntimeError("expected DPDispatcher Slurm block not found exactly once")
    target.write_text(source.replace(OLD, NEW, 1))

    result = digest(target)
    if result != PATCHED_SHA256:
        raise RuntimeError(f"patched hash mismatch: {result}")
    print(f"patched: {target}")


if __name__ == "__main__":
    main()
