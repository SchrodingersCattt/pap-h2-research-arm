#!/usr/bin/env python3
"""Run ReacNetGenerator with xu/yu/zu headers adapted in a temporary copy."""
from __future__ import annotations
import shutil
import subprocess
import sys
from pathlib import Path

SIDECARS = (".species", ".reactionabcd", ".route", ".moname", ".molecules.csv", ".reactionevent.csv")

def main() -> int:
    argv = list(sys.argv[1:])
    if "-i" not in argv:
        raise SystemExit("adapter requires ReacNet -i input")
    index = argv.index("-i")
    if index + 1 >= len(argv):
        raise SystemExit("missing input after -i")
    input_name = argv[index + 1]
    source = Path(input_name)
    if not source.is_file():
        raise FileNotFoundError(source)
    header = None
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ITEM: ATOMS"):
                header = line
                break
    real = "/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/reacnetgenerator"
    if header is None or "xu" not in header:
        return subprocess.run([real, *argv], check=False).returncode
    normalized = source.with_name(source.name + ".normalized")
    with source.open("r", encoding="utf-8", errors="replace") as src, normalized.open("w", encoding="utf-8") as dst:
        for line in src:
            if line.startswith("ITEM: ATOMS"):
                line = line.replace("xu yu zu", "x y z")
            dst.write(line)
    adapted = list(argv)
    adapted[index + 1] = normalized.name
    result = subprocess.run([real, *adapted], check=False)
    for suffix in SIDECARS:
        generated = Path(normalized.name + suffix)
        target = Path(source.name + suffix)
        if generated.is_file():
            if target.exists():
                target.unlink()
            generated.replace(target)
    normalized.unlink(missing_ok=True)
    return result.returncode

if __name__ == "__main__":
    raise SystemExit(main())
