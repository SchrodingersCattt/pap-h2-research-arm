#!/usr/bin/env python3
"""Transfer final Opt geometries into staged Freq inputs, optionally by material."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read_last_xyz(path: Path):
    lines = path.read_text().splitlines()
    cursor = 0
    last = None
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        n = int(lines[cursor].strip())
        block = lines[cursor + 2:cursor + 2 + n]
        if len(block) != n:
            break
        last = [line.split()[:4] for line in block]
        cursor += n + 2
    if last is None:
        raise ValueError(f"No XYZ frame in {path}")
    return last

def replace_geometry(inp: Path, atoms) -> None:
    lines = inp.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("* xyz "))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "*")
    lines[start + 1:end] = [
        f"  {element:<2s} {float(x):16.8f} {float(y):16.8f} {float(z):16.8f}"
        for element, x, y, z in atoms
    ]
    inp.write_text("\n".join(lines) + "\n")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=["all", "shared", "DAP-2", "PAP-2", "PAP-H2"], default="all")
    args = parser.parse_args()
    manifest = json.loads((HERE / "inputs" / "calculation_manifest.json").read_text())
    by_name = {(item["material"], item["name"], item["stage"]): item for item in manifest["species"]}
    updated = 0
    for item in manifest["species"]:
        if item["stage"] != "freq" or "opt_name" not in item:
            continue
        if args.material != "all" and item["material"] != args.material:
            continue
        opt = by_name[(item["material"], item["opt_name"], "opt")]
        xyz = HERE / opt["xyz"]
        if not xyz.exists():
            continue
        replace_geometry(HERE / item["input"], read_last_xyz(xyz))
        updated += 1
    print(f"Updated {updated} Freq geometries for {args.material}")

if __name__ == "__main__":
    main()
