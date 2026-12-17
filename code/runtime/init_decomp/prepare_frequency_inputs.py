#!/usr/bin/env python3
"""Replace frequency-stage coordinates with final Stage-1 ORCA geometries."""

from __future__ import annotations

import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
SPECIES = HERE / "species"


def final_geometry(output: Path) -> list[tuple[str, float, float, float]]:
    text = output.read_text(errors="replace")
    marker = "CARTESIAN COORDINATES (ANGSTROEM)"
    if marker not in text:
        raise ValueError(f"no Cartesian geometry block in {output}")
    block = text.rsplit(marker, maxsplit=1)[1].splitlines()[1:]
    atoms = []
    for line in block:
        fields = line.split()
        if not fields:
            break
        if fields[0].startswith("-"):
            break
        if len(fields) != 4 or fields[0] not in {"H", "C", "N", "O", "Cl", "K"}:
            continue
        atoms.append((fields[0], float(fields[1]), float(fields[2]), float(fields[3])))
    if not atoms:
        raise ValueError(f"empty Cartesian geometry block in {output}")
    return atoms


def replace_coordinates(input_path: Path, atoms: list[tuple[str, float, float, float]]) -> None:
    lines = input_path.read_text().splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("* xyz "))
    end = next(index for index in range(start + 1, len(lines)) if lines[index].strip() == "*")
    charge_mult = lines[start]
    coordinate_lines = [line for line in lines[start + 1 : end] if len(line.split()) == 4 and line.split()[0] in {"H", "C", "N", "O", "Cl", "K"}]
    expected = [line.split()[0] for line in coordinate_lines]
    if expected != [atom[0] for atom in atoms]:
        raise ValueError(f"element ordering mismatch in {input_path}: {expected} != {[atom[0] for atom in atoms]}")
    replacement = [charge_mult]
    replacement.extend(f"  {element:<2s} {x:16.8f} {y:16.8f} {z:16.8f}" for element, x, y, z in atoms)
    replacement.append("*")
    input_path.write_text("\n".join(lines[:start] + replacement + lines[end + 1 :]) + "\n")


def main() -> None:
    manifest = json.loads((INPUTS / "calculation_manifest.json").read_text())
    optimized = {
        item["name"]: item
        for item in manifest["species"]
        if item["stage"] == "opt"
    }
    prepared = 0
    for item in manifest["species"]:
        if item["stage"] != "freq":
            continue
        opt_item = optimized[item["opt_name"]]
        opt_output = HERE / Path(opt_item["input"]).with_suffix(".out")
        freq_input = HERE / item["input"]
        if not opt_output.exists() or "ORCA TERMINATED NORMALLY" not in opt_output.read_text(errors="replace"):
            raise RuntimeError(f"optimization is incomplete: {opt_output}")
        atoms = final_geometry(opt_output)
        replace_coordinates(freq_input, atoms)
        prepared += 1
    print(f"Prepared {prepared} frequency inputs from completed optimizations")


if __name__ == "__main__":
    main()