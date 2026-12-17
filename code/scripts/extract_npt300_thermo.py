#!/usr/bin/env python3
"""Extract the NPT300 MD thermo segment from a LAMMPS log into CSV."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


FIELDS = (
    "step",
    "atoms",
    "temperature_K",
    "potential_energy_eV",
    "kinetic_energy_eV",
    "total_energy_eV",
    "pressure_bar",
    "volume_A3",
    "density_g_cm3",
    "maximum_force_eV_A",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-final-step", required=True, type=int)
    args = parser.parse_args()

    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    marker = "NPT300_MD_BEGIN"
    if marker not in text:
        raise ValueError(f"Missing log marker: {marker}")
    md_text = text.rsplit(marker, 1)[1]

    rows: dict[int, list[float]] = {}
    for line in md_text.splitlines():
        fields = line.split()
        if len(fields) != len(FIELDS) or not re.fullmatch(r"\d+", fields[0]):
            continue
        values = [float(value) for value in fields]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite thermo row: {line}")
        rows[int(values[0])] = values

    if args.expected_final_step not in rows:
        raise ValueError(f"Missing final thermo step {args.expected_final_step}")
    with Path(args.output).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for step in sorted(rows):
            writer.writerow(rows[step])


if __name__ == "__main__":
    main()
