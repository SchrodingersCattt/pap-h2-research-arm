#!/usr/bin/env python3
"""Calculate auditable PXRD references for the ZWJ experimental scans."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Structure


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gaussian(grid: np.ndarray, center: float, fwhm: float) -> np.ndarray:
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return np.exp(-0.5 * ((grid - center) / sigma) ** 2)


def reflection_rows(
    material: str,
    structure: Structure,
    wavelength: float,
    component: str,
    two_theta_range: tuple[float, float],
) -> tuple[list[dict], list[tuple[float, float]]]:
    pattern = XRDCalculator(wavelength=wavelength, symprec=0).get_pattern(
        structure, two_theta_range=two_theta_range, scaled=False
    )
    maximum = max(pattern.y)
    rows = []
    for angle, intensity, hkls, d_spacing in zip(pattern.x, pattern.y, pattern.hkls, pattern.d_hkls):
        for item in hkls:
            h, k, l = item["hkl"]
            rows.append(
                {
                    "material": material,
                    "radiation_component": component,
                    "wavelength_A": wavelength,
                    "two_theta_deg": angle,
                    "intensity_raw": intensity,
                    "intensity_relative_percent": 100.0 * intensity / maximum,
                    "h": h,
                    "k": k,
                    "l": l,
                    "multiplicity": item["multiplicity"],
                    "d_spacing_A": d_spacing,
                }
            )
    peaks = [(float(angle), float(intensity)) for angle, intensity in zip(pattern.x, pattern.y)]
    return rows, peaks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = (root / args.config).resolve() if not args.config.is_absolute() else args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = (root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    minimum = float(config["two_theta"]["min_deg"])
    maximum = float(config["two_theta"]["max_deg"])
    step = float(config["two_theta"]["step_deg"])
    grid = np.round(np.arange(minimum, maximum + step / 2, step), 8)
    fwhm = float(config["broadening"]["fwhm_deg_2theta"])
    radiation = config["radiation"]
    included = [(name, spec) for name, spec in radiation.items() if float(spec["relative_weight"]) > 0]

    all_reflections: list[dict] = []
    pattern_rows: list[dict] = []
    structure_records = []
    for material in ("DAP-2", "PAP-2", "PAP-H2"):
        source = (root / config["structures"][material]).resolve()
        structure = Structure.from_file(source)
        component_rows: dict[str, list[dict]] = {}
        curve = np.zeros_like(grid)
        for component, spec in included:
            rows, peaks = reflection_rows(
                material,
                structure,
                float(spec["wavelength_A"]),
                component,
                (minimum, maximum),
            )
            component_rows[component] = rows
            all_reflections.extend(rows)
            for angle, intensity in peaks:
                curve += float(spec["relative_weight"]) * intensity * gaussian(
                    grid, angle, fwhm
                )
        curve /= curve.max()
        for angle, intensity in zip(grid, curve):
            pattern_rows.append(
                {"material": material, "two_theta_deg": angle, "intensity_normalized": intensity}
            )
        structure_records.append(
            {
                "material": material,
                "path": source.relative_to(root).as_posix(),
                "sha256": sha256(source),
                **config["csd_identifiers"][material],
                "formula": structure.composition.formula,
                "space_group": structure.get_space_group_info()[0],
                "space_group_number": structure.get_space_group_info()[1],
                "sites": len(structure),
                "kalpha1_reflection_groups": len(component_rows["Kalpha1"]),
            }
        )

    patterns_path = output_dir / "simulated_patterns.csv"
    with patterns_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pattern_rows[0]))
        writer.writeheader()
        writer.writerows(pattern_rows)
    reflections_path = output_dir / "bragg_reflections.csv"
    with reflections_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_reflections[0]))
        writer.writeheader()
        writer.writerows(all_reflections)

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {"path": config_path.relative_to(root).as_posix(), "sha256": sha256(config_path)},
        "structures": structure_records,
        "csd_query_provenance": config["csd_query_provenance"],
        "software": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "pymatgen": version("pymatgen"),
        },
        "radiation": radiation,
        "two_theta": config["two_theta"],
        "broadening": config["broadening"],
        "bragg_ticks": config["bragg_ticks"],
        "experimental_scans": config["experimental_scans"],
        "outputs": [
            {"path": patterns_path.relative_to(root).as_posix(), "sha256": sha256(patterns_path), "rows": len(pattern_rows)},
            {"path": reflections_path.relative_to(root).as_posix(), "sha256": sha256(reflections_path), "rows": len(all_reflections)},
        ],
        "claim_limits": [
            "Calculated intensities are normalized display references, not phase-fraction fits.",
            "Gaussian FWHM is display-only and is not an instrumental, size, or strain refinement.",
            "Kbeta is excluded because the instrument export does not report a residual Kbeta fraction.",
            "The PAP-H2 source block is labeled 378 K but its internal temperature tags report 293(2) K and its cation is disordered.",
        ],
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()