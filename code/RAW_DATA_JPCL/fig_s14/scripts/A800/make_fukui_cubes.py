#!/usr/bin/env python3
"""Subtract same-grid ORCA electron-density cube files into Fukui fields."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA_ROOT = ROOT / "data" / "fukui" / "isolated-cations" / "pbe0-d3bj-vertical"
FIG_ROOT = ROOT / "figures" / "fukui" / "isolated-cations"
MATERIALS = {"DAP-2": "H2DABCO2p", "PAP-2": "H2pz2p", "PAP-H2": "H2hpz2p"}


def read_cube(path: Path):
    lines = path.read_text(errors="replace").splitlines()
    natoms = abs(int(lines[2].split()[0]))
    counts = [int(lines[i].split()[0]) for i in (3, 4, 5)]
    nvalues = math.prod(abs(x) for x in counts)
    header_end = 6 + natoms
    meta = lines[:header_end]
    vectors = [[float(x) for x in lines[i].split()[1:4]] for i in (3, 4, 5)]
    determinant = (
        vectors[0][0] * (vectors[1][1] * vectors[2][2] - vectors[1][2] * vectors[2][1])
        - vectors[0][1] * (vectors[1][0] * vectors[2][2] - vectors[1][2] * vectors[2][0])
        + vectors[0][2] * (vectors[1][0] * vectors[2][1] - vectors[1][1] * vectors[2][0])
    )
    values = []
    for line in lines[header_end:]:
        values.extend(float(x) for x in line.split())
    if len(values) != nvalues:
        raise ValueError(f"{path}: expected {nvalues} grid values, found {len(values)}")
    return meta, values, counts, abs(determinant)


def write_cube(path: Path, meta: list[str], values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = list(meta)
    for i in range(0, len(values), 6):
        lines.append(" ".join(f"{x: .8e}" for x in values[i:i + 6]))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    out_root = FIG_ROOT / "cubes"
    out_root.mkdir(parents=True, exist_ok=True)
    selections = []
    normalization = {}
    for material, parent in MATERIALS.items():
        state_dir = HERE / "states" / material
        paths = {
            "parent": next(state_dir.joinpath("parent").glob("*.eldens.cube")),
            "electron_added": next(state_dir.joinpath("electron_added").glob("*.eldens.cube")),
            "electron_removed": next(state_dir.joinpath("electron_removed").glob("*.eldens.cube")),
        }
        meta_p, rho_p, counts_p, voxel = read_cube(paths["parent"])
        meta_a, rho_a, counts_a, voxel_a = read_cube(paths["electron_added"])
        meta_r, rho_r, counts_r, voxel_r = read_cube(paths["electron_removed"])
        if meta_p != meta_a or meta_p != meta_r or counts_p != counts_a or counts_p != counts_r:
            raise SystemExit(f"grid mismatch for {material}")
        if abs(voxel - voxel_a) > 1e-12 or abs(voxel - voxel_r) > 1e-12:
            raise SystemExit(f"voxel mismatch for {material}")
        values = {
            "fplus": [a - b for a, b in zip(rho_a, rho_p)],
            "fminus": [a - b for a, b in zip(rho_p, rho_r)],
            "fzero": [(a - b) / 2.0 for a, b in zip(rho_a, rho_r)],
            "dual_descriptor": [a - 2.0 * b + c for a, b, c in zip(rho_a, rho_p, rho_r)],
        }
        material_out = out_root / material
        for name, data in values.items():
            write_cube(material_out / f"{name}.cube", meta_p, data)
        integrals = {name: sum(data) * voxel for name, data in values.items()}
        normalization[material] = integrals
        site_csv = DATA_ROOT / "site_fukui.csv"
        rows = [r for r in csv.DictReader(site_csv.open()) if r["material"] == material and r["scheme"] == "Hirshfeld"]
        best_plus = max(rows, key=lambda r: float(r["endpoint_mean_f_plus"]))
        best_minus = max(rows, key=lambda r: float(r["endpoint_mean_f_minus"]))
        selections.extend([
            {"material": material, "descriptor": "f_plus", "site_id": best_plus["site_id"],
             "site_class": best_plus["site_class"], "cube": str(material_out / "fplus.cube")},
            {"material": material, "descriptor": "f_minus", "site_id": best_minus["site_id"],
             "site_class": best_minus["site_class"], "cube": str(material_out / "fminus.cube")},
        ])
        if abs(integrals["fplus"] - 1.0) > 0.05 or abs(integrals["fminus"] - 1.0) > 0.05 or abs(integrals["dual_descriptor"]) > 0.05:
            raise SystemExit(f"cube Fukui normalization failed for {material}: {integrals}")
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    with (FIG_ROOT / "surface_selection.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(selections[0]))
        writer.writeheader()
        writer.writerows(selections)
    cube_manifest = {
        "method": "ORCA electron-density grid subtraction",
        "grid_policy": "same parent/+1/+3 ORCA cube metadata required",
        "materials": list(MATERIALS),
        "products": selections,
        "normalization_integrals": normalization,
        "input_hashes": {},
    }
    for material in MATERIALS:
        for name in ("fplus", "fminus", "fzero", "dual_descriptor"):
            path = FIG_ROOT / "cubes" / material / f"{name}.cube"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            cube_manifest["input_hashes"][f"{material}/{name}.cube"] = digest
    (FIG_ROOT / "cube_manifest.json").write_text(json.dumps(cube_manifest, indent=2) + "\n")
    print(f"Wrote {len(selections) * 2} representative descriptor references and {len(MATERIALS) * 4} Fukui cubes")


if __name__ == "__main__":
    main()
