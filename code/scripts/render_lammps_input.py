#!/usr/bin/env python3
"""Render one deterministic LAMMPS input from the verified structure manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--temperature", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["materials"][args.material]
    data_path = Path(args.data).resolve()
    model_path = Path(args.model).resolve()
    elements = record["elements_by_lammps_type"]
    masses = record["masses_by_lammps_type"]
    if sha256(data_path) != record["lammps_data_sha256"]:
        raise ValueError("LAMMPS data SHA256 mismatch")

    mass_lines = "\n".join(
        f"mass {index} {mass:.12g}"
        for index, mass in enumerate(masses, start=1)
    )
    element_map = " ".join(elements)
    text = f"""variable model string {model_path}
variable target_temp equal {args.temperature}
variable random_seed equal {args.seed}

units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {data_path}

{mass_lines}
pair_style deepmd/kk ${{model}}
pair_coeff * * {element_map}

neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
timestep 0.0001

variable fmag atom sqrt(fx*fx+fy*fy+fz*fz)
compute fmax all reduce max v_fmag
thermo 1000
thermo_style custom step atoms temp pe ke etotal press vol density c_fmax
thermo_modify flush yes lost error

minimize 1.0e-6 1.0e-8 10000 100000
velocity all create 300.0 ${{random_seed}} mom yes rot yes dist gaussian

fix npt_eq all npt temp 300.0 300.0 0.01 iso 1.0 1.0 0.1
dump npt_dump all custom 1000 dump_npt_freq-1000.lammpstrj id type element x y z
dump_modify npt_dump element {element_map} sort id
restart 100000 restart.npt.*
run 100000
unfix npt_eq
undump npt_dump
write_restart restart.npt_final

reset_timestep 0
fix nvt_prod all nvt temp ${{target_temp}} ${{target_temp}} 0.01
dump nvt_dump all custom 100 dump_nvt_freq-100.lammpstrj id type element x y z
dump_modify nvt_dump element {element_map} sort id
restart 100000 restart.nvt.*
run 1000000
unfix nvt_prod
undump nvt_dump
write_restart restart.nvt_final
"""
    output = Path(args.output)
    output.write_text(text, encoding="utf-8")
    input_manifest = {
        "material": args.material,
        "temperature_K": args.temperature,
        "seed": args.seed,
        "structure_manifest": str(manifest_path),
        "structure_manifest_sha256": sha256(manifest_path),
        "lammps_data": str(data_path),
        "lammps_data_sha256": sha256(data_path),
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "elements_by_lammps_type": elements,
        "lammps_input": str(output.resolve()),
    }
    output.with_name("input_manifest.json").write_text(
        json.dumps(input_manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
