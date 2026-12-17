#!/usr/bin/env python3
"""Render a multi-model NPT300 LAMMPS input for model-deviation estimation.

Based on render_npt300_input.py but accepts multiple frozen models and
generates a ``pair_style deepmd`` line with ``out_freq`` / ``out_file``.
The Kokkos ``deepmd/kk`` implementation only supports a single model. This
renderer takes explicit --models arguments rather than a single manifest path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True,
                        help="Path to npt300.yaml config")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--models", required=True, nargs="+",
                        help="Paths to frozen .pt2 model files (≥2)")
    parser.add_argument("--out-freq", type=int, default=1000,
                        help="Model deviation output frequency in steps")
    parser.add_argument("--out-file", default="model_devi.out",
                        help="Model deviation output filename")
    parser.add_argument("--relative", type=float, default=1.0,
                        help="Force-relative level l in eV/angstrom")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.models) < 2:
        raise ValueError("Model deviation requires at least 2 models")

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.material not in config["materials"]:
        raise ValueError(f"Unknown material: {args.material}")
    if args.seed not in config["seeds"]:
        raise ValueError(f"Unexpected seed: {args.seed}")

    structure_manifest_path = Path(config["structure_manifest"]).resolve()
    structure_manifest = json.loads(structure_manifest_path.read_text(encoding="utf-8"))
    structure = structure_manifest["materials"][args.material]
    if structure.get("full_sanity_status") != "passed":
        raise ValueError(f"Structure sanity did not pass: {args.material}")

    data_path = Path(structure["lammps_data"]).resolve()
    if sha256(data_path) != structure["lammps_data_sha256"]:
        raise ValueError("LAMMPS data SHA256 mismatch")

    model_paths = []
    model_hashes = []
    for mp in args.models:
        p = Path(mp).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model not found: {p}")
        model_paths.append(str(p))
        model_hashes.append(sha256(p))

    md = config["md"]
    expected_total = md["equilibration_steps"] + md["production_steps"]
    if expected_total != md["total_steps"]:
        raise ValueError("NPT step counts are inconsistent")
    timestep_ps = md["timestep_fs"] / 1000.0

    elements = structure["elements_by_lammps_type"]
    masses = structure["masses_by_lammps_type"]
    mass_lines = "\n".join(
        f"mass {index} {mass:.12g}"
        for index, mass in enumerate(masses, start=1)
    )
    element_map = " ".join(elements)
    models_str = " ".join(model_paths)
    text = f"""variable random_seed equal {args.seed}

units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {data_path}

{mass_lines}
pair_style deepmd {models_str} out_freq {args.out_freq} out_file {args.out_file} relative {args.relative:.10g}
pair_coeff * * {element_map}

neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
timestep {timestep_ps:.10g}

variable fmag atom sqrt(fx*fx+fy*fy+fz*fz)
compute fmax all reduce max v_fmag
thermo {md['thermo_every_steps']}
thermo_style custom step atoms temp pe ke etotal press vol density c_fmax
thermo_modify flush yes lost error

minimize 1.0e-6 1.0e-8 10000 100000
reset_timestep 0
velocity all create {md['temperature_K']:.10g} ${{random_seed}} mom yes rot yes dist gaussian

print "NPT300_MD_BEGIN"
fix npt300 all npt temp {md['temperature_K']:.10g} {md['temperature_K']:.10g} {md['thermostat_damping_ps']:.10g} iso {md['pressure_bar']:.10g} {md['pressure_bar']:.10g} {md['barostat_damping_ps']:.10g}
dump trajectory all custom {md['dump_every_steps']} trajectory.lammpstrj id type element xu yu zu
dump_modify trajectory element {element_map} sort id
restart {md['restart_every_steps']} restart.npt300.*

run {md['equilibration_steps']}
write_restart restart.equil-{md['equilibration_steps']}
run {md['production_steps']}

write_restart restart.final-{md['total_steps']}
undump trajectory
unfix npt300
"""

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    input_manifest = {
        "schema_version": 1,
        "campaign": "npt300",
        "model_id": args.model_id,
        "mode": "model-deviation",
        "material": args.material,
        "seed": args.seed,
        "ensemble": "NPT",
        "cell_coupling": md["cell_coupling"],
        "temperature_K": md["temperature_K"],
        "pressure_bar": md["pressure_bar"],
        "timestep_fs": md["timestep_fs"],
        "thermostat_damping_ps": md["thermostat_damping_ps"],
        "barostat_damping_ps": md["barostat_damping_ps"],
        "equilibration_steps": md["equilibration_steps"],
        "production_steps": md["production_steps"],
        "total_steps": md["total_steps"],
        "dump_every_steps": md["dump_every_steps"],
        "thermo_every_steps": md["thermo_every_steps"],
        "restart_every_steps": md["restart_every_steps"],
        "structure_manifest": str(structure_manifest_path),
        "lammps_data": str(data_path),
        "lammps_data_sha256": sha256(data_path),
        "models": [
            {"path": p, "sha256": h}
            for p, h in zip(model_paths, model_hashes)
        ],
        "model_devi_out_freq": args.out_freq,
        "model_devi_out_file": args.out_file,
        "model_devi_relative_force_level_eV_per_A": args.relative,
        "elements_by_lammps_type": elements,
        "lammps_input": str(output.resolve()),
    }
    output.with_name("input_manifest.json").write_text(
        json.dumps(input_manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
