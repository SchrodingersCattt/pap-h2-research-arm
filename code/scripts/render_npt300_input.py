#!/usr/bin/env python3
"""Render one continuous 300 K, 1 bar zero-shot NPT trajectory."""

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
    parser.add_argument("--config", required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.material not in config["materials"]:
        raise ValueError(f"Unknown material: {args.material}")
    if args.seed not in config["seeds"]:
        raise ValueError(f"Unexpected seed: {args.seed}")

    model_manifest_path = Path(config["model_manifest"]).resolve()
    model_manifest = yaml.safe_load(model_manifest_path.read_text(encoding="utf-8"))
    model_id = config["model_id"]
    model = model_manifest["models"][model_id]
    if model["status"] != "enabled":
        raise ValueError(f"Model {model_id} is not enabled")

    structure_manifest_path = Path(config["structure_manifest"]).resolve()
    structure_manifest = json.loads(structure_manifest_path.read_text(encoding="utf-8"))
    structure = structure_manifest["materials"][args.material]
    if structure.get("full_sanity_status") != "passed":
        raise ValueError(f"Structure sanity did not pass: {args.material}")

    data_path = Path(structure["lammps_data"]).resolve()
    if sha256(data_path) != structure["lammps_data_sha256"]:
        raise ValueError("LAMMPS data SHA256 mismatch")
    model_path = Path(model["path"]).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    md = config["md"]
    expected_total = md["equilibration_steps"] + md["production_steps"]
    if expected_total != md["total_steps"]:
        raise ValueError("NPT step counts are inconsistent")
    timestep_ps = md["timestep_fs"] / 1000.0
    expected_ps = md["total_steps"] * timestep_ps
    if abs(expected_ps - md["total_ps"]) > 1.0e-12:
        raise ValueError("NPT duration and timestep are inconsistent")

    elements = structure["elements_by_lammps_type"]
    masses = structure["masses_by_lammps_type"]
    mass_lines = "\n".join(
        f"mass {index} {mass:.12g}"
        for index, mass in enumerate(masses, start=1)
    )
    element_map = " ".join(elements)
    text = f"""variable model string {model_path}
variable random_seed equal {args.seed}

units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {data_path}

{mass_lines}
pair_style {model['pair_style']} ${{model}}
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
        "model_id": model_id,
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
        "production_start_step": md["equilibration_steps"],
        "total_steps": md["total_steps"],
        "dump_every_steps": md["dump_every_steps"],
        "thermo_every_steps": md["thermo_every_steps"],
        "restart_every_steps": md["restart_every_steps"],
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "structure_manifest": str(structure_manifest_path),
        "structure_manifest_sha256": sha256(structure_manifest_path),
        "lammps_data": str(data_path),
        "lammps_data_sha256": sha256(data_path),
        "model_manifest": str(model_manifest_path),
        "model_manifest_sha256": sha256(model_manifest_path),
        "model": str(model_path),
        "model_sha256": model["sha256"],
        "elements_by_lammps_type": elements,
        "lammps_input": str(output),
    }
    output.with_name("input_manifest.json").write_text(
        json.dumps(input_manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
