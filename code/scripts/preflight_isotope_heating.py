#!/usr/bin/env python3
"""Validate H/D mass types, the electronic potential, and ReacNet inputs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment(env_root):
    env = os.environ.copy()
    env["PATH"] = f"{env_root / 'bin'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = ":".join([str(env_root / "kokkos/a800/lib"),
        str(env_root / "lib"), str(env_root / "lib/python3.12/site-packages/torch/lib"),
        env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env.update({"OMP_NUM_THREADS": "1", "DP_INTRA_OP_PARALLELISM_THREADS": "1",
                "DP_INTER_OP_PARALLELISM_THREADS": "1", "DP_INTERFACE_PREC": "high",
                "DP_CUDA_INFER": "2", "DP_AMP_INFER": "0", "DP_TF32_INFER": "0",
                "CUDA_VISIBLE_DEVICES": "0"})
    env.pop("PYTHONPATH", None)
    return env


def run_case(cmd, cwd, env, timeout, log_name):
    with (cwd / log_name).open("x", encoding="utf-8") as log:
        result = subprocess.run([str(x) for x in cmd], cwd=cwd, env=env,
                                stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"command exited {result.returncode}; inspect {cwd / log_name}")


def read_force_dump(path):
    with path.open(encoding="utf-8") as f:
        if f.readline().strip() != "ITEM: TIMESTEP":
            raise ValueError("invalid force dump")
        f.readline()
        if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError("invalid force dump count")
        n = int(f.readline())
        if not f.readline().startswith("ITEM: BOX BOUNDS"):
            raise ValueError("invalid force dump box")
        for _ in range(3):
            f.readline()
        columns = f.readline().split()[2:]
        needed = [columns.index(x) for x in ("id", "type", "x", "y", "z", "fx", "fy", "fz")]
        rows = []
        for _ in range(n):
            fields = f.readline().split()
            rows.append([float(fields[i]) for i in needed])
    rows = np.asarray(rows, dtype=float)
    return rows[np.argsort(rows[:, 0])]


def potential_from_log(path):
    lines = [match.group(1) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if (match := re.fullmatch(r"\s*KIE_POTENTIAL\s+([-+0-9.eE]+)\s*", line))]
    if len(lines) != 1:
        raise ValueError(f"expected one potential marker in {path}")
    return float(lines[0])


def render_run0(data, elements, masses, models):
    masses_text = "\n".join(f"mass {i} {mass:.12g}" for i, mass in enumerate(masses, 1))
    return f'''units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {data}
{masses_text}
pair_style deepmd {' '.join(models)} out_freq 1000 out_file model_devi.out relative 1.0
pair_coeff * * {' '.join(elements)}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
timestep 0.0001
thermo 1
thermo_style custom step atoms pe
thermo_modify format float %.17g
dump force all custom 1 forces.lammpstrj id type x y z fx fy fz
dump_modify force sort id format float %.17g
run 0
variable kie_potential equal pe
print "KIE_POTENTIAL ${{kie_potential}}"
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input_manifest.resolve()
    config = json.loads(input_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-preflight-input/v1":
        raise ValueError("unsupported preflight manifest")
    source = Path(config["source_lammps_data"])
    isotope = Path(config["isotope_lammps_data"])
    isotope_map = Path(config["isotope_map"])
    structures = Path(config["isotope_structures_manifest"])
    if sha256(source) != config["source_lammps_data_sha256"]:
        raise ValueError("baseline source hash mismatch")
    structure_data = json.loads(structures.read_text(encoding="utf-8"))["materials"][config["chemical_material"]]
    label_data = json.loads(isotope_map.read_text(encoding="utf-8"))
    if sha256(isotope) != structure_data["lammps_data_sha256"] or sha256(isotope) != label_data["output"]["sha256"]:
        raise ValueError("isotope structure hash mismatch")
    isotope_ids = set(map(int, label_data["selected_atom_ids_one_based"]))
    if len(isotope_ids) != int(config["expected_isotope_atoms"]):
        raise ValueError("unexpected number of labeled atoms")
    elements = structure_data["elements_by_lammps_type"]
    masses = structure_data["masses_by_lammps_type"]
    if elements != ["H", "C", "N", "O", "Cl", "K", "H"] or len(masses) != 7:
        raise ValueError("isotope potential type mapping is not the expected H/H map")
    if not (abs(float(masses[0]) - 1.008) < 1e-10 and abs(float(masses[6]) - 2.01410177812) < 1e-10):
        raise ValueError("isotope masses differ from the manifest")
    baseline_path = Path(config["baseline_input_manifest"])
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    models = []
    for item in baseline["models"]:
        path = Path(item["path"])
        if sha256(path) != item["sha256"]:
            raise ValueError(f"baseline deployment model hash mismatch: {path}")
        models.append(str(path))
    if len(models) != 4:
        raise ValueError("expected four matched baseline deployment models")

    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "input_manifest": {"path": str(input_path), "sha256": sha256(input_path)},
              "baseline_input_manifest": {"path": str(baseline_path), "sha256": sha256(baseline_path)},
              "models": baseline["models"]}
    status_path = out / "preflight_status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    env = environment(Path(config["environment_root"]))
    try:
        dumps, energies = {}, {}
        for label, data, symbol_map, mass_map in [
            ("H", source, elements[:6], masses[:6]), ("D", isotope, elements, masses),
        ]:
            case = out / f"run0-{label}"
            case.mkdir()
            (case / "in.lmp").write_text(render_run0(data, symbol_map, mass_map, models), encoding="utf-8")
            print(f"running {label} force comparison", flush=True)
            run_case([config["lammps"], "-in", "in.lmp"], case, env,
                     int(config["run_timeout_seconds"]), "lammps.stdout.log")
            dumps[label] = read_force_dump(case / "forces.lammpstrj")
            energies[label] = potential_from_log(case / "lammps.stdout.log")
        h, d = dumps["H"], dumps["D"]
        if h.shape != d.shape or h.shape[0] != int(config["expected_atoms"]):
            raise ValueError("force dumps do not contain the expected atom set")
        if not np.array_equal(h[:, 0], d[:, 0]) or not np.array_equal(h[:, 2:5], d[:, 2:5]):
            raise ValueError("run-0 inputs differ in atom IDs or positions")
        if set(d[d[:, 1] == 7, 0].astype(int)) != isotope_ids:
            raise ValueError("run-0 isotope IDs do not match the structure map")
        delta = d[:, 5:8] - h[:, 5:8]
        comparison = {"energy_difference_eV_per_atom": abs(energies["D"] - energies["H"]) / len(h),
                      "max_force_component_difference_eV_per_A": float(np.max(np.abs(delta))),
                      "rms_force_component_difference_eV_per_A": float(np.sqrt(np.mean(delta ** 2)))}
        if (comparison["energy_difference_eV_per_atom"] > config["max_energy_difference_eV_per_atom"] or
            comparison["max_force_component_difference_eV_per_A"] > config["max_force_difference_eV_per_A"] or
            comparison["rms_force_component_difference_eV_per_A"] > config["rms_force_difference_eV_per_A"]):
            raise ValueError(f"same-coordinate potential comparison failed: {comparison}")
        status["same_coordinate_comparison"] = comparison
        case = out / "short-D"
        case.mkdir()
        renderer = ROOT / "scripts/render_lammps_input_model_devi.py"
        cmd = [config["python"], str(renderer), "--manifest", str(structures),
               "--model-id", config["model"], "--material", config["chemical_material"],
               "--temperature", str(config["temperature_K"]), "--seed", str(config["seed"]),
               "--data", str(isotope), "--models", *models, "--output", str(case / "in.lmp")]
        print("rendering short D dynamics", flush=True)
        run_case(cmd, case, env, int(config["run_timeout_seconds"]), "renderer.stdout.log")
        input_file = case / "in.lmp"
        text = input_file.read_text(encoding="utf-8")
        replacements = {
            "minimize 1.0e-6 1.0e-8 10000 100000":
                f"minimize 1.0e-6 1.0e-8 {int(config['smoke_minimize_max_iterations'])} {int(config['smoke_minimize_max_evaluations'])}",
            "run 100000\n": f"run {int(config['smoke_npt_steps'])}\n",
            "run 1000000\n": f"run {int(config['smoke_nvt_steps'])}\n",
            "dump nvt_dump all custom 100 dump_nvt_freq-100.lammpstrj":
                f"dump nvt_dump all custom {int(config['smoke_dump_interval_steps'])} dump_nvt_freq-100.lammpstrj",
        }
        for before, after in replacements.items():
            if text.count(before) != 1:
                raise ValueError(f"baseline renderer changed: expected one {before!r}")
            text = text.replace(before, after, 1)
        input_file.write_text(text, encoding="utf-8")
        print("running short D dynamics", flush=True)
        run_case([config["lammps"], "-in", "in.lmp"], case, env,
                 int(config["run_timeout_seconds"]), "lammps.stdout.log")
        dump = case / "dump_nvt_freq-100.lammpstrj"
        if int(config["smoke_nvt_steps"]) % int(config["smoke_dump_interval_steps"]):
            raise ValueError("smoke NVT steps must be divisible by the dump interval")
        expected_frames = 1 + int(config["smoke_nvt_steps"]) // int(config["smoke_dump_interval_steps"])
        view_input = {"schema": "pap-h2.isotope-reacnet-view-input/v1", "sample_id": config["sample_id"],
                      "chemical_material": config["chemical_material"], "trajectory": str(dump),
                      "trajectory_sha256": sha256(dump), "isotope_map": str(isotope_map),
                      "isotope_map_sha256": sha256(isotope_map), "isotope_type": 7, "hydrogen_type": 1,
                      "expected_atoms": config["expected_atoms"], "expected_frames": expected_frames}
        view_input_path = out / "view_input.json"
        view_input_path.write_text(json.dumps(view_input, indent=2) + "\n", encoding="utf-8")
        print("preparing isotope-blind chemical view", flush=True)
        run_case([config["python"], str(ROOT / "scripts/prepare_isotope_reacnet_view.py"),
                  "--input-manifest", str(view_input_path), "--output-root", str(out / "view")],
                 out, env, int(config["run_timeout_seconds"]), "view.stdout.log")
        csv_path = out / "reacnet_input.csv"
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["campaign", "model", "variant", "material", "temperature_K", "seed", "trajectory", "expected_frames"])
            writer.writeheader()
            writer.writerow({"campaign": "heating", "model": config["model"],
                "variant": "reacnet-si01-10fs-dap2-nh-d-smoke", "material": config["chemical_material"],
                "temperature_K": config["temperature_K"], "seed": config["seed"],
                "trajectory": str(out / "view/canonical_h.lammpstrj"), "expected_frames": expected_frames})
        print("checking ReacNet species on normalized D trajectory", flush=True)
        cmd = [config["reacnet_python"], str(ROOT / "scripts/run_reacnet.py"),
               "--input-manifest", str(csv_path), "--output-dir", str(out / "reacnet"),
               "--structures-manifest", config["canonical_structures_manifest"],
               "--executable", config["reacnet"], "--items", "species", "--nproc", str(config["reacnet_processes"]),
               "--stepinterval", "1", "--ase-cutoff-mult", "1.2"]
        run_case(cmd, out, os.environ.copy(), int(config["run_timeout_seconds"]), "reacnet.stdout.log")
        species = out / "reacnet/sidecars" / config["chemical_material"] / f"T{config['temperature_K']}" / f"seed-{config['seed']}" / "species"
        generated = species.read_text(encoding="utf-8").splitlines()
        reference = Path(config["baseline_species"]).read_text(encoding="utf-8").splitlines()
        if len(generated) != expected_frames or generated[0].split(":", 1)[1].strip() != reference[0].split(":", 1)[1].strip():
            raise ValueError("ReacNet initial species do not match the H baseline")
        status.update({"status": "passed", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "short_dynamics_frames": len(generated), "initial_species_match": True,
                       "view_manifest_sha256": sha256(out / "view/view_manifest.json"),
                       "claim_boundary": "smoke test of classical mass mapping and species, not an isotope KIE"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (out / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
