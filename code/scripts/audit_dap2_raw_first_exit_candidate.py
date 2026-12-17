"""Check raw-coordinate isotope/bond geometry for one first-exit candidate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from ase.geometry import find_mic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
from legacy_npt300 import iter_lammps_dump  # noqa: E402


TYPE_TO_LABEL = {1: "H", 2: "C", 3: "N", 4: "O", 5: "Cl", 6: "K", 7: "D"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_table(table_path: Path, manifest_path: Path, relative_path: str,
                 required_item: str | None = None) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if required_item and required_item not in manifest.get("items", []):
        raise ValueError(f"{manifest_path} lacks required item {required_item}")
    records = [row for row in manifest.get("tables", []) if row.get("path") == relative_path]
    if len(records) != 1 or not table_path.is_file() or sha256(table_path) != records[0].get("sha256"):
        raise ValueError(f"table does not match its source analysis manifest: {table_path}")
    return manifest


def minimum_image(vector: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    displacement, distance = find_mic(vector, cell, pbc=pbc)
    return np.asarray(displacement, dtype=float), np.asarray(distance, dtype=float)


def geometry_row(frame, frame_index: int, atom_id: int, config: dict) -> dict:
    types = np.asarray(frame.atom_types, dtype=int)
    positions = np.asarray(frame.positions, dtype=float)
    cell = np.asarray(frame.cell, dtype=float)
    pbc = np.ones(3, dtype=bool)
    h_index = atom_id - 1
    if h_index < 0 or h_index >= len(types) or int(h_index + 1) != atom_id:
        raise ValueError(f"candidate atom ID {atom_id} is outside sorted 1..N IDs")
    atom_type = int(types[h_index])
    if atom_type not in TYPE_TO_LABEL:
        raise ValueError(f"unexpected atom type {atom_type} for atom {atom_id}")
    n_indices = np.flatnonzero(types == 3)
    o_indices = np.flatnonzero(types == 4)
    cl_indices = np.flatnonzero(types == 5)
    hpos = positions[h_index]
    n_vec, n_dist = minimum_image(positions[n_indices] - hpos, cell, pbc)
    o_vec, o_dist = minimum_image(positions[o_indices] - hpos, cell, pbc)
    ni = int(np.argmin(n_dist))
    oi = int(np.argmin(o_dist))
    n_index, o_index = int(n_indices[ni]), int(o_indices[oi])
    cl_vec, cl_dist = minimum_image(positions[cl_indices] - positions[o_index], cell, pbc)
    ci = int(np.argmin(cl_dist))
    cl_index = int(cl_indices[ci])
    _, all_cl_o_dist = minimum_image(positions[o_indices] - positions[cl_index], cell, pbc)
    clo_count = int(np.count_nonzero(all_cl_o_dist <= float(config["cl_o_bond_cutoff_A"])))
    h_to_n, _ = minimum_image(positions[n_index] - hpos, cell, pbc)
    h_to_o, _ = minimum_image(positions[o_index] - hpos, cell, pbc)
    denom = float(np.linalg.norm(h_to_n) * np.linalg.norm(h_to_o))
    angle = np.nan if denom <= 0 else float(np.degrees(np.arccos(np.clip(np.dot(h_to_n, h_to_o) / denom, -1.0, 1.0))))
    distance_n = float(n_dist[ni])
    distance_o = float(o_dist[oi])
    cl_o = float(cl_dist[ci])
    return {
        "frame_index": int(frame_index), "timestep": int(frame.timestep),
        "time_fs": float(frame_index) * float(config["frame_fs"]),
        "candidate_atom_id_one_based": atom_id, "lammps_type": atom_type,
        "isotope_label_from_type": TYPE_TO_LABEL[atom_type],
        "nearest_N_atom_id_one_based": n_index + 1,
        "H_N_A": distance_n,
        "NH_bond_like": bool(atom_type in (1, 7) and distance_n <= float(config["n_h_bond_like_cutoff_A"])),
        "NH_bond_broken_by_cutoff": bool(distance_n >= float(config["n_h_broken_cutoff_A"])),
        "nearest_O_atom_id_one_based": o_index + 1, "H_O_A": distance_o,
        "OH_bond_like": bool(distance_o <= float(config["o_h_bond_like_cutoff_A"])),
        "nearest_Cl_atom_id_one_based": cl_index + 1, "O_Cl_A": cl_o,
        "nearest_Cl_oxygen_count_within_cutoff": clo_count,
        "N_H_O_angle_deg": angle,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True, help="new output directory")
    args = parser.parse_args()
    config_path = resolve(args.config)
    output = resolve(args.output_dir)
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.dap2-raw-isotope-exit-candidate/v1":
        raise ValueError("unsupported candidate configuration")
    sources = {key: resolve(value) for key, value in config["sources"].items()}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    success = json.loads(sources["success_receipt"].read_text(encoding="utf-8"))
    if success.get("status") != "complete" or success.get("schema") != "pap-h2.isotope-heating-run/v1":
        raise ValueError("raw trajectory needs a complete isotope heating receipt")
    trajectory = Path(success["trajectory"]["path"]).resolve()
    if (trajectory != sources["trajectory"].resolve() or
            trajectory.stat().st_size != int(success["trajectory"]["bytes"])):
        raise ValueError("raw dump path or byte count differs from the completion receipt")
    if sha256(trajectory) != success["trajectory"]["sha256"]:
        raise ValueError("raw dump hash differs from the completion receipt")
    record = success["record"]
    if (record["sample_id"] != config["sample_id"] or
            int(record["temperature_K"]) != int(config["temperature_K"]) or
            int(record["seed"]) != int(config["seed"])):
        raise ValueError("trajectory completion receipt differs from the configured sample")
    iso_map_path = Path(success["isotope_map"]["path"]).resolve()
    if sha256(iso_map_path) != success["isotope_map"]["sha256"]:
        raise ValueError("initial isotope map changed after the trajectory completed")
    isotope_map = json.loads(iso_map_path.read_text(encoding="utf-8"))
    initial_d_ids = set(map(int, isotope_map["selected_atom_ids_one_based"]))

    label_manifest = verify_table(sources["label_candidates"], sources["label_analysis_manifest"],
                                  "audit/isotope_initial_first_exits.csv", "isotope_labels")
    event_manifest = verify_table(sources["destination_candidates"], sources["event_analysis_manifest"],
                                  "audit/h_destination_events.csv", "channel_rates")
    if sorted(label_manifest.get("input_identity", [])) != sorted(event_manifest.get("input_identity", [])):
        raise ValueError("label and destination manifests refer to different trajectories")
    keys = ["material", "temperature_K", "seed", "site", "exit_frame"]
    labels = pd.read_csv(sources["label_candidates"])
    destinations = pd.read_csv(sources["destination_candidates"])
    selector = ((labels["material"] == config["material"]) &
                (labels["temperature_K"] == int(config["temperature_K"])) &
                (labels["seed"] == int(config["seed"])) &
                (labels["site"] == int(config["site"])) &
                (labels["exit_frame"] == int(config["exit_frame"])) &
                (labels["pathway"] == "n_h"))
    selected = labels.loc[selector]
    if len(selected) != 1:
        raise ValueError(f"expected one first-exit isotope candidate row, found {len(selected)}")
    candidate = selected.iloc[0]
    if (candidate["initial_isotope_label"] != config["expected_initial_isotope_label"] or
            int(candidate["resolved_atom_id_one_based"]) != int(config["candidate_h_atom_id_one_based"])):
        raise ValueError("configured candidate differs from the hash-verified isotope-label ledger")
    selector_dest = np.ones(len(destinations), dtype=bool)
    for key in keys:
        selector_dest &= destinations[key].to_numpy() == candidate[key]
    selector_dest &= (destinations["h_atom"].to_numpy(dtype=int) == int(config["candidate_h_atom_id_one_based"]))
    selector_dest &= (destinations["channels"].fillna("").str.split(";").map(
        lambda value: "PX-NH" in value).to_numpy())
    selected_dest = destinations.loc[selector_dest]
    if len(selected_dest) != 1:
        raise ValueError(f"expected one destination row for candidate, found {len(selected_dest)}")
    dest_row = selected_dest.iloc[0]
    if (dest_row["acceptor"] != config["expected_exit_acceptor_category"] or
            dest_row["destination"] != config["expected_plus_500fs_destination_category"]):
        raise ValueError("configured acceptor/destination does not match the source ledger")
    if int(config["candidate_h_atom_id_one_based"]) not in initial_d_ids:
        raise ValueError("candidate atom ID is absent from the initial-D isotope map")

    exit_frame = int(config["exit_frame"])
    plus_window = int(round(500.0 / float(config["frame_fs"])) )
    frame_indices = [0, exit_frame - 1, exit_frame, exit_frame + plus_window]
    if min(frame_indices) < 0 or max(frame_indices) >= int(success["trajectory"]["frames"]):
        raise ValueError("requested raw frame falls outside the completed trajectory")
    wanted = set(frame_indices)
    frames = {}
    for index, frame in enumerate(iter_lammps_dump(trajectory)):
        if index in wanted:
            frames[index] = frame
        if index >= max(wanted):
            break
    if set(frames) != wanted:
        raise ValueError(f"raw dump did not yield all configured frames: {sorted(frames)}")
    atom_id = int(config["candidate_h_atom_id_one_based"])
    rows = [geometry_row(frames[index], index, atom_id, config) for index in frame_indices]
    if rows[0]["lammps_type"] != 7 or rows[0]["isotope_label_from_type"] != "D":
        raise ValueError("raw dump frame zero does not label the candidate as type-7 D")
    if int(frames[exit_frame].timestep) != exit_frame * int(config["dump_steps_per_frame"]):
        raise ValueError("raw dump timestep does not match configured frame interval")

    output.mkdir(parents=True, exist_ok=False)
    table = output / "candidate_frame_geometry.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    input_records = []
    for role, path in sources.items():
        input_records.append({"role": role, "path": str(path), "bytes": path.stat().st_size,
                             "sha256": sha256(path)})
    input_records.append({"role": "trajectory", "path": str(trajectory),
                          "bytes": trajectory.stat().st_size,
                          "sha256": success["trajectory"]["sha256"]})
    input_records.append({"role": "initial_isotope_map", "path": str(iso_map_path),
                          "bytes": iso_map_path.stat().st_size,
                          "sha256": success["isotope_map"]["sha256"]})
    manifest = {
        "schema": "pap-h2.dap2-raw-first-exit-candidate-geometry/v1",
        "campaign": "heating", "model": "ft_iter7", "sample_id": config["sample_id"],
        "temperature_K": int(config["temperature_K"]), "seed": int(config["seed"]),
        "site": int(config["site"]), "exit_frame": exit_frame,
        "candidate_h_atom_id_one_based": atom_id,
        "expected_initial_isotope_label": config["expected_initial_isotope_label"],
        "output_dir": str(output),
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "analysis_software": {"path": str(Path(__file__).resolve()),
                              "sha256": sha256(Path(__file__).resolve()),
                              "ase_version": importlib.metadata.version("ase"),
                              "numpy_version": np.__version__},
        "inputs": input_records,
        "frames": frame_indices,
        "geometry_cutoffs_A": {key: float(config[key]) for key in (
            "n_h_bond_like_cutoff_A", "n_h_broken_cutoff_A", "o_h_bond_like_cutoff_A", "cl_o_bond_cutoff_A")},
        "observed_geometry_summary": {
            "initial_type_is_D": rows[0]["isotope_label_from_type"] == "D",
            "pre_exit_N_H_distance_A": rows[1]["H_N_A"],
            "exit_N_H_distance_A": rows[2]["H_N_A"],
            "exit_H_O_distance_A": rows[2]["H_O_A"],
            "exit_nearest_Cl_O_distance_A": rows[2]["O_Cl_A"],
            "exit_nearest_Cl_oxygen_count": rows[2]["nearest_Cl_oxygen_count_within_cutoff"],
            "post_500fs_H_O_distance_A": rows[3]["H_O_A"],
            "scope": "one raw-coordinate candidate event; not a population or rate estimate",
        },
        "outputs": [{"path": table.name, "bytes": table.stat().st_size,
                     "sha256": sha256(table), "rows": len(rows)}],
        "claim_boundary": "One distance-based trajectory event audit. It can support a geometric bond-switch assignment for this one event only; not an elementary KIE, mechanism prevalence, transition state, barrier, or DSC prediction.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["observed_geometry_summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
