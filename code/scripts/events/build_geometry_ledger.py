#!/usr/bin/env python3
"""Build independent 100 fs K-Cl6 support ledgers and explicit A-to-K maps."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ase.data import atomic_numbers

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
for path in (ROOT / "scripts", ROOT / "algorithm" / "MatterVis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from _lib import legacy_npt300 as nptlib  # noqa: E402
from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS = (26083101, 26083102, 26083103)
TEMPERATURE = 1666
NVT_FRAME_FS = 10.0
SAMPLE_STEP = 10  # 100 fs grid
PERSISTENCE_FS = (100, 500, 1000)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    text = str(value)
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def vectors(centers: np.ndarray, ligands: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = (ligands[None, :, :] - centers[:, None, :]) @ np.linalg.inv(cell)
    delta -= np.rint(delta)
    cart = delta @ cell
    return cart, np.linalg.norm(cart, axis=2)


def persistent_onsets(complete: np.ndarray, sample_frames: np.ndarray, window_fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return first observed start/end frames bracketing continuous sampled failure."""
    interval_fs = SAMPLE_STEP * NVT_FRAME_FS
    samples = int(round(window_fs / interval_fs)) + 1
    failed = ~complete
    site_count = complete.shape[1]
    starts = np.full(site_count, -1, dtype=np.int32)
    ends = np.full(site_count, -1, dtype=np.int32)
    for site in range(site_count):
        run = np.convolve(failed[:, site].astype(np.int16), np.ones(samples, dtype=np.int16), mode="valid")
        matches = np.flatnonzero(run == samples)
        if len(matches):
            position = int(matches[0])
            starts[site] = int(sample_frames[position])
            ends[site] = int(sample_frames[position + samples - 1])
    return starts, ends


def process(material: str, seed: int, structures: dict) -> dict:
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        material,
        resolve(item["supercell_cif"]),
        resolve(item["lammps_data"]),
        elements,
    )
    a_batch = nptlib.fragment_batch(a_fragments)
    x_batch = nptlib.fragment_batch(x_fragments)
    heating = ROOT / f"runtime/heating/ft_iter7/{material}/T{TEMPERATURE}/seed-{seed}"
    npt_path = heating / "dump_npt_freq-1000.lammpstrj"
    nvt_path = heating / "dump_nvt_freq-100.lammpstrj"
    npt = index_lammps_dump(npt_path)
    nvt = index_lammps_dump(nvt_path)
    first = read_lammps_frame(npt, 0, type_map=elements, sort_by_id=True)
    k_indices = np.flatnonzero(first.atomic_numbers == atomic_numbers["K"])
    if len(k_indices) != 192 or len(a_fragments) != 192 or len(x_fragments) != 576:
        raise ValueError(
            f"{material}/{seed}: expected A/K/X=192/192/576, got "
            f"{len(a_fragments)}/{len(k_indices)}/{len(x_fragments)}"
        )
    cl_indices = np.asarray([
        int(fragment.indices[next(i for i, symbol in enumerate(fragment.symbols) if symbol == "Cl")])
        for fragment in x_fragments
    ], dtype=np.int32)

    baseline_ids = list(range(max(0, len(npt.records) - 31), len(npt.records)))
    k_distances = []
    a_distances = []
    for frame_id in baseline_ids:
        frame = read_lammps_frame(npt, frame_id, type_map=elements, sort_by_id=True)
        a_centers, _ = nptlib.batch_centers(frame, a_batch)
        x_centers, _ = nptlib.batch_centers(frame, x_batch)
        _, k_dist = vectors(frame.positions[k_indices], frame.positions[cl_indices], frame.cell)
        _, a_dist = vectors(a_centers, x_centers, frame.cell)
        k_distances.append(k_dist)
        a_distances.append(a_dist)
    k_stack = np.stack(k_distances)
    median_k = np.median(k_stack, axis=0)
    tracked_x_rows = np.argsort(median_k, axis=1)[:, :6]
    sorted_k = np.sort(k_stack, axis=2)
    cutoff = float(np.median((sorted_k[:, :, 5] + sorted_k[:, :, 6]) / 2.0))
    a_anchor_x_rows = np.argsort(np.median(np.stack(a_distances), axis=0), axis=1)[:, :12]
    tracked_cl_ids = cl_indices[tracked_x_rows]
    a_anchor_cl_ids = cl_indices[a_anchor_x_rows]

    neighborhoods = []
    for a_site in range(192):
        anchors = set(a_anchor_cl_ids[a_site].tolist())
        k_rows = np.asarray([
            k_row for k_row in range(192)
            if anchors.intersection(tracked_cl_ids[k_row].tolist())
        ], dtype=np.int32)
        neighborhoods.append(k_rows)

    sample_frames = np.arange(0, len(nvt.records), SAMPLE_STEP, dtype=np.int32)
    complete = np.empty((len(sample_frames), 192), dtype=bool)
    rows = np.arange(192)[:, None]
    for position, frame_id in enumerate(sample_frames):
        frame = read_lammps_frame(nvt, int(frame_id), type_map=elements, sort_by_id=True)
        _, distance = vectors(frame.positions[k_indices], frame.positions[cl_indices], frame.cell)
        complete[position] = np.all(distance[rows, tracked_x_rows] <= cutoff, axis=1)
        if position % 250 == 0:
            print(f"{material}/{seed}: {position + 1}/{len(sample_frames)}", flush=True)

    onset_arrays = {}
    for window_fs in PERSISTENCE_FS:
        start, end = persistent_onsets(complete, sample_frames, window_fs)
        onset_arrays[f"loss_{window_fs}fs_start_frame"] = start
        onset_arrays[f"loss_{window_fs}fs_end_frame"] = end

    stem = f"{material.replace('-', '_')}_{seed}"
    npz_path = OUT / f"geometry_{stem}.npz"
    np.savez_compressed(
        npz_path,
        sample_frames=sample_frames,
        complete=complete,
        k_atom_ids_zero_based=k_indices.astype(np.int32),
        tracked_cl_atom_ids_zero_based=tracked_cl_ids.astype(np.int32),
        a_anchor_cl_atom_ids_zero_based=a_anchor_cl_ids.astype(np.int32),
        **onset_arrays,
    )
    site_rows = []
    for k_row in range(192):
        row = {
            "material": material,
            "temperature_K": TEMPERATURE,
            "seed": seed,
            "k_row": k_row,
            "k_atom_id_zero_based": int(k_indices[k_row]),
            "tracked_cl_atom_ids_zero_based": ";".join(map(str, tracked_cl_ids[k_row])),
            "k_cl_cutoff_A": cutoff,
        }
        for window_fs in PERSISTENCE_FS:
            start = onset_arrays[f"loss_{window_fs}fs_start_frame"][k_row]
            end = onset_arrays[f"loss_{window_fs}fs_end_frame"][k_row]
            row[f"loss_{window_fs}fs_start_frame"] = start if start >= 0 else np.nan
            row[f"loss_{window_fs}fs_end_frame"] = end if end >= 0 else np.nan
            row[f"loss_{window_fs}fs_right_censored"] = start < 0
        site_rows.append(row)
    site_path = OUT / f"geometry_{stem}_sites.csv"
    pd.DataFrame(site_rows).to_csv(site_path, index=False)

    map_rows = []
    for a_site, k_rows in enumerate(neighborhoods):
        map_rows.append({
            "material": material,
            "temperature_K": TEMPERATURE,
            "seed": seed,
            "a_site": a_site,
            "a_heavy_atom_ids_zero_based": ";".join(
                str(int(index)) for index, symbol in zip(a_fragments[a_site].indices, a_fragments[a_site].symbols)
                if symbol in {"C", "N"}
            ),
            "a_anchor_cl_atom_ids_zero_based": ";".join(map(str, a_anchor_cl_ids[a_site])),
            "k_rows": ";".join(map(str, k_rows)),
            "k_atom_ids_zero_based": ";".join(str(int(k_indices[row])) for row in k_rows),
            "neighborhood_size": len(k_rows),
        })
    map_path = OUT / f"neighborhood_{stem}.csv"
    pd.DataFrame(map_rows).to_csv(map_path, index=False)
    return {
        "material": material,
        "seed": seed,
        "sampling_fs": SAMPLE_STEP * NVT_FRAME_FS,
        "sample_count": len(sample_frames),
        "k_cl_cutoff_A": cutoff,
        "npz": str(npz_path),
        "npz_sha256": sha256(npz_path),
        "sites": str(site_path),
        "sites_sha256": sha256(site_path),
        "neighborhoods": str(map_path),
        "neighborhoods_sha256": sha256(map_path),
        "npt_sha256": sha256(npt_path),
        "nvt_sha256": sha256(nvt_path),
    }


def process_task(task):
    return process(*task)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--structures-manifest", type=Path, default=ROOT / "manifests/structures_manifest.yaml")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    structures = yaml.safe_load(args.structures_manifest.read_text())
    tasks = [(material, seed, structures) for material in MATERIALS for seed in SEEDS]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_task, task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"finished {result['material']}/{result['seed']}", flush=True)
    results.sort(key=lambda row: (row["material"], row["seed"]))
    site_frames = [pd.read_csv(row["sites"]) for row in results]
    map_frames = [pd.read_csv(row["neighborhoods"]) for row in results]
    pd.concat(site_frames, ignore_index=True).to_csv(OUT / "k_cl6_sites.csv", index=False)
    pd.concat(map_frames, ignore_index=True).to_csv(OUT / "a_k_neighborhoods.csv", index=False)
    payload = {
        "schema": "pap-h2.route-b-k-cl6-geometry/v1",
        "temperature_K": TEMPERATURE,
        "materials": list(MATERIALS),
        "seeds": list(SEEDS),
        "sampling_fs": SAMPLE_STEP * NVT_FRAME_FS,
        "persistence_fs": list(PERSISTENCE_FS),
        "persistence_sampling_contract": "failure is observed at both interval endpoints; samples = window/grid + 1",
        "geometry_definition": "K center plus six fixed Cl atoms selected by late-NPT median K-Cl distance",
        "complete_definition": "all six tracked K-Cl distances do not exceed the late-NPT median d6/d7 midpoint cutoff",
        "chemical_gate": "none",
        "spatial_join": "A late-NPT Cl anchors to K shells sharing at least one explicit Cl atom ID",
        "results": results,
    }
    (OUT / "geometry_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(OUT / "geometry_manifest.json")


if __name__ == "__main__":
    main()
