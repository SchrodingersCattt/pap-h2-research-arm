#!/usr/bin/env python3
"""Build all-temperature explicit K-Cl6 CShM/count plot tables."""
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
from molcrys_kit.analysis.shape import cshm
from molcrys_kit.structures.polyhedra import ideal_polyhedra_for_cn

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "scripts", ROOT / "algorithm" / "MatterVis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from _lib import legacy_npt300 as nptlib  # noqa: E402
from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS = (26083101, 26083102, 26083103)
TEMPERATURES = (1666, 1818, 2000, 2222, 2500)
NVT_FRAME_FS = 10.0
SAMPLE_STEP = 50
PERSISTENCE_PS = 0.1
IDEAL_OCT = np.asarray(ideal_polyhedra_for_cn(6)["octahedron"], dtype=float)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    text = str(value)
    for prefix in (
        "/aisi-nas/researcher/personal/pap-h2",
        "/aisi-vepfs/researcher/personal/pap-h2",
    ):
        if text.startswith(prefix):
            return ROOT / text[len(prefix):].lstrip("/")
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def vectors(centers: np.ndarray, ligands: np.ndarray, cell: np.ndarray):
    delta = (ligands[None, :, :] - centers[:, None, :]) @ np.linalg.inv(cell)
    delta -= np.rint(delta)
    cart = delta @ cell
    return cart, np.linalg.norm(cart, axis=2)


def score_shells(shells: np.ndarray) -> np.ndarray:
    values = np.full(len(shells), np.nan, dtype=float)
    for index, shell in enumerate(shells):
        try:
            values[index] = float(cshm(
                shell, IDEAL_OCT, n_random_inits=8, max_iter=30
            )["cshm"])
        except Exception:
            pass
    return values


def persistent_loss_starts(complete: np.ndarray, window_samples: int) -> np.ndarray:
    starts = np.full(complete.shape[1], -1, dtype=np.int32)
    kernel = np.ones(window_samples, dtype=np.int16)
    for site in range(complete.shape[1]):
        failed = (~complete[:, site]).astype(np.int16)
        runs = np.convolve(failed, kernel, mode="valid")
        matches = np.flatnonzero(runs == window_samples)
        if len(matches):
            starts[site] = int(matches[0])
    return starts


def process(material: str, temperature: int, seed: int, structures: dict) -> tuple[pd.DataFrame, dict]:
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    _, x_fragments, _, _ = nptlib.build_fragments(
        material, resolve(item["supercell_cif"]), resolve(item["lammps_data"]), elements
    )
    heating = ROOT / f"runtime/heating/ft_iter7/{material}/T{temperature}/seed-{seed}"
    npt_path = heating / "dump_npt_freq-1000.lammpstrj"
    nvt_path = heating / "dump_nvt_freq-100.lammpstrj"
    npt = index_lammps_dump(npt_path)
    nvt = index_lammps_dump(nvt_path)
    first = read_lammps_frame(npt, 0, type_map=elements, sort_by_id=True)
    k_indices = np.flatnonzero(first.atomic_numbers == atomic_numbers["K"])
    cl_indices = np.asarray([
        int(fragment.indices[next(i for i, symbol in enumerate(fragment.symbols) if symbol == "Cl")])
        for fragment in x_fragments
    ], dtype=np.int32)
    if len(k_indices) != 192 or len(cl_indices) != 576:
        raise ValueError(f"{material}/{temperature}/{seed}: expected K/Cl=192/576")

    baseline_ids = list(range(max(0, len(npt.records) - 31), len(npt.records)))
    distance_rows, vector_rows = [], []
    for frame_id in baseline_ids:
        frame = read_lammps_frame(npt, frame_id, type_map=elements, sort_by_id=True)
        vec, dist = vectors(frame.positions[k_indices], frame.positions[cl_indices], frame.cell)
        distance_rows.append(dist)
        vector_rows.append(vec)
    distance_stack = np.stack(distance_rows)
    median_distance = np.median(distance_stack, axis=0)
    tracked_rows = np.argsort(median_distance, axis=1)[:, :6]
    sorted_distance = np.sort(distance_stack, axis=2)
    cutoff = float(np.median((sorted_distance[:, :, 5] + sorted_distance[:, :, 6]) / 2.0))
    rows = np.arange(192)[:, None]
    baseline = np.median(np.stack([
        score_shells(vec[rows, tracked_rows]) for vec in vector_rows
    ]), axis=0)

    sample_frames = np.arange(0, len(nvt.records), SAMPLE_STEP, dtype=np.int32)
    complete = np.empty((len(sample_frames), 192), dtype=bool)
    scores = np.full((len(sample_frames), 192), np.nan, dtype=np.float32)
    for position, frame_id in enumerate(sample_frames):
        frame = read_lammps_frame(nvt, int(frame_id), type_map=elements, sort_by_id=True)
        vec, dist = vectors(frame.positions[k_indices], frame.positions[cl_indices], frame.cell)
        tracked_vec = vec[rows, tracked_rows]
        tracked_dist = dist[rows, tracked_rows]
        complete[position] = np.all(tracked_dist <= cutoff, axis=1)
        if np.any(complete[position]):
            scores[position, complete[position]] = score_shells(tracked_vec[complete[position]])
        if position % 250 == 0:
            print(f"{material}/{temperature}/{seed}: {position + 1}/{len(sample_frames)}", flush=True)

    grid_fs = SAMPLE_STEP * NVT_FRAME_FS
    window_samples = int(round(PERSISTENCE_PS / (grid_fs / 1000.0))) + 1
    loss_starts = persistent_loss_starts(complete, window_samples)
    output_rows = []
    for position, frame_id in enumerate(sample_frames):
        persistent_complete = (loss_starts < 0) | (position < loss_starts)
        supported = persistent_complete & complete[position] & np.isfinite(scores[position])
        excess = np.maximum(scores[position, supported] - baseline[supported], 0.0)
        output_rows.append({
            "material": material,
            "temperature_K": temperature,
            "seed": seed,
            "time_ps": frame_id * NVT_FRAME_FS / 1000.0,
            "bx6_count": int(persistent_complete.sum()),
            "bx6_excess_cshm_median": float(np.median(excess)) if len(excess) else np.nan,
            "support_sites": int(supported.sum()),
            "k_cl_cutoff_A": cutoff,
        })
    return pd.DataFrame(output_rows), {
        "material": material,
        "temperature_K": temperature,
        "seed": seed,
        "npt": str(npt_path),
        "npt_sha256": sha256(npt_path),
        "nvt": str(nvt_path),
        "nvt_sha256": sha256(nvt_path),
        "k_cl_cutoff_A": cutoff,
        "sampling_fs": grid_fs,
        "persistence_ps": PERSISTENCE_PS,
        "persistence_samples": window_samples,
    }


def process_task(task):
    return process(*task)


def sem(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structures-manifest", type=Path, default=ROOT / "manifests/structures_manifest.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    structures = yaml.safe_load(args.structures_manifest.read_text())
    work_dir = args.work_dir or args.output.with_name(args.output.stem + "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (material, temperature, seed, structures)
        for material in MATERIALS for temperature in TEMPERATURES for seed in SEEDS
    ]
    frames, receipts = [], []
    pending = []
    for task in tasks:
        material, temperature, seed, _ = task
        stem = f"{material.replace('-', '_')}_{temperature}_{seed}"
        frame_path = work_dir / f"{stem}.csv"
        receipt_path = work_dir / f"{stem}.json"
        if frame_path.is_file() and receipt_path.is_file():
            frames.append(pd.read_csv(frame_path))
            receipts.append(json.loads(receipt_path.read_text()))
        else:
            pending.append(task)
    print(f"resuming with {len(frames)} completed and {len(pending)} pending tasks", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_task, task): task for task in pending}
        for future in as_completed(futures):
            frame, receipt = future.result()
            frames.append(frame)
            receipts.append(receipt)
            stem = f"{receipt['material'].replace('-', '_')}_{receipt['temperature_K']}_{receipt['seed']}"
            frame.to_csv(work_dir / f"{stem}.csv", index=False)
            (work_dir / f"{stem}.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"finished {receipt['material']}/{receipt['temperature_K']}/{receipt['seed']}", flush=True)
    if len(frames) != len(tasks):
        raise ValueError(f"expected {len(tasks)} completed tasks, found {len(frames)}")
    seed_frame = pd.concat(frames, ignore_index=True)
    summary = seed_frame.groupby(
        ["material", "temperature_K", "time_ps"], as_index=False
    ).agg(
        bx6_count_mean=("bx6_count", "mean"),
        bx6_count_sem=("bx6_count", sem),
        bx6_cshm_median_mean=("bx6_excess_cshm_median", "mean"),
        bx6_cshm_median_sem=("bx6_excess_cshm_median", sem),
        support_sites_mean=("support_sites", "mean"),
        observations=("seed", "nunique"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    seed_output = args.output.with_name(args.output.stem + "_by_seed.csv")
    seed_frame.to_csv(seed_output, index=False)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps({
        "schema": "pap-h2.heating-kcl6-temperature/v1",
        "geometry": "K center plus six fixed Cl atoms selected by late-NPT median K-Cl distance",
        "cshm": "instantaneous octahedral excess CShM among persistent-surviving, currently complete shells",
        "count": "fixed 192-site denominator; current main-panel absorbing support implementation",
        "sampling_fs": SAMPLE_STEP * NVT_FRAME_FS,
        "persistence_ps": PERSISTENCE_PS,
        "support_gate_for_plot": "CShM displayed only while bx6_count_mean >= 19.2",
        "output": str(args.output),
        "seed_output": str(seed_output),
        "inputs": sorted(receipts, key=lambda row: (row["material"], row["temperature_K"], row["seed"])),
    }, indent=2) + "\n")
    print(json.dumps({"rows": len(summary), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()