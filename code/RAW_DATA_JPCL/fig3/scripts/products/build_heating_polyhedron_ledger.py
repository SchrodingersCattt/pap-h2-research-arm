#!/usr/bin/env python3
"""Build a tracked-shell validity ledger for a Heating polyhedron animation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from ase.data import atomic_numbers

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib import legacy_npt300 as nptlib  # noqa: E402
from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402
from molcrys_kit.analysis.shape import cshm  # noqa: E402
from molcrys_kit.structures.polyhedra import ideal_polyhedra_for_cn  # noqa: E402

B_SYMBOLS = {"DAP-2": "K", "PAP-2": "K", "PAP-H2": "K", "PAP-H4": "N"}
A_CUTOFF_A = 8.0
CSHM_CUTOFF = 3.0
CSHM_RANDOM_INITS = 8
CSHM_MAX_ITER = 30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _proxy(frame):
    return SimpleNamespace(positions=frame.positions, cell=frame.cell)


def _b_indices(frame, material: str, a_batch) -> np.ndarray:
    candidates = np.flatnonzero(frame.atomic_numbers == atomic_numbers[B_SYMBOLS[material]])
    if material == "PAP-H4":
        a_indices = set(np.asarray(a_batch.indices).reshape(-1).tolist())
        candidates = np.asarray([index for index in candidates if index not in a_indices])
    if len(candidates) != 192:
        raise ValueError(f"{material}: expected 192 B centers, got {len(candidates)}")
    return candidates


def _vectors(centers: np.ndarray, ligands: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = (ligands[None, :, :] - centers[:, None, :]) @ np.linalg.inv(cell)
    delta -= np.rint(delta)
    vectors = delta @ cell
    return vectors, np.linalg.norm(vectors, axis=2)


def _scores(shells: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    values = np.full(len(shells), np.nan, dtype=float)
    for index, shell in enumerate(shells):
        try:
            values[index] = float(cshm(
                shell,
                ideal,
                n_random_inits=CSHM_RANDOM_INITS,
                max_iter=CSHM_MAX_ITER,
            )["cshm"])
        except Exception:
            pass
    return values


def _tracked_neighbors(
    index,
    frames: list[int],
    a_batch,
    x_batch,
    b_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    a_distances = []
    b_distances = []
    a_vectors = []
    b_vectors = []
    for frame_index in frames:
        frame = read_lammps_frame(index, frame_index, sort_by_id=True)
        proxy = _proxy(frame)
        a_centers, _ = nptlib.batch_centers(proxy, a_batch)
        x_centers, _ = nptlib.batch_centers(proxy, x_batch)
        av, ad = _vectors(a_centers, x_centers, frame.cell)
        bv, bd = _vectors(frame.positions[b_indices], x_centers, frame.cell)
        a_distances.append(ad)
        b_distances.append(bd)
        a_vectors.append(av)
        b_vectors.append(bv)
    median_a = np.median(np.stack(a_distances), axis=0)
    median_b = np.median(np.stack(b_distances), axis=0)
    a_ligands = np.argsort(median_a, axis=1)[:, :12]
    b_ligands = np.argsort(median_b, axis=1)[:, :6]
    sorted_b = np.sort(np.stack(b_distances), axis=2)
    b_cutoff = float(np.median((sorted_b[:, :, 5] + sorted_b[:, :, 6]) / 2.0))
    rows = np.arange(192)[:, None]
    ideal_a = np.asarray(ideal_polyhedra_for_cn(12)["cuboctahedron"], dtype=float)
    ideal_b = np.asarray(ideal_polyhedra_for_cn(6)["octahedron"], dtype=float)
    baseline_a = np.median(np.stack([
        _scores(v[rows, a_ligands], ideal_a) for v in a_vectors
    ]), axis=0)
    baseline_b = np.median(np.stack([
        _scores(v[rows, b_ligands], ideal_b) for v in b_vectors
    ]), axis=0)
    return a_ligands, b_ligands, b_cutoff, baseline_a, baseline_b


def _chemical_exits(path: Path, material: str, temperature: int, seed: int) -> np.ndarray:
    frame = pd.read_csv(
        path,
        usecols=["material", "temperature_K", "seed", "site", "exit_frame", "censored"],
    )
    frame = frame[
        (frame.material == material)
        & (frame.temperature_K == temperature)
        & (frame.seed == seed)
    ]
    if len(frame) != 192:
        raise ValueError(f"expected 192 persistent-exit rows, got {len(frame)}")
    exits = np.full(192, np.iinfo(np.int32).max, dtype=np.int32)
    for row in frame.itertuples():
        if not bool(row.censored) and np.isfinite(row.exit_frame):
            exits[int(row.site)] = int(row.exit_frame)
    return exits


def _event_onsets(
    dump,
    frames: np.ndarray,
    a_batch,
    x_batch,
    b_indices: np.ndarray,
    a_ligands: np.ndarray,
    b_ligands: np.ndarray,
    b_cutoff: float,
    chemical_exit: np.ndarray,
    persistence_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    site_count = len(a_ligands)
    never = np.iinfo(np.int32).max
    a_shell_loss = np.full(site_count, never, dtype=np.int32)
    b_shell_loss = np.full(site_count, never, dtype=np.int32)
    a_collapse = np.full(site_count, never, dtype=np.int32)
    b_collapse = np.full(site_count, never, dtype=np.int32)
    a_run = np.zeros(site_count, dtype=np.int16)
    b_run = np.zeros(site_count, dtype=np.int16)
    a_score_rows = []
    b_score_rows = []
    rows = np.arange(site_count)[:, None]
    ideal_a = np.asarray(ideal_polyhedra_for_cn(12)["cuboctahedron"], dtype=float)
    ideal_b = np.asarray(ideal_polyhedra_for_cn(6)["octahedron"], dtype=float)
    grid_step = int(frames[1] - frames[0])
    for position, frame_index in enumerate(frames):
        frame = read_lammps_frame(dump, int(frame_index), sort_by_id=True)
        proxy = _proxy(frame)
        a_centers, _ = nptlib.batch_centers(proxy, a_batch)
        x_centers, _ = nptlib.batch_centers(proxy, x_batch)
        av, ad = _vectors(a_centers, x_centers, frame.cell)
        bv, bd = _vectors(frame.positions[b_indices], x_centers, frame.cell)
        a_tracked = av[rows, a_ligands]
        b_tracked = bv[rows, b_ligands]
        a_complete = np.all(ad[rows, a_ligands] <= A_CUTOFF_A, axis=1)
        b_complete = np.all(bd[rows, b_ligands] <= b_cutoff, axis=1)
        a_new_loss = (a_shell_loss == never) & ~a_complete
        b_new_loss = (b_shell_loss == never) & ~b_complete
        a_shell_loss[a_new_loss] = frame_index
        b_shell_loss[b_new_loss] = frame_index
        a_active = (frame_index < chemical_exit) & (a_shell_loss == never) & (a_collapse == never)
        b_active = (b_shell_loss == never) & (b_collapse == never)
        a_scores = np.full(site_count, np.nan, dtype=np.float32)
        b_scores = np.full(site_count, np.nan, dtype=np.float32)
        if np.any(a_active):
            a_scores[a_active] = _scores(a_tracked[a_active], ideal_a)
        if np.any(b_active):
            b_scores[b_active] = _scores(b_tracked[b_active], ideal_b)
        a_score_rows.append(a_scores)
        b_score_rows.append(b_scores)
        a_above = a_active & np.isfinite(a_scores) & (a_scores >= CSHM_CUTOFF)
        b_above = b_active & np.isfinite(b_scores) & (b_scores >= CSHM_CUTOFF)
        a_run = np.where(a_above, a_run + 1, 0)
        b_run = np.where(b_above, b_run + 1, 0)
        a_new_collapse = (a_collapse == never) & (a_run >= persistence_samples)
        b_new_collapse = (b_collapse == never) & (b_run >= persistence_samples)
        onset = frame_index - (persistence_samples - 1) * grid_step
        a_collapse[a_new_collapse] = onset
        b_collapse[b_new_collapse] = onset
        if position % 50 == 0:
            print(f"ledger: {position + 1}/{len(frames)}", flush=True)
    return (
        a_shell_loss,
        b_shell_loss,
        a_collapse,
        b_collapse,
        np.stack(a_score_rows),
        np.stack(b_score_rows),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", required=True, choices=tuple(B_SYMBOLS))
    parser.add_argument("--temperature", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--npt-trajectory", required=True)
    parser.add_argument("--nvt-trajectory", required=True)
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--persistent-exits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--site-table", required=True)
    parser.add_argument("--nvt-grid-step", type=int, default=10)
    parser.add_argument("--npt-baseline-ps", type=float, default=3.0)
    parser.add_argument("--npt-frame-ps", type=float, default=0.1)
    parser.add_argument("--nvt-frame-fs", type=float, default=10.0)
    parser.add_argument("--persistence-fs", type=float, default=500.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    npt_path = Path(args.npt_trajectory).resolve()
    nvt_path = Path(args.nvt_trajectory).resolve()
    structures_path = Path(args.structures_manifest).resolve()
    exits_path = Path(args.persistent_exits).resolve()
    output = Path(args.output).resolve()
    receipt = Path(args.receipt).resolve()
    site_table = Path(args.site_table).resolve()
    structures = yaml.safe_load(structures_path.read_text())
    item = structures["materials"][args.material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        args.material,
        Path(item["supercell_cif"]),
        Path(item["lammps_data"]),
        elements,
    )
    a_batch = nptlib.fragment_batch(a_fragments)
    x_batch = nptlib.fragment_batch(x_fragments)
    npt = index_lammps_dump(npt_path)
    nvt = index_lammps_dump(nvt_path)
    first_npt = read_lammps_frame(npt, 0, type_map=elements, sort_by_id=True)
    b_indices = _b_indices(first_npt, args.material, a_batch)
    baseline_count = int(round(args.npt_baseline_ps / args.npt_frame_ps)) + 1
    baseline_frames = list(range(max(0, len(npt.records) - baseline_count), len(npt.records)))
    a_ligands, b_ligands, b_cutoff, baseline_a, baseline_b = _tracked_neighbors(
        npt, baseline_frames, a_batch, x_batch, b_indices
    )
    chemical_exit = _chemical_exits(
        exits_path, args.material, args.temperature, args.seed
    )
    grid_frames = np.arange(0, len(nvt.records), args.nvt_grid_step, dtype=np.int32)
    grid_fs = args.nvt_grid_step * args.nvt_frame_fs
    persistence_samples = int(round(args.persistence_fs / grid_fs)) + 1
    results = _event_onsets(
        nvt,
        grid_frames,
        a_batch,
        x_batch,
        b_indices,
        a_ligands,
        b_ligands,
        b_cutoff,
        chemical_exit,
        persistence_samples,
    )
    a_shell_loss, b_shell_loss, a_collapse, b_collapse, a_scores, b_scores = results
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    site_table.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        grid_frames=grid_frames,
        a_ligands=a_ligands.astype(np.int16),
        b_ligands=b_ligands.astype(np.int16),
        a_chemical_exit_frame=chemical_exit,
        a_shell_loss_frame=a_shell_loss,
        b_shell_loss_frame=b_shell_loss,
        a_cshm_collapse_frame=a_collapse,
        b_cshm_collapse_frame=b_collapse,
        a_cshm=a_scores,
        b_cshm=b_scores,
        a_baseline_cshm=baseline_a.astype(np.float32),
        b_baseline_cshm=baseline_b.astype(np.float32),
        b_cutoff_A=np.asarray(b_cutoff),
    )
    never = np.iinfo(np.int32).max
    rows = []
    for kind, ligands, baseline, shell_loss, collapse in (
        ("A-X12", a_ligands, baseline_a, a_shell_loss, a_collapse),
        ("B-X6", b_ligands, baseline_b, b_shell_loss, b_collapse),
    ):
        for site_id in range(192):
            rows.append({
                "material": args.material,
                "temperature_K": args.temperature,
                "seed": args.seed,
                "site_kind": kind,
                "site_id": site_id,
                "tracked_ligand_ids": ";".join(map(str, ligands[site_id])),
                "late_npt_baseline_cshm": baseline[site_id],
                "chemical_exit_frame": chemical_exit[site_id] if kind == "A-X12" and chemical_exit[site_id] != never else np.nan,
                "tracked_shell_loss_frame": shell_loss[site_id] if shell_loss[site_id] != never else np.nan,
                "persistent_cshm_collapse_frame": collapse[site_id] if collapse[site_id] != never else np.nan,
            })
    pd.DataFrame(rows).to_csv(site_table, index=False)
    payload = {
        "schema": "pap-h2.heating-polyhedron-validity-ledger/v1",
        "material": args.material,
        "temperature_K": args.temperature,
        "seed": args.seed,
        "npt_trajectory": str(npt_path),
        "npt_trajectory_sha256": sha256(npt_path),
        "nvt_trajectory": str(nvt_path),
        "nvt_trajectory_sha256": sha256(nvt_path),
        "persistent_exits": str(exits_path),
        "persistent_exits_sha256": sha256(exits_path),
        "structures_manifest": str(structures_path),
        "structures_manifest_sha256": sha256(structures_path),
        "ledger": str(output),
        "ledger_sha256": sha256(output),
        "site_table": str(site_table),
        "site_table_sha256": sha256(site_table),
        "late_npt_tracking": {
            "baseline_frames": baseline_frames,
            "baseline_window_ps": args.npt_baseline_ps,
            "selection": "smallest median center-to-ClO4-centroid distances over final NPT baseline window",
            "a_ligands": 12,
            "b_ligands": 6,
        },
        "physical_grid": {
            "nvt_frame_step": args.nvt_grid_step,
            "interval_fs": grid_fs,
            "frames": len(grid_frames),
        },
        "cshm": {
            "A-X12_ideal": "cuboctahedron",
            "B-X6_ideal": "octahedron",
            "cutoff": CSHM_CUTOFF,
            "persistence_fs": args.persistence_fs,
            "persistence_samples": persistence_samples,
            "n_random_inits": CSHM_RANDOM_INITS,
            "max_iter": CSHM_MAX_ITER,
            "interpretation": "library irregular boundary used only for animation visual state",
        },
        "shell_completeness": {
            "A-X12": f"all tracked ligand centroids within {A_CUTOFF_A} A",
            "B-X6": "all tracked ligand centroids within late-NPT median d6/d7 midpoint cutoff",
            "B-X6_cutoff_A": b_cutoff,
        },
        "chemical_gate": "A-X12 only: frame precedes canonical 500 fs persistent parent first exit; B-X6 independent",
    }
    receipt.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"ledger": str(output), "site_table": str(site_table), "grid_frames": len(grid_frames)}, indent=2))


if __name__ == "__main__":
    main()
