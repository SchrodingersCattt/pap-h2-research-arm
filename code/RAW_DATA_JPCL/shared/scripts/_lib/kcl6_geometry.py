"""Fixed-shell K-Cl6 support ledgers for the Heating event-ordering analysis.

Each K site is paired with six fixed Cl atoms chosen from the late NPT
equilibration (smallest median K-Cl distances).  On a 100 fs NVT sampling
grid a site is *complete* when all six tracked K-Cl distances stay within the
late-NPT median d6/d7 midpoint cutoff.  Each A site is mapped to the K sites
whose tracked Cl atoms intersect the A site's twelve nearest late-NPT ClO4
anchors (explicit Cl atom IDs, no distance cutoff in the join).

The geometry is chemistry-free: no ReacNet product, bond graph or A-site
state enters the ledger.  K-Cl6 support is local coordination, not bulk
framework collapse or crystallinity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "pap-h2.kcl6-geometry-ledger/v1"
SITES_PER_TRAJECTORY = 192
X_PER_TRAJECTORY = 576
K_SHELL_SIZE = 6
A_ANCHOR_SIZE = 12
LEDGER_ARRAYS = (
    "sample_frames",
    "complete",
    "k_atom_ids_zero_based",
    "tracked_cl_atom_ids_zero_based",
    "a_anchor_cl_atom_ids_zero_based",
    "neighborhood_k_rows",
    "k_cl_cutoff_A",
)


@dataclass(frozen=True)
class LedgerSettings:
    """Sampling contract for one ledger build (all times are physical)."""

    nvt_frame_fs: float = 10.0
    sample_interval_fs: float = 100.0
    npt_frame_ps: float = 0.1
    npt_baseline_ps: float = 3.0

    @property
    def sample_step(self) -> int:
        step = self.sample_interval_fs / self.nvt_frame_fs
        if abs(step - round(step)) > 1.0e-9 or round(step) < 1:
            raise ValueError("sample interval must be a positive multiple of the NVT frame interval")
        return int(round(step))

    @property
    def npt_baseline_frames(self) -> int:
        return int(round(self.npt_baseline_ps / self.npt_frame_ps)) + 1


def ledger_stem(material: str, seed: int) -> str:
    """Return the file stem used for one material/seed ledger, e.g. ``PAP_H2_26083101``."""
    return f"{material.replace('-', '_')}_{int(seed)}"


def ledger_path(root: Path, temperature: int, material: str, seed: int) -> Path:
    """Return ``{root}/T{temperature}/{stem}.npz``."""
    return Path(root) / f"T{int(temperature)}" / f"{ledger_stem(material, seed)}.npz"


def minimum_image_vectors(
    centers: np.ndarray, ligands: np.ndarray, cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return all center-to-ligand minimum-image vectors and their lengths.

    ``centers`` is (n, 3), ``ligands`` is (m, 3) and ``cell`` holds the lattice
    vectors as rows; the outputs have shapes (n, m, 3) and (n, m).
    """
    delta = (ligands[None, :, :] - centers[:, None, :]) @ np.linalg.inv(cell)
    delta -= np.rint(delta)
    cartesian = delta @ cell
    return cartesian, np.linalg.norm(cartesian, axis=2)


def persistence_samples(window_fs: float, interval_fs: float) -> int:
    """Number of consecutive grid samples that span ``window_fs``.

    Loss must be observed at both interval endpoints, so a 500 fs window on a
    100 fs grid needs six consecutive samples (``window / interval + 1``).
    """
    ratio = window_fs / interval_fs
    if abs(ratio - round(ratio)) > 1.0e-9 or round(ratio) < 1:
        raise ValueError(f"window {window_fs} fs is not a positive multiple of {interval_fs} fs")
    return int(round(ratio)) + 1


def persistent_loss_onsets(
    complete: np.ndarray, sample_frames: np.ndarray, samples: int
) -> np.ndarray:
    """Return the first frame that opens ``samples`` consecutive incomplete samples.

    ``complete`` is a (time, site) boolean matrix on the grid ``sample_frames``.
    Sites that never satisfy the run are right-censored and returned as ``inf``.
    """
    if complete.ndim != 2 or len(sample_frames) != complete.shape[0]:
        raise ValueError("complete must be (samples, sites) and match sample_frames")
    if samples < 1:
        raise ValueError("samples must be positive")
    failed = (~complete.astype(bool)).astype(np.int32)
    onsets = np.full(complete.shape[1], np.inf)
    if samples > failed.shape[0]:
        return onsets
    cumulative = np.vstack([np.zeros((1, failed.shape[1]), dtype=np.int32), np.cumsum(failed, axis=0)])
    window_sums = cumulative[samples:] - cumulative[:-samples]
    hit = window_sums == samples
    has_hit = hit.any(axis=0)
    first = np.argmax(hit, axis=0)
    onsets[has_hit] = np.asarray(sample_frames, dtype=float)[first[has_hit]]
    return onsets


def tracked_shells(
    k_distances: np.ndarray, a_distances: np.ndarray, cl_atom_ids: np.ndarray
) -> dict[str, Any]:
    """Select fixed K-Cl6 shells, the completeness cutoff and A-site Cl anchors.

    ``k_distances`` is (frames, K, X) K-to-Cl distances and ``a_distances`` is
    (frames, A, X) A-centroid-to-ClO4-centroid distances over the late NPT
    baseline.  ``cl_atom_ids`` maps X rows to Cl atom IDs.
    """
    median_k = np.median(k_distances, axis=0)
    tracked_rows = np.argsort(median_k, axis=1)[:, :K_SHELL_SIZE]
    ordered = np.sort(k_distances, axis=2)
    cutoff = float(np.median((ordered[:, :, K_SHELL_SIZE - 1] + ordered[:, :, K_SHELL_SIZE]) / 2.0))
    anchor_rows = np.argsort(np.median(a_distances, axis=0), axis=1)[:, :A_ANCHOR_SIZE]
    return {
        "tracked_x_rows": tracked_rows,
        "tracked_cl_atom_ids": cl_atom_ids[tracked_rows].astype(np.int32),
        "a_anchor_cl_atom_ids": cl_atom_ids[anchor_rows].astype(np.int32),
        "k_cl_cutoff_A": cutoff,
    }


def neighborhood_k_rows(a_anchor_cl_atom_ids: np.ndarray, tracked_cl_atom_ids: np.ndarray) -> np.ndarray:
    """Map every A site to the K rows that share at least one tracked Cl atom.

    Returns an (A, n) int array; all A sites must have the same neighborhood size.
    """
    shells = [set(row.tolist()) for row in tracked_cl_atom_ids]
    neighborhoods = [
        [k_row for k_row, shell in enumerate(shells) if shell.intersection(anchors.tolist())]
        for anchors in a_anchor_cl_atom_ids
    ]
    sizes = {len(rows) for rows in neighborhoods}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"A-site K neighborhoods must have one non-zero size, got {sorted(sizes)}")
    return np.asarray(neighborhoods, dtype=np.int16)


def load_ledger(path: Path) -> dict[str, np.ndarray]:
    """Load one ledger and check its array contract."""
    with np.load(path) as payload:
        missing = [name for name in LEDGER_ARRAYS if name not in payload.files]
        if missing:
            raise ValueError(f"K-Cl6 ledger missing arrays {missing}: {path}")
        ledger = {name: payload[name] for name in LEDGER_ARRAYS}
    complete = ledger["complete"]
    if complete.ndim != 2 or complete.shape[0] != len(ledger["sample_frames"]):
        raise ValueError(f"K-Cl6 ledger complete/sample_frames mismatch: {path}")
    if ledger["neighborhood_k_rows"].max() >= complete.shape[1]:
        raise ValueError(f"K-Cl6 ledger neighborhood references an unknown K row: {path}")
    return ledger


def build_trajectory_ledger(
    material: str,
    structures_item: dict[str, Any],
    npt_path: Path,
    nvt_path: Path,
    settings: LedgerSettings,
    resolve: Any,
    progress_every: int = 250,
) -> dict[str, np.ndarray]:
    """Build the K-Cl6 support ledger of one Heating trajectory.

    ``structures_item`` is the material entry of the structures manifest and
    ``resolve`` maps its paths to local files.  The trajectory readers come
    from MatterVis and the fragment topology from ``legacy_npt300``.
    """
    from ase.data import atomic_numbers
    from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame

    from _lib import legacy_npt300 as nptlib

    elements = list(structures_item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        material,
        resolve(structures_item["supercell_cif"]),
        resolve(structures_item["lammps_data"]),
        elements,
    )
    a_batch = nptlib.fragment_batch(a_fragments)
    x_batch = nptlib.fragment_batch(x_fragments)
    npt = index_lammps_dump(npt_path)
    nvt = index_lammps_dump(nvt_path)
    first = read_lammps_frame(npt, 0, type_map=elements, sort_by_id=True)
    k_ids = np.flatnonzero(first.atomic_numbers == atomic_numbers["K"])
    counts = (len(a_fragments), len(k_ids), len(x_fragments))
    if counts != (SITES_PER_TRAJECTORY, SITES_PER_TRAJECTORY, X_PER_TRAJECTORY):
        raise ValueError(f"{material}: expected A/K/X=192/192/576, got {'/'.join(map(str, counts))}")
    cl_ids = np.asarray([
        int(fragment.indices[next(i for i, symbol in enumerate(fragment.symbols) if symbol == "Cl")])
        for fragment in x_fragments
    ], dtype=np.int32)

    baseline = range(max(0, len(npt.records) - settings.npt_baseline_frames), len(npt.records))
    k_distances, a_distances = [], []
    for frame_id in baseline:
        frame = read_lammps_frame(npt, frame_id, type_map=elements, sort_by_id=True)
        a_centers, _ = nptlib.batch_centers(frame, a_batch)
        x_centers, _ = nptlib.batch_centers(frame, x_batch)
        k_distances.append(minimum_image_vectors(frame.positions[k_ids], frame.positions[cl_ids], frame.cell)[1])
        a_distances.append(minimum_image_vectors(a_centers, x_centers, frame.cell)[1])
    shells = tracked_shells(np.stack(k_distances), np.stack(a_distances), cl_ids)
    neighborhoods = neighborhood_k_rows(shells["a_anchor_cl_atom_ids"], shells["tracked_cl_atom_ids"])

    sample_frames = np.arange(0, len(nvt.records), settings.sample_step, dtype=np.int32)
    complete = np.empty((len(sample_frames), SITES_PER_TRAJECTORY), dtype=bool)
    rows = np.arange(SITES_PER_TRAJECTORY)[:, None]
    for position, frame_id in enumerate(sample_frames):
        frame = read_lammps_frame(nvt, int(frame_id), type_map=elements, sort_by_id=True)
        distance = minimum_image_vectors(frame.positions[k_ids], frame.positions[cl_ids], frame.cell)[1]
        complete[position] = np.all(distance[rows, shells["tracked_x_rows"]] <= shells["k_cl_cutoff_A"], axis=1)
        if progress_every and position % progress_every == 0:
            print(f"{material}: {position + 1}/{len(sample_frames)} samples", flush=True)
    return {
        "sample_frames": sample_frames,
        "complete": complete,
        "k_atom_ids_zero_based": k_ids.astype(np.int32),
        "tracked_cl_atom_ids_zero_based": shells["tracked_cl_atom_ids"],
        "a_anchor_cl_atom_ids_zero_based": shells["a_anchor_cl_atom_ids"],
        "neighborhood_k_rows": neighborhoods,
        "k_cl_cutoff_A": np.asarray(shells["k_cl_cutoff_A"]),
    }
