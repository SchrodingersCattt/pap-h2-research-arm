"""Unique periodic O contacts and contiguous water-like runs for isotope audits."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def oxygen_contacts(positions, cell, atom_types, isotope_atom_ids, cutoff_A):
    """Return unique O IDs and contact counts for specified one-based H/D IDs."""
    positions, cell, types = np.asarray(positions, float), np.asarray(cell, float), np.asarray(atom_types, int)
    atoms = np.asarray(isotope_atom_ids, int)
    if (positions.shape != (len(types), 3) or cell.shape != (3, 3) or not np.isfinite(positions).all() or
            len(set(atoms.tolist())) != len(atoms) or (atoms < 1).any() or (atoms > len(types)).any() or
            not np.isin(types[atoms - 1], [1, 7]).all() or cutoff_A <= 0):
        raise ValueError("invalid positions, cell, isotope atom IDs, or cutoff")
    radius = float(cutoff_A) / float(np.linalg.svd(cell, compute_uv=False).min())
    if not np.isfinite(radius) or radius >= 0.5:
        raise ValueError("cell is too small or skewed for a unique contact image")
    fractional = (positions @ np.linalg.inv(cell)) % 1.0
    oxygen = np.flatnonzero(types == 4)
    tree = cKDTree(fractional[oxygen], boxsize=1.0)
    candidates = tree.query_ball_point(fractional[atoms - 1], radius * (1 + 1e-12))
    unique = np.zeros(len(atoms), dtype=np.int32)
    counts = np.zeros(len(atoms), dtype=np.int32)
    for i, (atom_id, candidate) in enumerate(zip(atoms, candidates)):
        indices = oxygen[np.asarray(candidate, dtype=int)]
        delta = fractional[indices] - fractional[atom_id - 1]
        delta -= np.rint(delta)
        matches = indices[np.linalg.norm(delta @ cell, axis=1) <= cutoff_A] + 1
        counts[i] = len(matches)
        if len(matches) == 1:
            unique[i] = matches[0]
    return unique, counts


def water_like_runs(raw_frames, oxygen_ids, water_flags, min_snapshots):
    """Find uninterrupted sampled runs sharing one O ID and water-like species."""
    frames, oxygen, water = np.asarray(raw_frames, int), np.asarray(oxygen_ids, int), np.asarray(water_flags, bool)
    if (frames.ndim != 1 or frames.shape != oxygen.shape or frames.shape != water.shape or len(frames) == 0 or
            (np.diff(frames) != 1).any() or min_snapshots < 2):
        raise ValueError("water-like runs require consecutive raw frames and a positive span")
    key = np.where(water, oxygen, 0)
    runs, start = [], 0
    for stop in range(1, len(key) + 1):
        if stop == len(key) or key[stop] != key[start]:
            if key[start] > 0 and stop - start >= min_snapshots:
                runs.append({"oxygen_atom_id": int(key[start]), "first_raw_frame": int(frames[start]),
                             "last_raw_frame": int(frames[stop - 1]), "consecutive_snapshots": stop - start})
            start = stop
    return runs
