"""Distance-based, sampled N–H/N–D occupancy diagnostics for labeled trajectories."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


def nitrogen_occupancy(positions, cell, atom_types, nitrogen_ids, initial_d_ids, cutoff_A):
    """Classify unique N–H/D contacts; shared or multiple contacts stay ambiguous.

    IDs are one based. Output states are 0=none, 1=H, 2=D, 3=ambiguous.
    Periodic tree search uses a singular-value bound, then exact Cartesian
    distances for the uniquely nearest fractional image within the cutoff.
    """
    positions, cell, types = np.asarray(positions, float), np.asarray(cell, float), np.asarray(atom_types, int)
    nitrogen = np.asarray(nitrogen_ids, int)
    selected = set(map(int, initial_d_ids))
    if (positions.shape != (len(types), 3) or cell.shape != (3, 3) or not np.isfinite(positions).all() or
            len(set(nitrogen.tolist())) != len(nitrogen) or (nitrogen < 1).any() or (nitrogen > len(types)).any() or
            not np.all(types[nitrogen - 1] == 3) or cutoff_A <= 0):
        raise ValueError("invalid atom positions, cell, nitrogen IDs, or cutoff")
    d_ids = set((np.flatnonzero(types == 7) + 1).tolist())
    if d_ids != selected:
        raise ValueError("D type IDs do not match the original isotope map")
    minimum_singular = float(np.linalg.svd(cell, compute_uv=False).min())
    radius = float(cutoff_A) / minimum_singular
    if not np.isfinite(radius) or radius >= 0.5:
        raise ValueError("cell is too small or skewed for a unique contact image")
    fractional = (positions @ np.linalg.inv(cell)) % 1.0
    hydrogen_indices = np.flatnonzero(np.isin(types, [1, 7]))
    tree = cKDTree(fractional[hydrogen_indices], boxsize=1.0)
    candidates = tree.query_ball_point(fractional[nitrogen - 1], radius * (1 + 1e-12))
    contacts = []
    for n_id, candidate in zip(nitrogen, candidates):
        indices = hydrogen_indices[np.asarray(candidate, dtype=int)]
        delta = fractional[indices] - fractional[n_id - 1]
        delta -= np.rint(delta)
        distance = np.linalg.norm(delta @ cell, axis=1)
        contacts.append((indices[distance <= cutoff_A] + 1).tolist())
    shared = Counter(h for group in contacts for h in group)
    states = np.zeros(len(nitrogen), dtype=np.uint8)
    partners = np.zeros(len(nitrogen), dtype=np.int32)
    for i, group in enumerate(contacts):
        if len(group) == 1 and shared[group[0]] == 1:
            partners[i] = group[0]
            states[i] = 2 if group[0] in selected else 1
        elif group:
            states[i] = 3
    return states, partners


def sampled_isotope_switches(states, raw_frames, min_consecutive):
    """Find changes between long sampled H/D runs, allowing unresolved gaps.

    The output identifies occupancy-switch candidates, not direct exchanges.
    A run of six 100 fs snapshots spans 500 fs but does not establish continuous
    10 fs-resolved persistence between snapshots.
    """
    states, frames = np.asarray(states, int), np.asarray(raw_frames, int)
    if (states.ndim != 1 or len(states) != len(frames) or len(states) == 0 or min_consecutive < 2 or
            not np.isin(states, [0, 1, 2, 3]).all() or (np.diff(frames) <= 0).any()):
        raise ValueError("invalid sampled occupancy sequence")
    runs = []
    start = 0
    for stop in range(1, len(states) + 1):
        if stop == len(states) or states[stop] != states[start]:
            if states[start] in (1, 2) and stop - start >= min_consecutive:
                runs.append({"state": int(states[start]), "start_index": start, "end_index": stop - 1,
                             "start_frame": int(frames[start]), "end_frame": int(frames[stop - 1]),
                             "confirmation_frame": int(frames[start + min_consecutive - 1])})
            start = stop
    events = []
    for previous, current in zip(runs, runs[1:]):
        if previous["state"] != current["state"]:
            events.append({"from_isotope": "H" if previous["state"] == 1 else "D",
                           "to_isotope": "H" if current["state"] == 1 else "D",
                           "previous_end_frame": previous["end_frame"], "new_start_frame": current["start_frame"],
                           "confirmation_frame": current["confirmation_frame"],
                           "unresolved_sample_count": current["start_index"] - previous["end_index"] - 1})
    return events
