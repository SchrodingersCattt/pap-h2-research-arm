"""Pure geometry helpers for an exploratory constrained transfer scan."""
from __future__ import annotations

import numpy as np


def force_components(force, direction):
    force = np.asarray(force, dtype=float)
    direction = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if force.shape != (3,) or direction.shape != (3,) or not np.isfinite(force).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError("force and nonzero direction must be finite three-vectors")
    unit = direction / norm
    parallel = float(np.dot(force, unit))
    return parallel, float(np.linalg.norm(force - parallel * unit))


def descending_force_brackets(fractions, parallel_forces):
    """Return force sign changes consistent with, but not proving, a scan maximum."""
    fractions, forces = np.asarray(fractions, dtype=float), np.asarray(parallel_forces, dtype=float)
    if (fractions.ndim != 1 or forces.shape != fractions.shape or len(fractions) < 2 or
            not np.isfinite(fractions).all() or not np.isfinite(forces).all() or (np.diff(fractions) <= 0).any()):
        raise ValueError("scan fractions must be finite and strictly increasing")
    return [{"left_fraction": float(fractions[i]), "right_fraction": float(fractions[i + 1]),
             "left_parallel_force_eV_A": float(forces[i]), "right_parallel_force_eV_A": float(forces[i + 1])}
            for i in range(len(forces) - 1) if forces[i] < 0 < forces[i + 1]]
