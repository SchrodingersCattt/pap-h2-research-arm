"""Display-only short-lived H--X continuity; never changes ReacNet graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols


VISUAL_H_X_LIMIT_A = {"C": 1.45, "N": 1.40, "O": 1.35}
MAX_CONTINUITY_FRAMES = 3


@dataclass(frozen=True)
class ContinuityHint:
    hydrogen: int
    partner: int
    element: str
    distance_A: float
    frames_since_bond: int


def continuity_hints(frame, components, frame_index, previous_index, state):
    """Track native H--X bonds and suggest muted hints for H singletons only.

    ``state`` maps H IDs to (last chemically bonded X, last bonded frame).
    A nonconsecutive sampled frame resets it: the animation must not bridge an
    unobserved trajectory interval. Chemical bonds are read exclusively from
    current ReacNet components. A new real bond always replaces any old hint.
    """
    if previous_index is None or frame_index != previous_index + 1:
        state = {}
    elements = [chemical_symbols[int(number)] for number in frame.atomic_numbers]
    positions = np.asarray(frame.positions, dtype=float)
    cell = np.asarray(frame.cell, dtype=float)
    inverse = np.linalg.inv(cell)
    heavy = np.asarray(
        [index for index, element in enumerate(elements) if element in VISUAL_H_X_LIMIT_A],
        dtype=int,
    )
    real_neighbors: dict[int, list[int]] = {}
    singletons: set[int] = set()
    for component in components:
        if len(component.atom_ids) == 1 and not component.bonds:
            atom = component.atom_ids[0]
            if elements[atom] == "H":
                singletons.add(atom)
        for left, right, _ in component.bonds:
            if elements[left] == "H":
                real_neighbors.setdefault(left, []).append(right)
            if elements[right] == "H":
                real_neighbors.setdefault(right, []).append(left)

    next_state = {}
    for hydrogen, neighbors in real_neighbors.items():
        if len(neighbors) == 1 and elements[neighbors[0]] in VISUAL_H_X_LIMIT_A:
            next_state[hydrogen] = (neighbors[0], frame_index)
    hints = []
    for hydrogen in sorted(singletons.intersection(state)):
        partner, last_bonded = state[hydrogen]
        age = frame_index - last_bonded
        if not 1 <= age <= MAX_CONTINUITY_FRAMES:
            continue
        vectors = positions[heavy] - positions[hydrogen]
        fractional = vectors @ inverse
        distances = np.linalg.norm((fractional - np.rint(fractional)) @ cell, axis=1)
        nearest = int(np.argmin(distances))
        if int(heavy[nearest]) != partner:
            continue
        distance = float(distances[nearest])
        element = elements[partner]
        if distance > VISUAL_H_X_LIMIT_A[element]:
            continue
        hints.append(ContinuityHint(hydrogen, partner, element, distance, age))
        next_state[hydrogen] = (partner, last_bonded)
    return next_state, tuple(hints)
