"""Reactive-path endpoint construction for bimolecular A-site channels.

This module builds *geometric initial guesses* for fixed-cell paths: a reactant
endpoint (intact cation plus one neighbouring perchlorate), a product endpoint
with an explicit, atom-mapped bond change, and the rigid-group decomposition
that ``molcrys_kit.operations.interpolate_reactive_path`` consumes.

It does not relax, optimize, or claim a transition state or a minimum-energy
path.  A path built here is an input to an external NEB engine; the barrier is
whatever that engine converges, on the calculator it was given.

Scope notes:

- The endpoint geometry comes from a real trajectory frame.  Positions are read
  as written by LAMMPS (wrapped into the cell); every displacement uses the
  minimum-image convention, so a wrapped frame is handled correctly.
- Charge and multiplicity are declared, recorded, and exported with the images.
  For the ring-opening channel the electron assignment is provisional: a single
  bond cleavage in a closed-shell cation can be homolytic or heterolytic and only
  the electronic-structure stage can decide.  The declaration says so instead of
  implying an answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Covalent cutoffs for intramolecular perception inside one molecule.  These are
# deliberately tighter than the ReacNetGenerator natural-cutoff graph: only the
# donor molecule and its ring are needed here.
BOND_CUTOFFS = {
    frozenset({"H", "C"}): 1.30,
    frozenset({"H", "N"}): 1.25,
    frozenset({"H", "O"}): 1.20,
    frozenset({"C", "C"}): 1.85,
    frozenset({"C", "N"}): 1.80,
    frozenset({"N", "N"}): 1.70,
    frozenset({"O", "O"}): 1.75,
    frozenset({"O", "Cl"}): 1.85,
    frozenset({"O", "K"}): 3.00,
}

H_TRANSFER_O_H_TARGET_A = 1.00
CN_OPEN_TARGET_A = 2.60
CLASH_LIMIT_A = 1.20


@dataclass(frozen=True)
class Frame:
    """One LAMMPS custom-dump frame in a triclinic cell."""

    positions: np.ndarray
    symbols: tuple[str, ...]
    atom_ids: np.ndarray
    cell: np.ndarray
    step: int
    source_note: str = "positions as written by LAMMPS (wrapped into the cell)"

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def pbc(self) -> tuple[bool, bool, bool]:
        return (True, True, True)


def _cell_from_bounds(bounds: list[list[float]]) -> np.ndarray:
    xlo, xhi, xy = bounds[0]
    ylo, yhi, xz = bounds[1]
    zlo, zhi, yz = bounds[2]
    return np.array(
        [
            [xhi - xlo, 0.0, 0.0],
            [xy, yhi - ylo, 0.0],
            [xz, yz, zhi - zlo],
        ]
    )


def read_lammps_frame(path: Path, frame_index: int) -> Frame:
    """Read one frame from a LAMMPS ``custom id type element x y z`` dump."""

    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    with Path(path).open("r", encoding="utf-8") as handle:
        index = -1
        while True:
            line = handle.readline()
            if not line:
                raise IndexError(f"frame {frame_index} not found in {path}")
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            index += 1
            step = int(handle.readline().split()[0])
            handle.readline()  # ITEM: NUMBER OF ATOMS
            n_atoms = int(handle.readline().split()[0])
            handle.readline()  # ITEM: BOX BOUNDS
            bounds = [
                [float(value) for value in handle.readline().split()] for _ in range(3)
            ]
            handle.readline()  # ITEM: ATOMS
            if index == frame_index:
                rows = [handle.readline().split() for _ in range(n_atoms)]
                break
            for _ in range(n_atoms):
                handle.readline()
    return Frame(
        positions=np.array([[float(r[3]), float(r[4]), float(r[5])] for r in rows]),
        symbols=tuple(str(r[2]) for r in rows),
        atom_ids=np.array([int(r[0]) for r in rows], dtype=int),
        cell=_cell_from_bounds(bounds),
        step=step,
    )


def min_image_delta(positions: np.ndarray, cell: np.ndarray, i: int, j: int) -> np.ndarray:
    """Minimum-image displacement ``r_j - r_i`` in a triclinic cell."""

    delta = positions[j] - positions[i]
    fractional = np.linalg.solve(cell.T, delta)
    fractional -= np.round(fractional)
    return cell.T @ fractional


def _cutoff(left: str, right: str) -> float | None:
    return BOND_CUTOFFS.get(frozenset({left, right}))


def bonded(positions: np.ndarray, cell: np.ndarray, symbols, i: int, j: int) -> bool:
    cutoff = _cutoff(symbols[i], symbols[j])
    if cutoff is None:
        return False
    return float(np.linalg.norm(min_image_delta(positions, cell, i, j))) <= cutoff


def molecule_of(frame: Frame, seed_index: int, *, ionic: bool = True) -> list[int]:
    """Atoms in the same molecule as ``seed_index`` (hydrogens included).

    ``ionic=False`` restricts the walk to covalent contacts, which is what
    wrapping whole molecules into the cell needs: including the potassium-oxygen
    contacts merges every perchlorate and every potassium into one object, and a
    wrap would then translate the whole ionic sublattice at once.
    """

    found = {seed_index}
    frontier = [seed_index]
    while frontier:
        current = frontier.pop()
        for other in range(frame.n_atoms):
            if other in found:
                continue
            if not ionic and "K" in {frame.symbols[current], frame.symbols[other]}:
                continue
            if bonded(frame.positions, frame.cell, frame.symbols, current, other):
                found.add(other)
                frontier.append(other)
    return sorted(found)


def hydrogens_on(frame: Frame, index: int) -> tuple[int, ...]:
    """Hydrogen indices bonded to one atom."""

    return tuple(
        other
        for other in range(frame.n_atoms)
        if frame.symbols[other] == "H"
        and bonded(frame.positions, frame.cell, frame.symbols, index, other)
    )


def acceptor_anion(frame: Frame, oxygen: int) -> tuple[int, ...]:
    """The perchlorate (or other acceptor anion) group containing ``oxygen``."""

    chlorine = [
        other
        for other in range(frame.n_atoms)
        if frame.symbols[other] == "Cl"
        and float(
            np.linalg.norm(min_image_delta(frame.positions, frame.cell, oxygen, other))
        )
        <= 1.70
    ]
    if len(chlorine) != 1:
        raise ValueError(f"expected one chlorine bound to oxygen {oxygen}")
    centre = chlorine[0]
    group = {centre}
    for other in range(frame.n_atoms):
        if other == centre:
            continue
        if frozenset({frame.symbols[centre], frame.symbols[other]}) not in BOND_CUTOFFS:
            continue
        if float(
            np.linalg.norm(min_image_delta(frame.positions, frame.cell, centre, other))
        ) <= 1.85:
            group.add(other)
    return tuple(sorted(group))


def ring_bonds(
    frame: Frame, molecule: list[int], positions: np.ndarray | None = None
) -> dict[str, object]:
    """Locate the seven-membered C-N ring and label its C-N bonds by arc.

    The two ring nitrogens split the ring into a two-carbon bridge (short arc)
    and a three-carbon bridge (long arc), matching the repository channel policy.
    """

    reference = frame.positions if positions is None else positions
    heavy = [i for i in molecule if frame.symbols[i] in {"C", "N"}]
    adjacency: dict[int, list[int]] = {i: [] for i in heavy}
    for position, i in enumerate(heavy):
        for j in heavy[position + 1 :]:
            if bonded(reference, frame.cell, frame.symbols, i, j):
                adjacency[i].append(j)
                adjacency[j].append(i)
    nitrogens = sorted(i for i in heavy if frame.symbols[i] == "N")
    if len(nitrogens) != 2:
        raise ValueError(f"expected two ring nitrogens, found {len(nitrogens)}")
    path = _shortest_path(adjacency, nitrogens[0], nitrogens[1])
    if path is None:
        raise ValueError("the two ring nitrogens are not bridged")
    if len(path) != 4:
        raise ValueError(f"expected a two-carbon bridge, got {len(path) - 2} carbons")
    short_bridge = path[1:-1]
    long_bridge = [i for i in heavy if i not in path]
    if len(long_bridge) != 3:
        raise ValueError(f"expected a three-carbon bridge, got {len(long_bridge)}")
    first, second = nitrogens
    long_ends = [
        i
        for i in long_bridge
        if bonded(reference, frame.cell, frame.symbols, i, first)
        or bonded(reference, frame.cell, frame.symbols, i, second)
    ]
    if len(long_ends) != 2:
        raise ValueError("could not identify both long-bridge C-N bonds")
    return {
        "ring": [*path, *long_bridge],
        "short_bridge": short_bridge,
        "long_bridge": long_bridge,
        "nitrogens": nitrogens,
        "short_cn_bonds": [(first, short_bridge[0]), (short_bridge[-1], second)],
        "long_cn_bonds": [(first, long_ends[0]), (long_ends[1], second)],
    }


def _shortest_path(
    adjacency: dict[int, list[int]], start: int, goal: int
) -> list[int] | None:
    queue: list[list[int]] = [[start]]
    seen = {start}
    while queue:
        path = queue.pop(0)
        node = path[-1]
        if node == goal:
            return path
        for neighbour in sorted(adjacency[node]):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(path + [neighbour])
    return None


def read_cif_frame(path) -> Frame:
    """Read an ordered crystallographic cell through MolCrysKit as one frame.

    The CIF holds the asymmetric unit, so the symmetry expansion has to happen
    before the cell can be used as a periodic structure.  MolCrysKit performs
    that expansion and returns the full cell with its lattice.
    """

    from molcrys_kit.structures.crystal import MolecularCrystal

    crystal = MolecularCrystal.from_cif(str(path))
    atoms = crystal.to_ase()
    symbols = tuple(atoms.get_chemical_symbols())
    return Frame(
        positions=np.asarray(atoms.get_positions(), dtype=float),
        symbols=symbols,
        atom_ids=np.arange(len(symbols), dtype=int),
        cell=np.asarray(atoms.get_cell(), dtype=float),
        step=0,
        source_note=f"ordered cell expanded from {path}",
    )


def find_transfer_site(frame: Frame) -> dict[str, object]:
    """Shortest N-H...O contact between an A-site ammonium hydrogen and perchlorate.

    The A-site cation is recognised by its heavy-atom composition (five carbons
    and two nitrogens).  The returned site carries the donor, the hydrogen and
    the accepting oxygen, so a path can be declared without hand-picking atom
    indices.
    """

    import collections

    visited: set[int] = set()
    best: dict[str, object] | None = None
    for index in range(frame.n_atoms):
        if frame.symbols[index] != "N" or index in visited:
            continue
        molecule = molecule_of(frame, index)
        visited.update(molecule)
        heavy = [i for i in molecule if frame.symbols[i] in {"C", "N"}]
        counts = collections.Counter(frame.symbols[i] for i in heavy)
        if counts.get("C") != 5 or counts.get("N") != 2:
            continue
        for nitrogen in [i for i in molecule if frame.symbols[i] == "N"]:
            for hydrogen in hydrogens_on(frame, nitrogen):
                for oxygen in range(frame.n_atoms):
                    if frame.symbols[oxygen] != "O":
                        continue
                    distance = float(
                        np.linalg.norm(
                            min_image_delta(frame.positions, frame.cell, oxygen, hydrogen)
                        )
                    )
                    if best is None or distance < float(best["h_o_distance_A"]):
                        best = {
                            "donor_atom": int(nitrogen),
                            "transferred_h": int(hydrogen),
                            "acceptor_o": int(oxygen),
                            "h_o_distance_A": distance,
                            "n_h_distance_A": float(
                                np.linalg.norm(
                                    min_image_delta(
                                        frame.positions, frame.cell, nitrogen, hydrogen
                                    )
                                )
                            ),
                            "n_o_distance_A": float(
                                np.linalg.norm(
                                    min_image_delta(frame.positions, frame.cell, nitrogen, oxygen)
                                )
                            ),
                            "cation_atoms": molecule,
                        }
    if best is None:
        raise ValueError("no A-site N-H...O contact found in this structure")
    return best


XH_STANDARD_A = {"N": 1.012, "C": 1.089, "O": 0.960}


def normalize_xh(frame: Frame, targets: dict[str, float] | None = None) -> tuple[np.ndarray, list[dict]]:
    """Move hydrogens to standard X-H bond lengths along the same direction.

    X-ray structures place hydrogen with the riding model, so their N-H and C-H
    distances are systematically about 0.1 A short of the neutron or DFT values.
    A path built on those coordinates starts from a compressed donor bond, so the
    distances are normalised before the endpoints are constructed.  Directions are
    preserved and only the hydrogen is moved.
    """

    targets = targets or XH_STANDARD_A
    positions = frame.positions.copy()
    records = []
    for hydrogen in range(frame.n_atoms):
        if frame.symbols[hydrogen] != "H":
            continue
        heavy = [
            other
            for other in range(frame.n_atoms)
            if frame.symbols[other] in targets
            and bonded(frame.positions, frame.cell, frame.symbols, other, hydrogen)
        ]
        if len(heavy) != 1:
            continue
        anchor = heavy[0]
        direction = min_image_delta(frame.positions, frame.cell, anchor, hydrogen)
        norm = float(np.linalg.norm(direction))
        if norm == 0.0:
            continue
        target = targets[frame.symbols[anchor]]
        positions[hydrogen] = frame.positions[anchor] + direction / norm * target
        records.append(
            {
                "hydrogen": int(hydrogen),
                "anchor": int(anchor),
                "element": frame.symbols[anchor],
                "before_A": norm,
                "after_A": target,
            }
        )
    return positions, records


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation matrix taking one unit vector onto another (Rodrigues)."""

    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    axis = np.cross(source, target)
    sin_angle = float(np.linalg.norm(axis))
    cos_angle = float(np.dot(source, target))
    if sin_angle < 1.0e-12:
        if cos_angle > 0.0:
            return np.eye(3)
        perpendicular = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) > 0.9:
            perpendicular = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, perpendicular)
        axis = axis / np.linalg.norm(axis)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)
    axis = axis / sin_angle
    angle = math.atan2(sin_angle, cos_angle)
    cross_matrix = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + math.sin(angle) * cross_matrix
        + (1.0 - math.cos(angle)) * (cross_matrix @ cross_matrix)
    )


def secondary_acceptor(
    frame: Frame, acceptor_group: tuple[int, ...], acceptor_o: int, radius: float = 5.0
) -> int | None:
    """Nearest perchlorate oxygen outside the acceptor anion.

    The released O-H hydrogen bond needs a partner, so the path can end with the
    new O-H pointing at a second perchlorate instead of at the original donor.
    """

    group = set(int(i) for i in acceptor_group)
    best_distance = radius
    best: int | None = None
    for index in range(frame.n_atoms):
        if frame.symbols[index] != "O" or index in group:
            continue
        distance = float(
            np.linalg.norm(
                min_image_delta(frame.positions, frame.cell, acceptor_o, index)
            )
        )
        if distance < best_distance:
            best_distance = distance
            best = index
    return best


def contiguous_group(frame: Frame, group: tuple[int, ...]) -> np.ndarray:
    """Rewrite one group so its atoms sit in a single periodic image.

    MolCrysKit resolves exactly one lattice shift per rigid group, so a group
    whose atoms straddle a cell face cannot be fitted as a rigid body.  The
    returned coordinates describe the same structure: only lattice translations
    of individual atoms change.
    """

    positions = frame.positions.copy()
    anchor = group[0]
    for index in group:
        positions[index] = frame.positions[anchor] + min_image_delta(
            frame.positions, frame.cell, anchor, index
        )
    return positions


def build_h_transfer_staged(
    frame: Frame,
    *,
    molecule: list[int],
    donor_atom: int,
    transferred_h: int,
    acceptor_o: int,
    acceptor_group: tuple[int, ...],
    secondary_o: int | None = None,
) -> dict[str, object]:
    """Two-stage proton-transfer endpoints: reorient the anion, then transfer.

    Stage 1 rotates the acceptor anion about its chlorine so that the accepting
    oxygen sits on the N-H axis at the existing N...O separation.  No bond
    changes.  Stage 2 moves the hydrogen onto that oxygen, with the new O-H
    pointing towards a second perchlorate when one is available.  Interpolating
    the two stages separately keeps the rotation and the transfer as distinct
    motions instead of smearing both into one straight-line image set.
    """

    chlorine = [
        index
        for index in acceptor_group
        if frame.symbols[index] == "Cl"
    ]
    if len(chlorine) != 1:
        raise ValueError("acceptor_group must contain exactly one chlorine")
    chlorine_index = chlorine[0]

    n_to_h = min_image_delta(frame.positions, frame.cell, donor_atom, transferred_h)
    n_to_h_unit = n_to_h / np.linalg.norm(n_to_h)
    cl_to_n = min_image_delta(frame.positions, frame.cell, chlorine_index, donor_atom)
    n_o_distance = float(
        np.linalg.norm(
            min_image_delta(frame.positions, frame.cell, donor_atom, acceptor_o)
        )
    )

    # Everything below is expressed in the chlorine-centred frame, so the
    # rotation is the real swing of the accepting oxygen and not an artefact of
    # an atom that happens to sit on the other side of a cell face.
    cl_to_o = min_image_delta(frame.positions, frame.cell, chlorine_index, acceptor_o)
    target_rel = cl_to_n + n_to_h_unit * n_o_distance
    rotation = rotation_between(cl_to_o, target_rel)

    reactant = contiguous_group(frame, tuple(sorted(acceptor_group)))
    reoriented = reactant.copy()
    for index in acceptor_group:
        relative = min_image_delta(
            frame.positions, frame.cell, chlorine_index, index
        )
        # Keep the rotated anion contiguous.  MolCrysKit resolves exactly one
        # lattice shift per rigid group, so a group whose atoms sit on different
        # periodic images cannot be fitted.
        reoriented[index] = reactant[chlorine_index] + rotation @ relative

    rotation_angle = math.degrees(
        math.acos(
            float(
                np.clip(
                    np.dot(
                        cl_to_o / np.linalg.norm(cl_to_o),
                        target_rel / np.linalg.norm(target_rel),
                    ),
                    -1.0,
                    1.0,
                )
            )
        )
    )


    if secondary_o is not None:
        direction = min_image_delta(reoriented, frame.cell, acceptor_o, secondary_o)
    else:
        direction = min_image_delta(frame.positions, frame.cell, donor_atom, acceptor_o)
    direction = direction / np.linalg.norm(direction)
    transferred = reoriented.copy()
    transferred[transferred_h] = reoriented[acceptor_o] + direction * H_TRANSFER_O_H_TARGET_A

    cation_rigid = tuple(index for index in molecule if index != transferred_h)
    return {
        "rotation_stage": {
            "group": tuple(sorted(acceptor_group)),
            "pivot_atom": int(chlorine_index),
            "rotation": rotation,
            "angle_deg": rotation_angle,
            "reactant_positions": reactant,
            "product_positions": reoriented,
        },
        "transfer_stage": Endpoints(
            reactant=reoriented,
            product=transferred,
            bond_changes=[
                {
                    "atoms": [donor_atom, transferred_h],
                    "reactant_bonded": True,
                    "product_bonded": False,
                },
                {
                    "atoms": [acceptor_o, transferred_h],
                    "reactant_bonded": False,
                    "product_bonded": True,
                },
            ],
            rigid_groups={
                "acceptor_anion": tuple(sorted(acceptor_group)),
                "cation_body": tuple(sorted(cation_rigid)),
            },
            moving_atoms=(transferred_h,),
            declaration={
                "kind": "h_transfer",
                "rotation_axis_angle_deg": 0.0,
                "target_o_h_distance_A": H_TRANSFER_O_H_TARGET_A,
                "secondary_acceptor_atom": secondary_o,
                "product_o_h_direction_source": (
                    "towards the secondary perchlorate oxygen"
                    if secondary_o is not None
                    else "away from the donor along the N...O axis"
                ),
            },
        ),
        "rotation_angle_deg": rotation_angle,
        "secondary_acceptor_o": secondary_o,
        "n_o_distance_A": n_o_distance,
    }


def axis_angle_from_matrix(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis and angle of a rotation matrix.

    The sweep interpolates a rotation, so the axis has to come from the matrix.
    Recovering it from a pair of position vectors fails whenever the vector pair
    happens to be parallel to the axis (or degenerate), which silently produces a
    sweep about the wrong axis and a jump in the last frame.
    """

    matrix = np.asarray(rotation, dtype=float)
    cos_angle = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cos_angle)
    if angle < 1.0e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if abs(math.pi - angle) < 1.0e-6:
        # Near 180 degrees the antisymmetric part vanishes, so read the axis
        # from the symmetric part instead.
        diagonal = np.diag(matrix)
        axis = np.sqrt(np.clip((diagonal + 1.0) / 2.0, 0.0, None))
        if matrix[1, 0] + matrix[0, 1] < 0.0:
            axis[1] = -axis[1]
        if matrix[2, 0] + matrix[0, 2] < 0.0:
            axis[2] = -axis[2]
        norm = np.linalg.norm(axis)
        return (axis / norm if norm else np.array([0.0, 0.0, 1.0])), angle
    axis = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=float,
    )
    axis = axis / (2.0 * math.sin(angle))
    return axis / np.linalg.norm(axis), angle


def slerp_unit(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    """Spherical interpolation between two unit vectors."""

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    start = start / np.linalg.norm(start)
    end = end / np.linalg.norm(end)
    cosine = float(np.clip(np.dot(start, end), -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1.0e-9:
        return start
    sine = math.sin(angle)
    weight_start = math.sin((1.0 - fraction) * angle) / sine
    weight_end = math.sin(fraction * angle) / sine
    direction = weight_start * start + weight_end * end
    return direction / np.linalg.norm(direction)


def smoothstep(value: float) -> float:
    """Smooth 0→1 ramp with zero first derivative at both ends."""

    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def build_h_transfer_coupled(
    frame: Frame,
    *,
    molecule: list[int],
    donor_atom: int,
    transferred_h: int,
    acceptor_o: int,
    acceptor_group: tuple[int, ...],
    secondary_o: int | None = None,
    rotation_complete_fraction: float = 0.85,
    transfer_start_fraction: float = 0.15,
    n_images: int = 11,
) -> dict[str, object]:
    """Coupled proton-transfer path: the acceptor swings and the H crosses at once.

    One path parameter drives two motions with overlapping smooth ramps, so every
    frame changes both the acceptor orientation and the hydrogen position.  The
    hydrogen rides the moving oxygen: its target is the current accepting oxygen
    plus the final O-H direction, so the transfer completes exactly when the swing
    does.

    A staged path (all rotation, then all transfer) was tried first and rejected:
    it has a visible kink at the stage boundary even though every frame is
    displacement-continuous.
    """

    chlorine = [index for index in acceptor_group if frame.symbols[index] == "Cl"]
    if len(chlorine) != 1:
        raise ValueError("acceptor_group must contain exactly one chlorine")
    chlorine_index = chlorine[0]

    n_to_h = min_image_delta(frame.positions, frame.cell, donor_atom, transferred_h)
    n_to_h_unit = n_to_h / np.linalg.norm(n_to_h)
    cl_to_n = min_image_delta(frame.positions, frame.cell, chlorine_index, donor_atom)
    n_o_distance = float(
        np.linalg.norm(
            min_image_delta(frame.positions, frame.cell, donor_atom, acceptor_o)
        )
    )
    cl_to_o = min_image_delta(frame.positions, frame.cell, chlorine_index, acceptor_o)
    target_rel = cl_to_n + n_to_h_unit * n_o_distance
    rotation = rotation_between(cl_to_o, target_rel)
    axis, total_angle = axis_angle_from_matrix(rotation)

    reactant = contiguous_group(frame, tuple(sorted(acceptor_group)))
    product_positions = reactant.copy()
    for index in acceptor_group:
        relative = min_image_delta(frame.positions, frame.cell, chlorine_index, index)
        product_positions[index] = reactant[chlorine_index] + rotation @ relative

    if secondary_o is not None:
        oh_direction = min_image_delta(
            product_positions, frame.cell, acceptor_o, secondary_o
        )
    else:
        oh_direction = min_image_delta(
            product_positions, frame.cell, transferred_h, acceptor_o
        )
    oh_direction = oh_direction / np.linalg.norm(oh_direction)
    hydrogen = product_positions[acceptor_o] + oh_direction * H_TRANSFER_O_H_TARGET_A
    # Express the product hydrogen as the minimum-image continuation of the
    # reactant hydrogen.  A lattice translation leaves the structure unchanged,
    # but interpolation code that continues a free atom by its minimum image
    # would otherwise report an endpoint mismatch of one whole cell.
    delta = hydrogen - reactant[transferred_h]
    fractional = delta @ np.linalg.inv(frame.cell)
    fractional -= np.rint(fractional)
    product_positions[transferred_h] = reactant[transferred_h] + fractional @ frame.cell

    crosses = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    initial_oh = min_image_delta(reactant, frame.cell, acceptor_o, transferred_h)
    initial_oh_distance = float(np.linalg.norm(initial_oh))
    initial_oh_direction = initial_oh / initial_oh_distance
    frames: list[np.ndarray] = []
    profile: list[dict[str, float]] = []
    for index in range(n_images):
        lam = index / (n_images - 1) if n_images > 1 else 1.0
        angle = total_angle * smoothstep(lam / rotation_complete_fraction)
        progress = smoothstep(
            (lam - transfer_start_fraction) / (1.0 - transfer_start_fraction)
        )
        step = (
            np.eye(3)
            + math.sin(angle) * crosses
            + (1.0 - math.cos(angle)) * (crosses @ crosses)
        )
        positions = reactant.copy()
        for atom in acceptor_group:
            relative = min_image_delta(reactant, frame.cell, chlorine_index, atom)
            positions[atom] = reactant[chlorine_index] + step @ relative
        # The hydrogen is carried in polar coordinates about the accepting oxygen:
        # the O-H direction swings from the reactant direction to the released
        # product direction while the O-H distance closes from its reactant value
        # to the bonded one.  A straight-line interpolation instead drags H past
        # both heavy atoms and clashes with them.
        direction = slerp_unit(initial_oh_direction, oh_direction, progress)
        distance = (1.0 - progress) * initial_oh_distance + progress * H_TRANSFER_O_H_TARGET_A
        positions[transferred_h] = positions[acceptor_o] + direction * distance
        frames.append(positions)
        profile.append(
            {
                "frame": index,
                "lambda": lam,
                "rotation_fraction": smoothstep(lam / rotation_complete_fraction),
                "transfer_fraction": progress,
                "rotation_angle_deg": math.degrees(angle),
                "n_h_distance_A": float(
                    np.linalg.norm(
                        min_image_delta(positions, frame.cell, donor_atom, transferred_h)
                    )
                ),
                "h_o_distance_A": distance,
            }
        )
    frames[0] = reactant
    frames[-1] = product_positions

    cation_rigid = tuple(index for index in molecule if index != transferred_h)
    return {
        "frames": frames,
        "reactant": reactant,
        "product": product_positions,
        "profile": profile,
        "rotation_axis": [float(value) for value in axis],
        "total_rotation_deg": math.degrees(total_angle),
        "secondary_acceptor_o": secondary_o,
        "n_o_distance_A": n_o_distance,
        "moving_atoms": tuple(sorted({*acceptor_group, transferred_h})),
        "rigid_groups": {
            "acceptor_anion": tuple(sorted(acceptor_group)),
            "cation_body": tuple(sorted(cation_rigid)),
        },
        "bond_changes": [
            {
                "atoms": [donor_atom, transferred_h],
                "reactant_bonded": True,
                "product_bonded": False,
            },
            {
                "atoms": [acceptor_o, transferred_h],
                "reactant_bonded": False,
                "product_bonded": True,
            },
        ],
    }


def rotation_sweep_images(
    frame: Frame,
    rotation_stage: dict[str, object],
    n_images: int,
) -> list[np.ndarray]:
    """Interpolate a rigid rotation of one group about a pivot atom.

    The sweep is generated here rather than through the rigid-group fit because
    the fit resolves one lattice shift per group: a group that straddles a cell
    face cannot be fitted even when it is perfectly rigid.  Rotation about the
    pivot preserves the internal geometry exactly.
    """

    pivot = int(rotation_stage["pivot_atom"])
    group = [int(index) for index in rotation_stage["group"]]
    rotation = np.asarray(rotation_stage["rotation"], dtype=float)
    axis, total = axis_angle_from_matrix(rotation)
    cross_matrix = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    base = np.asarray(rotation_stage["reactant_positions"], dtype=float)
    product = np.asarray(rotation_stage["product_positions"], dtype=float)
    images = []
    for index in range(n_images):
        fraction = index / (n_images - 1) if n_images > 1 else 1.0
        angle = total * fraction
        step = (
            np.eye(3)
            + math.sin(angle) * cross_matrix
            + (1.0 - math.cos(angle)) * (cross_matrix @ cross_matrix)
        )
        positions = base.copy()
        for atom in group:
            relative = min_image_delta(base, frame.cell, pivot, atom)
            positions[atom] = base[pivot] + step @ relative
        images.append(positions)
    # The last image must reproduce the declared product exactly.
    images[-1] = product
    return images


def wrap_into_cell(frame: Frame) -> tuple[np.ndarray, list[dict]]:
    """Translate whole molecules by lattice vectors so each centroid is in [0,1).

    A symmetry-expanded CIF can leave copies of a molecule outside the primary
    cell (fractional coordinates above one).  Interpolation code that continues a
    free atom by its minimum image then disagrees with a declared endpoint that
    keeps the original image, and the two differ by exactly one lattice vector.
    Wrapping every molecule as a rigid unit removes that ambiguity without moving
    any atom relative to its own molecule.
    """

    positions = frame.positions.copy()
    cell = np.asarray(frame.cell, dtype=float)
    inverse = np.linalg.inv(cell)
    seen: set[int] = set()
    records: list[dict] = []
    for index in range(frame.n_atoms):
        if index in seen:
            continue
        molecule = molecule_of(frame, index, ionic=False)
        seen.update(molecule)
        centroid = positions[np.asarray(molecule, dtype=int)].mean(axis=0)
        fractional = centroid @ inverse
        shift = -np.floor(fractional)
        if np.any(shift != 0):
            records.append(
                {
                    "molecule_seed": int(index),
                    "n_atoms": len(molecule),
                    "lattice_shift": [int(value) for value in shift],
                }
            )
            positions[np.asarray(molecule, dtype=int)] += shift @ cell
    return positions, records


@dataclass
class Endpoints:
    """Reactant/product geometry pair plus the path declaration."""

    reactant: np.ndarray
    product: np.ndarray
    bond_changes: list[dict[str, object]]
    rigid_groups: dict[str, tuple[int, ...]]
    moving_atoms: tuple[int, ...]
    declaration: dict[str, object] = field(default_factory=dict)


def build_h_transfer(
    frame: Frame,
    *,
    molecule: list[int],
    donor_atom: int,
    transferred_h: int,
    acceptor_o: int,
    acceptor_group: tuple[int, ...],
    cation_rigid: tuple[int, ...] | None = None,
    product_reference_positions: np.ndarray | None = None,
) -> Endpoints:
    """Move one N-H hydrogen onto an acceptor oxygen.

    The acceptor O-H direction is taken from a post-event reference frame when
    one is supplied, so the product orientation is a configuration the system
    actually adopts; otherwise it follows the reactant O...H line.
    """

    if product_reference_positions is None:
        direction = min_image_delta(frame.positions, frame.cell, acceptor_o, transferred_h)
    else:
        direction = min_image_delta(product_reference_positions, frame.cell, acceptor_o, transferred_h)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise ValueError("degenerate O...H direction")
    product = frame.positions.copy()
    product[transferred_h] = (
        frame.positions[acceptor_o] + direction / norm * H_TRANSFER_O_H_TARGET_A
    )
    rigid_cation = (
        cation_rigid
        if cation_rigid is not None
        else tuple(i for i in molecule if i != transferred_h)
    )
    return Endpoints(
        reactant=frame.positions.copy(),
        product=product,
        bond_changes=[
            {
                "atoms": [donor_atom, transferred_h],
                "reactant_bonded": True,
                "product_bonded": False,
            },
            {
                "atoms": [acceptor_o, transferred_h],
                "reactant_bonded": False,
                "product_bonded": True,
            },
        ],
        rigid_groups={
            "acceptor_anion": tuple(sorted(acceptor_group)),
            "cation_body": tuple(sorted(rigid_cation)),
        },
        moving_atoms=(transferred_h,),
        declaration={
            "kind": "h_transfer",
            "target": {"o_h_distance_A": H_TRANSFER_O_H_TARGET_A},
            "product_o_h_direction_source": (
                "reactant frame O...H line"
                if product_reference_positions is None
                else "post-event reference frame O...H line"
            ),
            "reactant_n_h_distance_A": float(
                np.linalg.norm(
                    min_image_delta(frame.positions, frame.cell, donor_atom, transferred_h)
                )
            ),
            "reactant_h_o_distance_A": float(
                np.linalg.norm(
                    min_image_delta(frame.positions, frame.cell, acceptor_o, transferred_h)
                )
            ),
        },
    )


def build_cn_open(
    frame: Frame,
    *,
    molecule: list[int],
    bond_pair: tuple[int, int],
    ring: dict[str, object],
) -> Endpoints:
    """Translate the bridge CH group away from the ring nitrogen.

    The moving rigid group is the broken-bond carbon together with its
    hydrogens; the rest of the cation stays rigid and fixed.
    """

    carbon, nitrogen = bond_pair
    if frame.symbols[carbon] == "N" and frame.symbols[nitrogen] == "C":
        carbon, nitrogen = nitrogen, carbon
    if frame.symbols[carbon] != "C" or frame.symbols[nitrogen] != "N":
        raise ValueError("bond_pair must contain one carbon and one nitrogen")
    direction = min_image_delta(frame.positions, frame.cell, nitrogen, carbon)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise ValueError("degenerate C-N direction")
    shift = (CN_OPEN_TARGET_A - norm) * direction / norm
    moving = {carbon, *hydrogens_on(frame, carbon)}
    product = frame.positions.copy()
    for index in sorted(moving):
        product[index] = frame.positions[index] + shift
    remainder = tuple(i for i in molecule if i not in moving)
    return Endpoints(
        reactant=frame.positions.copy(),
        product=product,
        bond_changes=[
            {"atoms": [carbon, nitrogen], "reactant_bonded": True, "product_bonded": False}
        ],
        rigid_groups={
            "bridge_fragment": tuple(sorted(moving)),
            "cation_remainder": tuple(sorted(remainder)),
        },
        moving_atoms=tuple(sorted(moving)),
        declaration={
            "kind": "cn_open",
            "target": {"c_n_distance_A": CN_OPEN_TARGET_A},
            "reactant_c_n_distance_A": norm,
            "ring": {
                "atoms": [int(i) for i in ring["ring"]],
                "short_bridge": [int(i) for i in ring["short_bridge"]],
                "long_bridge": [int(i) for i in ring["long_bridge"]],
            },
        },
    )


def validate_endpoints(frame: Frame, endpoints: Endpoints) -> dict[str, object]:
    """Check that nothing outside the moving set was displaced."""

    moved = np.linalg.norm(endpoints.product - endpoints.reactant, axis=1)
    stationary = np.setdiff1d(
        np.arange(frame.n_atoms), np.asarray(endpoints.moving_atoms, dtype=int)
    )
    moving = np.asarray(endpoints.moving_atoms, dtype=int)
    return {
        "n_atoms": frame.n_atoms,
        "max_displacement_A": float(moved.max()),
        "max_displacement_outside_moving_set_A": float(moved[stationary].max())
        if stationary.size
        else 0.0,
        "moving_atoms": [int(i) for i in moving],
        "moving_centroid_product": [float(value) for value in endpoints.product[moving].mean(axis=0)],
    }


def active_clash_report(
    frame: Frame, positions: np.ndarray, active: tuple[int, ...]
) -> dict[str, object]:
    """Minimum non-bonded distance among the active atoms and their neighbours."""

    neighbourhood = set(int(i) for i in active)
    for index in sorted(neighbourhood):
        for other in range(frame.n_atoms):
            if bonded(positions, frame.cell, frame.symbols, index, other):
                neighbourhood.add(other)
    ordered = sorted(neighbourhood)
    worst = math.inf
    worst_pair: tuple[int, int] | None = None
    for position, i in enumerate(ordered):
        for j in ordered[position + 1 :]:
            if bonded(positions, frame.cell, frame.symbols, i, j):
                continue
            distance = float(np.linalg.norm(min_image_delta(positions, frame.cell, i, j)))
            if distance < worst:
                worst, worst_pair = distance, (i, j)
    if worst_pair is None:
        return {
            "min_nonbonded_distance_A": None,
            "min_nonbonded_pair": None,
            "clashes": 0,
        }
    return {
        "min_nonbonded_distance_A": float(worst),
        "min_nonbonded_pair": [int(worst_pair[0]), int(worst_pair[1])],
        "clash_limit_A": CLASH_LIMIT_A,
        "clashes": int(worst < CLASH_LIMIT_A),
    }
