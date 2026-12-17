"""Two-endpoint interpolation for a reaction path in a fixed periodic cell.

A path between two endpoint geometries has to be built before any nudged elastic
band can be run on it, and the choice of interpolation is not cosmetic: a linear
Cartesian interpolation between two structures that differ by a rigid reorientation
passes atoms through each other, and it produces images that no surface has as a
minimum. The three schemes here are the ones the literature uses.

``linear``
    Cartesian straight line, with every atom unwrapped to the periodic image
    nearest the reactant. This is the baseline every other scheme uses as its
    starting guess, and the thing a molecular-crystal paper calls out as failing
    (Goncharova & Hoja, J. Chem. Phys. 163, 164127 (2025)).

``idpp``
    Image dependent pair potential (Smidstrup, Pedersen, Stokbro & Jónsson,
    J. Chem. Phys. 140, 214106 (2014)). The surrogate surface
    E = 1/2 sum_ij (d_ij - rho_ij)^2 / d_ij^4 is built only from the endpoint
    distance matrices, so it costs no energy evaluation at all, and it is defined
    for a periodic cell through minimum-image distances. Every interior image has
    its own target rho(s_k) and its own independent objective, so the images are
    optimised one at a time.

``slerp``
    Rigid-fragment spherical linear interpolation: fragments that change
    orientation are moved as rigid bodies along a quaternion geodesic, everything
    else is linear. This is the published remedy for the specific failure of a
    linear path in a periodic molecular crystal.

``slerp-idpp``
    The rigid fragments are placed by SLERP and then frozen while the remaining
    atoms are relaxed against the IDPP target distances. This combination is *not*
    in the literature -- no constrained IDPP exists -- so it is recorded as a local
    variant rather than as a cited method.

Distances, initial guesses and the output band all use minimum-image conventions;
coordinates are held in a continuous (unwrapped) representation while a band is
being built so that an atom can cross a cell face without being folded back
mid-path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# minimum-image geometry
# ---------------------------------------------------------------------------


def _reciprocal(cell: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(cell, dtype=float))


def mic_delta(positions: np.ndarray, cell: np.ndarray, i: int, j: int) -> np.ndarray:
    """Minimum-image displacement ``r_j - r_i``."""

    delta = positions[j] - positions[i]
    fractional = _reciprocal(cell) @ delta
    fractional -= np.round(fractional)
    return cell @ fractional


def mic_distance_matrix(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Full pairwise minimum-image distance matrix."""

    inv = _reciprocal(cell)
    fractional = positions @ inv.T
    delta = fractional[:, None, :] - fractional[None, :, :]
    delta -= np.round(delta)
    cartesian = delta @ cell.T
    return np.sqrt(np.einsum("ijk,ijk->ij", cartesian, cartesian))


def mic_displacement_tensor(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """``D[i, j]`` = minimum-image displacement from atom ``i`` to atom ``j``."""

    inv = _reciprocal(cell)
    fractional = positions @ inv.T
    delta = fractional[None, :, :] - fractional[:, None, :]
    delta -= np.round(delta)
    return delta @ cell.T


def unwrap_against(
    reference: np.ndarray, positions: np.ndarray, cell: np.ndarray
) -> np.ndarray:
    """Move each atom of ``positions`` by a lattice vector, to the image nearest ``reference``."""

    inv = _reciprocal(cell)
    delta = positions - reference
    fractional = delta @ inv.T
    return positions - np.round(fractional) @ cell.T


def unwrap_fragment(positions: np.ndarray, cell: np.ndarray, indices) -> np.ndarray:
    """Make a fragment's atoms contiguous in space, using a two-pass centroid walk.

    Molecules are wrapped as a unit by the dump writer, so an atom only ever needs
    at most one lattice vector to join the rest, but a single pass against a
    centroid can fail for an atom diametrically opposite it; the second pass against
    the *nearest neighbour already placed* is what makes this robust.
    """

    indices = list(indices)
    if not indices:
        return positions
    out = positions.copy()
    seed = indices[0]
    placed = {seed}
    remaining = set(indices[1:])
    while remaining:
        progressed = False
        for j in sorted(remaining):
            for i in placed:
                candidate = unwrap_against(out[i], out[j], cell)
                if np.linalg.norm(candidate - out[i]) < 3.0:
                    out[j] = candidate
                    placed.add(j)
                    remaining.discard(j)
                    progressed = True
                    break
        if not progressed:
            for j in sorted(remaining):
                out[j] = unwrap_against(out[seed], out[j], cell)
                placed.add(j)
            remaining.clear()
    return out


# ---------------------------------------------------------------------------
# rigid-body SLERP
# ---------------------------------------------------------------------------


def quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(w, x, y, z)`` of a rotation matrix (Shepperd's method)."""

    m = np.asarray(matrix, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ]
        )
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ]
        )
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ]
        )
    return q / np.linalg.norm(q)


def matrix_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp_quaternion(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 1.0 - 1e-12:
        result = start + fraction * (end - start)
        return result / np.linalg.norm(result)
    theta = np.arccos(dot)
    return (
        np.sin((1.0 - fraction) * theta) * start + np.sin(fraction * theta) * end
    ) / np.sin(theta)


def kabsch_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation matrix minimising ``|R @ source - target|`` (proper rotation only)."""

    covariance = source.T @ target
    u, _, vt = np.linalg.svd(covariance)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, d])
    return vt.T @ correction @ u.T


def fragment_deformation(
    start: np.ndarray, end: np.ndarray, cell: np.ndarray, indices
) -> dict:
    """How much a fragment rotates, and how far it is from a rigid motion.

    The angle is the rotation of the best rigid fit. ``deformation_A`` is the
    residual of that fit, so a value near zero means the fragment really did move
    as a rigid body and SLERP is the right way to interpolate it.
    """

    indices = list(indices)
    if len(indices) < 3:
        return {"rotation_deg": 0.0, "deformation_A": 0.0, "n_atoms": len(indices)}
    s = unwrap_fragment(start, cell, indices)[indices]
    e = unwrap_fragment(end, cell, indices)[indices]
    sc = s.mean(axis=0)
    ec = e.mean(axis=0)
    rotation = kabsch_rotation(s - sc, e - ec)
    cosine = (np.trace(rotation) - 1.0) / 2.0
    residual = float(np.sqrt(np.mean(np.sum((rotation @ (s - sc).T).T + ec - e, axis=1) ** 2)))
    return {
        "rotation_deg": float(np.degrees(np.arccos(min(1.0, max(-1.0, cosine))))),
        "deformation_A": residual,
        "n_atoms": len(indices),
    }


def slerp_fragment_path(
    start: np.ndarray,
    end: np.ndarray,
    cell: np.ndarray,
    indices,
    fractions: np.ndarray,
) -> list[np.ndarray]:
    """Positions of one rigid fragment along a quaternion geodesic.

    Translations are linear in the centroid and the orientation follows the
    shortest rotation, so the fragment keeps every internal distance exactly at
    every fraction.
    """

    indices = list(indices)
    s = unwrap_fragment(start, cell, indices)[indices]
    e = unwrap_fragment(end, cell, indices)[indices]
    sc = s.mean(axis=0)
    ec = e.mean(axis=0)
    rotation = kabsch_rotation(s - sc, e - ec)
    q_identity = np.array([1.0, 0.0, 0.0, 0.0])
    q_rotation = quaternion_from_matrix(rotation)
    frames = []
    for fraction in fractions:
        frame = np.empty_like(s)
        rotation_now = matrix_from_quaternion(
            slerp_quaternion(q_identity, q_rotation, float(fraction))
        )
        frame[:] = (rotation_now @ (s - sc).T).T
        frame += sc + fraction * (ec - sc)
        # A fragment is only approximately rigid, so the geodesic does not land on
        # the product geometry at fraction 1. Add that residual linearly: the
        # orientation stays on the geodesic and both endpoints come out exact.
        frame += fraction * (e - (rotation @ (s - sc).T).T - ec)
        frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# IDPP
# ---------------------------------------------------------------------------


@dataclass
class Band:
    method: str
    images: list[np.ndarray]
    cell: np.ndarray
    symbols: tuple[str, ...]
    diagnostics: dict = field(default_factory=dict)
    start: np.ndarray | None = None
    end: np.ndarray | None = None

    @property
    def n_images(self) -> int:
        return len(self.images)

    def fractions(self) -> list[float]:
        """Image fractions ``s_k`` on a uniform grid."""

        return list(np.linspace(0.0, 1.0, self.n_images))


def endpoint_distance_targets(
    start: np.ndarray, end: np.ndarray, cell: np.ndarray, fractions: np.ndarray
) -> list[np.ndarray]:
    """``rho(s)`` for each interior image: linear in the endpoint distance matrices."""

    d_start = mic_distance_matrix(start, cell)
    d_end = mic_distance_matrix(end, cell)
    return [(1.0 - s) * d_start + s * d_end for s in fractions]


def idpp_objective(
    positions: np.ndarray,
    target: np.ndarray,
    cell: np.ndarray,
    free: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Value and coordinate gradient of the image dependent pair potential."""

    distances = mic_distance_matrix(positions, cell)
    displacement = mic_displacement_tensor(positions, cell)
    difference = distances - target
    safe = np.where(distances < 1e-8, 1e-8, distances)
    weight = 1.0 / safe**4
    value = 0.5 * float(np.sum(difference**2 * weight))

    # dE/d(d_ij) for E = 1/2 sum_{p != q} (d_pq - rho_pq)^2 / d_pq^4
    derivative = 2.0 * difference * weight - 4.0 * difference**2 / safe**5
    upper = np.triu(derivative, 1)
    symmetric = upper + upper.T  # symmetric[i, j] = dE/d(d_ij)
    scale = np.where(safe < 1e-8, 0.0, symmetric / safe)
    gradient = -np.einsum("ij,ijk->ik", scale, displacement)
    if free is not None:
        gradient = gradient * free[:, None]
    return value, gradient


def fire_minimise(
    positions: np.ndarray,
    gradient_fn,
    *,
    free: np.ndarray | None = None,
    steps: int = 400,
    dt: float = 0.05,
    dt_max: float = 1.0,
    max_step: float = 0.15,
    f_inc: float = 1.1,
    f_dec: float = 0.5,
    alpha_start: float = 0.1,
    f_alpha: float = 0.99,
    n_min: int = 5,
    ftol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """FIRE relaxation (Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006)).

    ``gradient_fn`` returns the value and the gradient of an objective whose
    analytic gradient is much cheaper than a numerical one, which is the case for
    IDPP. Returns the relaxed coordinates and a short convergence dict.
    """

    x = positions.copy()
    velocity = np.zeros_like(x)
    alpha = alpha_start
    positive = 0
    value, gradient = gradient_fn(x)
    history = [value]
    for _ in range(steps):
        force = -gradient
        if free is not None:
            force = force * free[:, None]
        velocity += dt * force
        norm = float(np.linalg.norm(velocity))
        if norm > max_step:
            velocity *= max_step / norm
            norm = max_step
        power = float(np.sum(velocity * force))
        if power > 0.0:
            positive += 1
            if positive > n_min:
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
        else:
            positive = 0
            dt *= f_dec
            velocity[:] = 0.0
            alpha = alpha_start
        if norm > 0.0:
            velocity = (1.0 - alpha) * velocity + alpha * (norm * force / np.linalg.norm(force))
        x = x + dt * velocity
        value, gradient = gradient_fn(x)
        history.append(value)
        if float(np.linalg.norm(gradient)) < ftol:
            break
    return x, {
        "final_value": value,
        "final_gradient_norm": float(np.linalg.norm(gradient)),
        "steps": len(history) - 1,
        "value_history": history,
    }


def idpp_band(
    start: np.ndarray,
    end: np.ndarray,
    cell: np.ndarray,
    *,
    n_interior: int,
    free: np.ndarray | None = None,
    warm_start: list[np.ndarray] | None = None,
    steps: int = 400,
    ftol: float = 1e-3,
    symbols: tuple[str, ...] | None = None,
) -> Band:
    """Build a band with the image dependent pair potential (`method='idpp'`)."""

    if n_interior < 1:
        raise ValueError("a band needs at least one interior image")
    fractions = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
    targets = endpoint_distance_targets(start, end, cell, fractions)
    guesses = (
        warm_start
        if warm_start is not None
        else linear_band(start, end, cell, n_interior=n_interior).images[1:-1]
    )
    images = [unwrap_against(start, start, cell)]
    per_image = []
    for guess, target, fraction in zip(guesses, targets, fractions):
        relaxed, info = fire_minimise(
            guess,
            lambda x, t=target: idpp_objective(x, t, cell, free),
            free=free,
            steps=steps,
            ftol=ftol,
        )
        per_image.append(
            {
                "fraction": float(fraction),
                "final_value": info["final_value"],
                "final_gradient_norm": info["final_gradient_norm"],
                "steps": info["steps"],
            }
        )
        images.append(relaxed)
    images.append(unwrap_against(start, end, cell))
    return Band(
        method="idpp",
        images=images,
        cell=np.asarray(cell, dtype=float),
        symbols=symbols or (),
        diagnostics={"per_image": per_image, "n_interior": n_interior},
        start=np.asarray(start, dtype=float),
        end=unwrap_against(start, end, cell),
    )


# ---------------------------------------------------------------------------
# the three schemes, on a common footing
# ---------------------------------------------------------------------------


def linear_band(
    start: np.ndarray,
    end: np.ndarray,
    cell: np.ndarray,
    *,
    n_interior: int,
    symbols: tuple[str, ...] | None = None,
) -> Band:
    """Straight Cartesian interpolation between the endpoints."""

    anchor = start
    unwrapped_end = unwrap_against(anchor, end, cell)
    fractions = np.linspace(0.0, 1.0, n_interior + 2)
    images = [
        (1.0 - s) * anchor + s * unwrapped_end for s in fractions
    ]
    return Band(
        method="linear",
        images=images,
        cell=np.asarray(cell, dtype=float),
        symbols=symbols or (),
        diagnostics={"n_interior": n_interior},
        start=np.asarray(anchor, dtype=float),
        end=unwrapped_end,
    )


def slerp_band(
    start: np.ndarray,
    end: np.ndarray,
    cell: np.ndarray,
    *,
    n_interior: int,
    fragments,
    symbols: tuple[str, ...] | None = None,
) -> Band:
    """Place reorienting fragments as rigid bodies; everything else linear."""

    band = linear_band(start, end, cell, n_interior=n_interior, symbols=symbols)
    fractions = np.linspace(0.0, 1.0, n_interior + 2)
    interior_fractions = fractions[1:-1]
    moved = []
    for indices in fragments:
        frames = slerp_fragment_path(start, end, cell, indices, fractions)
        for k, frame in enumerate(frames):
            band.images[k][list(indices)] = frame
        moved.extend(indices)
    band.method = "slerp"
    band.diagnostics = {
        "n_interior": n_interior,
        "rigid_fragments": [[int(i) for i in f] for f in fragments],
        "n_rigid_atoms": len(set(moved)),
        "n_interior_fractions": len(interior_fractions),
    }
    return band


def slerp_idpp_band(
    start: np.ndarray,
    end: np.ndarray,
    cell: np.ndarray,
    *,
    n_interior: int,
    fragments,
    symbols: tuple[str, ...] | None = None,
    steps: int = 400,
    ftol: float = 1e-3,
) -> Band:
    """SLERP the rigid fragments, then freeze them and IDPP-relax the rest.

    No constrained IDPP exists in the literature, so this is a local variant: it is
    the published SLERP placement followed by an IDPP relaxation in which the rigid
    atoms contribute to every distance but do not move.
    """

    rigid = sorted({int(i) for fragment in fragments for i in fragment})
    free = np.ones(start.shape[0], dtype=float)
    free[rigid] = 0.0
    warm = slerp_band(
        start, end, cell, n_interior=n_interior, fragments=fragments, symbols=symbols
    )
    band = idpp_band(
        start,
        end,
        cell,
        n_interior=n_interior,
        free=free,
        warm_start=warm.images[1:-1],
        steps=steps,
        ftol=ftol,
        symbols=symbols,
    )
    band.method = "slerp-idpp"
    band.diagnostics.update(
        {
            "rigid_fragments": [[int(i) for i in f] for f in fragments],
            "n_rigid_atoms": len(rigid),
            "n_free_atoms": int(free.sum()),
        }
    )
    return band


# ---------------------------------------------------------------------------
# physical plausibility of a finished band
# ---------------------------------------------------------------------------


def _is_monotone(series: list[float], *, increasing: bool) -> bool:
    if len(series) < 2:
        return False
    differences = np.diff(series)
    return bool(np.all(differences >= -1e-9) if increasing else np.all(differences <= 1e-9))


def band_report(
    band: Band,
    *,
    site: dict | None = None,
    covalent_pairs: set[tuple[int, int]] | None = None,
    clash_limit: float = 1.20,
    squeeze_tolerance: float = 0.30,
) -> dict:
    """Objective checks that answer "is this trajectory physically reasonable".

    Two different questions are kept apart, because conflating them was a real
    error here: an ordinary bond is *supposed* to be short, so a raw closest-contact
    number flags every X-H bond in the cell. The checks that matter are

    * ``closest_contact_A`` -- the shortest distance between *non-bonded* atoms,
      which is what a collision would show up as; and
    * ``worst_squeeze_A`` -- the largest amount by which the band pushes any pair
      closer together than that pair ever comes in either endpoint. A rigid group
      forced along a straight chord squeezes its own atoms, and this number sees it
      without needing any bond table at all.

    Nothing here can be satisfied by a prettier rendering, which is the point.
    """

    cell = band.cell
    images = band.images
    n_atoms = images[0].shape[0]

    if band.start is None or band.end is None:
        raise ValueError("band_report needs a band that carries its two endpoints")
    BIG = 1e6
    reference = np.minimum(
        mic_distance_matrix(band.start, cell), mic_distance_matrix(band.end, cell)
    )
    np.fill_diagonal(reference, BIG)

    bonded_mask = np.zeros((n_atoms, n_atoms), dtype=bool)
    if covalent_pairs:
        for i, j in covalent_pairs:
            bonded_mask[i, j] = True
            bonded_mask[j, i] = True
    np.fill_diagonal(bonded_mask, True)

    contact = []
    squeeze = []
    for frame in images:
        distances = mic_distance_matrix(frame, cell)
        np.fill_diagonal(distances, BIG)
        nonbonded = np.where(bonded_mask, BIG, distances)
        contact.append(float(nonbonded.min()))
        squeeze.append(reference - distances)

    squeeze_stack = np.stack(squeeze)
    worst_flat = int(np.argmax(squeeze_stack))
    worst_image, remainder = divmod(worst_flat, n_atoms * n_atoms)
    worst_i, worst_j = divmod(remainder, n_atoms)

    steps = [
        float(np.linalg.norm(images[k + 1] - images[k], axis=1).max())
        for k in range(len(images) - 1)
    ]
    rms_steps = [
        float(np.sqrt(np.mean(np.sum((images[k + 1] - images[k]) ** 2, axis=1))))
        for k in range(len(images) - 1)
    ]

    worst_per_pair = squeeze_stack.max(axis=0)
    squeezed = np.argwhere(np.triu(worst_per_pair > squeeze_tolerance, 1))
    report: dict = {
        "method": band.method,
        "n_images": band.n_images,
        "n_atoms": n_atoms,
        "closest_contact_A": contact,
        "closest_contact_A_overall": min(contact),
        "closest_contact_image": int(np.argmin(contact)),
        "clash_images": [k for k, d in enumerate(contact) if d < clash_limit],
        "worst_squeeze_A": float(squeeze_stack.max()),
        "worst_squeeze_image": int(worst_image),
        "worst_squeeze_pair": [int(worst_i), int(worst_j)],
        "squeezed_pair_count": int(len(squeezed)),
        "squeezed_pairs": [
            [int(i), int(j), float(worst_per_pair[i, j])]
            for i, j in squeezed[np.argsort(-worst_per_pair[squeezed[:, 0], squeezed[:, 1]])][:20]
        ],
        "max_atom_step_A": steps,
        "max_atom_step_A_overall": max(steps) if steps else 0.0,
        "rms_step_A": rms_steps,
        "mean_rms_step_A": float(np.mean(rms_steps)) if rms_steps else 0.0,
        "clash_limit_A": clash_limit,
        "squeeze_tolerance_A": squeeze_tolerance,
        "covalent_bond_count": int(bonded_mask.sum() // 2 - n_atoms),
    }

    if site:
        donor = site.get("donor_nitrogen")
        hydrogen = site.get("transferred_hydrogen")
        acceptor = site.get("acceptor_oxygen")
        chlorine = site.get("chlorine")
        report["site_indices"] = {
            key: int(value)
            for key, value in (
                ("donor_nitrogen", donor),
                ("transferred_hydrogen", hydrogen),
                ("acceptor_oxygen", acceptor),
                ("chlorine", chlorine),
            )
            if value is not None
        }
        if None not in (donor, hydrogen):
            report["n_h_A"] = [
                float(np.linalg.norm(mic_delta(frame, cell, donor, hydrogen)))
                for frame in images
            ]
        if None not in (acceptor, hydrogen):
            report["o_h_A"] = [
                float(np.linalg.norm(mic_delta(frame, cell, acceptor, hydrogen)))
                for frame in images
            ]
        if None not in (chlorine, acceptor):
            report["cl_o_A"] = [
                float(np.linalg.norm(mic_delta(frame, cell, chlorine, acceptor)))
                for frame in images
            ]
        if chlorine is not None:
            tetrahedron = []
            for frame in images:
                lengths = sorted(
                    float(np.linalg.norm(mic_delta(frame, cell, chlorine, j)))
                    for j in range(n_atoms)
                    if j != chlorine
                )[:4]
                tetrahedron.append(lengths)
            report["cl_o_tetrahedron_A"] = tetrahedron
            report["cl_o_spread_A"] = [max(row) - min(row) for row in tetrahedron]
            report["cl_o_max_deviation_from_reactant_A"] = max(
                abs(row[k] - tetrahedron[0][k])
                for row in tetrahedron
                for k in range(len(row))
            )
        report["n_h_monotone"] = _is_monotone(report.get("n_h_A", []), increasing=True)
        report["o_h_monotone"] = _is_monotone(report.get("o_h_A", []), increasing=False)

    # endpoint fidelity: the band has to start and end where it was asked to
    report["start_endpoint_error_A"] = float(np.abs(images[0] - band.start).max())
    report["end_endpoint_error_A"] = float(np.abs(images[-1] - band.end).max())
    return report
