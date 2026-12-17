"""Deterministic, H-aware camera selection; never transforms molecular coordinates.

Visibility is a geometric proxy using sampled sphere surfaces and projected
bond capsules, not a photometric guarantee. The full parent is scored equally
across all H atoms; pure-deletion products cannot introduce new occluders.
Final renders still require visual inspection.
"""
from __future__ import annotations

import math
import numpy as np

ATOM_RADIUS = 0.092  # Measured MatterVis ball_stick radius at atom_scale=.4.
BOND_RADIUS = 0.075
ORTHO_SCALE = 3.4
PANEL_SIZE = (1800, 1500)
ANNOTATION_RADIUS_PX = 90.0


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def screen_basis(direction, up):
    viewer = unit(direction)
    right = unit(np.cross(-viewer, up))
    vertical = unit(np.cross(right, -viewer))
    return right, vertical, viewer


def camera_metrics(graph, profile, *, target=None):
    ids = sorted(graph)
    index = {node: i for i, node in enumerate(ids)}
    xyz = np.asarray([graph.nodes[n]["xyz"] for n in ids], dtype=float)
    center = xyz.mean(axis=0) if target is None else np.asarray(target, dtype=float)
    right, up, viewer = screen_basis(profile["view_direction"], profile["camera_up"])
    coords = (xyz - center) @ np.column_stack((right, up, viewer))
    xy, depth = coords[:, :2], coords[:, 2]  # Larger depth is nearer the viewer.
    bonds = np.asarray([(index[a], index[b]) for a, b in graph.edges], dtype=int).reshape(-1, 2)
    offsets = [(0., 0.)]
    for radius, count in ((.5, 8), (.85, 16)):
        offsets.extend((radius * math.cos(2 * math.pi * i / count),
                        radius * math.sin(2 * math.pi * i / count)) for i in range(count))
    offsets = np.asarray(offsets) * ATOM_RADIUS
    surface_z = np.sqrt(ATOM_RADIUS ** 2 - np.sum(offsets ** 2, axis=1))
    visible = []
    for i in range(len(ids)):
        points = xy[i] + offsets
        front = depth[i] + surface_z
        separation2 = np.sum((points[:, None, :] - xy[None, :, :]) ** 2, axis=2)
        atom_front = depth[None, :] + np.sqrt(np.maximum(ATOM_RADIUS ** 2 - separation2, 0))
        blocked = (separation2 < ATOM_RADIUS ** 2) & (atom_front > front[:, None] + 1e-8)
        blocked[:, i] = False
        occluded = blocked.any(axis=1)
        other_bonds = bonds[(bonds != i).all(axis=1)]
        if len(other_bonds):
            a, b = other_bonds[:, 0], other_bonds[:, 1]
            delta = xy[b] - xy[a]
            denominator = np.sum(delta ** 2, axis=1)
            t = np.clip(np.sum((points[:, None, :] - xy[a]) * delta, axis=2)
                        / np.maximum(denominator, 1e-12), 0, 1)
            t[:, denominator < 1e-12] = (depth[b] > depth[a])[denominator < 1e-12]
            closest = xy[a] + t[:, :, None] * delta
            distance2 = np.sum((points[:, None, :] - closest) ** 2, axis=2)
            bond_front = depth[a] + t * (depth[b] - depth[a]) + np.sqrt(np.maximum(BOND_RADIUS ** 2 - distance2, 0))
            occluded |= ((distance2 < BOND_RADIUS ** 2) & (bond_front > front[:, None] + 1e-8)).any(axis=1)
        visible.append(float(np.mean(~occluded)))
    hydrogen = [i for i, n in enumerate(ids) if graph.nodes[n]["element"] == "H"]
    heavy = [i for i in range(len(ids)) if i not in hydrogen]
    h_bonds = []
    clearances = []
    for h in hydrogen:
        neighbors = list(graph.neighbors(ids[h]))
        if len(neighbors) != 1:
            raise ValueError("retained explicit H must have one donor")
        donor = index[neighbors[0]]
        planar = float(np.linalg.norm(xy[h] - xy[donor]))
        length = float(np.linalg.norm(xyz[h] - xyz[donor]))
        h_bonds.append({"hydrogen": ids[h], "donor": ids[donor], "projected_fraction": planar / length,
                        "projected_length_A": planar, "visible_fraction_proxy": visible[h]})
        others = [i for i in range(len(ids)) if i not in (h, donor)]
        clearance = min((float(np.linalg.norm(xy[h] - xy[i])) - 2 * ATOM_RADIUS for i in others), default=1.)
        for a, b in bonds:
            if h in (a, b):
                continue
            delta = xy[b] - xy[a]
            t = np.clip(float((xy[h] - xy[a]) @ delta) / max(float(delta @ delta), 1e-12), 0, 1)
            clearance = min(clearance, float(np.linalg.norm(xy[h] - xy[a] - t * delta)) - ATOM_RADIUS - BOND_RADIUS)
        clearances.append(clearance)
    heavy_separations = [float(np.linalg.norm(xy[a] - xy[b])) for j, a in enumerate(heavy) for b in heavy[j + 1:]]
    pixel_scale = PANEL_SIZE[1] / (2 * ORTHO_SCALE)
    radii = np.array([ATOM_RADIUS * pixel_scale if i in hydrogen else ANNOTATION_RADIUS_PX for i in range(len(ids))])
    pixel_xy = np.column_stack((PANEL_SIZE[0] / 2 + xy[:, 0] * pixel_scale,
                                PANEL_SIZE[1] / 2 - xy[:, 1] * pixel_scale))
    edge_clearance = float(min(np.min(pixel_xy - radii[:, None]),
                               np.min(np.asarray(PANEL_SIZE) - pixel_xy - radii[:, None])))
    return {
        "metric_scope": "parent/retained sphere samples and projected bond-capsule occlusion proxy; visual review required",
        "hidden_h_count": sum(visible[i] < .6 for i in hydrogen),
        "short_h_bond_count": sum(b["projected_fraction"] < .45 for b in h_bonds),
        "hidden_heavy_count": sum(visible[i] < .6 for i in heavy),
        "crowded_heavy_pairs": sum(d < .35 for d in heavy_separations),
        "ambiguous_h_count": sum(d < 0 for d in clearances),
        "minimum_h_projected_fraction": min((b["projected_fraction"] for b in h_bonds), default=1.),
        "minimum_h_visible_fraction": min((visible[i] for i in hydrogen), default=1.),
        "h_clearance_10th_percentile_A": float(np.quantile(clearances, .1)) if clearances else 1.,
        "canvas_clearance_px": edge_clearance,
        "atom_visible_fraction_proxy": {str(n): visible[i] for i, n in enumerate(ids)},
        "h_bonds": h_bonds,
    }


def visibility_rank(metrics):
    """Prefer fewer bad features and then improve the worst H, not only a mean."""
    return (metrics["hidden_h_count"], metrics["short_h_bond_count"], metrics["hidden_heavy_count"],
            metrics["crowded_heavy_pairs"], metrics["ambiguous_h_count"],
            -round(metrics["minimum_h_projected_fraction"], 8),
            -round(metrics["minimum_h_visible_fraction"], 8),
            -round(metrics["h_clearance_10th_percentile_A"], 8))


def select_camera(parent, reference):
    right, up, viewer = screen_basis(reference["view_direction"], reference["camera_up"])
    target = np.mean([parent.nodes[n]["xyz"] for n in sorted(parent)], axis=0)
    trials = {}
    def evaluate(a, b):
        key = (float(a), float(b))
        if key in trials:
            return
        direction = unit(viewer + math.tan(math.radians(a)) * right + math.tan(math.radians(b)) * up)
        vertical = unit(up - direction * float(up @ direction))
        profile = {"view_direction": direction.tolist(), "camera_up": vertical.tolist()}
        metrics = camera_metrics(parent, profile, target=target)
        if metrics["canvas_clearance_px"] < 20:
            return
        deviation = math.degrees(math.acos(float(np.clip(direction @ viewer, -1, 1))))
        trials[key] = {"profile": profile, "metrics": metrics, "offset_degrees": list(key),
                       "rotation_degrees": deviation}
    for a in range(-40, 41, 5):
        for b in range(-40, 41, 5):
            evaluate(a, b)
    if not trials or (0., 0.) not in trials:
        raise ValueError("reference camera fails the complete-parent/annotation framing constraint")
    ranking = lambda t: (*visibility_rank(t["metrics"]), round(t["rotation_degrees"], 8), *t["offset_degrees"])
    coarse = min(trials.values(), key=ranking)
    a0, b0 = coarse["offset_degrees"]
    for a in range(-4, 5):
        for b in range(-4, 5):
            evaluate(a0 + a, b0 + b)
    selected = min(trials.values(), key=ranking)
    baseline = trials[0., 0.]
    return {"schema": "pap-h2.second-decomp-camera/v1", "target": target.tolist(),
            "ortho_scale": ORTHO_SCALE, "panel_size": list(PANEL_SIZE),
            "geometry_proxy": {"atom_radius_A": ATOM_RADIUS, "bond_radius_A": BOND_RADIUS, "sphere_samples": 25},
            "search": {"coarse_degrees": [-40, 40, 5], "refine_degrees": [-4, 4, 1],
                       "valid_trial_count": len(trials), "randomness": "none", "population_weighting": "none"},
            "scope": "full intact parent with all H; one selected camera for every candidate of this material",
            "baseline": baseline, "selected": selected,
            "rank_not_worse_than_reference": ranking(selected) <= ranking(baseline)}