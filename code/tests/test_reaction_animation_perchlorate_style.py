"""Tracked ClO4 rendering must not jump when its ReacNet role changes."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithm" / "MatterVis"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "products"))

from reaction_animation_common import ComponentGraph, build_local_scene  # noqa: E402
from mat_viewer.config import atom_radius  # noqa: E402


ACCEPTOR = {0, 1, 2, 3, 4}
CL_O_BONDS = ((0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1))


def _frame():
    return SimpleNamespace(
        atomic_numbers=np.asarray([17, 8, 8, 8, 8, 7, 1]),
        positions=np.asarray([
            (1.0, 0.0, 0.0), (2.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0), (1.0, 1.5, 0.0), (1.0, 0.0, 1.5),
            (4.5, 0.0, 0.0), (3.4, 0.1, 0.0),
        ]),
        cell=np.eye(3) * 40.0,
    )


def _local_scene(components, focus):
    return build_local_scene(
        _frame(), components, focus, 5,
        reaction_context_ids=ACCEPTOR,
        acceptor_atom_ids=ACCEPTOR,
    )


def _cl_o_bonds(scene):
    labels = [atom["label"] for atom in scene["atoms"]]
    return [
        bond for bond in scene["bonds"]
        if "Cl1" in (labels[bond["i"]], labels[bond["j"]])
    ]


def test_tracked_perchlorate_style_is_constant_across_focus_handoff():
    donor = ComponentGraph("NH", (5, 6), ((5, 6, 1),))
    perchlorate = ComponentGraph("ClO4", (0, 1, 2, 3, 4), CL_O_BONDS)
    before = _local_scene((donor, perchlorate), donor)
    bridged = ComponentGraph(
        "NH-ClO4", tuple(range(7)), (*CL_O_BONDS, (5, 6, 1), (6, 1, 1))
    )
    during = _local_scene((bridged,), bridged)

    for scene, role in ((before, "reaction_context"), (during, "focus")):
        for atom_id in ACCEPTOR:
            atom = next(atom for atom in scene["atoms"] if atom["label"].endswith(str(atom_id + 1)))
            assert atom["_render_opacity_group_id"] == role
            assert atom["_render_style"] == "ball_stick"
            assert atom["_render_opacity_scale"] == 1.0
            assert atom["atom_radius"] == pytest.approx(atom_radius(atom["elem"]))
        bonds = _cl_o_bonds(scene)
        assert len(bonds) == 4
        assert all(bond["_render_style"] == "stick" for bond in bonds)
        assert all(bond["_render_radius_scale"] == 1.0 for bond in bonds)
        assert all(bond["alpha"] == 1.0 for bond in bonds)


def test_uniform_display_does_not_resurrect_broken_cl_o_bond():
    donor = ComponentGraph("NH", (5, 6), ((5, 6, 1),))
    perchlorate = ComponentGraph("ClO3", (0, 1, 2, 3), CL_O_BONDS[:3])
    oxygen = ComponentGraph("O", (4,), ())
    scene = _local_scene((donor, perchlorate, oxygen), donor)
    assert len(_cl_o_bonds(scene)) == 3
    assert scene["graph_metrics"]["focus_bond_count"] == 1