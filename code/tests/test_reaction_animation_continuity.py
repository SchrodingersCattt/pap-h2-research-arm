"""The visual H--X hint must not become a chemical graph edge."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "products"))

from continuity_bonds import continuity_hints  # noqa: E402
from render_reaction_animations import attach_continuity_annotations  # noqa: E402
from mat_viewer.render.planning import prepare_render  # noqa: E402


def _frame(h, carbon=(0, 0, 0), oxygen=(3, 0, 0)):
    return SimpleNamespace(
        atomic_numbers=np.asarray([1, 6, 8]),
        positions=np.asarray([h, carbon, oxygen], dtype=float),
        cell=np.eye(3) * 20,
    )


def _bonded(partner=1):
    return (SimpleNamespace(atom_ids=(0, partner), bonds=((0, partner, 1),)),)


def _singleton():
    return (
        SimpleNamespace(atom_ids=(0,), bonds=()),
        SimpleNamespace(atom_ids=(1,), bonds=()),
        SimpleNamespace(atom_ids=(2,), bonds=()),
    )


def test_continuity_for_at_most_three_native_adjacent_frames():
    state, hints = continuity_hints(_frame((1.08, 0, 0)), _bonded(), 10, None, {})
    assert not hints
    isolated = _singleton()
    for frame in (11, 12, 13):
        state, hints = continuity_hints(_frame((1.36, 0, 0)), isolated, frame, frame - 1, state)
        assert len(hints) == 1
        assert (hints[0].hydrogen, hints[0].partner) == (0, 1)
        assert hints[0].frames_since_bond == frame - 10
        assert isolated[0].bonds == ()
    _, hints = continuity_hints(_frame((1.36, 0, 0)), isolated, 14, 13, state)
    assert not hints


def test_gap_distance_new_bond_and_nearer_acceptor_stop_old_hint():
    state, _ = continuity_hints(_frame((1.08, 0, 0)), _bonded(), 10, None, {})
    isolated = _singleton()
    assert not continuity_hints(_frame((1.36, 0, 0)), isolated, 12, 10, state)[1]
    assert not continuity_hints(_frame((1.48, 0, 0)), isolated, 11, 10, state)[1]
    assert not continuity_hints(_frame((1.34, 0, 0), oxygen=(1.32, 0, 0)), isolated, 11, 10, state)[1]
    # Do not fall back to a farther old C when a closer O exceeds its own cap.
    assert not continuity_hints(
        _frame((0, 0, 0), carbon=(1.38, 0, 0), oxygen=(1.36, 0, 0)),
        isolated, 11, 10, state,
    )[1]
    _, hints = continuity_hints(_frame((2, 0, 0)), _bonded(2), 11, 10, state)
    assert not hints


def test_oxygen_threshold_and_periodic_nearest_image():
    frame = _frame((0.1, 0, 0), carbon=(10, 0, 0), oxygen=(19.1, 0, 0))
    state, _ = continuity_hints(frame, _bonded(2), 0, None, {})
    frame.positions[0] = (0.4, 0, 0)  # minimum-image H--O distance = 1.30 A
    state, hints = continuity_hints(frame, _singleton(), 1, 0, state)
    assert len(hints) == 1 and hints[0].element == "O"
    assert hints[0].distance_A == pytest.approx(1.3)


def test_hint_is_native_display_only_line_in_both_panels():
    frame = _frame((1.36, 0, 0))
    previous, _ = continuity_hints(_frame((1.08, 0, 0)), _bonded(), 10, None, {})
    _, hints = continuity_hints(frame, _singleton(), 11, 10, previous)
    atoms = [
        {"elem": symbol, "cart": frame.positions[i], "label": f"{symbol}{i}",
         "_render_opacity_group_id": "focus"}
        for i, symbol in enumerate(("H", "C", "O"))
    ]
    full = {"atoms": atoms, "bonds": [], "matrix": frame.cell, "display_mode": "cluster"}
    local = {
        "atoms": atoms, "bonds": [], "matrix": frame.cell, "display_mode": "cluster",
        "atom_positions_by_id": {str(i): pos.tolist() for i, pos in enumerate(frame.positions)},
    }
    report = attach_continuity_annotations(full, local, hints)
    assert report[0]["frames_since_real_bond"] == 1
    assert report[0]["panels"] == ["full", "local"]
    for scene in (full, local):
        assert scene["bonds"] == []
        plan = prepare_render(scene, render={"show_cell": False})
        annotations = [p for p in plan.primitives if p.metadata.get("kind") == "bond_annotation"]
        assert len(annotations) == 1
        assert annotations[0].metadata["display_only"] is True
        assert annotations[0].dash == (7.0, 5.0)
        assert annotations[0].rgba[-1] == pytest.approx(0.42)
        assert not [p for p in plan.primitives if p.metadata.get("kind") == "bond"]


def test_local_annotation_does_not_point_to_unrendered_periodic_image():
    frame = _frame((0.4, 0, 0), carbon=(10, 0, 0), oxygen=(19.1, 0, 0))
    previous, _ = continuity_hints(frame, _bonded(2), 10, None, {})
    _, hints = continuity_hints(frame, _singleton(), 11, 10, previous)
    atoms = [
        {"cart": frame.positions[i], "_render_opacity_group_id": "focus"}
        for i in range(3)
    ]
    full = {"atoms": atoms, "bonds": []}
    local = {
        "bonds": [],
        "atom_positions_by_id": {"0": [0, 0, 0], "2": [19.1, 0, 0]},
    }
    assert not attach_continuity_annotations(full, local, hints)
    assert not full.get("bond_annotations")
    assert not local.get("bond_annotations")
    local["atom_positions_by_id"]["2"] = [-1.32, 0, 0]
    report = attach_continuity_annotations(full, local, hints)
    assert report[0]["panels"] == ["local"]
    assert not full.get("bond_annotations")
    assert len(local["bond_annotations"]) == 1
