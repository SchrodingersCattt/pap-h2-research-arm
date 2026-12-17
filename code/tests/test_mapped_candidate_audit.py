"""Check the path-audit calculations that inform the revision."""

import sys
from pathlib import Path

import pytest
from ase import Atoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from products.audit_mapped_candidate_paths import angle_sum, crossing_rows  # noqa: E402


def test_zero_crossings_are_interpolated_without_hiding_reversals():
    rows = [
        {"frame": 0, "q": -1.0, "height": 0.1},
        {"frame": 1, "q": 1.0, "height": 0.3},
        {"frame": 2, "q": -1.0, "height": 0.7},
    ]
    result = crossing_rows(rows, "q", ["height"])
    assert len(result) == 2
    assert result[0]["fraction"] == pytest.approx(0.5)
    assert result[0]["height"] == pytest.approx(0.2)
    assert result[1]["height"] == pytest.approx(0.5)


def test_angle_sum_is_invariant_to_periodic_reimaging():
    atoms = Atoms("NCCC", positions=[[0.1, 5, 5], [9.1, 5, 5], [0.1, 6, 5], [0.1, 5, 6]],
                  cell=[10, 10, 10], pbc=True)
    before = angle_sum(atoms, 0, [1, 2, 3])
    atoms.positions[1] -= [10, 0, 0]
    assert before == pytest.approx(270.0)
    assert angle_sum(atoms, 0, [1, 2, 3]) == pytest.approx(before)
