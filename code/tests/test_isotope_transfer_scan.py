import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_transfer_scan import descending_force_brackets, force_components


def test_parallel_and_perpendicular_components_are_geometric():
    parallel, perpendicular = force_components([3, 4, 0], [2, 0, 0])
    assert parallel == pytest.approx(3)
    assert perpendicular == pytest.approx(4)
    with pytest.raises(ValueError):
        force_components([1, 2, 3], [0, 0, 0])


def test_force_sign_change_only_brackets_a_possible_maximum():
    brackets = descending_force_brackets([0, 0.25, 0.5, 0.75, 1], [-2, -1, 1, 2, -1])
    assert len(brackets) == 1
    assert brackets[0]["left_fraction"] == pytest.approx(0.25)
    assert brackets[0]["right_fraction"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        descending_force_brackets([0, 0], np.array([-1, 1]))
