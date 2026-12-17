"""Regression checks for recovered CP2K geometry/force evidence."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from products.audit_cp2k_relaxation import (  # noqa: E402
    HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    last_force_block,
    restart_coordinates,
    signed_height,
)


def test_last_cp2k_force_block_is_used_and_converted_to_ev_per_angstrom():
    text = """ATOMIC FORCES in [a.u.]
      1 1 N 0.1 0.0 0.0
      2 2 H 0.0 0.2 0.0
SUM OF ATOMIC FORCES
ATOMIC FORCES in [a.u.]
      1 1 N 0.0 0.001 0.0
      2 2 H 0.0 0.0 -0.002
SUM OF ATOMIC FORCES
"""
    forces, symbols = last_force_block(text, 2)
    assert symbols == ["N", "H"]
    assert forces[1, 2] == pytest.approx(-0.002 * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM)
    with pytest.raises(ValueError, match="of 3 atoms"):
        last_force_block(text, 3)


def test_restart_coordinates_preserve_atom_order(tmp_path):
    restart = tmp_path / "restart"
    restart.write_text("&COORD\nN 1.0D+00 2.0 3.0\nH 4.0 5.0 6.0\n&END COORD\n")
    symbols, positions = restart_coordinates(restart)
    assert symbols == ["N", "H"]
    np.testing.assert_allclose(positions, [[1, 2, 3], [4, 5, 6]])


def test_plane_height_is_invariant_to_periodic_reimaging():
    atoms = Atoms("NCCC", positions=[[0.2, 5, 1], [9.9, 4, 0], [0.5, 4, 0], [0.2, 6, 0]],
                  cell=[10, 10, 10], pbc=True)
    before = signed_height(atoms, 0, 1, 2, 3)
    atoms.positions[1] += [10, 0, 0]
    assert abs(before) == pytest.approx(1.0)
    assert signed_height(atoms, 0, 1, 2, 3) == pytest.approx(before)
