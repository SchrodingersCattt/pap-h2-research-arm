"""Tests for preserving geometry and atom identity during isotope labeling."""

from pathlib import Path
import sys

import pytest
from ase import Atoms
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_isotope_structures import molecule_inventory, replace_lammps_atom_types


def test_lammps_label_changes_only_selected_h_type_and_mass():
    text = """example

3 atoms
6 atom types

Masses

1 1.008 # H
2 12.011 # C
3 14.007 # N
4 15.999 # O
5 35.45 # Cl
6 39.0983 # K

Atoms # atomic

1 3 0.0 0.0 0.0
2 1 1.0 0.0 0.0
3 1 2.0 0.0 0.0
"""
    output = replace_lammps_atom_types(text, {2}, d_mass=2.01410177812)
    assert "7 atom types" in output
    assert "7 2.01410177812 # isotope D, electronic element H" in output
    assert "2 7 1.0 0.0 0.0" in output
    assert "3 1 2.0 0.0 0.0" in output
    with pytest.raises(ValueError):
        replace_lammps_atom_types(text, {1}, d_mass=2.01410177812)
    with pytest.raises(ValueError):
        replace_lammps_atom_types(text, {9}, d_mass=2.01410177812)


def test_inventory_uses_unique_nh_pairs_and_atom_ids():
    atoms = Atoms("NHNH", positions=[[1, 1, 1], [2, 1, 1], [5, 1, 1], [6, 1, 1]],
                  cell=[10, 10, 10], pbc=True)
    atoms.set_array("id", np.array([1, 2, 3, 4]))
    molecules, pairs, _ = molecule_inventory(atoms, nh_cutoff=1.1, heavy_bond_scale=1.2,
                                             expected_formula={"N": 1})
    assert [(n, h) for n, h, _ in pairs] == [(1, 2), (3, 4)]
    assert [m["initial_n_h_atom_ids"] for m in molecules] == [[2], [4]]

    ambiguous = Atoms("NNH", positions=[[1, 1, 1], [3, 1, 1], [2, 1, 1]],
                      cell=[10, 10, 10], pbc=True)
    ambiguous.set_array("id", np.array([1, 2, 3]))
    with pytest.raises(ValueError, match="uniquely assigned"):
        molecule_inventory(ambiguous, nh_cutoff=1.1, heavy_bond_scale=1.2,
                           expected_formula={"N": 1})
