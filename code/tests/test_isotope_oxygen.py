import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_oxygen import oxygen_contacts, water_like_runs


def test_periodic_oxygen_contact_and_ambiguous_contacts():
    positions = np.array([[9.8, 1, 1], [0.2, 1, 1], [5, 5, 5], [5.4, 5, 5]], float)
    cell = np.diag([10.0, 10.0, 10.0])
    types = np.array([7, 4, 1, 4])
    unique, counts = oxygen_contacts(positions, cell, types, [1, 3], 1.0)
    assert unique.tolist() == [2, 4] and counts.tolist() == [1, 1]
    positions[3] = [0.4, 1, 1]
    unique, counts = oxygen_contacts(positions, cell, types, [1, 3], 1.0)
    assert unique.tolist() == [0, 0] and counts.tolist() == [2, 0]


def test_water_like_run_requires_same_oxygen_and_uninterrupted_frames():
    frames = np.arange(8)
    oxygen = [4, 4, 4, 4, 5, 5, 5, 5]
    flags = [True, True, False, True, True, True, True, True]
    assert water_like_runs(frames, oxygen, flags, 3) == [
        {"oxygen_atom_id": 5, "first_raw_frame": 4, "last_raw_frame": 7, "consecutive_snapshots": 4}
    ]
