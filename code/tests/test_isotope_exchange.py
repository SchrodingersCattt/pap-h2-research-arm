import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_exchange import nitrogen_occupancy, sampled_isotope_switches


def test_periodic_contact_and_shared_hydrogen_are_distinguished():
    cell = np.diag([10.0, 10.0, 10.0])
    positions = np.array([[9.8, 1, 1], [0.2, 1, 1], [5, 5, 5], [5.6, 5, 5]], float)
    types = np.array([3, 7, 3, 1])
    states, partners = nitrogen_occupancy(positions, cell, types, [1, 3], {2}, 1.0)
    assert states.tolist() == [2, 1] and partners.tolist() == [2, 4]
    positions[2] = [0.4, 1, 1]
    states, partners = nitrogen_occupancy(positions, cell, types, [1, 3], {2}, 1.0)
    assert states.tolist() == [3, 3] and partners.tolist() == [0, 0]
    with pytest.raises(ValueError, match="D type IDs"):
        nitrogen_occupancy(positions, cell, types, [1, 3], set(), 1.0)


def test_sampled_switch_preserves_gap_and_confirmation_time():
    states = [1] * 6 + [0, 3] + [2] * 6 + [1] * 3
    events = sampled_isotope_switches(states, np.arange(len(states)) * 10, 6)
    assert len(events) == 1
    assert events[0] == {"from_isotope": "H", "to_isotope": "D", "previous_end_frame": 50,
                         "new_start_frame": 80, "confirmation_frame": 130, "unresolved_sample_count": 2}
