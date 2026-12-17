from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_isotope_reacnet_view import normalize


def frame(step, isotope_id=2):
    rows = [f"1 {7 if isotope_id == 1 else 1} H 0 0 0\n",
            f"2 {7 if isotope_id == 2 else 1} H 1 0 0\n",
            "3 3 N 2 0 0\n"]
    return (f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n3\n"
            "ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
            "ITEM: ATOMS id type element x y z\n" + "".join(rows))


def test_view_preserves_frames_and_ids_while_mapping_isotope_type():
    output = StringIO()
    stats = normalize(StringIO(frame(0) + frame(100)), output, isotope_ids={2},
                      source_type=7, target_type=1, expected_atoms=3)
    assert stats == {"frames": 2, "first_timestep": 0, "last_timestep": 100,
                     "replaced_atom_records": 2}
    assert output.getvalue().count("2 1 H 1 0 0") == 2
    assert "3 3 N 2 0 0" in output.getvalue()


def test_view_rejects_changed_isotope_identity():
    with pytest.raises(ValueError, match="isotope atom IDs changed"):
        normalize(StringIO(frame(0) + frame(100, isotope_id=1)), StringIO(),
                  isotope_ids={2}, source_type=7, target_type=1, expected_atoms=3)
