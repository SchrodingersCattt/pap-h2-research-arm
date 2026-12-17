import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preflight_isotope_exchange_relay import contiguous_runs


def test_contact_runs_split_on_missing_frame_or_species_change():
    rows = [
        {"raw_frame": 1, "oxygen_atom_id": 7, "species_smiles": "A"},
        {"raw_frame": 2, "oxygen_atom_id": 7, "species_smiles": "A"},
        {"raw_frame": 4, "oxygen_atom_id": 7, "species_smiles": "A"},
        {"raw_frame": 5, "oxygen_atom_id": 7, "species_smiles": "B"},
    ]
    runs = contiguous_runs(rows, ["oxygen_atom_id", "species_smiles"])
    assert [(x["first_raw_frame"], x["last_raw_frame"], x["species_smiles"]) for x in runs] == [
        (1, 2, "A"), (4, 4, "A"), (5, 5, "B")
    ]
