"""Screen crystallographic DABCO N-H···O(ClO4) contacts for DFT path setup.

This is a geometry inventory only. It does not assign a proton-transfer
mechanism, barrier, transition state, or rate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from ase.geometry import find_mic
from ase.io import read


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def formula(symbols: list[str]) -> str:
    counts = Counter(symbols)
    order = ["C", "H", "N", "O", "Cl", "K"]
    return "".join(f"{element}{counts.pop(element)}" if counts.get(element, 0) != 1
                   else element for element in order if counts.get(element, 0)) + "".join(
        f"{element}{count}" if count != 1 else element for element, count in sorted(counts.items())
    )


def mic(vector: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> tuple[np.ndarray, float]:
    displacement, distance = find_mic(vector, cell, pbc=pbc)
    return np.asarray(displacement, dtype=float), float(distance)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True, help="ordered periodic CIF")
    parser.add_argument("--molecule-inventory", required=True,
                        help="MCK io molecules --json output for the same CIF")
    parser.add_argument("--output-dir", required=True, help="new output directory; must not exist")
    args = parser.parse_args()
    structure = Path(args.structure).resolve()
    inventory_path = Path(args.molecule_inventory).resolve()
    output = Path(args.output_dir).resolve()
    for path in (structure, inventory_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if not isinstance(inventory, list):
        raise ValueError("MCK molecule inventory must be a JSON list")
    atoms = read(structure)
    symbols = atoms.get_chemical_symbols()
    observed_counts = Counter(symbols)
    expected_counts = Counter({"C": 48, "H": 112, "N": 16, "O": 96, "Cl": 24, "K": 8})
    if len(atoms) != 304 or observed_counts != expected_counts:
        raise ValueError(f"unexpected CIF composition/order: atoms={len(atoms)}, counts={dict(observed_counts)}")
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    positions = np.asarray(atoms.positions, dtype=float)
    if not bool(pbc.all()):
        raise ValueError("ordered DAP-2 input must be periodic in all directions")

    dabco = [row for row in inventory if row.get("formula") == "C6H14N2"]
    if len(dabco) != 8:
        raise ValueError(f"expected eight DABCOH2 molecules, found {len(dabco)}")
    for row in dabco:
        indices = [int(index) for index in row["atom_indices"]]
        if len(indices) != 22 or formula([symbols[index] for index in indices]) != "C6H14N2":
            raise ValueError(f"MCK/ASE atom ordering mismatch for molecule {row.get('molecule_index')}")

    nitrogen = np.asarray([i for i, symbol in enumerate(symbols) if symbol == "N"], dtype=int)
    oxygen = np.asarray([i for i, symbol in enumerate(symbols) if symbol == "O"], dtype=int)
    chlorine = np.asarray([i for i, symbol in enumerate(symbols) if symbol == "Cl"], dtype=int)
    # Confirm that each perchlorate oxygen has a short Cl-O bond to one chlorine.
    oxygen_to_cl = {}
    for o in oxygen:
        candidates = []
        for cl in chlorine:
            _, distance = mic(positions[cl] - positions[o], cell, pbc)
            candidates.append((distance, int(cl)))
        distance, cl = min(candidates)
        if distance > 1.9:
            raise ValueError(f"oxygen {o} has no plausible Cl-O bond (nearest={distance:.3f} A)")
        oxygen_to_cl[int(o)] = (cl, distance)

    rows = []
    nh_index = 0
    for molecule in dabco:
        indices = set(map(int, molecule["atom_indices"]))
        molecule_n = [i for i in indices if symbols[i] == "N"]
        molecule_h = [i for i in indices if symbols[i] == "H"]
        for n in molecule_n:
            bonded_h = []
            for h in molecule_h:
                vector, distance = mic(positions[h] - positions[n], cell, pbc)
                if distance <= 1.25:
                    bonded_h.append((int(h), vector, distance))
            if len(bonded_h) != 1:
                raise ValueError(f"N atom {n} has {len(bonded_h)} N-H candidates; expected one")
            h, vector_nh, distance_nh = bonded_h[0]
            contacts = []
            for o in oxygen:
                vector_ho, distance_ho = mic(positions[o] - positions[h], cell, pbc)
                if distance_ho > 4.5:
                    continue
                donor_to_acceptor, distance_no = mic(positions[o] - positions[n], cell, pbc)
                if distance_ho <= 1e-10:
                    continue
                h_to_n = -vector_nh / distance_nh
                h_to_o = vector_ho / distance_ho
                cosine = float(np.clip(np.dot(h_to_n, h_to_o), -1.0, 1.0))
                angle = math.degrees(math.acos(cosine))
                cl, cl_o_distance = oxygen_to_cl[int(o)]
                contacts.append({
                    "molecule_index": int(molecule["molecule_index"]), "nh_index": nh_index,
                    "N_atom_zero_based": int(n), "H_atom_zero_based": int(h),
                    "N_H_A": distance_nh, "O_atom_zero_based": int(o),
                    "nearest_Cl_atom_zero_based": cl, "Cl_O_A": cl_o_distance,
                    "H_O_A": distance_ho, "N_O_A": distance_no, "N_H_O_angle_deg": angle,
                    "screened_hbond": bool(distance_ho <= 3.6 and angle >= 120.0),
                })
            contacts.sort(key=lambda row: (-row["N_H_O_angle_deg"], row["H_O_A"], row["N_O_A"]))
            for rank, contact in enumerate(contacts, start=1):
                contact["rank_for_donor"] = rank
                rows.append(contact)
            nh_index += 1

    if nh_index != 16:
        raise ValueError(f"expected 16 crystallographic N-H donors, found {nh_index}")
    frame = pd.DataFrame(rows).sort_values(
        ["molecule_index", "N_atom_zero_based", "rank_for_donor"]
    ).reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=False)
    table_path = output / "nh_o_contacts.csv"
    frame.to_csv(table_path, index=False)
    manifest = {
        "schema": "pap-h2.dap2-reactant-hbond-contact-screen/v1",
        "structure": {"path": str(structure), "bytes": structure.stat().st_size,
                      "sha256": sha256(structure)},
        "molecule_inventory": {"path": str(inventory_path), "bytes": inventory_path.stat().st_size,
                               "sha256": sha256(inventory_path)},
        "software": {"ase_version": importlib.metadata.version("ase"),
                     "numpy_version": np.__version__},
        "structure_facts": {"atoms": int(len(atoms)), "cell_A": cell.tolist(),
                            "formula": "KH14C6N2(ClO4)3", "dabcoh2_molecules": len(dabco),
                            "nh_donors": nh_index},
        "screen": {"N_H_bond_check_max_A": 1.25, "Cl_O_check_max_A": 1.9,
                   "candidate_H_O_max_A": 3.6, "candidate_N_H_O_min_deg": 120.0,
                   "all_O_contact_rows_max_H_O_A": 4.5,
                   "claim_limit": "static-crystal geometric contact screen only; not a reaction path, transition state, barrier, or rate"},
        "outputs": [{"path": table_path.name, "bytes": table_path.stat().st_size,
                     "sha256": sha256(table_path), "rows": int(len(frame)),
                     "screened_contacts": int(frame["screened_hbond"].sum())}],
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output), "nh_donors": nh_index,
                      "contacts": len(frame), "screened_hbonds": int(frame["screened_hbond"].sum()),
                      "analysis_manifest": str(output / "analysis_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
