"""Check CIF atom order and molecule centroids between ASE and MCK inventory."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import warnings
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--molecule-inventory", required=True)
    parser.add_argument("--output-dir", required=True, help="new output directory")
    args = parser.parse_args()
    structure = Path(args.structure).resolve()
    inventory_path = Path(args.molecule_inventory).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")
    for path in (structure, inventory_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atoms = read(structure)
    symbols = atoms.get_chemical_symbols()
    if len(atoms) != 304 or Counter(symbols) != Counter({
            "C": 48, "H": 112, "N": 16, "O": 96, "Cl": 24, "K": 8}):
        raise ValueError("ASE CIF reading did not preserve the expected DAP-2 unit-cell composition")
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    dabco = [row for row in inventory if row.get("formula") == "C6H14N2"]
    if len(dabco) != 8:
        raise ValueError(f"expected eight DABCOH2 molecule records, got {len(dabco)}")
    alignment_rows = []
    for molecule in dabco:
        indices = np.asarray(molecule["atom_indices"], dtype=int)
        if len(indices) != 22 or Counter(symbols[i] for i in indices) != Counter(
                {"C": 6, "H": 14, "N": 2}):
            raise ValueError(f"MCK atom indices do not map to the expected DABCOH2 formula: {molecule}")
        reference = positions[indices[0]]
        displacements, _ = find_mic(positions[indices] - reference, cell, pbc=pbc)
        ase_centroid = reference + np.mean(np.asarray(displacements, dtype=float), axis=0)
        mck_centroid = np.asarray(molecule["centroid"], dtype=float)
        delta, distance = find_mic(ase_centroid - mck_centroid, cell, pbc=pbc)
        alignment_rows.append({
            "molecule_index": int(molecule["molecule_index"]), "formula": molecule["formula"],
            "atom_count": int(len(indices)), "mck_centroid_x_A": float(mck_centroid[0]),
            "mck_centroid_y_A": float(mck_centroid[1]), "mck_centroid_z_A": float(mck_centroid[2]),
            "ase_unwrapped_centroid_x_A": float(ase_centroid[0]),
            "ase_unwrapped_centroid_y_A": float(ase_centroid[1]),
            "ase_unwrapped_centroid_z_A": float(ase_centroid[2]),
            "mic_centroid_delta_A": float(distance),
        })
    frame = pd.DataFrame(alignment_rows).sort_values("molecule_index").reset_index(drop=True)
    max_delta = float(frame["mic_centroid_delta_A"].max())
    if max_delta > 1e-6:
        raise ValueError(f"ASE/MCK DABCO centroid alignment failed: max MIC delta={max_delta:.6g} A")

    oxygen = [i for i, symbol in enumerate(symbols) if symbol == "O"]
    chlorine = [i for i, symbol in enumerate(symbols) if symbol == "Cl"]
    oxygen_counts = Counter()
    max_cl_o = 0.0
    for o in oxygen:
        distances = []
        for cl in chlorine:
            _, distance = find_mic(positions[cl] - positions[o], cell, pbc=pbc)
            distances.append((float(distance), int(cl)))
        distance, nearest_cl = min(distances)
        if distance > 1.9:
            raise ValueError(f"oxygen {o} has no plausible Cl-O bond")
        oxygen_counts[nearest_cl] += 1
        max_cl_o = max(max_cl_o, distance)
    if sorted(oxygen_counts.values()) != [4] * 24:
        raise ValueError(f"geometric ClO4 mapping is not four O per Cl: {dict(oxygen_counts)}")

    output.mkdir(parents=True, exist_ok=False)
    table = output / "molecule_centroid_alignment.csv"
    frame.to_csv(table, index=False)
    manifest = {
        "schema": "pap-h2.dap2-cif-mck-ase-alignment/v1",
        "structure": {"path": str(structure), "sha256": sha256(structure)},
        "molecule_inventory": {"path": str(inventory_path), "sha256": sha256(inventory_path)},
        "software": {"ase_version": importlib.metadata.version("ase"), "numpy_version": np.__version__},
        "checks": {
            "unit_cell_atom_count": int(len(atoms)), "dabco_molecule_count": len(dabco),
            "dabco_mic_centroid_max_delta_A": max_delta,
            "oxygen_count": len(oxygen), "chlorine_count": len(chlorine),
            "four_oxygen_per_chlorine": True, "max_nearest_cl_o_A": max_cl_o,
            "ase_warnings": [str(item.message) for item in caught],
            "claim_limit": "parser/atom-order alignment check only; no structural operation or reaction claim",
        },
        "outputs": [{"path": table.name, "bytes": table.stat().st_size, "sha256": sha256(table)}],
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["checks"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
