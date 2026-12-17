"""Prepare an explicit ABINIT static-PBE input for the ordered DAP-2 cell."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from ase.io import read


ELEMENT_ORDER = ("H", "C", "N", "O", "Cl", "K")
ZNUCL = {"H": 1, "C": 6, "N": 7, "O": 8, "Cl": 17, "K": 19}
EXPECTED_COUNTS = Counter({"C": 48, "H": 112, "N": 16, "O": 96, "Cl": 24, "K": 8})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True, help="ordered periodic DAP-2 CIF")
    parser.add_argument("--pseudopotentials-dir", required=True)
    parser.add_argument("--pseudopotential-manifest", required=True)
    parser.add_argument("--output-dir", required=True, help="new isolated calculation directory")
    parser.add_argument("--ecut-ha", type=float, required=True)
    parser.add_argument("--nband", type=int, required=True)
    parser.add_argument("--k-grid", type=int, nargs=3, required=True)
    parser.add_argument("--nstep", type=int, required=True)
    parser.add_argument("--mpi-ranks", type=int, required=True)
    parser.add_argument("--npband", type=int, required=True)
    parser.add_argument("--npfft", type=int, required=True)
    parser.add_argument("--np-spkpt", type=int, required=True)
    args = parser.parse_args()
    structure = Path(args.structure).resolve()
    pseudo_dir = Path(args.pseudopotentials_dir).resolve()
    pseudo_manifest_path = Path(args.pseudopotential_manifest).resolve()
    output = Path(args.output_dir).resolve()
    for path in (structure, pseudo_manifest_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    if not pseudo_dir.is_dir():
        raise NotADirectoryError(pseudo_dir)
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")
    if (args.ecut_ha <= 0 or args.nband <= 0 or args.nstep <= 0 or
            min(args.k_grid) < 1 or min(args.mpi_ranks, args.npband, args.npfft, args.np_spkpt) < 1):
        raise ValueError("cutoff, bands, steps, k-grid and parallel counts must be positive")
    if args.npband * args.npfft * args.np_spkpt != args.mpi_ranks:
        raise ValueError("npband*npfft*np_spkpt must equal the requested MPI rank count")
    if args.nband % args.npband != 0:
        raise ValueError("nband must be divisible by npband for this explicit parallel layout")

    pseudo_manifest = json.loads(pseudo_manifest_path.read_text(encoding="utf-8"))
    pseudo_records = {row["element"]: row for row in pseudo_manifest["pseudopotentials"]}
    if set(pseudo_records) != set(ELEMENT_ORDER):
        raise ValueError("pseudopotential manifest must contain exactly H, C, N, O, Cl and K")
    for element in ELEMENT_ORDER:
        record = pseudo_records[element]
        pseudo_path = pseudo_dir / record["filename"]
        if (not pseudo_path.is_file() or pseudo_path.stat().st_size != int(record["bytes"]) or
                sha256(pseudo_path) != record["sha256"]):
            raise ValueError(f"pseudopotential file does not match manifest: {pseudo_path}")
        header = pseudo_path.read_text(encoding="ascii", errors="ignore").splitlines()
        fields = header[1].split()
        codec = header[2].split()
        if (int(round(float(fields[0]))) != ZNUCL[element] or
                int(round(float(fields[1]))) != int(record["zion"]) or
                int(codec[0]) != 8 or int(codec[1]) != 11):
            raise ValueError(f"unexpected psp8 header for {element}: {header[:3]}")

    atoms = read(structure)
    symbols = atoms.get_chemical_symbols()
    counts = Counter(symbols)
    if len(atoms) != 304 or counts != EXPECTED_COUNTS:
        raise ValueError(f"unexpected ordered DAP-2 unit-cell composition: {len(atoms)} {dict(counts)}")
    if not bool(np.asarray(atoms.pbc, dtype=bool).all()):
        raise ValueError("DAP-2 static DFT input must be periodic in all three dimensions")
    cell = np.asarray(atoms.cell.array, dtype=float)
    lengths = np.linalg.norm(cell, axis=1)
    rprim = cell / lengths[:, None]
    xred = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    species_index = {element: index + 1 for index, element in enumerate(ELEMENT_ORDER)}
    typat = [species_index[symbol] for symbol in symbols]
    valence_electrons = sum(int(pseudo_records[symbol]["zion"]) for symbol in symbols)
    if valence_electrons != 1200 or args.nband < valence_electrons // 2:
        raise ValueError(f"invalid electron/band count: valence={valence_electrons}, nband={args.nband}")

    output.mkdir(parents=True, exist_ok=False)
    lines = [
        "# Static periodic DAP-2 PBE single-point preflight; not a transition-state calculation.",
        "# Atom order and coordinates are read from the explicitly hashed CIF source.",
        "",
        f"acell {lengths[0]:.12f} {lengths[1]:.12f} {lengths[2]:.12f} angstrom",
        "rprim",
        *["  " + "  ".join(f"{value:.14f}" for value in row) for row in rprim],
        f"natom {len(atoms)}",
        f"ntypat {len(ELEMENT_ORDER)}",
        "znucl " + " ".join(str(ZNUCL[element]) for element in ELEMENT_ORDER),
        "typat",
    ]
    lines.extend("  " + " ".join(str(x) for x in typat[i:i + 16])
                 for i in range(0, len(typat), 16))
    lines.extend(["xred"])
    lines.extend("  " + "  ".join(f"{value:.12f}" for value in row) for row in xred)
    lines.extend([
        "",
        f"ecut {args.ecut_ha:.8f}",
        f"nband {args.nband}",
        "ixc 11",
        "occopt 1",
        "kptopt 1",
        "ngkpt " + " ".join(str(value) for value in args.k_grid),
        "nshiftk 1",
        "shiftk 0.0 0.0 0.0",
        "paral_kgb 1",
        f"npband {args.npband}",
        f"npfft {args.npfft}",
        f"np_spkpt {args.np_spkpt}",
        f"nstep {args.nstep}",
        "iscf 7",
        "tolvrs 1.0d-8",
        "prtwf 0",
        "prtden 0",
        "pp_dirpath " + json.dumps(str(pseudo_dir)),
        "pseudos " + json.dumps(", ".join(f"{element}.psp8" for element in ELEMENT_ORDER)),
        "",
    ])
    input_path = output / "dap2.abi"
    input_path.write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "schema": "pap-h2.dap2-abinit-static-input/v1",
        "calculation": "fixed-cell, static electronic single point",
        "structure": {"path": str(structure), "bytes": structure.stat().st_size,
                      "sha256": sha256(structure)},
        "pseudopotential_manifest": {"path": str(pseudo_manifest_path),
                                      "sha256": sha256(pseudo_manifest_path)},
        "pseudopotentials": [{"element": element, "path": str(pseudo_dir / pseudo_records[element]["filename"]),
                              "sha256": pseudo_records[element]["sha256"]} for element in ELEMENT_ORDER],
        "software": {"ase_version": importlib.metadata.version("ase")},
        "settings": {"xc": "PBE", "ixc": 11, "ecut_Ha": float(args.ecut_ha),
                     "nband": int(args.nband), "k_grid": list(map(int, args.k_grid)),
                     "nstep": int(args.nstep), "mpi_ranks": int(args.mpi_ranks),
                     "parallelism": {"paral_kgb": 1, "npband": int(args.npband),
                                     "npfft": int(args.npfft), "np_spkpt": int(args.np_spkpt)},
                     "valence_electrons": valence_electrons,
                     "cell_A": cell.tolist(), "atoms": int(len(atoms)),
                     "atom_counts": dict(counts)},
        "output": {"path": str(input_path), "bytes": input_path.stat().st_size,
                   "sha256": sha256(input_path)},
        "claim_boundary": "Input preparation only. A converged single-point result is not a reaction path, barrier, KIE, finite-temperature free energy, or DSC prediction.",
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output), "input": str(input_path),
                      "analysis_manifest": str(output / "analysis_manifest.json"),
                      "atoms": len(atoms), "valence_electrons": valence_electrons}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
