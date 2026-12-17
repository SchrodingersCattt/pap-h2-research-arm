#!/usr/bin/env python3
"""Generate ORCA inputs for isolated A-site homolytic bond dissociations.

The starting parent geometries and exact atom-label site map are created by
`extract_cations.py`. Each unique N-H/C-H operation removes H radical.  A
single C-N/C-C cut in a saturated dication ring produces a dication diradical,
not two independently charge-balanced fragments, so those cases use a 3.0 Å
constrained broken-symmetry singlet and a constrained triplet ring-opening
calculation.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
SPECIES = HERE / "species"

ROUTE_OPT = "! PBE0 def2-TZVP D3BJ TightSCF Opt"
ROUTE_FREQ = "! PBE0 def2-TZVP D3BJ TightSCF Freq"
ROUTE_UKS_OPT = "! UKS PBE0 def2-TZVP D3BJ TightSCF Opt"
ROUTE_UKS_FREQ = "! UKS PBE0 def2-TZVP D3BJ TightSCF Freq"
ROUTE_UKS_SP = "! UKS PBE0 def2-TZVP D3BJ TightSCF"
ROUTE_UKS_CONSTRAINED_OPT = ROUTE_UKS_OPT
MAXCORE_MB = 2000
HARTREE_TO_KCAL_MOL = 627.5094740631


def read_registry() -> dict:
    registry_path = INPUTS / "site_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Missing {registry_path}; run extract_cations.py first")
    return json.loads(registry_path.read_text())


def distance(first: list[float], second: list[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(first, second)))


def stretch_bond(atoms: list[dict], first_label: str, second_label: str, target_distance: float = 3.0) -> list[dict]:
    """Translate the smaller ring fragment to make one selected bond 3.0 Å.

    Both C-N and C-C cleavages partition the saturated ring into a radical
    cation plus a neutral radical.  This campaign's primary thermochemical
    result is H-atom abstraction; the stretched heavy-atom scans are retained
    as an explicit, auditable diagnostic rather than masquerading as a relaxed
    molecular BDE.
    """
    lookup = {atom["label"]: atom for atom in atoms}
    first, second = lookup[first_label], lookup[second_label]
    initial = distance(first["xyz"], second["xyz"])
    direction = [(right - left) / initial for left, right in zip(first["xyz"], second["xyz"])]
    translated = []
    for atom in atoms:
        copied = {**atom, "xyz": list(atom["xyz"])}
        if atom["label"] == second_label:
            copied["xyz"] = [value + (target_distance - initial) * vector for value, vector in zip(copied["xyz"], direction)]
        translated.append(copied)
    return translated


def write_inp(path: Path, name: str, charge: int, multiplicity: int, atoms: list[dict], route: str, note: str, constraints: list[tuple[int, int, float]] | None = None, broken_symmetry: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {name}: PBE0-D3BJ/def2-TZVP  charge={charge} mult={multiplicity}",
        f"# {note}",
        route,
        "",
        f"%maxcore {MAXCORE_MB}",
        "",
    ]
    lines += ["%scf", "  MaxIter 500"]
    if broken_symmetry:
        lines.append("  BrokenSym 1,1")
    lines += ["end", ""]
    if constraints:
        lines += ["%geom", "  Constraints"]
        lines += [f"    {{ B {first} {second} {target:.6f} C }}" for first, second, target in constraints]
        lines += ["  end", "end", ""]
    lines.append(f"* xyz {charge} {multiplicity}")
    for atom in atoms:
        x, y, z = atom["xyz"]
        lines.append(f"  {atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}")
    lines += ["*", ""]
    path.write_text("\n".join(lines))


def write_xyz(path: Path, atoms: list[dict], comment: str) -> None:
    lines = [str(len(atoms)), comment]
    for atom in atoms:
        x, y, z = atom["xyz"]
        lines.append(f"{atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}  # {atom['label']}")
    path.write_text("\n".join(lines) + "\n")


def add_species(manifest: list[dict], stage: str, material: str, name: str, role: str, charge: int, multiplicity: int, route: str, atoms: list[dict], note: str, site: dict | None = None, constraints: list[tuple[int, int, float]] | None = None, broken_symmetry: bool = False, opt_name: str | None = None) -> None:
    directory = SPECIES / stage / material / name
    write_inp(directory / f"{name}.inp", name, charge, multiplicity, atoms, route, note, constraints, broken_symmetry)
    write_xyz(directory / f"{name}.xyz", atoms, note)
    manifest.append(
        {
            "material": material,
            "stage": stage,
            "name": name,
            "role": role,
            "charge": charge,
            "multiplicity": multiplicity,
            "route": route,
            "input": str((directory / f"{name}.inp").relative_to(HERE)),
            "site": site,
            "constraints": constraints,
            "broken_symmetry": broken_symmetry,
            "opt_name": opt_name,
        }
    )


def main() -> None:
    registry = read_registry()
    if SPECIES.exists():
        shutil.rmtree(SPECIES)
    manifest: list[dict] = []

    h_atom = [{"label": "H", "element": "H", "xyz": [0.0, 0.0, 0.0]}]
    add_species(manifest, "opt", "shared", "H_rad", "hydrogen_radical", 0, 2, ROUTE_UKS_SP, h_atom, "Isolated hydrogen atom; no vibrational modes.")

    for material, record in registry["materials"].items():
        parent = record["parent"]
        atoms = record["atoms"]
        add_species(
            manifest,
            "opt",
            material,
            parent,
            "parent_dication",
            record["charge"],
            record["multiplicity"],
            ROUTE_OPT,
            atoms,
            "Parent dication extracted from the experimental crystal structure.",
        )
        add_species(
            manifest,
            "freq",
            material,
            parent,
            "parent_frequency",
            record["charge"],
            record["multiplicity"],
            ROUTE_FREQ,
            atoms,
            "Frequency stage; geometry is replaced from the optimized parent output.",
            opt_name=parent,
        )
        for site in record["sites"]:
            if site["kind"] == "h_loss":
                site_name = f"{parent}_{site['id']}_rad"
                fragment_atoms = [atom for atom in atoms if atom["label"] != site["atom"]]
                note = f"H-atom loss at {site['class']} ({site['atom']}); radical-cation fragment."
                add_species(manifest, "opt", material, site_name, "radical_cation_fragment", 2, 2, ROUTE_UKS_OPT, fragment_atoms, note, site)
                add_species(
                    manifest,
                    "freq",
                    material,
                    site_name,
                    "radical_cation_frequency",
                    2,
                    2,
                    ROUTE_UKS_FREQ,
                    fragment_atoms,
                    f"Frequency stage for {site_name}; geometry is replaced from the optimized radical-cation output.",
                    site,
                    opt_name=site_name,
                )
                continue

            fragment_atoms = stretch_bond(atoms, *site["atoms"])
            # ORCA %geom atom indices are zero-based.
            indices = {atom["label"]: index for index, atom in enumerate(fragment_atoms)}
            constraint = [(indices[site["atoms"][0]], indices[site["atoms"][1]], 3.0)]
            note = (
                f"Constrained {site['bond_type']} ring opening for {site['class']} "
                f"({site['atoms'][0]}--{site['atoms'][1]}) at 3.0 Å."
            )
            add_species(
                manifest, "opt", material, f"{parent}_{site['id']}_bs_singlet", "constrained_ring_opening",
                2, 1, ROUTE_UKS_CONSTRAINED_OPT, fragment_atoms, note, site, constraint, broken_symmetry=True,
            )
            add_species(
                manifest, "opt", material, f"{parent}_{site['id']}_triplet", "constrained_ring_opening",
                2, 3, ROUTE_UKS_CONSTRAINED_OPT, fragment_atoms, note, site, constraint,
            )

    payload = {
        "method": "ORCA 6.1.1; PBE0-D3BJ/def2-TZVP; staged Opt then Freq; ORCA PAL MPI",
        "h2kcal_mol": HARTREE_TO_KCAL_MOL,
        "maxcore_mb_per_rank": MAXCORE_MB,
        "species": manifest,
    }
    (INPUTS / "calculation_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Generated {len(manifest)} ORCA inputs under {SPECIES.relative_to(HERE)}")


if __name__ == "__main__":
    main()