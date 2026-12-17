#!/usr/bin/env python3
"""Generate a charge-balanced, EAP-8-aligned initial-decomposition campaign."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REGISTRY = ROOT / "runtime" / "init_decomp" / "inputs" / "site_registry.json"
EAP8_SPECIES = Path("/aisi-nas/researcher/personal/eap8/mechanism/bond_dissociate_orca/species")
SPECIES = HERE / "species"
INPUTS = HERE / "inputs"
RESULTS = HERE / "results"
MAXCORE = 2000

ROUTES = {
    "closed_opt": "! PBE0 def2-TZVP D3BJ TightSCF Opt",
    "closed_freq": "! PBE0 def2-TZVP D3BJ TightSCF Freq",
    "open_opt": "! UKS PBE0 def2-TZVP D3BJ TightSCF Opt",
    "open_freq": "! UKS PBE0 def2-TZVP D3BJ TightSCF Freq",
    "open_sp": "! UKS PBE0 def2-TZVP D3BJ TightSCF",
}


def read_xyz(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()
    n = int(lines[0])
    atoms = []
    for line in lines[2:2 + n]:
        fields = line.split()
        atoms.append({"element": fields[0], "xyz": [float(x) for x in fields[1:4]], "label": fields[0]})
    return atoms


def shared_atoms(name: str) -> list[dict]:
    source = EAP8_SPECIES / name / f"{name}.xyz"
    if source.exists():
        return read_xyz(source)
    if name == "K_plus":
        return [{"element": "K", "xyz": [0.0, 0.0, 0.0], "label": "K"}]
    if name == "H_rad":
        return [{"element": "H", "xyz": [0.0, 0.0, 0.0], "label": "H"}]
    if name == "ClO4m":
        return [
            {"element": "Cl", "xyz": [0.0, 0.0, 0.0], "label": "Cl"},
            {"element": "O", "xyz": [0.833766, 0.833766, 0.833766], "label": "O1"},
            {"element": "O", "xyz": [-0.833766, -0.833766, 0.833766], "label": "O2"},
            {"element": "O", "xyz": [0.833766, -0.833766, -0.833766], "label": "O3"},
            {"element": "O", "xyz": [-0.833766, 0.833766, -0.833766], "label": "O4"},
        ]
    if name == "ClO4_rad":
        return [
            {"element": "Cl", "xyz": [-0.077828, -0.000010, -0.000072], "label": "Cl"},
            {"element": "O", "xyz": [-0.841578, 1.177892, 0.001147], "label": "O1"},
            {"element": "O", "xyz": [-0.842945, -1.176970, -0.000257], "label": "O2"},
            {"element": "O", "xyz": [0.925610, -0.001216, 1.079949], "label": "O3"},
            {"element": "O", "xyz": [0.924298, 0.000315, -1.080685], "label": "O4"},
        ]
    if name == "HClO4":
        return [
            {"element": "Cl", "xyz": [-0.136742, 0.009513, -0.000020], "label": "Cl"},
            {"element": "O", "xyz": [1.457728, -0.293859, 0.000066], "label": "O1"},
            {"element": "O", "xyz": [-0.371812, 0.747345, -1.178102], "label": "O2"},
            {"element": "O", "xyz": [-0.372640, 0.744375, 1.179671], "label": "O3"},
            {"element": "O", "xyz": [-0.659392, -1.289835, -0.001752], "label": "O4"},
            {"element": "H", "xyz": [1.893536, 0.574074, 0.001281], "label": "H"},
        ]
    raise FileNotFoundError(f"No shared geometry for {name}")


def write_xyz(path: Path, atoms: list[dict], comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), comment]
    for atom in atoms:
        x, y, z = atom["xyz"]
        lines.append(f"{atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}  # {atom.get('label', atom['element'])}")
    path.write_text("\n".join(lines) + "\n")


def write_inp(path: Path, name: str, charge: int, mult: int, atoms: list[dict], route: str, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name}: charge={charge} mult={mult}", f"# {note}", route, "", f"%maxcore {MAXCORE}", "", "%scf", "  MaxIter 500", "end", "", f"* xyz {charge} {mult}"]
    for atom in atoms:
        x, y, z = atom["xyz"]
        lines.append(f"  {atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}")
    lines += ["*", ""]
    path.write_text("\n".join(lines))


def atom_counts(atoms: list[dict]) -> dict[str, int]:
    return dict(Counter(atom["element"] for atom in atoms))


def main() -> None:
    registry = json.loads(REGISTRY.read_text())
    INPUTS.mkdir(parents=True, exist_ok=True)
    SPECIES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = {
        "campaign": "init_decomp_eap8_aligned",
        "method": "ORCA 6.1.1; PBE0-D3BJ/def2-TZVP; staged Opt then Freq",
        "stoichiometry": {"K_plus": 1, "ClO4m": 3},
        "species": [],
        "reactions": [],
    }

    def add(item: dict, atoms: list[dict], route_key: str, stage: str) -> None:
        name = item["name"]
        directory = SPECIES / stage / item["material"] / name
        write_xyz(directory / f"{name}.xyz", atoms, item["note"])
        write_inp(directory / f"{name}.inp", name, item["charge"], item["multiplicity"], atoms, ROUTES[route_key], item["note"])
        manifest["species"].append({**item, "stage": stage, "input": str((directory / f"{name}.inp").relative_to(HERE)), "xyz": str((directory / f"{name}.xyz").relative_to(HERE)), "formula": atom_counts(atoms)})

    shared_defs = [
        ("shared", "K_plus", "K+", 1, 1, "closed_opt", "K+ spectator required by PAP-H2 crystal stoichiometry."),
        ("shared", "ClO4m", "ClO4-", -1, 1, "closed_opt", "Perchlorate counterion."),
        ("shared", "HClO4", "HClO4", 0, 1, "closed_opt", "Protonated perchloric acid product."),
        ("shared", "ClO4_rad", "ClO4 radical", 0, 2, "open_opt", "Perchlorate radical for electron transfer."),
        ("shared", "H_rad", "H atom for homolysis", 0, 2, "open_sp", "Isolated H atom; no vibrational modes."),
    ]
    for material, key, note, charge, mult, route, desc in shared_defs:
        item = {"material": material, "name": key, "role": "shared_reagent", "charge": charge, "multiplicity": mult, "note": desc}
        add(item, shared_atoms(key), route, "opt")
        if key in {"ClO4m", "HClO4", "ClO4_rad"}:
            add({**item, "role": "shared_reagent_frequency", "opt_name": key, "note": f"Frequency stage for {key}."}, shared_atoms(key), "open_freq" if mult == 2 else "closed_freq", "freq")

    for material, record in registry["materials"].items():
        parent = record["parent"]
        atoms = record["atoms"]
        parent_item = {"material": material, "name": parent, "role": "parent_dication", "charge": 2, "multiplicity": 1, "note": "Parent A-site dication from the ordered experimental CIF."}
        add(parent_item, atoms, "closed_opt", "opt")
        add({**parent_item, "role": "parent_frequency", "opt_name": parent, "note": "Frequency stage after parent optimization."}, atoms, "closed_freq", "freq")

        h_sites = [site for site in record["sites"] if site["kind"] == "h_loss"]
        for site in h_sites:
            site_id = site["id"]
            fragment = [atom for atom in atoms if atom["label"] != site["atom"]]
            pt_name = f"{parent}_{site_id}_pt"
            pt_item = {"material": material, "name": pt_name, "role": "deprotonated_cation", "charge": 1, "multiplicity": 1, "site": site, "note": f"Proton-transfer product at {site['class']}; A+ plus HClO4."}
            add(pt_item, fragment, "closed_opt", "opt")
            add({**pt_item, "role": "deprotonated_cation_frequency", "opt_name": pt_name, "note": f"Frequency stage for {pt_name}."}, fragment, "closed_freq", "freq")
            hom_name = f"{parent}_{site_id}_hom_rad"
            hom_item = {"material": material, "name": hom_name, "role": "homolytic_radical_dication", "charge": 2, "multiplicity": 2, "site": site, "note": f"H-atom homolysis product at {site['class']}; A-H radical dication plus H atom."}
            add(hom_item, fragment, "open_opt", "opt")
            add({**hom_item, "role": "homolytic_radical_frequency", "opt_name": hom_name, "note": f"Frequency stage for {hom_name}."}, fragment, "open_freq", "freq")

            manifest["reactions"].append({
                "id": f"{material}_{site_id}_proton_transfer",
                "material": material,
                "class": "proton_transfer",
                "energy_kind": "E0",
                "reactants": {parent: 1, "ClO4m": 3, "K_plus": 1},
                "products": {pt_name: 1, "HClO4": 1, "ClO4m": 2, "K_plus": 1},
                "site": site,
            })
            manifest["reactions"].append({
                "id": f"{material}_{site_id}_homolysis",
                "material": material,
                "class": "homolysis",
                "energy_kind": "E0",
                "reactants": {parent: 1, "ClO4m": 3, "K_plus": 1},
                "products": {hom_name: 1, "H_rad": 1, "ClO4m": 3, "K_plus": 1},
                "site": site,
            })

        et_name = f"{parent}_electron_rad"
        et_item = {"material": material, "name": et_name, "role": "electron_transfer_radical_cation", "charge": 1, "multiplicity": 2, "note": "Electron-transfer radical cation; paired with ClO4 radical."}
        add(et_item, atoms, "open_opt", "opt")
        add({**et_item, "role": "electron_transfer_radical_frequency", "opt_name": et_name, "note": f"Frequency stage for {et_name}."}, atoms, "open_freq", "freq")
        manifest["reactions"].append({
            "id": f"{material}_electron_transfer",
            "material": material,
            "class": "electron_transfer",
            "energy_kind": "E0",
            "reactants": {parent: 1, "ClO4m": 3, "K_plus": 1},
            "products": {et_name: 1, "ClO4_rad": 1, "ClO4m": 2, "K_plus": 1},
        })

    for reaction in manifest["reactions"]:
        def charge(side):
            total = 0
            for name, count in side.items():
                item = next(x for x in manifest["species"] if x["name"] == name and x["stage"] == "opt")
                total += item["charge"] * count
            return total
        reaction["reactant_charge"] = charge(reaction["reactants"])
        reaction["product_charge"] = charge(reaction["products"])
        if reaction["reactant_charge"] != reaction["product_charge"]:
            raise RuntimeError(f"Charge imbalance in {reaction['id']}")

    (INPUTS / "calculation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Generated {len(manifest['species'])} staged species and {len(manifest['reactions'])} charge-balanced reactions")


if __name__ == "__main__":
    main()
