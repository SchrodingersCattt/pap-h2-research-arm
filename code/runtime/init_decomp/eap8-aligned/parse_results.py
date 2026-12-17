#!/usr/bin/env python3
"""Parse completed ORCA outputs and evaluate charge-balanced reactions."""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARTREE_TO_KCAL_MOL = 627.5094740631

def parse_output(path: Path):
    if not path.exists():
        return {"complete": False, "energy_hartree": None, "zpe_hartree": None, "error": "missing output"}
    text = path.read_text(errors="replace")
    if "ORCA TERMINATED NORMALLY" not in text:
        return {"complete": False, "energy_hartree": None, "zpe_hartree": None, "error": "ORCA did not terminate normally"}
    energies = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    if not energies:
        return {"complete": False, "energy_hartree": None, "zpe_hartree": None, "error": "missing final energy"}
    zpes = re.findall(r"Zero point energy\s+\.\.\.\s+(-?\d+\.\d+)\s+Eh", text)
    return {"complete": True, "energy_hartree": float(energies[-1]), "zpe_hartree": float(zpes[-1]) if zpes else 0.0, "error": None}


def net_stoichiometry(reaction):
    net = {}
    for name, count in reaction["products"].items():
        net[name] = net.get(name, 0) + count
    for name, count in reaction["reactants"].items():
        net[name] = net.get(name, 0) - count
    return {name: coef for name, coef in net.items() if coef}

def main() -> None:
    manifest = json.loads((HERE / "inputs" / "calculation_manifest.json").read_text())
    species_records = []
    energies = {}
    zpes = {}
    freq_complete = {}
    for item in manifest["species"]:
        if item["stage"] != "opt":
            continue
        parsed = parse_output((HERE / item["input"]).with_suffix(".out"))
        key = (item["material"], item["name"])
        energies[key] = parsed["energy_hartree"]
        zpes[key] = parsed["zpe_hartree"]
        species_records.append({**item, **parsed})
    for item in manifest["species"]:
        if item["stage"] != "freq":
            continue
        parsed = parse_output((HERE / item["input"]).with_suffix(".out"))
        key = (item["material"], item.get("opt_name", item["name"]))
        freq_complete[key] = parsed["complete"]
        if parsed["complete"]:
            zpes[key] = parsed["zpe_hartree"]
        species_records.append({**item, **parsed})

    RESULTS = HERE / "results"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "species_energies.csv").open("w", newline="") as handle:
        fields = ["material", "name", "stage", "role", "complete", "energy_hartree", "zpe_hartree", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in species_records)

    reaction_rows = []
    for reaction in manifest["reactions"]:
        material = reaction["material"]
        def get_energy(name):
            key = ("shared", name) if name in {"K_plus", "ClO4m", "HClO4", "ClO4_rad", "H_rad"} else (material, name)
            return energies.get(key)
        def key_for(name):
            return ("shared", name) if name in {"K_plus", "ClO4m", "HClO4", "ClO4_rad", "H_rad"} else (material, name)
        def get_zpe(name):
            key = key_for(name)
            return zpes.get(key, 0.0)
        def has_freq(name):
            if name in {"K_plus", "H_rad"}:
                return True
            return freq_complete.get(key_for(name), False)
        net = net_stoichiometry(reaction)
        complete_el = all(get_energy(name) is not None for name in net)
        complete_zpe = complete_el and all(has_freq(name) for name in net)
        delta_el = None if not complete_el else sum(coef * get_energy(name) for name, coef in net.items()) * HARTREE_TO_KCAL_MOL
        delta_0 = None if not complete_zpe else sum(coef * (get_energy(name) + get_zpe(name)) for name, coef in net.items()) * HARTREE_TO_KCAL_MOL
        reaction_rows.append({
            "id": reaction["id"], "material": material, "class": reaction["class"], "site_id": reaction.get("site", {}).get("id", ""),
            "energy_kind": reaction["energy_kind"], "complete": complete_el,
            "delta_E_el_kcal_mol": delta_el,
            "delta_E0_kcal_mol": delta_0,
        })
    with (RESULTS / "reaction_energies.csv").open("w", newline="") as handle:
        fields = list(reaction_rows[0]) if reaction_rows else ["id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reaction_rows)
    (RESULTS / "provenance.json").write_text(json.dumps({"method": manifest["method"], "manifest": "inputs/calculation_manifest.json", "h2kcal_mol": HARTREE_TO_KCAL_MOL}, indent=2) + "\n")
    complete = sum(row["complete"] for row in reaction_rows)
    print(f"Wrote {len(reaction_rows)} reactions; {complete} complete")

if __name__ == "__main__":
    main()
