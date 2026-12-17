#!/usr/bin/env python3
"""Parse ORCA energies for the initial A-site decomposition campaign.

Outputs two scientifically distinct tables:
* `h_abstraction_bde.csv`: ZPE-corrected gas-phase N-H/C-H homolytic BDEs.
* `ring_opening.csv`: constrained 3.0 Å C-N/C-C electronic energies relative
  to the optimized parent dication, including broken-symmetry singlet/triplet
  splitting.  These values are diagnostics, not fragment BDEs.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
SPECIES = HERE / "species"
RESULTS = HERE / "results"
HARTREE_TO_KCAL_MOL = 627.5094740631


def parse_output(path: Path) -> dict:
    text = path.read_text(errors="replace")
    completed = "ORCA TERMINATED NORMALLY" in text
    energy_matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    if not energy_matches:
        raise ValueError("missing FINAL SINGLE POINT ENERGY")
    zpe_matches = re.findall(r"Zero point energy\s+\.\.\.\s+(-?\d+\.\d+)\s+Eh", text)
    return {
        "completed": completed,
        "electronic_energy_hartree": float(energy_matches[-1]),
        "zpe_hartree": float(zpe_matches[-1]) if zpe_matches else 0.0,
    }


def out_path(item: dict) -> Path:
    return HERE / Path(item["input"]).with_suffix(".out")


def energy_item(values: dict, item: dict) -> dict:
    return values[(item["stage"], item["material"], item["name"])]


def load_calculations() -> tuple[dict, dict]:
    manifest = json.loads((INPUTS / "calculation_manifest.json").read_text())
    values = {}
    missing = []
    failures = []
    for item in manifest["species"]:
        if item.get("status") in {"rejected_topology", "superseded"}:
            continue
        output = out_path(item)
        if not output.exists():
            missing.append(str(output.relative_to(HERE)))
            continue
        try:
            parsed = parse_output(output)
            if not parsed["completed"]:
                failures.append(f"{item['input']}: ORCA did not terminate normally")
                continue
            values[(item["stage"], item["material"], item["name"])] = {**item, **parsed}
        except ValueError as error:
            failures.append(f"{item['input']}: {error}")
    if missing or failures:
        details = [*(f"missing: {entry}" for entry in missing), *failures]
        raise RuntimeError("Cannot parse incomplete campaign:\n" + "\n".join(details))
    return manifest, values


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    manifest, values = load_calculations()
    RESULTS.mkdir(exist_ok=True)
    h_energy = energy_item(values, next(item for item in manifest["species"] if item["role"] == "hydrogen_radical"))["electronic_energy_hartree"]

    bde_rows = []
    ring_rows = []
    parents = [item for item in manifest["species"] if item["role"] == "parent_dication"]
    for parent_item in parents:
        material = parent_item["material"]
        parent = energy_item(values, parent_item)
        parent_freq_item = next(item for item in manifest["species"] if item["stage"] == "freq" and item["material"] == material and item["role"] == "parent_frequency")
        parent_freq = energy_item(values, parent_freq_item)
        parent_e0 = parent["electronic_energy_hartree"] + parent_freq["zpe_hartree"]
        ring_by_site: dict[str, dict] = {}
        for item in manifest["species"]:
            if item["material"] != material or item["role"] not in {"radical_cation_fragment", "constrained_ring_opening"}:
                continue
            result = energy_item(values, item)
            site = item["site"]
            if item["role"] == "radical_cation_fragment":
                freq_item = next(freq for freq in manifest["species"] if freq["stage"] == "freq" and freq["material"] == material and freq["opt_name"] == item["name"])
                freq_result = energy_item(values, freq_item)
                fragment_e0 = result["electronic_energy_hartree"] + freq_result["zpe_hartree"]
                bde_rows.append(
                    {
                        "material": material,
                        "site_id": site["id"],
                        "site_class": site["class"],
                        "bond_type": site["bond_type"],
                        "parent_e0_hartree": f"{parent_e0:.10f}",
                        "radical_e0_hartree": f"{fragment_e0:.10f}",
                        "hydrogen_electronic_energy_hartree": f"{h_energy:.10f}",
                        "bde_e0_kcal_mol": f"{(fragment_e0 + h_energy - parent_e0) * HARTREE_TO_KCAL_MOL:.3f}",
                    }
                )
            else:
                entry = ring_by_site.setdefault(site["id"], {"site": site})
                state = "bs_singlet" if item["broken_symmetry"] else "triplet"
                entry[state] = result["electronic_energy_hartree"]
        for entry in ring_by_site.values():
            singlet = entry.get("bs_singlet")
            triplet = entry.get("triplet")
            if singlet is None and triplet is None:
                raise RuntimeError(f"{material} {entry['site']['id']}: no accepted constrained spin state")
            parent_energy = parent["electronic_energy_hartree"]
            ring_rows.append(
                {
                    "material": material,
                    "site_id": entry["site"]["id"],
                    "site_class": entry["site"]["class"],
                    "bond_type": entry["site"]["bond_type"],
                    "constraint_angstrom": "3.000",
                    "parent_electronic_energy_hartree": f"{parent['electronic_energy_hartree']:.10f}",
                    "bs_singlet_energy_hartree": "" if singlet is None else f"{singlet:.10f}",
                    "triplet_energy_hartree": "" if triplet is None else f"{triplet:.10f}",
                    "bs_singlet_relative_kcal_mol": "" if singlet is None else f"{(singlet - parent_energy) * HARTREE_TO_KCAL_MOL:.3f}",
                    "triplet_relative_kcal_mol": "" if triplet is None else f"{(triplet - parent_energy) * HARTREE_TO_KCAL_MOL:.3f}",
                    "triplet_minus_bs_singlet_kcal_mol": "" if singlet is None or triplet is None else f"{(triplet - singlet) * HARTREE_TO_KCAL_MOL:.3f}",
                }
            )

    write_csv(
        RESULTS / "h_abstraction_bde.csv",
        bde_rows,
        ["material", "site_id", "site_class", "bond_type", "parent_e0_hartree", "radical_e0_hartree", "hydrogen_electronic_energy_hartree", "bde_e0_kcal_mol"],
    )
    write_csv(
        RESULTS / "ring_opening.csv",
        ring_rows,
        ["material", "site_id", "site_class", "bond_type", "constraint_angstrom", "parent_electronic_energy_hartree", "bs_singlet_energy_hartree", "triplet_energy_hartree", "bs_singlet_relative_kcal_mol", "triplet_relative_kcal_mol", "triplet_minus_bs_singlet_kcal_mol"],
    )
    (RESULTS / "provenance.json").write_text(
        json.dumps(
            {
                "method": manifest["method"],
                "h2kcal_mol": HARTREE_TO_KCAL_MOL,
                "tables": {
                    "h_abstraction_bde.csv": "ZPE-corrected N-H/C-H homolytic BDEs",
                    "ring_opening.csv": "3.0 Å constrained C-N/C-C electronic ring-opening diagnostics; not BDEs",
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {len(bde_rows)} H-abstraction BDEs and {len(ring_rows)} ring-opening diagnostics to {RESULTS.relative_to(HERE)}")


if __name__ == "__main__":
    main()