#!/usr/bin/env python3
"""Validate atom and charge balance in the EAP-8-aligned manifest."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

def scale(formula: dict, factor: int) -> Counter:
    return Counter({element: count * factor for element, count in formula.items()})

def main() -> None:
    manifest = json.loads((HERE / "inputs" / "calculation_manifest.json").read_text())
    species = {item["name"]: item for item in manifest["species"] if item["stage"] == "opt"}
    failures = []
    for reaction in manifest["reactions"]:
        react_formula = Counter()
        prod_formula = Counter()
        react_charge = prod_charge = 0
        for name, count in reaction["reactants"].items():
            item = species[name]
            react_formula += scale(item["formula"], count)
            react_charge += item["charge"] * count
        for name, count in reaction["products"].items():
            item = species[name]
            prod_formula += scale(item["formula"], count)
            prod_charge += item["charge"] * count
        if react_formula != prod_formula or react_charge != prod_charge:
            failures.append((reaction["id"], dict(react_formula), dict(prod_formula), react_charge, prod_charge))
    if failures:
        for failure in failures:
            print("FAIL", failure)
        raise SystemExit(1)
    print(f"PASS: {len(manifest['reactions'])} reactions atom- and charge-balanced")

if __name__ == "__main__":
    main()
