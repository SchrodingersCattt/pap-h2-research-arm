#!/usr/bin/env python3
"""Reclassify calculated rates using exact frame-zero parent identities."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

from pathway_classifier import classify_pathway, counts, smiles_graph
from postprocess_common import load_yaml, split_reaction_side, write_csv


def initial_formula_smiles(path: Path, formula: dict) -> set[str]:
    with path.open(encoding="utf-8") as handle:
        fields = next(handle).split()
    identities = set()
    total = 0
    for smiles, raw_count in zip(fields[2::2], fields[3::2]):
        graph = smiles_graph(smiles)
        if graph is not None and counts(graph) == Counter(formula):
            identities.add(smiles)
            total += int(raw_count)
    if total <= 0:
        raise ValueError(f"No matching frame-zero identity in {path}: {formula}")
    return identities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pathway-output", required=True)
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--config", default="configs/postprocess.yaml")
    parser.add_argument("--dump-name", default="dump_nvt_freq-100.lammpstrj")
    parser.add_argument("--minimum-occurrence", type=int, default=11)
    args = parser.parse_args()

    config = load_yaml(args.config)
    parent_identities: dict[tuple[str, int, int], set[str]] = {}
    ammonium_identities: dict[tuple[str, int, int], set[str]] = {}
    grouped: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    source = Path(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")

    with source.open(newline="", encoding="utf-8") as input_handle:
        reader = csv.DictReader(input_handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {source}")
        with temporary.open("w", newline="", encoding="utf-8") as output_handle:
            writer = csv.DictWriter(
                output_handle,
                fieldnames=reader.fieldnames,
                lineterminator="\n",
            )
            writer.writeheader()
            for row in reader:
                material = row["material"]
                temperature = int(row["temperature_K"])
                seed = int(row["seed"])
                key = (material, temperature, seed)
                material_config = config["materials"][material]
                if key not in parent_identities:
                    species = (
                        Path(args.runs_root)
                        / material
                        / f"T{temperature}"
                        / f"seed-{seed}"
                        / f"{args.dump_name}.species"
                    )
                    parent_identities[key] = initial_formula_smiles(
                        species, material_config["parent_formula"]
                    )
                    if material_config["b_site"] == "ammonium":
                        ammonium_identities[key] = initial_formula_smiles(
                            species, {"N": 1, "H": 4}
                        )
                    else:
                        ammonium_identities[key] = set()
                reactants = set(
                    split_reaction_side(
                        row["reaction"].split("->", 1)[0]
                    )
                )
                needs_graph_classification = bool(
                    reactants & parent_identities[key]
                    or reactants & ammonium_identities[key]
                )
                if needs_graph_classification:
                    pathway = classify_pathway(
                        row["reaction"],
                        material_config["parent_formula"],
                        material_config["topology"],
                        material_config["b_site"],
                        parent_smiles=parent_identities[key],
                    )
                else:
                    pathway = "not_parent_initiated"
                row["pathway"] = pathway
                writer.writerow(row)
                group_key = (
                    material,
                    temperature,
                    seed,
                    pathway,
                    int(row["molecularity"]),
                    row["rate_unit"],
                )
                grouped[group_key].append(
                    (float(row["rate_constant"]), int(row["occurrence"]))
                )
    os.replace(temporary, output)

    pathway_rows = []
    for key, values in sorted(grouped.items()):
        material, temperature, seed, pathway, molecularity, unit = key
        occurrences = sum(value[1] for value in values)
        pathway_rows.append(
            {
                "material": material,
                "temperature_K": temperature,
                "seed": seed,
                "pathway": pathway,
                "molecularity": molecularity,
                "rate_unit": unit,
                "rate_constant": sum(value[0] for value in values),
                "occurrence": occurrences,
                "reaction_count": len(values),
                "statistically_sufficient": (
                    occurrences >= args.minimum_occurrence
                ),
            }
        )
    write_csv(
        args.pathway_output,
        pathway_rows,
        [
            "material",
            "temperature_K",
            "seed",
            "pathway",
            "molecularity",
            "rate_unit",
            "rate_constant",
            "occurrence",
            "reaction_count",
            "statistically_sufficient",
        ],
    )


if __name__ == "__main__":
    main()
