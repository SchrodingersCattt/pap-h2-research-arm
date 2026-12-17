#!/usr/bin/env python3
"""Calculate reaction and pathway rates with the DeepEMS-25 expression."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from pathway_classifier import classify_pathway
from postprocess_common import (
    calculate_rate,
    csv_values,
    discover_trajectories,
    get_cell,
    load_yaml,
    rate_unit,
    reaction_molecularity,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Requires ReacNet --items reactions; network/report are unnecessary."
    )
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--config", default="configs/postprocess.yaml")
    parser.add_argument("--dump-name", default="dump_nvt_freq-100.lammpstrj")
    parser.add_argument("--sidecar-suffix", default="")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--minimum-occurrence", type=int, default=11)
    parser.add_argument("--output", default="results/rates.csv")
    parser.add_argument("--pathway-output", default="results/pathway_counts.csv")
    args = parser.parse_args()
    config = load_yaml(args.config)
    reaction_rows = []
    grouped: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    for trajectory in discover_trajectories(
        args.runs_root,
        args.dump_name,
        csv_values(args.materials),
        csv_values(args.temperatures, int),
        csv_values(args.seeds, int),
    ):
        sidecar_stem = Path(f"{trajectory.dump}{args.sidecar_suffix}")
        species_file = Path(f"{sidecar_stem}.species")
        reaction_file = Path(f"{sidecar_stem}.reactionabcd")
        if not species_file.exists() or not reaction_file.exists():
            continue
        material_config = config["materials"][trajectory.material]
        rates = calculate_rate(
            species_file,
            reaction_file,
            get_cell(trajectory.dump),
            args.timestep_fs,
            max_stat=0,
        )
        for reaction, (rate, occurrence) in rates.items():
            molecularity = reaction_molecularity(reaction)
            pathway = classify_pathway(
                reaction,
                material_config["parent_formula"],
                material_config["topology"],
                material_config["b_site"],
            )
            row = {
                "material": trajectory.material,
                "temperature_K": trajectory.temperature,
                "seed": trajectory.seed,
                "reaction": reaction,
                "pathway": pathway,
                "molecularity": molecularity,
                "rate_constant": rate,
                "rate_unit": rate_unit(molecularity),
                "occurrence": occurrence,
                "statistically_sufficient": occurrence >= args.minimum_occurrence,
            }
            reaction_rows.append(row)
            grouped[
                (
                    trajectory.material,
                    trajectory.temperature,
                    trajectory.seed,
                    pathway,
                    molecularity,
                    row["rate_unit"],
                )
            ].append((rate, occurrence))
    pathway_rows = []
    for key, values in sorted(grouped.items()):
        material, temperature, seed, pathway, molecularity, unit = key
        occurrences = sum(value[1] for value in values)
        pathway_rate = sum(value[0] for value in values)
        pathway_rows.append(
            {
                "material": material,
                "temperature_K": temperature,
                "seed": seed,
                "pathway": pathway,
                "molecularity": molecularity,
                "rate_unit": unit,
                "rate_constant": pathway_rate,
                "occurrence": occurrences,
                "reaction_count": len(values),
                "statistically_sufficient": occurrences >= args.minimum_occurrence,
            }
        )
    write_csv(
        args.output,
        reaction_rows,
        [
            "material", "temperature_K", "seed", "reaction", "pathway",
            "molecularity", "rate_constant", "rate_unit", "occurrence",
            "statistically_sufficient",
        ],
    )
    write_csv(
        args.pathway_output,
        pathway_rows,
        [
            "material", "temperature_K", "seed", "pathway", "molecularity",
            "rate_unit", "rate_constant", "occurrence", "reaction_count",
            "statistically_sufficient",
        ],
    )


if __name__ == "__main__":
    main()

