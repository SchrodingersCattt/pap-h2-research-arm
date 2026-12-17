#!/usr/bin/env python3
"""Fit DeepEMS-style ln(k) versus 1000/T with hierarchical bootstrap."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import linregress

R_KJ = 8.31446261815324


def truth(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def linear_fit(rows: list[dict]) -> tuple[float, float, float, list[dict]]:
    by_temperature: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_temperature[int(row["temperature_K"])].append(float(row["rate_constant"]))
    temperatures = np.array(sorted(by_temperature), dtype=float)
    rates = np.array([np.mean(by_temperature[int(t)]) for t in temperatures])
    x = 1000.0 / temperatures
    y = np.log(rates)
    fit = linregress(x, y)
    residuals = [
        {
            "temperature_K": int(temperature),
            "ln_k": float(observed),
            "residual": float(observed - (fit.slope * inv_t + fit.intercept)),
        }
        for temperature, inv_t, observed in zip(temperatures, x, y)
    ]
    return float(fit.slope), float(fit.intercept), float(fit.rvalue**2), residuals


def bootstrap(
    rows: list[dict], samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    by_temperature: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_temperature[int(row["temperature_K"])].append(row)
    temperatures = np.array(sorted(by_temperature), dtype=float)
    slopes = []
    intercepts = []
    for _ in range(samples):
        rates = []
        valid = True
        for temperature in temperatures:
            pool = by_temperature[int(temperature)]
            selected = rng.choice(pool, size=len(pool), replace=True)
            sampled_rates = []
            for row in selected:
                occurrence = int(row["occurrence"])
                sampled_occurrence = rng.poisson(occurrence)
                if sampled_occurrence > 0:
                    sampled_rates.append(
                        float(row["rate_constant"]) * sampled_occurrence / occurrence
                    )
            if not sampled_rates:
                valid = False
                break
            rates.append(np.mean(sampled_rates))
        if valid:
            fit = linregress(1000.0 / temperatures, np.log(rates))
            slopes.append(fit.slope)
            intercepts.append(fit.intercept)
    return np.asarray(slopes), np.asarray(intercepts)


def make_plot(rows: list[dict], output_dir: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    frame["temperature_K"] = pd.to_numeric(frame["temperature_K"])
    frame["rate_constant"] = pd.to_numeric(frame["rate_constant"])
    groups = list(frame.groupby(["pathway", "molecularity"]))
    columns = min(3, len(groups))
    rows_n = int(np.ceil(len(groups) / columns))
    fig, axes = plt.subplots(rows_n, columns, figsize=(4 * columns, 3.2 * rows_n), squeeze=False)
    for axis, ((pathway, molecularity), group) in zip(axes.flat, groups):
        for material, material_group in group.groupby("material"):
            means = material_group.groupby("temperature_K")["rate_constant"].mean().sort_index()
            x = 1000.0 / means.index.to_numpy(dtype=float)
            y = np.log(means.to_numpy(dtype=float))
            axis.scatter(x, y, label=material)
            if len(x) >= 2:
                fit = linregress(x, y)
                order = np.argsort(x)
                axis.plot(x[order], (fit.slope * x + fit.intercept)[order])
        axis.set_title(f"{pathway} (m={molecularity})")
        axis.set_xlabel(r"1000/$T$ (K$^{-1}$)")
        axis.set_ylabel(r"ln($k$)")
    for axis in axes.flat[len(groups):]:
        axis.axis("off")
    axes.flat[0].legend(frameon=False)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "arrhenius.png", dpi=dpi)
    fig.savefig(output_dir / "arrhenius.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/pathway_counts.csv")
    parser.add_argument("--output", default="results/arrhenius.csv")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--minimum-valid-temperatures", type=int, default=4)
    parser.add_argument("--expected-temperatures", type=int, default=5)
    parser.add_argument("--expected-trajectory-cells", type=int, default=15)
    parser.add_argument("--minimum-r-squared", type=float, default=0.80)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=260831)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        source = [
            row
            for row in csv.DictReader(handle)
            if truth(row["statistically_sufficient"]) and float(row["rate_constant"]) > 0
        ]
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in source:
        grouped[
            (
                row["material"],
                row["pathway"],
                int(row["molecularity"]),
                row["rate_unit"],
            )
        ].append(row)
    rng = np.random.default_rng(args.random_seed)
    output_rows = []
    plotted_rows = []
    for key, rows in sorted(grouped.items()):
        material, pathway, molecularity, unit = key
        valid_temperatures = sorted({int(row["temperature_K"]) for row in rows})
        if len(valid_temperatures) < args.minimum_valid_temperatures:
            output_rows.append(
                {
                    "material": material,
                    "pathway": pathway,
                    "molecularity": molecularity,
                    "rate_unit": unit,
                    "trajectory_cells": len(rows),
                    "valid_temperatures": len(valid_temperatures),
                    "temperature_K": json.dumps(valid_temperatures),
                    "activation_energy_kJ_mol": np.nan,
                    "activation_energy_ci_low": np.nan,
                    "activation_energy_ci_high": np.nan,
                    "ln_A": np.nan,
                    "A": np.nan,
                    "ln_A_ci_low": np.nan,
                    "ln_A_ci_high": np.nan,
                    "r_squared": np.nan,
                    "minimum_occurrence": min(int(row["occurrence"]) for row in rows),
                    "maximum_occurrence": max(int(row["occurrence"]) for row in rows),
                    "arrhenius_supported": False,
                    "interpretation": (
                        "fit unavailable: fewer than "
                        f"{args.minimum_valid_temperatures} observed temperatures"
                    ),
                    "residuals": "[]",
                    "bootstrap_samples": 0,
                }
            )
            plotted_rows.extend(rows)
            continue
        slope, intercept, r_squared, residuals = linear_fit(rows)
        slopes, intercepts = bootstrap(rows, args.bootstrap_samples, rng)
        if not len(slopes):
            continue
        ea_samples = -slopes * R_KJ
        trajectory_cells = len(rows)
        supported = (
            len(valid_temperatures) == args.expected_temperatures
            and trajectory_cells == args.expected_trajectory_cells
            and r_squared >= args.minimum_r_squared
        )
        output_rows.append(
            {
                "material": material,
                "pathway": pathway,
                "molecularity": molecularity,
                "rate_unit": unit,
                "trajectory_cells": trajectory_cells,
                "valid_temperatures": len(valid_temperatures),
                "temperature_K": json.dumps(valid_temperatures),
                "activation_energy_kJ_mol": -slope * R_KJ,
                "activation_energy_ci_low": np.percentile(ea_samples, 2.5),
                "activation_energy_ci_high": np.percentile(ea_samples, 97.5),
                "ln_A": intercept,
                "A": float(np.exp(intercept)),
                "ln_A_ci_low": np.percentile(intercepts, 2.5),
                "ln_A_ci_high": np.percentile(intercepts, 97.5),
                "r_squared": r_squared,
                "minimum_occurrence": min(int(row["occurrence"]) for row in rows),
                "maximum_occurrence": max(int(row["occurrence"]) for row in rows),
                "arrhenius_supported": supported,
                "interpretation": (
                    "reportable apparent Arrhenius slope"
                    if supported
                    else "descriptive only: incomplete coverage and/or poor linearity"
                ),
                "residuals": json.dumps(residuals, separators=(",", ":")),
                "bootstrap_samples": len(slopes),
            }
        )
        plotted_rows.extend(rows)
    fields = [
        "material", "pathway", "molecularity", "rate_unit",
        "trajectory_cells", "valid_temperatures", "temperature_K",
        "activation_energy_kJ_mol", "activation_energy_ci_low",
        "activation_energy_ci_high", "ln_A", "A", "ln_A_ci_low",
        "ln_A_ci_high", "r_squared", "minimum_occurrence",
        "maximum_occurrence", "arrhenius_supported", "interpretation",
        "residuals", "bootstrap_samples",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    make_plot(plotted_rows, Path(args.figures_dir), args.dpi)


if __name__ == "__main__":
    main()

