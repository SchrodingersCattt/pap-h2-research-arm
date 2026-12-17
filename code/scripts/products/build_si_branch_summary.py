#!/usr/bin/env python3
"""Build manuscript-ready persistent first-exit branch summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
TEMPERATURES = (1666, 1818, 2000, 2222, 2500)
SITE_COUNT = 192
BRANCH_OPERATIONS = {
    "DAP-2": {
        "N-H loss": ("H-:N",),
        "C-H loss": ("H-:C",),
        "C-N opening": ("break:C-N_bridge",),
    },
    "PAP-2": {
        "N-H loss": ("H-:N",),
        "C-H loss": ("H-:C",),
        "C-N opening": ("break:C-N_equivalent",),
    },
    "PAP-H2": {
        "N-H loss": ("H-:N",),
        "C2-alpha C-H loss": ("H-:C_short_alpha",),
        "C3-alpha C-H loss": ("H-:C_long_alpha",),
        "C3-beta C-H loss": ("H-:C_long_beta",),
        "C-N opening": ("break:C-N_short_arc", "break:C-N_long_arc"),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sem(series: pd.Series) -> float:
    return float(series.std(ddof=1) / len(series) ** 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    operations = pd.read_csv(args.operations)
    rows: list[dict[str, object]] = []
    for material in MATERIALS:
        for temperature in TEMPERATURES:
            selected = operations[
                operations["material"].eq(material)
                & operations["temperature_K"].eq(temperature)
            ]
            seeds = sorted(int(value) for value in selected["seed"].unique())
            if len(seeds) != 3:
                raise ValueError(f"{material}/{temperature}: expected three seeds, found {seeds}")
            seed_rows: list[dict[str, float]] = []
            for seed in seeds:
                frame = selected[selected["seed"].eq(seed)]
                if int(frame["site_count"].sum()) != SITE_COUNT:
                    raise ValueError(f"{material}/{temperature}/{seed}: denominator is not {SITE_COUNT}")
                values = {
                    label: float(frame.loc[frame["operation"].isin(operation_names), "site_count"].sum())
                    for label, operation_names in BRANCH_OPERATIONS[material].items()
                }
                values["Other operations"] = SITE_COUNT - sum(values.values())
                seed_rows.append({label: value / SITE_COUNT * 100.0 for label, value in values.items()})
            seed_frame = pd.DataFrame(seed_rows)
            for branch in (*BRANCH_OPERATIONS[material], "Other operations"):
                rows.append({
                    "material": material,
                    "temperature_K": temperature,
                    "branch": branch,
                    "mean_percent": float(seed_frame[branch].mean()),
                    "sem_percent": sem(seed_frame[branch]),
                    "seed_count": len(seeds),
                    "initial_sites_per_seed": SITE_COUNT,
                })

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps({
        "schema": "pap-h2.si-branch-summary/v1",
        "source": str(args.operations),
        "source_sha256": sha256(args.operations),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "materials": list(MATERIALS),
        "temperatures_K": list(TEMPERATURES),
        "seed_count": 3,
        "initial_sites_per_seed": SITE_COUNT,
        "classification": BRANCH_OPERATIONS,
        "other_operations": "192 minus the listed exact single-operation branches within each seed",
        "statistics": "mean and standard error across three seed percentages",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
