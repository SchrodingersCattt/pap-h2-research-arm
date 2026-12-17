#!/usr/bin/env python3
"""Build the SI event-ordering tables from the analyze_heating audit summary.

Inputs are ``audit/event_ordering_summary.csv`` written by
``scripts/analyze_heating.py --items event_ordering``.  Outputs:

* ``si_event_ordering_temperature.csv``: primary windows, one row per
  temperature and material group; random-pairing nulls are supplementary.
* ``si_event_ordering_window_grid.csv``: chemistry x framework window grid.

Percentages are seed-equal means (seed is the independent unit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib.contracts import atomic_write_json, file_record, repository_root, resolve_path  # noqa: E402

DATA = "data/heating/ft_iter7/reacnet-si01-10fs"
GROUP_ORDER = ("DAP-2", "PAP-2", "PAP-H2", "all")
NULL_COLUMNS = {
    "null_other_site_mean": "null_other_site_pct",
    "null_non_neighbor_mean": "null_non_neighbor_pct",
    "null_time_shuffle_mean": "null_time_shuffle_pct",
}


def temperature_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Primary-window chemistry-first fractions by temperature and material."""
    primary = summary[summary["primary"].astype(bool)].copy()
    if primary.empty:
        raise ValueError("summary has no primary-window rows")
    primary["group_order"] = primary["material"].map(GROUP_ORDER.index)
    primary = primary.sort_values(["temperature_K", "group_order"])
    table = pd.DataFrame({
        "temperature_K": primary["temperature_K"].astype(int),
        "material": primary["material"],
        "trajectories": primary["trajectories"].astype(int),
        "events": primary["events"].astype(int),
        "chemistry_window_fs": primary["chemistry_window_fs"].astype(int),
        "framework_window_fs": primary["framework_window_fs"].astype(int),
        "framework_samples": primary["framework_samples"].astype(int),
        "chemistry_first_pct": (100.0 * primary["chemistry_first_fraction"]).round(1),
        "chemistry_first_se_pct": (100.0 * primary["chemistry_first_seed_sem"]).round(1),
        "lag_median_ps": primary["lag_median_ps"].round(2),
        "t_chem_median_ps": primary["t_chem_median_ps"].round(2),
        "t_support_median_ps": primary["t_support_median_ps"].round(2),
    })
    for source, target in NULL_COLUMNS.items():
        table[target] = (100.0 * primary[source]).round(1).to_numpy()
    return table.reset_index(drop=True)


def window_grid_table(summary: pd.DataFrame, temperatures: list[int]) -> pd.DataFrame:
    """Chemistry-first percentages over the chemistry x framework window grid."""
    selected = summary[summary["temperature_K"].isin(temperatures)]
    table = selected.pivot_table(
        index=["temperature_K", "chemistry_window_fs", "framework_window_fs", "framework_samples"],
        columns="material",
        values="chemistry_first_fraction",
    )
    table = (100.0 * table[[group for group in GROUP_ORDER if group in table.columns]]).round(1)
    table.columns = [f"{group}_pct" for group in table.columns]
    return table.reset_index().astype({
        "temperature_K": int, "chemistry_window_fs": int, "framework_window_fs": int, "framework_samples": int,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", default=f"{DATA}/audit/event_ordering_summary.csv")
    parser.add_argument("--output-dir", default=f"{DATA}/tables")
    parser.add_argument("--window-grid-temperatures", type=int, nargs="+", default=[1666])
    args = parser.parse_args()
    root = repository_root()
    summary_path = resolve_path(root, args.summary)
    output = resolve_path(root, args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(summary_path)
    tables = {
        "si_event_ordering_temperature.csv": temperature_table(summary),
        "si_event_ordering_window_grid.csv": window_grid_table(summary, args.window_grid_temperatures),
    }
    for name, frame in tables.items():
        temporary = output / f".{name}.tmp"
        frame.to_csv(temporary, index=False)
        temporary.replace(output / name)
    receipt = {
        "schema": "pap-h2.si-event-ordering-tables/v1",
        "command": "python scripts/products/build_si_event_ordering_tables.py " + " ".join(sys.argv[1:]),
        "summary": file_record(summary_path, root=root),
        "window_grid_temperatures_K": args.window_grid_temperatures,
        "outputs": [file_record(output / name, root=root) for name in tables],
        "definitions": {
            "chemistry_first": "fraction of A-site events with t_support > t_chem (ties are not chemistry-first)",
            "aggregation": "mean ± S.E. over trajectories (seed-equal); S.E. is the sample standard error of the per-seed fractions",
            "nulls": "supplementary random-pairing controls, 300 replicates per trajectory, primary windows only",
        },
    }
    atomic_write_json(output / "si_event_ordering.manifest.json", receipt)
    print(json.dumps({"status": "complete", "outputs": [str(output / name) for name in tables]}, indent=2))


if __name__ == "__main__":
    main()
