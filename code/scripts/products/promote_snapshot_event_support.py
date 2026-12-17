#!/usr/bin/env python3
"""Promote the three selected N-H snapshot events with local K-Cl6 support data.

This product is deliberately a compact audit table.  It joins the active
atom-resolved N-H selection with explicit event-neighborhood and K-Cl6 inputs,
so visualization products never depend on exploratory ``_tmp`` artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KEYS = ["material", "temperature_K", "seed", "site"]
EXPECTED = {
    ("DAP-2", 26083101, 6): (124, 1745.0, 1750),
    ("PAP-2", 26083102, 11): (43, 1870.0, 1870),
    ("PAP-H2", 26083101, 24): (40, 1175.0, 1190),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _require_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    if frame.duplicated(keys).any():
        raise ValueError(f"{label} contains duplicate keys: {keys}")


def _parse_ints(value: object) -> list[int]:
    return [int(item) for item in str(value).split(";") if item]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selected-events",
        type=Path,
        default=ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.csv",
    )
    parser.add_argument("--event-structure", type=Path, required=True)
    parser.add_argument("--event-k-lags", type=Path, required=True)
    parser.add_argument("--k-cl6-sites", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_event_support.csv",
    )
    args = parser.parse_args()

    selected = pd.read_csv(args.selected_events)
    required_selected = set(KEYS) | {
        "transition_frame", "exit_frame", "operation", "assignment_status",
        "reactionevent_reconciled",
    }
    missing = sorted(required_selected - set(selected.columns))
    if missing:
        raise ValueError(f"selected-event input missing columns: {missing}")
    _require_unique(selected, KEYS, "selected-event input")
    selected = selected[selected["temperature_K"] == 1666].copy()
    if len(selected) != 3 or set(selected["material"]) != {"DAP-2", "PAP-2", "PAP-H2"}:
        raise ValueError("selected-event input must contain exactly the three 1666 K snapshot events")
    if not selected["reactionevent_reconciled"].astype(bool).all():
        raise ValueError("all selected snapshot events must reconcile to ReacNet")

    event_structure = pd.read_csv(args.event_structure)
    _require_unique(event_structure, KEYS, "event-structure input")
    needed_structure = set(KEYS) | {
        "operation", "assignment_status", "exit_frame", "neighborhood_size", "k_rows",
        "k_atom_ids_zero_based", "neighborhood_median_loss_500fs_start_frame",
        "neighborhood_median_loss_500fs_lag_ps", "neighborhood_median_loss_500fs_right_censored",
    }
    missing = sorted(needed_structure - set(event_structure.columns))
    if missing:
        raise ValueError(f"event-structure input missing columns: {missing}")

    selected = selected.merge(
        event_structure[list(needed_structure)], on=KEYS, validate="one_to_one", suffixes=("_selection", "_support")
    )
    for column in ("operation", "assignment_status", "exit_frame"):
        left, right = f"{column}_selection", f"{column}_support"
        if not (selected[left] == selected[right]).all():
            raise ValueError(f"selected-event and support inputs disagree on {column}")
    if selected["neighborhood_median_loss_500fs_right_censored"].astype(bool).any():
        raise ValueError("selected snapshot support endpoints must be observed")
    if not (selected["neighborhood_size"] == 8).all():
        raise ValueError("selected snapshot support neighborhoods must contain eight K units")

    event_lags = pd.read_csv(args.event_k_lags)
    event_lags = event_lags[event_lags["window_fs"] == 500].copy()
    lag_keys = KEYS + ["k_row"]
    _require_unique(event_lags, lag_keys, "500 fs event-K lag input")
    needed_lags = set(lag_keys) | {"k_atom_id_zero_based", "loss_start_frame", "right_censored"}
    missing = sorted(needed_lags - set(event_lags.columns))
    if missing:
        raise ValueError(f"event-K lag input missing columns: {missing}")

    k_sites = pd.read_csv(args.k_cl6_sites)
    k_keys = ["material", "temperature_K", "seed", "k_row"]
    _require_unique(k_sites, k_keys, "K-Cl6 site input")
    needed_sites = set(k_keys) | {
        "k_atom_id_zero_based", "tracked_cl_atom_ids_zero_based", "k_cl_cutoff_A",
        "loss_500fs_start_frame", "loss_500fs_right_censored",
    }
    missing = sorted(needed_sites - set(k_sites.columns))
    if missing:
        raise ValueError(f"K-Cl6 site input missing columns: {missing}")

    rows: list[dict] = []
    for event in selected.itertuples(index=False):
        k_rows = _parse_ints(event.k_rows)
        expected_k_ids = _parse_ints(event.k_atom_ids_zero_based)
        if len(k_rows) != 8 or len(expected_k_ids) != 8:
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: invalid eight-K support neighborhood")
        subset = event_lags[
            (event_lags["material"] == event.material)
            & (event_lags["temperature_K"] == event.temperature_K)
            & (event_lags["seed"] == event.seed)
            & (event_lags["site"] == event.site)
        ].set_index("k_row").reindex(k_rows)
        if len(subset) != 8 or subset.isna().any().any() or subset["right_censored"].astype(bool).any():
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: incomplete 500 fs K-lag records")
        if subset["k_atom_id_zero_based"].astype(int).tolist() != expected_k_ids:
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: K atom IDs disagree")
        site_subset = k_sites[
            (k_sites["material"] == event.material)
            & (k_sites["temperature_K"] == event.temperature_K)
            & (k_sites["seed"] == event.seed)
        ].set_index("k_row").reindex(k_rows)
        if len(site_subset) != 8 or site_subset.isna().any().any() or site_subset["loss_500fs_right_censored"].astype(bool).any():
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: incomplete K-Cl6 site records")
        starts = subset["loss_start_frame"].astype(float).to_numpy()
        median_frame = float(np.median(starts))
        reported_frame = float(event.neighborhood_median_loss_500fs_start_frame)
        if not np.isclose(median_frame, reported_frame):
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: support median mismatch")
        display_frame = int(np.sort(starts)[len(starts) // 2])
        key = (event.material, int(event.seed), int(event.site))
        expected = EXPECTED.get(key)
        if expected is None or (int(event.exit_frame_selection), median_frame, display_frame) != expected:
            raise ValueError(f"unexpected snapshot support selection for {key}")
        lost_count = int(np.count_nonzero(starts <= display_frame))
        if lost_count < 5:
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: display frame does not reach upper median")
        if not np.allclose(site_subset["loss_500fs_start_frame"].astype(float).to_numpy(), starts):
            raise ValueError(f"{event.material}/{event.seed}/{event.site}: K onset mismatch")
        rows.append({
            "material": event.material,
            "temperature_K": int(event.temperature_K),
            "seed": int(event.seed),
            "site": int(event.site),
            "operation": event.operation_selection,
            "assignment_status": event.assignment_status_selection,
            "reactionevent_reconciled": bool(event.reactionevent_reconciled),
            "exit_frame": int(event.exit_frame_selection),
            "t_chem_ps": float(event.exit_frame_selection) * 0.01,
            "support_persistence_fs": 500,
            "support_sampling_fs": 100,
            "support_endpoint": "median persistent-loss onset across eight fixed neighboring K(ClO4)6 units",
            "neighborhood_size": 8,
            "k_rows": ";".join(map(str, k_rows)),
            "k_atom_ids_zero_based": ";".join(map(str, expected_k_ids)),
            "tracked_cl_atom_ids_zero_based": "|".join(site_subset["tracked_cl_atom_ids_zero_based"].astype(str)),
            "k_cl_cutoffs_A": ";".join(f"{value:.12g}" for value in site_subset["k_cl_cutoff_A"].astype(float)),
            "k_loss_500fs_start_frames": ";".join(str(int(value)) for value in starts),
            "k_loss_500fs_start_times_ps": ";".join(f"{value * 0.01:.2f}" for value in starts),
            "t_support_frame": median_frame,
            "t_support_ps": median_frame * 0.01,
            "support_lag_ps": median_frame * 0.01 - float(event.exit_frame_selection) * 0.01,
            "support_right_censored": False,
            "display_frame": display_frame,
            "display_time_ps": display_frame * 0.01,
            "lost_units_at_display": lost_count,
            "selection_policy": "upper median sampled onset: first 100 fs sample by which at least five of eight neighboring K-Cl6 units have reached 500 fs persistent loss",
        })
    result = pd.DataFrame(rows).sort_values("material", key=lambda values: values.map({"DAP-2": 0, "PAP-2": 1, "PAP-H2": 2}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(args.output)
    manifest = {
        "schema": "pap-h2.snapshot-event-support/v1",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": [
            {"path": str(path), "sha256": sha256(path)}
            for path in (args.selected_events, args.event_structure, args.event_k_lags, args.k_cl6_sites)
        ],
        "output": {"path": str(args.output), "sha256": sha256(args.output)},
        "contract": {
            "support_endpoint": "median 500 fs persistent-loss onset across eight fixed neighboring K-Cl6 units",
            "support_sampling_fs": 100,
            "display_policy": "upper median sampled support-loss frame",
            "claim_limit": "local K-Cl6 coordination support, not bulk framework collapse",
        },
    }
    atomic_json(args.output.with_suffix(".manifest.json"), manifest)
    print(result[["material", "seed", "site", "t_chem_ps", "t_support_ps", "display_time_ps", "lost_units_at_display"]].to_string(index=False))


if __name__ == "__main__":
    main()