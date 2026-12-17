#!/usr/bin/env python3
"""Summarize tracked-shell CShM ledgers into a plot-ready Heating table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEVER = np.iinfo(np.int32).max


def sem(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--nvt-frame-fs", type=float, default=10.0)
    parser.add_argument("--persistence-fs", type=float, default=100.0)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    inputs: list[dict] = []
    records = []
    calibration: dict[tuple[str, str], list[np.ndarray]] = {}
    for receipt_path in sorted(args.ledger_dir.glob("*.json")):
        receipt = json.loads(receipt_path.read_text())
        ledger_path = Path(receipt["ledger"])
        ledger = np.load(ledger_path)
        records.append((receipt_path, receipt, ledger_path, ledger))
        frames = ledger["grid_frames"].astype(int)
        times_ps = frames * args.nvt_frame_fs / 1000.0
        material = str(receipt["material"])
        for prefix, label in (("a", "A-X12"), ("b", "B-X6")):
            scores = ledger[f"{prefix}_cshm"].astype(float)
            baseline = ledger[f"{prefix}_baseline_cshm"].astype(float)
            excess = np.maximum(scores - baseline[None, :], 0.0)
            early = (times_ps >= 0.5) & (times_ps <= 2.0)
            at_five = int(np.argmin(np.abs(times_ps - 5.0)))
            stable = np.isfinite(scores[at_five])
            values = excess[early][:, stable]
            calibration.setdefault((material, label), []).append(
                values[np.isfinite(values)]
            )
    thresholds = {
        key: float(np.quantile(np.concatenate(parts), args.threshold_quantile))
        for key, parts in calibration.items()
    }

    for receipt_path, receipt, ledger_path, ledger in records:
        frames = ledger["grid_frames"].astype(int)
        material = str(receipt["material"])
        temperature = int(receipt["temperature_K"])
        seed = int(receipt["seed"])
        for prefix, label in (("a", "A-X12"), ("b", "B-X6")):
            scores = ledger[f"{prefix}_cshm"].astype(float)
            baseline = ledger[f"{prefix}_baseline_cshm"].astype(float)
            collapse = ledger[f"{prefix}_cshm_collapse_frame"].astype(np.int64)
            shell_loss = ledger[f"{prefix}_shell_loss_frame"].astype(np.int64)
            excess = np.maximum(scores - baseline[None, :], 0.0)
            grid_fs = float(receipt["physical_grid"]["interval_fs"])
            persistence_samples = int(round(args.persistence_fs / grid_fs)) + 1
            # The current sample and its predecessor span 100 fs on the
            # canonical physical grid. Missing support is retained as NaN.
            persistent_excess = pd.DataFrame(excess).rolling(
                window=persistence_samples, min_periods=persistence_samples
            ).median().to_numpy()
            persistent_maximum = np.fmax.accumulate(
                np.where(np.isfinite(persistent_excess), persistent_excess, -np.inf),
                axis=0,
            )
            persistent_maximum[~np.isfinite(persistent_maximum)] = np.nan
            threshold = thresholds[(material, label)]
            normalized_maximum = persistent_maximum / threshold
            for position, frame_index in enumerate(frames):
                instant_values = excess[position]
                instant_valid = np.isfinite(instant_values)
                values = instant_values[instant_valid]
                cumulative_values = persistent_maximum[position]
                cumulative_valid = np.isfinite(cumulative_values)
                normalized_values = normalized_maximum[position]
                normalized_valid = np.isfinite(normalized_values)
                rows.append({
                    "material": material,
                    "temperature_K": temperature,
                    "seed": seed,
                    "time_ps": frame_index * args.nvt_frame_fs / 1000.0,
                    "shell": label,
                    "excess_cshm_median": float(np.median(values)) if len(values) else np.nan,
                    "excess_cshm_mean": float(np.mean(values)) if len(values) else np.nan,
                    "persistent_maximum_excess_cshm_median": (
                        float(np.median(cumulative_values[cumulative_valid]))
                        if np.any(cumulative_valid) else np.nan
                    ),
                    "normalized_persistent_maximum_excess_cshm_median": (
                        float(np.median(normalized_values[normalized_valid]))
                        if np.any(normalized_valid) else np.nan
                    ),
                    "excess_cshm_threshold": threshold,
                    "persistent_excess_collapse_fraction": float(
                        np.mean(normalized_values >= 1.0)
                    ),
                    "support_sites": int(instant_valid.sum()),
                    "support_fraction": float(instant_valid.mean()),
                    "persistent_cshm_collapse_fraction": float(np.mean(collapse <= frame_index)),
                    "tracked_shell_loss_fraction": float(np.mean(shell_loss <= frame_index)),
                })
        inputs.append({
            "material": material,
            "temperature_K": temperature,
            "seed": seed,
            "ledger": str(ledger_path),
            "ledger_sha256": receipt["ledger_sha256"],
            "receipt": str(receipt_path),
        })
    seed_frame = pd.DataFrame(rows)
    if seed_frame.empty:
        raise ValueError(f"no ledger receipts found under {args.ledger_dir}")
    summary = seed_frame.groupby(
        ["material", "temperature_K", "time_ps", "shell"], as_index=False
    ).agg(
        excess_cshm_mean=("excess_cshm_median", "mean"),
        excess_cshm_sem=("excess_cshm_median", sem),
        persistent_maximum_excess_cshm_mean=(
            "persistent_maximum_excess_cshm_median", "mean"
        ),
        persistent_maximum_excess_cshm_sem=(
            "persistent_maximum_excess_cshm_median", sem
        ),
        normalized_persistent_maximum_excess_cshm_mean=(
            "normalized_persistent_maximum_excess_cshm_median", "mean"
        ),
        normalized_persistent_maximum_excess_cshm_sem=(
            "normalized_persistent_maximum_excess_cshm_median", sem
        ),
        excess_cshm_threshold=("excess_cshm_threshold", "first"),
        persistent_excess_collapse_fraction_mean=(
            "persistent_excess_collapse_fraction", "mean"
        ),
        support_fraction_mean=("support_fraction", "mean"),
        persistent_cshm_collapse_fraction_mean=("persistent_cshm_collapse_fraction", "mean"),
        tracked_shell_loss_fraction_mean=("tracked_shell_loss_fraction", "mean"),
        observations=("seed", "nunique"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    seed_path = args.output.with_name(args.output.stem + "_by_seed.csv")
    seed_frame.to_csv(seed_path, index=False)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps({
        "schema": "pap-h2.heating-polyhedron-cshm-summary/v1",
        "definition": "mean and SEM across seed-level site medians of late-NPT-baselined tracked-shell CShM",
        "main_metric": "running maximum of the 100 fs rolling median of nonnegative excess CShM, normalized by an early-intact Q99 threshold and summarized as a site median per seed",
        "excess_threshold": {
            "quantile": args.threshold_quantile,
            "calibration": "0.5-2 ps values from shells still supported at 5 ps, pooled within material and shell kind",
            "values": {f"{material}/{shell}": value for (material, shell), value in thresholds.items()},
            "persistence_fs": args.persistence_fs,
        },
        "collapse_definition": "CShM >= 3 continuously for 500 fs on the physical ledger grid",
        "output": str(args.output),
        "seed_output": str(seed_path),
        "inputs": inputs,
    }, indent=2) + "\n")
    print(json.dumps({"rows": len(summary), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
