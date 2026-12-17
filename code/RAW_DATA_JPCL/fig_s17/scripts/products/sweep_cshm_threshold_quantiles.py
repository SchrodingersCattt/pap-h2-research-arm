#!/usr/bin/env python3
"""Sweep the CShM collapse threshold and persistence window over the ledgers.

Reviewer request: at least at the lowest temperature, show how sensitive the
framework-collapse judgement is to the chosen CShM threshold, i.e. whether the
criterion sits on thermal noise.

Definitions, all taken from the tracked-shell ledger and the manuscript:

- ``excess_e(t)`` = ``max(S(t) - S0, 0)``, one value per site and frame, with
  ``S0`` the ledger baseline (median score over the last 3 ps of the 300 K NPT
  equilibration of the same trajectory).
- ``threshold_q`` = the ``q``-th quantile of ``excess_e`` over the 0.5-2 ps
  window pooled over sites and seeds, per material and per shell.  This is the
  calibration the manuscript already uses at ``q = 0.99``.
- collapse onset = the first frame that starts a continuous run of
  ``excess_e >= threshold_q`` lasting at least the persistence window.
- chemistry-first = the fraction of A sites whose canonical 500 fs persistent
  chemical first exit precedes that site's collapse onset.

The sweep reports all three as functions of ``q`` and of the persistence window,
so the reply can state whether the ordering survives a factor-of-ten change in
the threshold and a factor-of-ten change in the window.

    python scripts/products/sweep_cshm_threshold_quantiles.py \
        --ledger-dir _tmp/main_cshm_1666/ledgers \
        --ledger-dir _tmp/si_temperature_sensitivity/cshm_ledgers \
        --output-csv data/heating/ft_iter7/reacnet-si01-10fs/plots/cshm_threshold_sweep.csv \
        --output-figure figures/heating/ft_iter7/reacnet-si01-10fs/si_cshm_threshold_sweep/si_cshm_threshold_sweep \
        --manifest data/heating/ft_iter7/reacnet-si01-10fs/plots/cshm_threshold_sweep.manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEVER = np.iinfo(np.int32).max
SHELLS = (("A-X12", "a"), ("B-X6", "b"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-figure", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.95, 0.99, 0.999, 0.9999])
    parser.add_argument("--persistence-fs", type=float, nargs="+", default=[100.0, 500.0, 1000.0])
    parser.add_argument("--nvt-frame-fs", type=float, default=10.0)
    parser.add_argument("--calibration-window-ps", type=float, nargs=2, default=[0.5, 2.0])
    parser.add_argument(
        "--calibration-mode",
        choices=("pooled-window", "surviving-at"),
        default="pooled-window",
        help=(
            "'pooled-window' pools every site's excess inside the calibration window; "
            "'surviving-at' uses those sites whose tracked shell is still complete at the "
            "given time, matching the aggregate threshold used by the published table"
        ),
    )
    parser.add_argument("--survival-time-ps", type=float, default=5.0)
    parser.add_argument("--temperature", type=int, default=None, help="restrict to one temperature")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ledgers(dirs: list[Path], temperature: int | None):
    """Every receipt/ledger pair, deduplicated by (material, T, seed)."""

    records: dict[tuple[str, int, int], tuple[Path, dict, object]] = {}
    for directory in dirs:
        for receipt_path in sorted(Path(directory).glob("*.json")):
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            key = (str(receipt["material"]), int(receipt["temperature_K"]), int(receipt["seed"]))
            if temperature is not None and key[1] != temperature:
                continue
            ledger_path = Path(receipt["ledger"])
            if not ledger_path.exists():
                ledger_path = receipt_path.with_suffix(".npz")
            if not ledger_path.exists():
                raise FileNotFoundError(f"ledger missing for {receipt_path}")
            if key in records:
                continue
            records[key] = (ledger_path, receipt, np.load(ledger_path))
    return records


def collapse_onset(above: np.ndarray, persistence_samples: int, grid_step: int, frames: np.ndarray) -> np.ndarray:
    """First frame starting a continuous run, per site (NEVER when absent)."""

    n_frames, n_sites = above.shape
    onset = np.full(n_sites, NEVER, dtype=np.int64)
    run = np.zeros(n_sites, dtype=np.int64)
    for position in range(n_frames):
        run = np.where(above[position], run + 1, 0)
        new = (onset == NEVER) & (run >= persistence_samples)
        if np.any(new):
            start = max(0, position - persistence_samples + 1)
            onset[new] = frames[start]
    return onset


def chemistry_first(exits: np.ndarray, onsets: np.ndarray) -> tuple[float | None, int]:
    """Fraction of exited A sites whose chemical exit precedes the collapse onset."""

    defined = (exits != NEVER) & (onsets != NEVER)
    if not np.any(defined):
        return None, 0
    return float(np.mean(exits[defined] < onsets[defined])), int(defined.sum())


def main() -> int:
    args = parse_args()
    records = load_ledgers([Path(d) for d in args.ledger_dir], args.temperature)
    if not records:
        raise SystemExit("no ledgers found")
    calibration_lo, calibration_hi = args.calibration_window_ps
    rows: list[dict] = []
    inputs: list[dict] = []

    for (material, temperature, seed), (ledger_path, receipt, ledger) in sorted(records.items()):
        frames = ledger["grid_frames"].astype(np.int64)
        times_ps = frames * args.nvt_frame_fs / 1000.0
        calibration = (times_ps >= calibration_lo) & (times_ps <= calibration_hi)
        survival_index = int(np.argmin(np.abs(times_ps - args.survival_time_ps)))
        inputs.append(
            {
                "material": material,
                "temperature_K": temperature,
                "seed": seed,
                "ledger": str(ledger_path),
                "ledger_sha256": receipt.get("ledger_sha256") or sha256(ledger_path),
            }
        )
        for label, prefix in SHELLS:
            scores = ledger[f"{prefix}_cshm"].astype(np.float64)
            baseline = ledger[f"{prefix}_baseline_cshm"].astype(np.float64)
            excess = np.maximum(scores - baseline[None, :], 0.0)
            excess = np.where(np.isfinite(excess), excess, np.nan)
            if args.calibration_mode == "surviving-at":
                # Match the published threshold: calibrate only on sites whose
                # tracked shell is still complete at the survival time.
                stable = np.isfinite(scores[survival_index])
                window = excess[calibration][:, stable]
                pooled = window[np.isfinite(window)]
            else:
                window = excess[calibration]
                pooled = window[np.isfinite(window)]
            if pooled.size == 0:
                continue
            chemistry = (
                ledger["a_chemical_exit_frame"].astype(np.int64)
                if prefix == "a"
                else np.full(scores.shape[1], NEVER, dtype=np.int64)
            )
            for quantile in args.quantiles:
                threshold = float(np.quantile(pooled, quantile))
                for persistence_fs in args.persistence_fs:
                    samples = int(round(persistence_fs / args.nvt_frame_fs)) + 1
                    above = np.isfinite(excess) & (excess >= threshold)
                    onset = collapse_onset(above, samples, int(args.nvt_frame_fs), frames)
                    collapsed = int(np.sum(onset != NEVER))
                    median_onset_ps = (
                        float(np.median(onset[onset != NEVER]) * args.nvt_frame_fs / 1000.0)
                        if collapsed
                        else None
                    )
                    fraction, counted = chemistry_first(chemistry, onset)
                    rows.append(
                        {
                            "material": material,
                            "temperature_K": temperature,
                            "seed": seed,
                            "shell": label,
                            "quantile": quantile,
                            "persistence_fs": persistence_fs,
                            "threshold_excess_cshm": threshold,
                            "sites": int(scores.shape[1]),
                            "sites_collapsed": collapsed,
                            "fraction_collapsed": collapsed / scores.shape[1],
                            "median_onset_ps": median_onset_ps,
                            "chemistry_first_fraction": fraction,
                            "chemistry_first_sites": counted,
                        }
                    )

    frame = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_csv, index=False, float_format="%.6g")

    summary = (
        frame.groupby(["material", "temperature_K", "shell", "quantile", "persistence_fs"], as_index=False)
        .agg(
            threshold_excess_cshm=("threshold_excess_cshm", "mean"),
            fraction_collapsed_mean=("fraction_collapsed", "mean"),
            chemistry_first_mean=("chemistry_first_fraction", "mean"),
            chemistry_first_min=("chemistry_first_fraction", "min"),
            chemistry_first_max=("chemistry_first_fraction", "max"),
            seeds=("seed", "nunique"),
        )
    )
    print(summary.to_string(index=False))

    if args.output_figure is not None:
        render(args.output_figure, summary)

    if args.manifest is not None:
        payload = {
            "schema": "pap-h2.cshm-threshold-sweep/v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "definition": {
                "excess": "max(S(t) - baseline_S0, 0) per site and frame",
                "threshold": "q-quantile of excess pooled over sites and seeds in the calibration window",
                "calibration_window_ps": [calibration_lo, calibration_hi],
                "collapse_onset": "first frame starting a continuous run of excess >= threshold lasting the persistence window",
                "chemistry_first": (
                    "fraction of A sites whose canonical 500 fs persistent chemical first exit precedes the "
                    "collapse onset of the same site"
                ),
            },
            "parameters": {
                "quantiles": args.quantiles,
                "persistence_fs": args.persistence_fs,
                "nvt_frame_fs": args.nvt_frame_fs,
                "temperature_restriction": args.temperature,
            },
            "inputs": inputs,
            "outputs": {
                "csv": str(args.output_csv),
                "csv_sha256": sha256(args.output_csv),
                "figure_stem": None if args.output_figure is None else str(args.output_figure),
            },
            "claim_boundary": (
                "Threshold and window sensitivity of the geometry-only collapse detector. Not a melting point, "
                "not a phase transition, and not a change in the chemistry-first ordering beyond the reported "
                "range; the ledger scores are geometry-only continuous shape measures."
            ),
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.manifest} and {args.output_csv}")
    return 0


def render(stem: Path, summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    materials = sorted(summary["material"].unique())
    temperatures = sorted(summary["temperature_K"].unique())
    quantiles = sorted(summary["quantile"].unique())
    colors = {"DAP-2": "#4A90C4", "PAP-2": "#C97A50", "PAP-H2": "#3DA882"}

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for material in materials:
        for temperature in temperatures:
            subset = summary[
                (summary["material"] == material)
                & (summary["temperature_K"] == temperature)
                & (summary["shell"] == "A-X12")
                & (summary["persistence_fs"] == 500.0)
            ].sort_values("quantile")
            if subset.empty:
                continue
            axes[0].plot(
                subset["threshold_excess_cshm"],
                subset["fraction_collapsed_mean"],
                marker="o",
                color=colors.get(material, "#666666"),
                alpha=0.45 if temperature != min(temperatures) else 1.0,
                linewidth=1.2,
            )
            axes[1].plot(
                subset["threshold_excess_cshm"],
                subset["chemistry_first_mean"],
                marker="o",
                color=colors.get(material, "#666666"),
                alpha=0.45 if temperature != min(temperatures) else 1.0,
                linewidth=1.2,
            )
    axes[0].set_xlabel("threshold (excess CShM)")
    axes[0].set_ylabel("A-site fraction flagged collapsed")
    axes[0].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("threshold (excess CShM)")
    axes[1].set_ylabel("chemistry-first fraction")
    axes[1].set_ylim(0.0, 1.02)
    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.6)
    handles = [plt.Line2D([], [], color=colors[m], marker="o", linewidth=1.2, label=m) for m in materials]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    figure.suptitle("A-X12 threshold sweep, 500 fs persistence (opaque = lowest temperature)", fontsize=9)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(stem.with_suffix(f".{suffix}"), dpi=600)
    plt.close(figure)
    print(f"wrote {stem}.png and {stem}.pdf")


if __name__ == "__main__":
    raise SystemExit(main())
