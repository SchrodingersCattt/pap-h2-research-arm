#!/usr/bin/env python3
"""Align main-evo panel-a product curves with the Table S5 exact-change rule.

The upstream panel-a table assigned single skeletal openings that also carry an
external O atom (accepted_operation "break:...;external:O1") to the plain
opening family, whereas Table S5 (si_branch_summary.csv) counts them under
"Other operations".  This script rebuilds every product curve from the
per-site first-exit audit using the Table S5 exact single-operation mapping,
verifies that all unaffected curves reproduce the upstream CSV exactly, and
rewrites only the curves that differ.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

EXACT = {
    "DAP-2": {"H-:N": "N-H−", "H-:C": "C-H−", "break:C-N_bridge": "C-N-open", "break:C-C_bridge": "C-C-open"},
    "PAP-2": {"H-:N": "N-H−", "H-:C": "C-H−", "break:C-N_equivalent": "C-N-open", "break:C-C_equivalent": "C-C-open"},
    "PAP-H2": {"H-:N": "N-H−", "H-:C_short_alpha": "C2-α-H−", "H-:C_long_alpha": "C3-α-H−",
               "H-:C_long_beta": "C3-β-H−", "break:C-N_short_arc": "C2-CN-open",
               "break:C-N_long_arc": "C3-CN-open", "break:C-C_short_arc": "C2-CC-open",
               "break:C-C_long_arc": "C3-CC-open"},
}
SITES = 192


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path("data/heating/ft_iter7/reacnet-si01-10fs")
    ap.add_argument("--species", type=Path, default=root / "plots/species_time_main_evo_1666K.csv")
    ap.add_argument("--events", type=Path, default=root / "second_decomp_verification/site_next_events.csv")
    ap.add_argument("--receipt", type=Path, default=root / "main_evo_exact_change_reconciliation.json")
    args = ap.parse_args()
    before = sha(args.species)
    species = pd.read_csv(args.species)
    events = pd.read_csv(args.events)
    events = events[~events["first_exit_censored"].astype(bool)]
    seeds = sorted(events["seed"].unique())
    changed, verified = [], []
    for material, mapping in EXACT.items():
        for operation, label in mapping.items():
            mask = (species["material"] == material) & (species["operation_label"] == label)
            if not mask.any():
                continue
            rows = species[mask].sort_values("time_ps")
            t = rows["time_ps"].to_numpy(float)
            sub = events[(events["material"] == material) & (events["accepted_operation"] == operation)]
            per = np.array([
                np.searchsorted(np.sort(sub[sub["seed"] == s]["exit_time_fs"].to_numpy(float) / 1000.0),
                                t + 1e-9, side="right")
                for s in seeds
            ], dtype=float)
            mean_count = per.mean(0)
            sem_count = per.std(0, ddof=1) / np.sqrt(len(seeds))
            diff = float(np.abs(mean_count - rows["mean_count"].to_numpy(float)).max())
            record = {"material": material, "label": label, "operation": operation,
                      "upstream_final_count_mean": float(rows["mean_count"].iloc[-1]),
                      "exact_final_count_mean": float(mean_count[-1]), "max_abs_diff_count": diff}
            if diff < 1e-9:
                verified.append(record)
                continue
            extra = events[(events["material"] == material)
                           & events["accepted_operation"].str.startswith(operation + ";external:")]
            expected = len(extra) / len(seeds)
            if abs((rows["mean_count"].iloc[-1] - mean_count[-1]) - expected) > 1e-9:
                raise SystemExit(f"{material}/{label}: difference is not explained by external-atom exits")
            record["removed_external_atom_sites"] = int(len(extra))
            idx = rows.index
            species.loc[idx, "mean_count"] = mean_count
            species.loc[idx, "sem_count"] = sem_count
            species.loc[idx, "mean_percent"] = mean_count / SITES * 100.0
            species.loc[idx, "sem_percent"] = sem_count / SITES * 100.0
            changed.append(record)
    species.to_csv(args.species, index=False)
    args.receipt.write_text(json.dumps({
        "schema": "pap-h2.main-evo-exact-change-reconciliation/v1",
        "rule": "single exact operation per Table S5; external-atom openings -> Other operations",
        "species_csv": str(args.species), "sha256_before": before, "sha256_after": sha(args.species),
        "events_csv": str(args.events), "events_sha256": sha(args.events),
        "changed": changed, "verified_unchanged": verified,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(changed, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
