#!/usr/bin/env python3
"""Compare a deep-potential constrained-scan profile with DFT single points taken on the
same geometries, frame by frame, and judge the result against thresholds fixed in
advance.

The DFT profile rows carry the frame index of the geometry they were run on, so the two
profiles are joined on that index rather than on row order.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dp-profile", type=Path, required=True)
    p.add_argument("--dft-profile", type=Path, required=True)
    p.add_argument("--label", type=str, required=True)
    p.add_argument("--dp-ensemble", type=Path, default=None,
                   help="corrected relative-energy spread from committee_scan_profiles.py; "
                        "the spread column inside a constrained-scan profile is an absolute "
                        "offset spread and must not be used as an uncertainty")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--acceptance-eV", type=float, default=0.10,
                   help="per-point ceiling for calling the two surfaces in agreement")
    p.add_argument("--barrier-tolerance-eV", type=float, default=0.15)
    args = p.parse_args()

    with args.dp_profile.open(newline="", encoding="utf-8") as fh:
        dp_rows = list(csv.DictReader(fh))
    with args.dft_profile.open(newline="", encoding="utf-8") as fh:
        dft_rows = list(csv.DictReader(fh))
    if not dft_rows:
        raise SystemExit(f"{args.dft_profile} has no rows")
    dp_values = [float(r["relative_eV"]) for r in dp_rows]
    coords = [float(r["achieved_A"]) for r in dp_rows]
    spread = [float(r["spread_eV"]) if r.get("spread_eV") not in (None, "", "None") else None
              for r in dp_rows]
    if args.dp_ensemble is not None:
        with args.dp_ensemble.open(newline="", encoding="utf-8") as fh:
            ens = {int(r["frame"]): float(r["ensemble_spread_eV"])
                   for r in csv.DictReader(fh)}
        if len(ens) != len(dp_values):
            raise SystemExit("ensemble profile covers a different number of frames")
        spread = [ens[i] for i in range(len(dp_values))]

    out_rows = []
    for r in dft_rows:
        if r.get("status") != "converged":
            print(f"!! frame {r.get('image')} did not converge; excluded")
            continue
        i = int(r["image"])
        if i >= len(dp_values):
            raise SystemExit(f"DFT frame {i} has no deep-potential counterpart")
        dft_rel = float(r["dft_relative_energy_eV"])
        dp_rel = dp_values[i]
        out_rows.append({
            "frame": i,
            "coordinate_A": round(coords[i], 6),
            "dp_relative_eV": round(dp_rel, 6),
            "dft_relative_eV": round(dft_rel, 6),
            "dft_minus_dp_eV": round(dft_rel - dp_rel, 6),
            "abs_diff_eV": round(abs(dft_rel - dp_rel), 6),
            "dp_ensemble_spread_eV": spread[i],
            "dft_energy_hartree": r.get("dft_energy_hartree"),
            "dft_job_id": r.get("job_id"),
            "elapsed_seconds": r.get("elapsed_seconds"),
        })

    diffs = [r["abs_diff_eV"] for r in out_rows]
    within = sum(1 for d in diffs if d <= args.acceptance_eV)
    rms = math.sqrt(sum(d * d for d in diffs) / len(diffs)) if diffs else float("nan")
    dp_top = max(dp_values)
    dft_top = max(r["dft_relative_eV"] for r in out_rows)
    top_spread = [s for s in spread if s is not None]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    verdict = {
        "label": args.label,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"dp_profile": str(args.dp_profile), "dft_profile": str(args.dft_profile)},
        "n_points": len(out_rows),
        "dp_profile_max_eV": round(dp_top, 6),
        "dft_profile_max_eV": round(dft_top, 6),
        "max_abs_diff_eV": round(max(diffs), 6) if diffs else None,
        "max_diff_frame": out_rows[diffs.index(max(diffs))]["frame"] if diffs else None,
        "rms_abs_diff_eV": round(rms, 6),
        "points_within_acceptance_eV": within,
        "acceptance_eV": args.acceptance_eV,
        "barrier_difference_eV": round(dft_top - dp_top, 6),
        "barrier_tolerance_eV": args.barrier_tolerance_eV,
        "dp_ensemble_relative_spread_max_eV": round(max(top_spread), 6) if top_spread else None,
        "agreement_by_threshold": {
            f"<= {t} eV": sum(1 for d in diffs if d <= t) for t in (0.05, 0.10, 0.15, 0.20)
        },
        "claim_boundary": (
            "Comparison of one deep-potential surface with periodic PBE-D3(BJ) single points on "
            "the same constrained-scan geometries, in one fixed cell, neutral singlet, 0 K, no "
            "entropy and no zero-point correction. The DFT values are not relaxed at the "
            "constraint value, so they upper-bound the constrained DFT profile. The maximum of "
            "either profile is not a verified transition state and not a barrier."
        ),
    }
    print(json.dumps(verdict, indent=2))
    print(f"\n{'frame':>5} {'coord_A':>9} {'DP_eV':>9} {'DFT_eV':>9} {'DFT-DP':>9}")
    for r in out_rows:
        print(f"{r['frame']:>5} {r['coordinate_A']:>9.3f} {r['dp_relative_eV']:>+9.4f} "
              f"{r['dft_relative_eV']:>+9.4f} {r['dft_minus_dp_eV']:>+9.4f}")
    print(f"\nmax |diff| {max(diffs):.4f} eV at frame {verdict['max_diff_frame']}, "
          f"rms {rms:.4f} eV, {within}/{len(diffs)} points within {args.acceptance_eV} eV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
