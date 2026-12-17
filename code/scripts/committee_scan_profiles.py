#!/usr/bin/env python3
"""Correct reaction-energy uncertainty for the constrained scans.

``build_constrained_scan.py`` reported a per-model *absolute* energy spread, which is
dominated by constant offsets between ensemble members and is not an uncertainty on a
reaction energy.  What matters along a profile is the spread of the *relative* energy,
i.e. each member's energy minus that same member's energy at the reference geometry.
This recomputes that from the scan geometries, which costs one energy evaluation per
member per frame and no relaxation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

SHA = hashlib.sha256


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scans", nargs="+", required=True,
                   help="multi-frame extended XYZ files, one per scan")
    p.add_argument("--models", nargs="+", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    import os
    if args.device:
        os.environ.setdefault("DP_DEVICE", args.device)
    from deepmd.calculator import DP

    args.output_dir.mkdir(parents=True, exist_ok=True)
    calcs = [(str(m), DP(model=str(m))) for m in args.models]
    out = {"schema": "pap-h2.constrained-scan-ensemble/v1",
           "generated_utc": datetime.now(timezone.utc).isoformat(),
           "models": {str(m): SHA(Path(m).read_bytes()).hexdigest() for m in args.models},
           "scans": []}

    for scan in args.scans:
        frames = ase_read(str(scan), index=":")
        per_member = {}
        for name, calc in calcs:
            energies = []
            for f in frames:
                g = f.copy()
                g.calc = calc
                energies.append(float(g.get_potential_energy()))
            per_member[name] = energies
        ref = {k: v[0] for k, v in per_member.items()}
        rel = {k: [e - ref[k] for e in v] for k, v in per_member.items()}
        spread = [max(rel[k][i] for k in rel) - min(rel[k][i] for k in rel)
                  for i in range(len(frames))]
        mean_rel = [float(np.mean([rel[k][i] for k in rel])) for i in range(len(frames))]

        stem = Path(scan).stem.replace(".scan", "")
        csv = args.output_dir / f"{stem}_ensemble_profile.csv"
        with csv.open("w", encoding="utf-8") as fh:
            fh.write("frame,mean_relative_eV,ensemble_spread_eV," +
                     ",".join(f"rel_{Path(k).stem}_eV" for k in rel) + "\n")
            for i in range(len(frames)):
                fh.write(f"{i},{mean_rel[i]:.6f},{spread[i]:.6f}," +
                         ",".join(f"{rel[k][i]:.6f}" for k in rel) + "\n")
        record = {"scan": str(scan), "sha256": SHA(Path(scan).read_bytes()).hexdigest(),
                  "n_frames": len(frames), "csv": str(csv),
                  "mean_relative_eV": [round(v, 6) for v in mean_rel],
                  "ensemble_spread_relative_eV": [round(v, 6) for v in spread],
                  "max_spread_eV": round(max(spread), 6),
                  "spread_at_highest_point_eV": round(
                      spread[int(np.argmax(mean_rel))], 6)}
        out["scans"].append(record)
        print(f"{Path(scan).name}: frames {len(frames)}, "
              f"mean profile max {max(mean_rel):+.4f} eV at frame {int(np.argmax(mean_rel))}, "
              f"relative-energy spread max {max(spread):.4f} eV, "
              f"spread at the top {record['spread_at_highest_point_eV']:.4f} eV")

    (args.output_dir / "ensemble_scan_manifest.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.output_dir / "ensemble_scan_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
