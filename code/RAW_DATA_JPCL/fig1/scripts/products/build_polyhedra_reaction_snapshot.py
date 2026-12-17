#!/usr/bin/env python3
"""Build the canonical reaction snapshot with one palette-consistent workflow."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib.heating_colors import polyhedron_palette  # noqa: E402


def run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--mat-vis", default="/root/miniconda3/bin/mat-vis")
    parser.add_argument("--mck", default="/root/miniconda3/bin/mck")
    parser.add_argument("--mattervis-root", type=Path, default=ROOT / "algorithm/MatterVis")
    parser.add_argument("--font-dir", type=Path, default=Path("/usr/share/fonts"))
    args = parser.parse_args()

    expected = polyhedron_palette()
    env = dict(os.environ)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    env["PYTHONPATH"] = os.pathsep.join((
        str(args.mattervis_root.resolve()),
        "/aisi-nas/researcher/personal/MolCrysKit-perf-lazy-cli",
        str(SCRIPTS),
    ))
    with tempfile.TemporaryDirectory(prefix="pap-h2-snapshot-") as temporary:
        raw = Path(temporary) / "raw"
        run([
            args.python, "scripts/render_structure_polyhedra.py",
            "--project", str(ROOT),
            "--materials", "DAP-2", "PAP-2", "PAP-H2",
            "--output-stem", "structure_polyhedra_main",
            "--coordinate-transform", "none",
            "--mattervis-root", str(args.mattervis_root.resolve()),
            "--mat-vis", args.mat_vis,
            "--mck", args.mck,
            "--font-dir", str(args.font_dir.resolve()),
            "--workers", "1",
        ], env)
        for material in ("DAP-2", "PAP-2", "PAP-H2"):
            receipt = json.loads(
                (ROOT / f"figures/structures/_qa/{material}/combined.receipt.json").read_text()
            )
            if receipt.get("polyhedron_palette") != expected:
                raise RuntimeError(f"{material}: unit-cell palette receipt mismatch")
        run([
            args.python, "scripts/products/render_polyhedra_reaction_snapshots.py",
            "--snapshot-only", "--output", str(raw),
        ], env)
        raw_manifest = raw / "snapshot.figure.manifest.json"
        if json.loads(raw_manifest.read_text()).get("polyhedron_palette") != expected:
            raise RuntimeError("trajectory palette receipt mismatch")
        run([
            args.python, "scripts/products/promote_polyhedra_snapshot_assets.py",
            "--refresh-unit-cells-only",
        ], env)
        run([
            args.python, "scripts/products/promote_polyhedra_snapshot_assets.py",
            "--source-dir", str(raw / "_qa"),
            "--figure-manifest", str(raw_manifest),
            "--refresh-trajectory-polyhedra",
        ], env)
        run([args.python, "scripts/products/compose_polyhedra_reaction_snapshot.py"], env)


if __name__ == "__main__":
    main()