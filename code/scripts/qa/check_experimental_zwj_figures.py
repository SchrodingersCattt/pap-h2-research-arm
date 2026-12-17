#!/usr/bin/env python3
"""Check the scientific and delivery invariants of the ZWJ figures."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
MATERIALS = {"DAP-2", "PAP-2", "PAP-H2"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for product in ("dta", "pxrd"):
        output_dir = ROOT / "figures" / "experimental_zwj" / product
        manifest = json.loads((output_dir / "figure.manifest.json").read_text(encoding="utf-8"))
        assert manifest["target"]["width_mm"] == 210.0
        assert manifest["target"]["base_text_pt"] == 10
        assert manifest["target"]["font"] == "Arial"
        for item in manifest["outputs"]:
            path = output_dir / item["path"]
            assert path.is_file() and path.stat().st_size > 0
            assert sha256(path) == item["sha256"]
        with Image.open(output_dir / f"{product}.png") as image:
            assert image.size == (4960, 1700)
            assert abs(image.info["dpi"][0] - 600) < 0.2
        assert (output_dir / f"{product}.pdf").read_bytes().startswith(b"%PDF")
        assert "Arial" in (output_dir / f"{product}.svg").read_text(encoding="utf-8")

    dta_path = ROOT / "data" / "experimental_zwj" / "thermal_analysis" / "dta_curves.csv"
    with dta_path.open(newline="", encoding="utf-8") as handle:
        dta = [row for row in csv.DictReader(handle) if row["heating_rate_K_min-1"] == "10"]
    assert len(dta) == 7092
    assert {row["material"] for row in dta} == MATERIALS

    pxrd_dir = ROOT / "data" / "experimental_zwj" / "pxrd"
    analysis = json.loads((pxrd_dir / "analysis_manifest.json").read_text(encoding="utf-8"))
    assert analysis["radiation"]["Kalpha1"] == {"wavelength_A": 1.540593, "relative_weight": 1.0}
    assert analysis["radiation"]["Kalpha2"] == {"wavelength_A": 1.544414, "relative_weight": 0.5}
    assert analysis["radiation"]["Kbeta"]["included"] is False
    assert analysis["broadening"]["fwhm_deg_2theta"] == 0.10
    with (pxrd_dir / "simulated_patterns.csv").open(newline="", encoding="utf-8") as handle:
        patterns = list(csv.DictReader(handle))
    assert len(patterns) == 13_503
    for material in MATERIALS:
        rows = [row for row in patterns if row["material"] == material]
        assert len(rows) == 4501
        assert abs(max(float(row["intensity_normalized"]) for row in rows) - 1.0) < 1e-12
    source = (ROOT / "scripts" / "plot_experimental_zwj.py").read_text(encoding="utf-8")
    assert ".set_title(" not in source
    assert "set_yticks([])" in source
    print("PASS: ZWJ DTA/PXRD scientific, format, font, dimensions, DPI, and hash checks")


if __name__ == "__main__":
    main()
