"""Render the isotope plot fixture with an unmistakable synthetic watermark."""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

from matplotlib.figure import Figure


def main() -> None:
    if len(sys.argv) < 2:
        raise ValueError("explicit plotter and arguments are required")
    plotter = Path(sys.argv[1]).resolve()
    arguments = sys.argv[2:]
    if "--data-dir" not in arguments or "--output-dir" not in arguments:
        raise ValueError("explicit data and output directories are required")
    data = Path(arguments[arguments.index("--data-dir") + 1]).resolve()
    output = Path(arguments[arguments.index("--output-dir") + 1]).resolve()
    source = json.loads((data / "analysis_manifest.json").read_text(encoding="utf-8"))
    if source.get("data_origin") != "synthetic_test_fixture":
        raise ValueError("synthetic plot runner refuses inputs without an explicit synthetic label")
    original_savefig = Figure.savefig

    def marked_savefig(figure: Figure, *args, **kwargs):
        label = figure.text(
            0.5, 0.52, "SYNTHETIC TEST DATA", transform=figure.transFigure,
            ha="center", va="center", rotation=18, fontsize=24, fontweight="bold",
            color="#d000d0", alpha=0.85, zorder=1000,
        )
        try:
            return original_savefig(figure, *args, **kwargs)
        finally:
            label.remove()

    Figure.savefig = marked_savefig
    sys.path.insert(0, str(plotter.parent))
    sys.argv = [str(plotter), *arguments]
    runpy.run_path(str(plotter), run_name="__main__")

    receipt_path = output / "figure_manifest.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["data_origin"] = "synthetic_test_fixture"
    receipt["claim_boundary"] = (
        "Synthetic test fixture with fabricated rates; not observed simulation data "
        "and not an experimental KIE or elementary barrier."
    )
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    figure_dir = output / "isotope-comparison"
    figure_manifest_path = figure_dir / "figure.manifest.json"
    figure_manifest = json.loads(figure_manifest_path.read_text(encoding="utf-8"))
    figure_manifest["data_origin"] = "synthetic_test_fixture"
    figure_manifest_path.write_text(json.dumps(figure_manifest, indent=2) + "\n", encoding="utf-8")
    contract = figure_dir / "figure_contract.md"
    contract.write_text(
        "# SYNTHETIC TEST FIXTURE — NOT SIMULATION DATA\n\n"
        + contract.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (figure_dir / "SYNTHETIC_ONLY.txt").write_text(
        "Synthetic fabricated plotting test data. This figure is not a simulation result or an experimental KIE.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
