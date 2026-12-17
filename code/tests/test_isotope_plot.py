"""The isotope plot uses only precomputed CSV data and preserves provenance."""
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_plot_runner_refuses_unmarked_inputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "analysis_manifest.json").write_text(json.dumps({"model": "ft_iter7"}) + "\n", encoding="utf-8")
    output = tmp_path / "figures"
    result = subprocess.run([
        sys.executable, str(ROOT / "tests/_synthetic_isotope_plot_runner.py"),
        str(ROOT / "scripts/plot_heating.py"), "--data-dir", str(data),
        "--output-dir", str(output), "--items", "isotope-comparison"
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "explicit synthetic label" in result.stderr
    assert not output.exists()


def test_coincident_isotope_means_remain_distinguishable():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from plot_heating import draw_isotope_rate_axis

        rates = pd.DataFrame([
            {"isotope": sample, "x_1000_over_T_K": 0.5, "fit_log_rate": 25.0,
             "log_rate": 25.0, "log_rate_sem": 0.1}
            for sample in ("H", "D")
        ])
        figure, axis = plt.subplots()
        draw_isotope_rate_axis(axis, rates)
        markers = {line.get_marker(): line for line in axis.lines if line.get_marker() in {"o", "s"}}
        assert set(markers) == {"o", "s"}
        assert list(markers["o"].get_xdata()) == list(markers["s"].get_xdata())
        assert markers["s"].get_markerfacecolor() == "none"
        assert markers["s"].get_markersize() > markers["o"].get_markersize()
        assert markers["s"].get_zorder() > markers["o"].get_zorder()
        for container in axis.containers:
            assert all(bar.get_zorder() < markers["o"].get_zorder() for bar in container.lines[2])
    finally:
        plt.close("all")
        sys.path.remove(str(ROOT / "scripts"))


def test_isotope_plot_exports_all_formats_and_manifest(tmp_path):
    data, out = tmp_path / "data", tmp_path / "figures"
    (data / "plots").mkdir(parents=True)
    rows = []
    for isotope, offset in (("H", 0.0), ("D", -0.2)):
        for temp in (1666, 1818, 2000, 2222, 2500):
            x = 1000 / temp
            rows.append({"isotope": isotope, "temperature_K": temp, "x_1000_over_T_K": x,
                         "log_rate": 30 - 9 * x + offset, "log_rate_sem": 0.03,
                         "fit_log_rate": 30 - 9 * x + offset})
    pd.DataFrame(rows).to_csv(data / "plots/isotope_arrhenius_rates.csv", index=False)
    pd.DataFrame([{"temperature_K": t, "h_over_d": 1.2, "bootstrap_2p5": 1.1,
                   "bootstrap_97p5": 1.3} for t in (1666, 1818, 2000, 2222, 2500)]).to_csv(
        data / "plots/isotope_kie_by_temperature.csv", index=False)
    (data / "analysis_manifest.json").write_text(json.dumps({
        "model": "ft_iter7", "variant": "test", "data_origin": "synthetic_test_fixture"
    }) + "\n", encoding="utf-8")
    command = [sys.executable, str(ROOT / "tests/_synthetic_isotope_plot_runner.py"),
               str(ROOT / "scripts/plot_heating.py"), "--data-dir", str(data),
               "--output-dir", str(out), "--items", "isotope-comparison"]
    subprocess.run(command, check=True)
    for suffix in ("png", "pdf", "svg"):
        assert (out / f"isotope-comparison/isotope-comparison.{suffix}").stat().st_size > 0
    receipt = json.loads((out / "figure_manifest.json").read_text(encoding="utf-8"))
    assert len(receipt["input_files"]) == 2 and len(receipt["files"]) == 3
    assert len(receipt["isotope_raw_panel_sources"]) == 2
    assert receipt["data_origin"] == "synthetic_test_fixture"
    assert "not observed simulation data" in receipt["claim_boundary"]
    image = np.asarray(Image.open(out / "isotope-comparison/isotope-comparison.png").convert("RGB"))
    magenta = (image[:, :, 0] > 150) & (image[:, :, 2] > 150) & (image[:, :, 1] < 100)
    assert int(magenta.sum()) > 100, "synthetic output must be visibly watermarked"
    assert "SYNTHETIC" in (out / "isotope-comparison/SYNTHETIC_ONLY.txt").read_text(encoding="utf-8").upper()
    bounds = json.loads((out / "isotope-comparison/_qa/text_containment.json").read_text(encoding="utf-8"))
    assert bounds["records"]
    for item in bounds["records"]:
        x0, y0, x1, y1 = item["text_bbox_px"]
        _, _, width, height = item["container_bbox_px"]
        assert x0 >= 2 and y0 >= 2 and x1 <= width - 2 and y1 <= height - 2
    assert "not an experimental KIE" in receipt["claim_boundary"]
    assert receipt["isotope_parameters"]["png_dpi"] == 600
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as duplicate:
        duplicate.communicate(timeout=60)
        assert duplicate.returncode != 0
