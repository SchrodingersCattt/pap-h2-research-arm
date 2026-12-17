#!/usr/bin/env python3
"""Draw PAP-H2 Figure S11 directly from the converted instrument exports."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, input_records, sha256_file
from products.plot_product_evidence_split import IR_BANDS, MD_STYLES, MS_ORDER, annotation_geometry, canvas_text_geometry

SPECTRA = ("191.683", "301.683", "321.683", "351.683", "371.683", "381.683", "391.683", "401.683", "421.683")
HIGHLIGHT = "371.683"
COLOR = "#0D5579"


def load_table(manifest_path, manifest, key):
    record = manifest["outputs"][key]
    path = manifest_path.parent / record["file"]
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"{path} differs from the conversion manifest")
    data = pd.read_csv(path)
    if len(data) != record["rows"]:
        raise ValueError(f"{path} has an unexpected number of rows")
    return data, path


def draw_ms(ax, data):
    for offset, (mz, species, display) in enumerate(MS_ORDER):
        current = data[f"ion_current_mz{mz}_A"].to_numpy()
        delta = current - np.median(current[:100])
        scale = np.max(np.abs(delta))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"No usable MS signal for m/z {mz}")
        color = MD_STYLES[species][0] if species else "#555555"
        ax.plot(data.temperature_C, offset + 0.73 * delta / scale, color=color, lw=0.85)
        ax.text(46, offset + (0.34 if mz == 36 else 0.12), rf"$m/z$ {mz}  {display}", ha="left", va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2})
    ax.set(xlim=(25, 505), ylim=(-0.35, 7.95), xticks=[100, 200, 300, 400, 500], yticks=[],
           xlabel="Temperature / °C", ylabel="MS signal (normalized, offset)")


def draw_ftir(ax, frame):
    x = frame["wavenumber_cm-1"].to_numpy()
    offsets = np.arange(len(SPECTRA)) * 3.5
    offsets[4:] += 1.5
    offsets[5:] += 1.5
    for key, offset in zip(SPECTRA, offsets, strict=True):
        original = frame[key].to_numpy()
        signal = original - np.median(original[-100:]) + offset
        ax.plot(x, signal, color=COLOR if key == HIGHLIGHT else "#696969",
                lw=0.9 if key == HIGHLIGHT else 0.65)
        if key == HIGHLIGHT:
            highlight = signal
    ax.set(xlim=(4000, 400), ylim=(-3.1, 33.5), xticks=[4000, 3000, 2000, 1000, 400],
           xlabel=r"Wavenumber / cm$^{-1}$", ylabel="Transmittance (offset)",
           yticks=offsets, yticklabels=[f"{float(t):.1f} °C" for t in SPECTRA])
    ax.tick_params(axis="y", which="minor", left=False)
    ax.get_yticklabels()[SPECTRA.index(HIGHLIGHT)].set_fontweight("bold")
    offsets_pt = ((0, -13), (-7, -13), (0, -16), (-15, -13))
    for band, label_offset in zip(IR_BANDS[:3] + IR_BANDS[-1:], offsets_pt, strict=True):
        lo, hi = band["target_window_cm1"]
        candidates = np.flatnonzero((x >= lo) & (x <= hi))
        index = candidates[np.argmin(highlight[candidates])]
        ax.annotate(band["label"], (x[index], highlight[index]),
                    xytext=label_offset, textcoords="offset points",
                    ha="center", va="center",
                    arrowprops={"arrowstyle": "-", "color": COLOR, "lw": 0.55,
                                "shrinkA": 1, "shrinkB": 1.6})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.analysis_manifest.read_text(encoding="utf-8"))
    if source["schema"] != "pap-h2.evolved-gas-instrument-data/v1":
        raise ValueError("Unexpected evolved-gas data schema")
    ms, ms_path = load_table(args.analysis_manifest, source, "run1_thermal_ms")
    ftir, ftir_path = load_table(args.analysis_manifest, source, "run1_ftir")

    apply_a4_style()
    plt.rcParams["savefig.bbox"] = None
    figure, axes = plt.subplots(1, 2, figsize=(A4_WIDTH_IN, 5.2), dpi=150)
    axes[0].set_position([0.0423, 0.088, 0.4017, 0.819])
    axes[1].set_position([0.566, 0.088, 0.414, 0.819])
    figure.text(0.0423, 0.985, "(a) MS", va="top")
    figure.text(0.566, 0.985, "(b) FTIR", va="top")
    draw_ms(axes[0], ms)
    draw_ftir(axes[1], ftir)
    geometry = canvas_text_geometry(figure, list(axes))
    annotation = annotation_geometry(figure, axes[1])
    if geometry["min_text_canvas_padding_150dpi_px"] < 0.5 or geometry["text_sizes_pt"] != [10.0]:
        raise ValueError(f"Unexpected text geometry: {geometry}")
    if annotation["failures"]:
        raise ValueError(f"IR label geometry: {annotation['failures']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / f"evolved_gas.{ext}" for ext in ("png", "pdf", "svg")]
    for output in outputs:
        figure.savefig(output, dpi=600.05 if output.suffix == ".png" else None, facecolor="white")
        if output.suffix == ".svg":
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
    records = geometry.pop("text_records")
    qa = args.output_dir / "_qa"
    qa.mkdir(exist_ok=True)
    png_sha256 = sha256_file(outputs[0])
    atomic_write_json(qa / "text_containment.json", {"panel": "figure", "records": records})
    atomic_write_json(qa / "annotation-review.json", {
        "image": "../evolved_gas.png", "image_sha256": png_sha256,
        "review": "The four labels point to measured-band minima on the 371.7 °C trace.",
        "renderer_checks": annotation,
    })
    manifest = {
        "version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure": {"canonical_stem": "evolved_gas"},
        "target": {"width_mm": 210, "height_mm": 132.08, "qa_dpi": 600,
                   "min_dpi": 600, "max_dpi": 601, "min_text_pt": 10, "font": "Arial"},
        "panels": [
            {"id": name, "source": "evolved_gas.png", "source_stage": "raw-render",
             "slot": slot, "source_min_clearance_px": 8, "min_clearance_px": 8,
             "source_allow_touch_edges": [], "allow_touch_edges": []}
            for name, slot in (("a", [0.0, 0.0, 0.466, 1.0]), ("b", [0.466, 0.0, 1.0, 1.0]))
        ],
        "checks": {
            "whitespace": {"background_threshold": 245, "min_ink_fraction": 0.005,
                           "min_panel_bbox_fill": 0.06},
            "boundaries": {"bands": [{"id": "column-gap", "max_ink_pixels": 0,
                                     "rect": [0.458, 0.04, 0.471, 0.94]}]},
            "text_containment": {"applicable": True, "spec": "_qa/text_containment.json"},
            "annotations": {"applicable": True, "spec": "_qa/annotation-review.json"},
            "geometry": {"applicable": False, "reason": "Native matplotlib axes without resampling."},
            "colors": {"semantics": []},
        },
        "integrity": {"required_content": ["Instrument arrays"],
                      "evidence": {"Instrument arrays": "Hashed run 1 MS and FTIR tables."},
                      "scientific_changes": []},
        "consistency": {
            "constraints": ["The panels use the run 1 export and its corresponding FTIR workbook."],
            "evidence": {"source": "Hashed conversion manifest"},
        },
        "quantitative": {
            "transformations": ["Per-channel MS normalization and display offsets.",
                                "Common-scale FTIR with high-wavenumber reference offsets."],
            "units": {"MS x": "°C", "MS signal source": "A", "FTIR x": "cm^-1", "FTIR signal source": "%T"},
        },
        "deviations": {"records": []},
        "schema": "pap-h2.figure-manifest/v1",
        "canonical_stem": "evolved_gas",
        "inputs": input_records([args.analysis_manifest, ms_path, ftir_path, Path(__file__)]),
        "outputs": [{"path": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in outputs],
        "contract": {"width_mm": 210, "font": "Arial", "font_pt": 10, "png_dpi": 600,
                     "MS": "Subtract the first 100-point median, scale by each channel's maximum absolute deviation, and offset.",
                     "FTIR": "Subtract the median at the high-wavenumber end and vertically offset each spectrum on one common scale.",
                     "spectra_C": [float(key) for key in SPECTRA], "highlight_C": float(HIGHLIGHT)},
        "claim_boundary": "Nominal gas assignments; the highlighted FTIR features are approximate band positions.",
        "qa": {"renderer_geometry": geometry, "annotation_geometry": annotation},
    }
    for filename in ("figure_manifest.json", "figure.manifest.json"):
        atomic_write_json(args.output_dir / filename, manifest)


if __name__ == "__main__":
    main()
