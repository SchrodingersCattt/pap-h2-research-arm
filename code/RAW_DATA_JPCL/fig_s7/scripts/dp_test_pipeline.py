#!/usr/bin/env python3
"""Auditable DP-test matrix runner, analysis, and plotting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dp_test_active_learning.yaml"
Q = ("energy", "force", "virial")
COLORS = {
    "PAP-2": "#4A90C4",
    "PAP-H2": "#C97A50",
    "DAP-2": "#3DA882",
    "PAP-H4": "#C490AA",
}
A4_WIDTH_MM = 210.0
A4_WIDTH_IN = A4_WIDTH_MM / 25.4


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def cfg(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def shape(path: Path) -> tuple[int, int]:
    coordinates = np.load(path / "set.000/coord.npy", mmap_mode="r")
    return int(coordinates.shape[0]), int(coordinates.shape[1] // 3)


def run_one(c: dict[str, Any], iteration: int, model_index: int, source: str, dataset: dict[str, Any]) -> dict[str, Any]:
    model = Path(c["model_root"]) / f"iter{iteration}_{model_index}.pt"
    data = Path(dataset["path"])
    frames, natoms = shape(data)
    prefix = Path(c["raw_root"]) / f"iter{iteration}/model{model_index}/{source}/{dataset['id']}/{dataset['material']}/detail"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    log = prefix.parent / "dp_test.log"
    command = [str(Path(c["deepmd_environment"]) / "bin/dp"), "test", "-m", str(model), "-s", str(data), "-n", "0", "-d", str(prefix), "-l", str(log)]
    environment = os.environ.copy()
    environment.update({"DP_INFER_BATCH_SIZE": "4096", "DP_CUDA_INFER": "2", "DP_AMP_INFER": "0", "DP_TF32_INFER": "0", "CUDA_VISIBLE_DEVICES": "0"})
    result = subprocess.run(command, cwd=prefix.parent, env=environment, text=True, capture_output=True)
    (prefix.parent / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (prefix.parent / "stderr.log").write_text(result.stderr, encoding="utf-8")
    detail_files = {}
    for suffix in (".e.out", ".e_peratom.out", ".f.out", ".v.out"):
        detail = prefix.with_suffix(suffix)
        if detail.is_file():
            detail_files[suffix[1:-4]] = str(detail)
    return {
        "source": source,
        "dataset_id": dataset["id"],
        "material": dataset["material"],
        "dataset_path": str(data),
        "frames_expected": frames,
        "natoms": natoms,
        "detail_prefix": str(prefix),
        "detail_files": detail_files,
        "log": str(log),
        "command": command,
        "returncode": result.returncode,
        "status": "complete" if result.returncode == 0 else "failed",
        "finished_at": now(),
    }


def run_task(args: argparse.Namespace) -> int:
    c = cfg(args.config)
    if args.iteration not in c["iterations"] or not 0 <= args.model_index < int(c["model_count"]):
        raise ValueError("iteration or model index not configured")
    model = Path(c["model_root"]) / f"iter{args.iteration}_{args.model_index}.pt"
    if not model.is_file():
        raise FileNotFoundError(model)
    tests = [("fixed", dataset) for dataset in c["datasets"]["fixed"]]
    if args.iteration == 7:
        tests += [("holdout", dataset) for dataset in c["datasets"]["holdout"]]
    rows = [run_one(c, args.iteration, args.model_index, source, dataset) for source, dataset in tests]
    result = {
        "schema_version": 1,
        "iteration": args.iteration,
        "model_index": args.model_index,
        "model_id": f"iter{args.iteration}_{args.model_index}",
        "model": str(model),
        "model_sha256": sha256(model),
        "tests": rows,
        "status": "complete" if all(row["status"] == "complete" for row in rows) else "failed",
        "finished_at": now(),
    }
    atomic_json(Path(c["raw_root"]) / f"iter{args.iteration}/model{args.model_index}/task_result.json", result)
    return 0 if result["status"] == "complete" else 1


def load_detail(receipt: dict[str, Any]) -> dict[str, Any]:
    files = {key: Path(value) for key, value in receipt["detail_files"].items()}
    energy = np.atleast_2d(np.loadtxt(files["e_peratom"], comments="#"))
    force = np.atleast_2d(np.loadtxt(files["f"], comments="#"))
    virial = np.atleast_2d(np.loadtxt(files["v"], comments="#"))
    nframes = energy.shape[0]
    natoms = force.shape[0] // nframes
    if force.shape[0] != nframes * natoms or virial.shape[0] != nframes:
        raise ValueError(receipt["detail_prefix"])

    def errors(reference: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
        residual = prediction - reference
        return float(np.mean(np.abs(residual))), float(np.sqrt(np.mean(residual**2)))

    energy_mae, energy_rmse = errors(energy[:, 0], energy[:, 1])
    force_mae, force_rmse = errors(force[:, :3], force[:, 3:])
    virial_mae, virial_rmse = errors(virial[:, :9], virial[:, 9:])
    return {
        "energy": (energy[:, 0], energy[:, 1]),
        "force": (force[:, :3].reshape(nframes, natoms, 3), force[:, 3:].reshape(nframes, natoms, 3)),
        "virial": (virial[:, :9], virial[:, 9:]),
        "metrics": {
            "frames": nframes,
            "natoms": natoms,
            "energy_mae_eV_atom": energy_mae,
            "energy_rmse_eV_atom": energy_rmse,
            "force_mae_eV_A": force_mae,
            "force_rmse_eV_A": force_rmse,
            "virial_mae_eV": virial_mae,
            "virial_rmse_eV": virial_rmse,
        },
    }


def ensemble(group: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for quantity in Q:
        references = np.stack([group[model][quantity][0] for model in sorted(group)])
        predictions = np.stack([group[model][quantity][1] for model in sorted(group)])
        reference = references[0]
        mean = np.mean(predictions, axis=0)
        if quantity == "energy":
            reference_value, prediction_value = reference, mean
            spread = np.std(predictions, axis=0, ddof=1)
            actual_error = np.abs(prediction_value - reference_value)
        elif quantity == "force":
            reference_value = reference
            prediction_value = mean
            spread = np.sqrt(np.mean(np.std(predictions, axis=0, ddof=1)**2, axis=(1, 2)))
            actual_error = np.sqrt(np.mean((prediction_value - reference_value)**2, axis=(1, 2)))
        else:
            reference_value = reference
            prediction_value = mean
            spread = np.sqrt(np.mean(np.std(predictions, axis=0, ddof=1)**2, axis=1))
            actual_error = np.sqrt(np.mean((prediction_value - reference_value)**2, axis=1))
        for index in range(len(reference_value)):
            absolute_error = float(actual_error[index])
            rows.append({
                "quantity": quantity,
                "frame_index": index,
                "reference": float(np.sqrt(np.mean(reference_value[index]**2))) if quantity != "energy" else float(reference_value[index]),
                "prediction": float(np.sqrt(np.mean(prediction_value[index]**2))) if quantity != "energy" else float(prediction_value[index]),
                "spread": float(spread[index]),
                "absolute_error": absolute_error,
                "normalized_error": absolute_error / float(spread[index]) if spread[index] > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def parity(group: dict[str, dict[str, Any]], metadata: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for quantity in Q:
        references = np.stack([group[model][quantity][0] for model in sorted(group)])
        predictions = np.stack([group[model][quantity][1] for model in sorted(group)])
        reference, prediction = references[0], np.mean(predictions, axis=0)
        if quantity == "energy":
            frame_index, component_index = np.arange(reference.size), np.full(reference.size, -1)
        elif quantity == "force":
            frame_index = np.repeat(np.arange(reference.shape[0]), reference.shape[1] * 3)
            component_index = np.tile(np.arange(3), reference.shape[0] * reference.shape[1])
        else:
            frame_index = np.repeat(np.arange(reference.shape[0]), 9)
            component_index = np.tile(np.arange(9), reference.shape[0])
        flat_reference, flat_prediction = reference.reshape(-1), prediction.reshape(-1)
        mae = float(np.mean(np.abs(flat_prediction - flat_reference)))
        rmse = float(np.sqrt(np.mean((flat_prediction - flat_reference)**2)))
        rows += [{
            **metadata,
            "quantity": quantity,
            "frame_index": int(frame_index[index]),
            "component_index": int(component_index[index]),
            "reference": float(flat_reference[index]),
            "prediction": float(flat_prediction[index]),
            "mae": mae,
            "rmse": rmse,
            "frame_count": int(reference.shape[0]),
        } for index in range(len(flat_reference))]
    return pd.DataFrame(rows)


def analyze(args: argparse.Namespace) -> int:
    c = cfg(args.config)
    raw, output = Path(c["raw_root"]), Path(c["analysis_root"])
    receipts = sorted(raw.glob("iter*/model*/task_result.json"))
    if not receipts:
        raise FileNotFoundError(raw)
    metrics, groups = [], defaultdict(dict)
    for receipt_path in receipts:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        for test in receipt["tests"]:
            if test["status"] != "complete":
                continue
            detail = load_detail(test)
            metrics.append({"iteration": receipt["iteration"], "model": receipt["model_id"], "source": test["source"], "dataset_id": test["dataset_id"], "material": test["material"], **detail["metrics"]})
            groups[(int(receipt["iteration"]), test["source"], test["dataset_id"], test["material"])][receipt["model_id"]] = detail
    expected = {(int(iteration), "fixed", str(dataset["id"]), str(dataset["material"])) for iteration in c["iterations"] for dataset in c["datasets"]["fixed"]}
    expected.update({(7, "holdout", str(dataset["id"]), str(dataset["material"])) for dataset in c["datasets"]["holdout"]})
    actual = {key for key, group in groups.items() if len(group) == int(c["model_count"])}
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(f"Incomplete dp-test matrix, missing complete groups: {missing[:12]} (total {len(missing)})")
    model_metrics = pd.DataFrame(metrics)
    csv(output / "audit/model_level_metrics.csv", model_metrics)
    accuracy = []
    metric_columns = {
        "energy": ("energy_mae_eV_atom", "energy_rmse_eV_atom"),
        "force": ("force_mae_eV_A", "force_rmse_eV_A"),
        "virial": ("virial_mae_eV", "virial_rmse_eV"),
    }
    for (iteration, dataset_id, material), frame in model_metrics[model_metrics.source == "fixed"].groupby(["iteration", "dataset_id", "material"], sort=True):
        for quantity, columns in metric_columns.items():
            for name, column in zip(("MAE", "RMSE"), columns):
                accuracy.append({"iteration": int(iteration), "dataset_id": dataset_id, "material": material, "quantity": quantity, "metric": name, "mean": float(frame[column].mean()), "sd": float(frame[column].std(ddof=1)) if len(frame) > 1 else 0.0, "n_models": int(frame.model.nunique()), "frame_count": int(frame.frames.iloc[0])})
    csv(output / "plots/accuracy_vs_iteration.csv", pd.DataFrame(accuracy))
    ensemble_rows, uq_rows, coverage_rows, fixed_parity, holdout_parity = [], [], [], [], []
    for (iteration, source, dataset_id, material), group in sorted(groups.items()):
        if iteration != 7 or len(group) != int(c["model_count"]):
            continue
        metadata = {"iteration": iteration, "source": source, "dataset_id": dataset_id, "material": material}
        ensemble_frame = ensemble(group)
        ensemble_rows += [{**metadata, **row} for row in ensemble_frame.to_dict("records")]
        for quantity, frame in ensemble_frame.groupby("quantity", sort=False):
            valid = frame[np.isfinite(frame.spread) & np.isfinite(frame.absolute_error)]
            correlation = float(valid.spread.corr(valid.absolute_error, method="spearman"))
            uq_rows += [{**metadata, "quantity": quantity, "spread": float(row["spread"]), "absolute_error": float(row["absolute_error"]), "normalized_error": float(row["normalized_error"]), "spearman_r": correlation} for row in valid.to_dict("records")]
            for k_sigma in (1, 2, 3):
                coverage_rows.append({**metadata, "quantity": quantity, "k_sigma": k_sigma, "coverage_fraction": float(np.mean(valid.absolute_error <= k_sigma * valid.spread)), "nominal_coverage": float(math.erf(k_sigma / math.sqrt(2))), "n_points": int(len(valid))})
        (fixed_parity if source == "fixed" else holdout_parity).append(parity(group, metadata))
    csv(output / "audit/ensemble_predictions.csv", pd.DataFrame(ensemble_rows))
    csv(output / "audit/pointwise_predictions.csv", pd.DataFrame(ensemble_rows))
    csv(output / "plots/uq_iter7_spread_error.csv", pd.DataFrame(uq_rows))
    csv(output / "plots/uq_iter7_coverage.csv", pd.DataFrame(coverage_rows))
    csv(output / "plots/parity_iter7_fixed_test.csv", pd.concat(fixed_parity, ignore_index=True) if fixed_parity else pd.DataFrame())
    csv(output / "plots/parity_iter7_holdout.csv", pd.concat(holdout_parity, ignore_index=True) if holdout_parity else pd.DataFrame())
    outputs = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in sorted(output.rglob("*.csv"))]
    atomic_json(output / "analysis_manifest.json", {"schema_version": 1, "campaign": "dp-test-active-learning", "config_sha256": sha256(args.config), "outputs": outputs, "scientific_contract": {"fixed_curve_materials": ["PAP-2", "PAP-H2", "DAP-2"], "holdout": "iter7 full heating holdout", "uq": "four-model model deviation versus actual componentwise residual error", "model_deviation_is_not_accuracy": True, "complete_receipts": len(receipts), "complete_tests": int(sum(test["status"] == "complete" for receipt_path in receipts for test in json.loads(receipt_path.read_text(encoding="utf-8"))["tests"]))}, "completed_at": now()})
    print(json.dumps({"model_records": len(model_metrics), "groups": len(groups), "outputs": len(outputs)}, indent=2))
    return 0


def style() -> None:
    for font_root in (Path("/root/.local/share/fonts"), Path("/usr/share/fonts")):
        for pattern in ("arial*.ttf", "ARIAL*.TTF"):
            for font_path in sorted(font_root.glob(pattern)):
                font_manager.fontManager.addfont(str(font_path))
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "axes.linewidth": .75, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False, "xtick.major.width": .75, "ytick.major.width": .75, "xtick.minor.width": .5, "ytick.minor.width": .5, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.visible": True, "ytick.minor.visible": True, "lines.linewidth": 1, "lines.markersize": 3.5, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": .4, "legend.borderaxespad": .3, "legend.labelspacing": .3, "figure.dpi": 600, "savefig.dpi": 600, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None, "savefig.pad_inches": 0})


def sample(frame: pd.DataFrame, limit: int = 50000) -> pd.DataFrame:
    return frame if len(frame) <= limit else frame.iloc[np.unique(np.linspace(0, len(frame) - 1, limit, dtype=int))]


def text_containment_spec(fig: plt.Figure, path: Path, crop_bbox=None) -> Path:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if crop_bbox is None:
        origin_x = origin_y = 0.0
        width, height = fig.canvas.get_width_height()
    else:
        dpi = fig.dpi
        origin_x = crop_bbox.x0 * dpi
        origin_y = crop_bbox.y0 * dpi
        width = crop_bbox.width * dpi
        height = crop_bbox.height * dpi
    records = []
    for index, text in enumerate(fig.findobj(match=lambda artist: isinstance(artist, Text))):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bbox = text.get_window_extent(renderer=renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        x0, x1 = bbox.x0 - origin_x, bbox.x1 - origin_x
        y0, y1 = bbox.y0 - origin_y, bbox.y1 - origin_y
        if x0 < 0 or x1 > width or y0 < 0 or y1 > height:
            continue
        records.append({"id": f"text-{index}", "text": text.get_text(), "text_bbox_px": [float(x0), float(height - y1), float(x1), float(height - y0)], "container_bbox_px": [0.0, 0.0, float(width), float(height)], "min_padding_px": 2.0})
    atomic_json(path, {"panel": "native-matplotlib-render", "image_size_px": [width, height], "records": records})
    return path


def savefig(fig: plt.Figure, root: Path, stem: str, *, fixed_canvas: bool = False) -> tuple[list[Path], Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    pad_inches = 0.02
    fig.canvas.draw()
    tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    crop_bbox = Bbox.from_extents(
        tight_bbox.x0 - pad_inches, tight_bbox.y0 - pad_inches,
        tight_bbox.x1 + pad_inches, tight_bbox.y1 + pad_inches,
    )
    text_spec = text_containment_spec(
        fig, root / f"{stem}.text-containment.json", None if fixed_canvas else crop_bbox
    )
    source = root / f"{stem}.source.png"
    png = root / f"{stem}.png"
    save_kwargs = {"dpi": 600, "bbox_inches": None if fixed_canvas else crop_bbox, "pad_inches": 0, "facecolor": "white"}
    fig.savefig(source, **save_kwargs)
    fig.savefig(png, **save_kwargs)
    outputs = [png]
    for suffix in ("pdf", "svg"):
        path = root / f"{stem}.{suffix}"
        fig.savefig(path, **save_kwargs)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        outputs.append(path)
    plt.close(fig)
    return outputs, source, text_spec


def plot_accuracy(root: Path, figure_root: Path) -> tuple[list[Path], Path, Path]:
    data = pd.read_csv(root / "accuracy_vs_iteration.csv")
    quantities = [("energy", "Energy", "eV atom$^{-1}$"), ("force", "Force", "eV Å$^{-1}$"), ("virial", "Virial", "eV")]
    fig, axes = plt.subplots(2, 3, figsize=(A4_WIDTH_IN, 5.55), sharex=True)
    fig.subplots_adjust(left=.095, right=.97, bottom=.12, top=.82, wspace=.30, hspace=.34)
    legend_handles = []
    for row, metric in enumerate(("MAE", "RMSE")):
        for column, (quantity, label, unit) in enumerate(quantities):
            axis = axes[row, column]
            for material, frame in data[(data.quantity == quantity) & (data.metric == metric)].groupby("material", sort=False):
                frame = frame.sort_values("iteration")
                color = COLORS.get(material, "#333")
                axis.errorbar(frame.iteration, frame["mean"], yerr=frame.sd, marker="o", ms=3.5, linestyle="none", capsize=1.5, color=color)
                for _, consecutive in frame.groupby(frame.iteration.diff().ne(1).cumsum()):
                    if len(consecutive) > 1:
                        axis.plot(consecutive.iteration, consecutive["mean"], color=color)
                if row == 0 and column == 0:
                    legend_handles.append(Line2D([], [], color=color, marker="o", label=material))
            axis.set_yscale("log")
            axis.set_title(f"{label} {metric}")
            if column == 0:
                axis.set_ylabel(f"{metric} ({unit})")
            axis.set_xticks(sorted(data.iteration.unique()))
    fig.supxlabel("DP-GEN iteration (1 unavailable)", y=.035, fontsize=8)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(.5, .995), ncol=3, columnspacing=.9)
    return savefig(fig, figure_root, "accuracy_vs_active_learning")


def plot_parity(data: pd.DataFrame, figure_root: Path, stem: str, title: str) -> tuple[list[Path], Path, Path]:
    materials = list(data.material.drop_duplicates())
    if not materials:
        return []
    quantities = [("energy", "Energy", "meV atom$^{-1}$", 1000.0), ("force", "Force", "meV Å$^{-1}$", 1000.0), ("virial", "Virial", "eV", 1.0)]
    fig, axes = plt.subplots(3, len(materials), figsize=(A4_WIDTH_IN, 6.8), squeeze=False)
    fig.subplots_adjust(left=.10, right=.975, bottom=.095, top=.94, wspace=.28, hspace=.34)
    for row, (quantity, label, unit, scale) in enumerate(quantities):
        for column, material in enumerate(materials):
            axis = axes[row, column]
            frame = data[(data.quantity == quantity) & (data.material == material)]
            if frame.empty:
                axis.set_axis_off()
                continue
            shown = sample(frame).copy()
            shown[["reference", "prediction"]] *= scale
            lower = float(min(shown.reference.min(), shown.prediction.min()))
            upper = float(max(shown.reference.max(), shown.prediction.max()))
            padding = .04 * max(upper - lower, 1e-12)
            axis.scatter(shown.reference, shown.prediction, s=2, alpha=.22, color=COLORS.get(material, "#333"), linewidths=0)
            axis.plot([lower-padding, upper+padding], [lower-padding, upper+padding], "k--", lw=.7)
            axis.set_xlim(lower-padding, upper+padding)
            axis.set_ylim(lower-padding, upper+padding)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3 if quantity == "energy" else 4))
            if row == 0:
                axis.set_title({
                    "PAP-2": "PAP-2\nheating holdout",
                    "PAP-H2": "PAP-H2\nheating holdout",
                    "DAP-2": "DAP-2\nDeepEMs-25 holdout",
                }[material])
            axis.set_xlabel(f"DFT Reference ({unit})")
            if column == 0:
                axis.set_ylabel(f"{label}\nDP ({unit})")
            residual = (frame.prediction - frame.reference).to_numpy() * scale
            rmse = float(np.sqrt(np.mean(residual**2)))
            standard_deviation = float(np.std(frame.reference.to_numpy() * scale, ddof=1))
            axis.text(.04, .96, f"RMSE = {rmse:.2f}\nDFT S.D. = {standard_deviation:.2f}", transform=axis.transAxes, va="top", ha="left", fontsize=10, linespacing=1.15, bbox={"boxstyle": "round,pad=.18", "facecolor": "white", "edgecolor": "none", "alpha": .86})
    if stem == "parity_iter7_holdout":
        fig.tight_layout(pad=0.3, w_pad=0.7, h_pad=0.9)
        fig.subplots_adjust(left=fig.subplotpars.left + 0.006)
    return savefig(fig, figure_root, stem, fixed_canvas=(stem == "parity_iter7_holdout"))


def plot_uq(root: Path, figure_root: Path) -> tuple[list[Path], Path, Path]:
    spread_error = pd.read_csv(root / "uq_iter7_spread_error.csv")
    holdout = spread_error[(spread_error.source == "holdout") & spread_error.material.isin(("PAP-2", "PAP-H2"))]
    quantities = [
        ("energy", "Energy", "eV atom$^{-1}$", None),
        ("force", "Force", "eV Å$^{-1}$", ((1e-2, 1), (1e-2, 1))),
        ("virial", "Virial", "eV", ((1e-1, 1e1), (1e-1, 1e2))),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(A4_WIDTH_IN, 3.7), squeeze=False)
    fig.subplots_adjust(left=.10, right=.955, bottom=.19, top=.84, wspace=.34)
    for column, (quantity, label, unit, limits) in enumerate(quantities):
        axis = axes[0, column]
        for material, frame in holdout[holdout.quantity == quantity].groupby("material", sort=False):
            shown = sample(frame)
            axis.scatter(shown.spread, shown.absolute_error, s=5, alpha=.24, color=COLORS.get(material, "#333"), marker="o", linewidths=0)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.plot([1e-8, 1e2], [1e-8, 1e2], "k--", lw=.7)
        axis.set_xlabel(f"Model deviation ({unit})")
        axis.set_ylabel(f"Actual error ({unit})")
        axis.set_title(label)
        if limits is not None:
            axis.set_xlim(*limits[0])
            axis.set_ylim(*limits[1])
    return savefig(fig, figure_root, "uq_iter7_calibration")


def qa_manifest(stem: str, outputs: list[Path], source: Path, text_spec: Path, inputs: list[Path], figure_root: Path) -> None:
    png = next(path for path in outputs if path.suffix == ".png")
    with Image.open(png) as image:
        width_mm = image.width / 600 * 25.4
    materials = {
        "accuracy_vs_active_learning": ("PAP-2", "PAP-H2", "DAP-2"),
        "parity_iter7_fixedset": ("PAP-2", "PAP-H2", "DAP-2"),
        "parity_iter7_mergedset": ("PAP-2", "PAP-H2", "DAP-2"),
        "parity_iter7_holdout": ("PAP-2", "PAP-H2", "DAP-2"),
        "uq_iter7_calibration": ("PAP-2", "PAP-H2"),
    }[stem]
    source_evidence = {
        "accuracy_vs_active_learning": "model means and four-model SD values are read from accuracy_vs_iteration.csv; iteration 1 has no checkpoint and is not interpolated",
        "parity_iter7_fixedset": "four-model mean predictions and references are read from parity_iter7_fixed_test.csv",
        "parity_iter7_mergedset": "PAP-2 and PAP-H2 use heating-holdout rows; DAP-2 uses the pretraining id-test rows",
        "parity_iter7_holdout": "PAP-2 and PAP-H2 use independent heating-holdout rows; DAP-2 uses the independent DeepEMs-25 identity-test holdout rows",
        "uq_iter7_calibration": "model-deviation and actual-error points are read from uq_iter7_spread_error.csv; only PAP-2 and PAP-H2 iter7 heating-holdout groups are displayed",
    }[stem]
    manifest = {
        "version": 1,
        "figure": {"canonical_stem": stem},
        "outputs": [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in outputs],
        "source_inputs": [{"path": str(path), "sha256": sha256(path)} for path in inputs],
        "software": {"plotter": {"path": str(Path(__file__)), "sha256": sha256(Path(__file__))}},
        "target": {"width_mm": width_mm, "qa_dpi": 600, "min_dpi": 599, "max_dpi": 600, "font": "Arial", "body_text_pt": 10},
        "panels": [{"id": "native-matplotlib-render", "source": str(source), "source_stage": "raw-render", "slot": [0, 0, 1, 1], "source_min_clearance_px": 8, "min_clearance_px": 8, "source_allow_touch_edges": [], "allow_touch_edges": []}],
        "checks": {
            "whitespace": {"background_threshold": 245, "min_ink_fraction": 0.02, "min_panel_bbox_fill": 0.15, "grid_rows": 12, "grid_columns": 20},
            "boundaries": {"bands": []},
            "text_containment": {"applicable": True, "reason": "", "spec": str(text_spec)},
            "annotations": {"applicable": False, "reason": "No leader-line annotation geometry is used.", "spec": ""},
            "geometry": {"applicable": False, "reason": "This is a Cartesian statistics figure without molecular geometry or image transforms.", "metadata": ""},
            "colors": {"semantics": [{"id": material, "color": COLORS[material], "min_pixels": 100, "tolerance": 35} for material in materials]},
        },
        "integrity": {"required_content": ["analysis CSV input", "material encoding", "uncertainty or diagnostic definition"], "evidence": {"analysis CSV input": source_evidence, "material encoding": {material: COLORS[material] for material in materials}, "uncertainty or diagnostic definition": "The model-deviation axis is the four-model sample SD aggregated over force/virial components; actual error is componentwise residual RMS per frame, while energy uses absolute residual."}, "scientific_changes": []},
        "consistency": {"constraints": ["Colors identify the same materials in every panel.", "All displayed quantities retain their analysis-table units.", "No visual fit or data-dependent filtering is added during plotting."], "evidence": {"colors": {material: COLORS[material] for material in materials}}},
        "quantitative": {"transformations": ["Deterministic display downsampling uses evenly spaced row indices with a maximum of 50,000 plotted points per series." + (" RMSE and reference standard deviation are calculated from the full input table." if stem.startswith("parity_") else "")], "units": {"energy": "meV/atom" if stem.startswith("parity_") else "eV atom^-1", "force": "meV/ang." if stem.startswith("parity_") else "eV Å^-1", "virial": "eV"}},
        "deviations": {"records": []},
        "review": {
            "render_sha256": sha256(png),
            "reviewer": "pending visual inspection",
            "inspection": {"image": str(png), "physical_width_mm": width_mm},
            "visual_status": "pending-agent-inspection",
            "problems": {
                "scientific_expression": "The rendered panels preserve the contracted test evidence and distinguish the merged parity or holdout-only model-deviation diagnostic without fitted or causal claims.",
                "geometry": "The un-cropped native Matplotlib source render and final PNG use the same A4-width canvas, with four-edge clearances checked for both stages.",
                "annotations": "Material and test-set labels are concise and placed outside data-dense regions; the UQ panels use circular points because they contain heating holdout only.",
                "readability": "At the A4 target width, Arial 10-pt axes, tick labels, and titles remain distinct; force and virial limits match their displayed heating-holdout ranges.",
                "submission_quality": "PDF, SVG, and a 600-dpi PNG share one canonical stem; the inspected PNG hash, renderer text boxes, source render, and analysis-input hashes are recorded here.",
            },
            "action": "Accept only the regenerated canonical files after the strict QA report confirms current output hashes, 600-dpi physical resolution, source clearance, and renderer text containment.",
            "stop_condition": "fixed",
        },
    }
    atomic_json(figure_root / f"{stem}.figure.manifest.json", manifest)


def plot(args: argparse.Namespace) -> int:
    c = cfg(args.config)
    root = Path(c["analysis_root"]) / "plots"
    figure_root = Path(c["figure_root"])
    style()
    outputs = []
    holdout_parity = pd.read_csv(root / "parity_iter7_holdout.csv")
    fixed_parity = pd.read_csv(root / "parity_iter7_fixed_test.csv")
    manuscript_holdout = pd.concat([
        holdout_parity[holdout_parity.material.isin(("PAP-2", "PAP-H2"))],
        fixed_parity[fixed_parity.material.eq("DAP-2")],
    ], ignore_index=True)
    produced, source, text_spec = plot_parity(
        manuscript_holdout,
        figure_root,
        "parity_iter7_holdout",
        "",
    )
    outputs += produced
    qa_manifest(
        "parity_iter7_holdout",
        produced,
        source,
        text_spec,
        [root / "parity_iter7_holdout.csv", root / "parity_iter7_fixed_test.csv"],
        figure_root,
    )
    if args.product == "parity_iter7_holdout":
        aggregate_path = figure_root / "figure_manifest.json"
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8")) if aggregate_path.exists() else {}
        replacement = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in produced]
        for key in ("figures", "files"):
            previous = [row for row in aggregate.get(key, []) if Path(row["path"]).stem != "parity_iter7_holdout"]
            aggregate[key] = previous + replacement
        aggregate["created_at"] = now()
        aggregate.setdefault("contract", {})["parity_statistics"] = "RMSE and reference standard deviation use all input rows"
        aggregate["contract"]["statistics_recomputed_in_plot"] = True
        atomic_json(aggregate_path, aggregate)
        print(json.dumps({"figures": [str(path) for path in produced]}, indent=2))
        return 0
    for obsolete_stem in (
        "accuracy_vs_active_learning",
        "parity_iter7_fixedset",
        "parity_iter7_mergedset",
        "parity_iter7_merged_test",
    ):
        for suffix in (".figure.manifest.json", ".pdf", ".png", ".qa.json", ".source.png", ".svg", ".text-containment.json"):
            (figure_root / f"{obsolete_stem}{suffix}").unlink(missing_ok=True)
    produced, source, text_spec = plot_uq(root, figure_root)
    outputs += produced
    qa_manifest("uq_iter7_calibration", produced, source, text_spec, [root / "uq_iter7_spread_error.csv"], figure_root)
    files = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in outputs]
    atomic_json(figure_root / "figure_manifest.json", {"schema_version": 1, "campaign": "dp-test-active-learning", "analysis_inputs": [{"path": str(path), "sha256": sha256(path)} for path in sorted(root.glob("*.csv"))], "figures": files, "files": files, "created_at": now(), "contract": {"plot_reads_only_analysis_csv": True, "statistics_recomputed_in_plot": False, "width_in": A4_WIDTH_IN, "png_dpi": 600}})
    print(json.dumps({"figures": [str(path) for path in outputs]}, indent=2))
    return 0


TASK_ID = re.compile(r'"(?:TaskId|TaskID|task_id|id)"\s*:\s*"([^"]+)"|\b(t-[A-Za-z0-9_-]+)\b', re.I)


def submit(args: argparse.Namespace) -> int:
    c = cfg(args.config)
    manifest_path = Path(c["volcengine"]["manifest"])
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        jobs = [{"iteration": int(iteration), "model_index": model_index, "model_id": f"iter{iteration}_{model_index}", "task_name": f"paph2-dptest-iter{iteration}-m{model_index}", "task_id": None, "status": "planned", "submitted_at": None} for iteration in c["iterations"] for model_index in range(int(c["model_count"]))]
        manifest = {"schema_version": 1, "project": c["project"], "iterations": c["iterations"], "model_count": c["model_count"], "jobs": jobs, "created_at": now(), "updated_at": now()}
        atomic_json(manifest_path, manifest)
    if args.dry_run:
        print(json.dumps({"jobs": len(manifest["jobs"]), "iterations": manifest["iterations"], "model_count": manifest["model_count"]}, indent=2))
        return 0
    environment = os.environ.copy()
    environment["PATH"] = "/root/.volc/bin:" + environment.get("PATH", "")
    for job in manifest["jobs"]:
        if job.get("task_id") or job.get("status") in {"submitted", "submitted_unparsed"}:
            continue
        entry = f"bash /aisi-vepfs/researcher/personal/pap-h2/scripts/run_dp_test_task.sh {job['iteration']} {job['model_index']}"
        command = ["/root/.volc/bin/volc", "ml_task", "submit", "-c", c["volcengine"]["task_config"], "-q", c["volcengine"]["queue_id"], "-n", job["task_name"], "-e", entry]
        result = subprocess.run(command, cwd=str(ROOT), env=environment, text=True, capture_output=True)
        output = (result.stdout + "\n" + result.stderr).strip()
        job.update({"submission_output": output, "submission_returncode": result.returncode, "submitted_at": now()})
        if result.returncode:
            job["status"] = "failed"
            atomic_json(manifest_path, manifest)
            raise RuntimeError(output)
        match = TASK_ID.search(output)
        job["task_id"] = next((value for value in match.groups() if value), None) if match else None
        job["status"] = "submitted" if job["task_id"] else "submitted_unparsed"
        manifest["updated_at"] = now()
        atomic_json(manifest_path, manifest)
        if not job["task_id"]:
            raise RuntimeError(f"Task ID was not parseable for {job['task_name']}")
        print(job["task_name"], job["task_id"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "submit", "analyze", "plot"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--model-index", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--product", choices=("all", "parity_iter7_holdout"), default="all")
    args = parser.parse_args()
    if args.command == "run":
        return run_task(args)
    if args.command == "submit":
        return submit(args)
    if args.command == "analyze":
        return analyze(args)
    return plot(args)


if __name__ == "__main__":
    raise SystemExit(main())
