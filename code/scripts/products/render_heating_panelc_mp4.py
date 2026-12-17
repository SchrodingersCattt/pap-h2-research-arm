#!/usr/bin/env python3
"""Render a Heating polyhedron animation with a synchronized main-panel-(c) metric pane."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MATTERVIS = ROOT / "algorithm" / "MatterVis"
SCRIPTS = ROOT / "scripts"
for path in (MATTERVIS, SCRIPTS, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import render_heating_polyhedron_mp4 as base  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=tuple(base.B_SYMBOLS))
    parser.add_argument("--temperature", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--validity-ledger", required=True)
    parser.add_argument("--panel-c-mean", required=True)
    parser.add_argument("--panel-c-by-seed", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--frame-range", default="0:10001:1")
    parser.add_argument("--time-scale", choices=("linear", "log"), default="log")
    parser.add_argument("--output-frames", type=int, default=600)
    parser.add_argument("--log-start-ps", type=float, default=0.1)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--panel-width", type=int, default=520)
    parser.add_argument("--framing-margin", type=float, default=1.35)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--atom-scale", type=float, default=0.70)
    parser.add_argument("--bond-radius", type=float, default=0.07)
    parser.add_argument("--bond-skin", type=float, default=0.5)
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def _strictly_increasing_unique(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    kept: list[int] = []
    last = -1
    for value in values.tolist():
        value = int(value)
        if value > last:
            kept.append(value)
            last = value
    return np.asarray(kept, dtype=np.int64)


def select_frame_indices(
    spec: str,
    total: int,
    *,
    source_times_ps: np.ndarray,
    time_scale: str,
    output_frames: int,
    log_start_ps: float,
) -> list[int]:
    values = [int(value) if value else None for value in spec.split(":")]
    if len(values) not in (2, 3):
        raise ValueError("frame range must be START:STOP[:STEP]")
    selected = np.asarray(list(range(*slice(*values).indices(total))), dtype=np.int64)
    if len(selected) < 2:
        raise ValueError("animation requires at least two source frames")
    if time_scale == "linear":
        if output_frames not in (0, len(selected)):
            raise ValueError("--output-frames is only valid for --time-scale log")
        return selected.tolist()
    if output_frames < 3:
        raise ValueError("logarithmic animation requires at least three requested frames")
    if log_start_ps <= 0:
        raise ValueError("--log-start-ps must be positive")
    source_times_ps = np.asarray(source_times_ps, dtype=float)[selected]
    positive = source_times_ps[source_times_ps > 0]
    if len(positive) == 0:
        raise ValueError("logarithmic animation needs positive source times")
    start_ps = max(float(log_start_ps), float(positive[0]))
    end_ps = float(source_times_ps[-1])
    if start_ps >= end_ps:
        raise ValueError("logarithmic start must be below the final source time")
    targets = np.geomspace(start_ps, end_ps, int(output_frames) - 1)
    ordinals = np.searchsorted(source_times_ps, targets, side="left")
    ordinals = np.clip(ordinals, 1, len(selected) - 1)
    left = np.maximum(ordinals - 1, 1)
    right = ordinals
    choose_right = np.abs(source_times_ps[right] - targets) <= np.abs(
        source_times_ps[left] - targets
    )
    ordinals = np.where(choose_right, right, left)
    ordinals = _strictly_increasing_unique(ordinals)
    indices = np.concatenate(([selected[0]], selected[ordinals]))
    indices = _strictly_increasing_unique(indices)
    if len(indices) < 3:
        raise RuntimeError("logarithmic selection collapsed to fewer than three frames")
    return indices.tolist()


class PanelCPlot:
    """Static main-panel-(c) curves plus a trajectory-seed marker."""

    CSHM_COLOR = "#C97A50"
    COUNT_COLOR = "#555555"
    GRID_COLOR = "#D7D7D7"

    def __init__(
        self,
        mean_path: Path,
        seed_path: Path,
        material: str,
        seed: int,
        *,
        width: int,
        height: int,
    ) -> None:
        import matplotlib.pyplot as plt

        mean = pd.read_csv(mean_path)
        by_seed = pd.read_csv(seed_path)
        self.mean_path = mean_path
        self.seed_path = seed_path
        self.material = material
        self.seed = int(seed)
        self.mean = mean[mean["material"].astype(str) == material].copy()
        self.seed_data = by_seed[
            (by_seed["material"].astype(str) == material)
            & (by_seed["seed"].astype(int) == int(seed))
        ].copy()
        if self.mean.empty:
            raise ValueError(f"no panel-c mean rows for {material}")
        if self.seed_data.empty:
            raise ValueError(f"no panel-c seed rows for {material}/{seed}")
        self.mean = self.mean.sort_values("time_ps")
        self.seed_data = self.seed_data.sort_values("time_ps")
        self.width = int(width)
        self.height = int(height)
        dpi = 100
        self.fig = plt.figure(
            figsize=(self.width / dpi, self.height / dpi), dpi=dpi, facecolor="white"
        )
        self.ax = self.fig.add_axes([0.14, 0.13, 0.70, 0.76])
        self.count_ax = self.ax.twinx()
        self.ax.set_xscale("log")
        self.ax.set_xlim(0.1, 100.0)
        self.ax.set_xlabel("t (ps)")
        self.ax.set_ylabel("BX6 excess CShM", color=self.CSHM_COLOR)
        self.count_ax.set_ylabel("BX6 count", color=self.COUNT_COLOR)
        self.count_ax.set_ylim(0.0, 192.0)
        self.count_ax.set_yticks([0, 96, 192])
        cshm = pd.to_numeric(self.mean["bx6_cshm_median_mean"], errors="coerce")
        sem = pd.to_numeric(self.mean["bx6_cshm_median_sem"], errors="coerce").fillna(0.0)
        support = cshm.notna()
        max_cshm = float((cshm[support] + sem[support]).max()) if support.any() else 1.0
        self.ax.set_ylim(0.0, max(1.0, max_cshm * 1.12))
        self.ax.grid(axis="y", color=self.GRID_COLOR, linewidth=0.5, alpha=0.7)
        self.ax.set_title(
            f"panel (c)  {material}  |  {int(seed)}", fontsize=9, weight="bold", pad=8
        )
        self.ax.plot(
            self.mean["time_ps"], cshm, color=self.CSHM_COLOR, linewidth=1.25,
            label="BX6 excess CShM",
        )
        self.ax.fill_between(
            self.mean["time_ps"].to_numpy(float),
            (cshm - sem).to_numpy(float),
            (cshm + sem).to_numpy(float),
            where=support.to_numpy(bool), color=self.CSHM_COLOR, alpha=0.14, linewidth=0,
        )
        self.count_ax.plot(
            self.mean["time_ps"], self.mean["bx6_count_mean"],
            color=self.COUNT_COLOR, linestyle=":", linewidth=1.0, label="BX6 count",
        )
        threshold = self.mean[self.mean["bx6_count_mean"] < 19.2]
        self.threshold_ps = float(threshold["time_ps"].iloc[0]) if not threshold.empty else None
        if self.threshold_ps is not None:
            self.ax.axvline(
                self.threshold_ps, color="#888888", linestyle="--", linewidth=0.8, alpha=0.9
            )
            self.ax.text(
                self.threshold_ps, 0.97, "10% support", transform=self.ax.get_xaxis_transform(),
                rotation=90, ha="right", va="top", fontsize=7, color="#666666",
            )
        self.ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.4, borderaxespad=0.2)
        self.fig.canvas.draw()
        self.background = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        self.ax_transform = self.ax.transData
        self.count_transform = self.count_ax.transData
        self.pixel_height = self.background.shape[0]

    def _seed_row(self, time_ps: float) -> pd.Series:
        rows = self.seed_data[self.seed_data["time_ps"] <= float(time_ps)]
        if rows.empty:
            return self.seed_data.iloc[0]
        return rows.iloc[-1]

    def compose(self, base_rgb: np.ndarray, time_ps: float) -> tuple[np.ndarray, dict]:
        row = self._seed_row(time_ps)
        shown_time = max(float(time_ps), 0.1)
        x_px = float(self.ax_transform.transform((shown_time, 0.0))[0])
        out_panel = Image.fromarray(self.background.copy(), mode="RGB")
        draw = ImageDraw.Draw(out_panel)
        draw.line([(int(round(x_px)), 0), (int(round(x_px)), self.height)], fill="#222222", width=2)
        count_value = float(row["bx6_count"]) if pd.notna(row["bx6_count"]) else float("nan")
        cshm_value = float(row["bx6_excess_cshm_median"]) if pd.notna(row["bx6_excess_cshm_median"]) else float("nan")
        if np.isfinite(count_value):
            y_px = float(self.count_transform.transform((shown_time, count_value))[1])
            y_draw = int(round(self.pixel_height - y_px))
            draw.ellipse([(int(x_px - 5), y_draw - 5), (int(x_px + 5), y_draw + 5)], fill=self.COUNT_COLOR, outline="white", width=1)
        if np.isfinite(cshm_value):
            y_px = float(self.ax_transform.transform((shown_time, cshm_value))[1])
            y_draw = int(round(self.pixel_height - y_px))
            draw.ellipse([(int(x_px - 5), y_draw - 5), (int(x_px + 5), y_draw + 5)], fill=self.CSHM_COLOR, outline="white", width=1)
        label = f"t={time_ps:.3g} ps  count={count_value:.0f}"
        label += f"  CShM={cshm_value:.2f}" if np.isfinite(cshm_value) else "  CShM=unsupported"
        draw.rectangle([(8, 8), (self.width - 8, 32)], fill="white")
        draw.text((12, 12), label, fill="#111111")
        panel_rgb = np.asarray(out_panel)
        gap = np.full((base_rgb.shape[0], 8, 3), 255, dtype=np.uint8)
        return np.concatenate((base_rgb, gap, panel_rgb), axis=1), {
            "metric_sample_time_ps": float(row["time_ps"]),
            "bx6_count": None if not np.isfinite(count_value) else count_value,
            "bx6_excess_cshm_median": None if not np.isfinite(cshm_value) else cshm_value,
        }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    trajectory = Path(args.trajectory).resolve()
    structures_manifest = Path(args.structures_manifest).resolve()
    ledger_path = Path(args.validity_ledger).resolve()
    output = Path(args.output).resolve()
    receipt = Path(args.receipt).resolve()
    mean_path = Path(args.panel_c_mean).resolve()
    seed_path = Path(args.panel_c_by_seed).resolve()
    for path in (trajectory, structures_manifest, ledger_path, mean_path, seed_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.workers <= 0 or args.width <= 0 or args.height <= 0 or args.panel_width <= 0:
        raise ValueError("render dimensions and workers must be positive")
    manifest = yaml.safe_load(structures_manifest.read_text(encoding="utf-8"))
    item = manifest["materials"][args.material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = base.nptlib.build_fragments(
        args.material, Path(item["supercell_cif"]), Path(item["lammps_data"]), elements
    )
    a_batch = base.nptlib.fragment_batch(a_fragments)
    x_batch = base.nptlib.fragment_batch(x_fragments)
    dump = base.index_lammps_dump(trajectory)
    source_times_ps = np.asarray(
        [float(record.timestep) * args.timestep_fs / 1000.0 for record in dump.records],
        dtype=float,
    )
    indices = select_frame_indices(
        args.frame_range, len(dump.records), source_times_ps=source_times_ps,
        time_scale=args.time_scale, output_frames=args.output_frames, log_start_ps=args.log_start_ps
    )
    first = base.read_lammps_frame(dump, indices[0], sort_by_id=True)
    expected_atoms = int(item["atom_count"])
    if first.natoms != expected_atoms:
        raise ValueError(f"{args.material}: expected {expected_atoms} atoms, got {first.natoms}")
    b_indices = base._b_indices(first, args.material, elements, a_batch)
    camera_indices = tuple(dict.fromkeys((indices[0], indices[len(indices) // 2], indices[-1])))
    camera = base.fit_shared_frame_camera(
        tuple(base.read_lammps_frame(dump, index, sort_by_id=False) for index in camera_indices),
        width=args.width, height=args.height, projection="orthographic", camera_axis=None,
        view_direction=None, camera_position=None, camera_up=None, fit_multiplier=1.8,
        zoom=1.0, framing_margin=args.framing_margin,
    )
    panel = PanelCPlot(mean_path, seed_path, args.material, args.seed, width=args.panel_width, height=args.height)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    partial = receipt.parent / f"{output.stem}.partial.mp4"
    partial.unlink(missing_ok=True)
    total_width = args.width + 8 + args.panel_width
    writer = base._mp4_writer(partial, width=total_width, height=args.height, fps=args.fps)
    with np.load(ledger_path) as source:
        ledger = {name: source[name] for name in source.files}
    canonical_bonds = base._canonical_bond_pairs(a_fragments, x_fragments)
    worker_state = {
        "dump": dump, "camera": camera, "a_batch": a_batch, "x_batch": x_batch,
        "b_indices": b_indices, "bond_pairs": canonical_bonds.pairs,
        "bond_display_cutoff_A": 2.5, "ledger": ledger,
        "width": args.width, "height": args.height,
        "scale": args.scale, "atom_scale": args.atom_scale, "bond_radius": args.bond_radius,
        "bond_skin": args.bond_skin, "workers": args.workers, "timestep_fs": args.timestep_fs,
    }
    tasks = [(ordinal, frame_index) for ordinal, frame_index in enumerate(indices)]
    futures = {}
    next_submit = 0
    previews = []
    metric_rows = []
    start_methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in start_methods else "spawn")
    from concurrent.futures import ProcessPoolExecutor
    try:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context, initializer=base._worker_init,
            initargs=(worker_state,)
        ) as pool:
            for expected in range(len(tasks)):
                while next_submit < len(tasks) and len(futures) < max(2, args.workers * 2):
                    futures[next_submit] = pool.submit(base._render_frame_worker, tasks[next_submit])
                    next_submit += 1
                ordinal, rgb_bytes, frame_counts = futures.pop(expected).result()
                base_rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(args.height, args.width, 3)
                time_ps = float(frame_counts["timestep"]) * args.timestep_fs / 1000.0
                composed, metric = panel.compose(base_rgb, time_ps)
                writer.send(composed)
                metric_rows.append({"ordinal": int(ordinal), "source_frame": int(frame_counts["frame_index"]), "time_ps": time_ps, **metric, **frame_counts})
                if ordinal in {0, len(tasks) // 2, len(tasks) - 1}:
                    qa_dir = receipt.parent / "_qa"
                    qa_dir.mkdir(parents=True, exist_ok=True)
                    preview = qa_dir / f"{args.material.replace('-', '_')}_{ordinal:04d}.png"
                    Image.fromarray(composed).save(preview)
                    previews.append(str(preview))
                if ordinal % 25 == 0:
                    print(f"{args.material}: {ordinal + 1}/{len(tasks)} t={time_ps:.4g} ps metric_count={metric['bx6_count']} metric_cshm={metric['bx6_excess_cshm_median']}", flush=True)
    finally:
        writer.close()
    partial.replace(output)
    selected_times_ps = source_times_ps[np.asarray(indices, dtype=int)].tolist()
    payload = {
        "schema": "pap-h2.heating-polyhedron-animation/v3",
        "material": args.material, "temperature_K": args.temperature, "seed": args.seed,
        "trajectory": str(trajectory), "trajectory_sha256": sha256(trajectory),
        "structures_manifest": str(structures_manifest), "structures_manifest_sha256": sha256(structures_manifest),
        "validity_ledger": str(ledger_path), "validity_ledger_sha256": sha256(ledger_path),
        "bonding": {
            "mode": "fixed_canonical_topology",
            "source": "structures_manifest supercell topology via build_fragments",
            "bond_count": int(len(canonical_bonds.pairs)),
            "display_cutoff_A": 2.5,
            "distance_inference": False,
            "inter_fragment_bonds": False,
            "cross_boundary_display_bonds_omitted": True,
        },
        "panel_c": {
            "mean_table": str(mean_path), "mean_table_sha256": sha256(mean_path),
            "by_seed_table": str(seed_path), "by_seed_table_sha256": sha256(seed_path),
            "definition": "main panel (c) BX6 excess CShM plus BX6 count",
            "mean_sem": "three-seed mean and SEM", "marker_rule": "nearest previous 0.5 ps row; no interpolation",
            "support_threshold_count": 19.2, "support_threshold_time_ps": panel.threshold_ps,
        },
        "output": str(output), "output_sha256": sha256(output), "output_bytes": output.stat().st_size,
        "frame_range": args.frame_range, "time_scale": args.time_scale, "log_start_ps": args.log_start_ps,
        "requested_output_frames": args.output_frames, "selected_frames": indices, "selected_times_ps": selected_times_ps,
        "output_frames": len(indices), "unique_source_frames": len(set(indices)),
        "source_time_step_ps": float(np.median(np.diff(source_times_ps))) if len(source_times_ps) > 1 else None,
        "dump_timestep_fs": args.timestep_fs, "fps": args.fps,
        "width": total_width, "height": args.height, "base_width": args.width, "panel_width": args.panel_width,
        "workers": args.workers, "polyhedron_counts": metric_rows, "previews": previews,
        "elapsed_s": time.perf_counter() - started,
    }
    receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("material", "output", "output_bytes", "output_sha256", "output_frames", "elapsed_s")}, indent=2))


if __name__ == "__main__":
    main()
