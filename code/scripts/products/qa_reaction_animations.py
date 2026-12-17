#!/usr/bin/env python3
"""Blocking visual and scientific QA for corrected reaction animations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib.heating_colors import ATOM_COLORS
from _lib.heating_colors import REACTION_COLORS

EXPECTED_TRACKS = {
    "DAP_2_CN", "PAP_2_CN", "PAP_H2_CN", "DAP_2_NH", "PAP_2_NH",
    "PAP_H2_NH", "DAP_2_CH", "PAP_2_CH", "PAP_H2_CH_C2alpha",
    "PAP_H2_CH_C3alpha",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def color_pixels(image: np.ndarray, color: str, tolerance: float = 45.0) -> int:
    rgb = np.asarray([int(color[index:index+2], 16) for index in (1, 3, 5)])
    return int(np.count_nonzero(np.linalg.norm(image.astype(float) - rgb, axis=2) <= tolerance))


def minimum_color_distance(image: np.ndarray, color: str) -> float:
    rgb = np.asarray([int(color[index:index+2], 16) for index in (1, 3, 5)])
    return float(np.linalg.norm(image.astype(float) - rgb, axis=2).min())


def inspect_preview(path: Path) -> tuple[list[str], dict]:
    image = np.asarray(Image.open(path).convert("RGB"))
    errors = []
    if image.shape[:2] != (1240, 1754):
        errors.append("geometry")
        return errors, {}
    left = image[104:1148, :877]
    right = image[104:1148, 877:]
    left_ink = float(np.mean(np.min(left, axis=2) < 242))
    right_ink = float(np.mean(np.min(right, axis=2) < 242))
    near_black = float(np.mean(np.max(image, axis=2) < 35))
    if not 0.01 <= left_ink <= 0.65:
        errors.append(f"left ink fraction {left_ink:.4f}")
    if not 0.005 <= right_ink <= 0.55:
        errors.append(f"right ink fraction {right_ink:.4f}")
    if near_black > 0.08:
        errors.append(f"near-black fraction {near_black:.4f}")
    canonical = {symbol: color_pixels(image, color) for symbol, color in ATOM_COLORS.items()}
    canonical_minimum_distance = {
        symbol: minimum_color_distance(image, color)
        for symbol, color in ATOM_COLORS.items()
    }
    for symbol in ("C", "N", "O", "Cl"):
        if canonical_minimum_distance[symbol] > 95:
            errors.append(f"missing canonical {symbol} color")
    return errors, {
        "left_ink_fraction": left_ink,
        "right_ink_fraction": right_ink,
        "near_black_fraction": near_black,
        "canonical_color_pixels": canonical,
        "canonical_minimum_rgb_distance": canonical_minimum_distance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--allow-candidate", action="store_true")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    product = json.loads(manifest_path.read_text())
    output = manifest_path.parent
    errors: list[str] = []
    results = {}
    if product.get("schema") != "pap-h2.reaction-animations/v2":
        errors.append("product schema")
    if product.get("visual_acceptance") != "pending":
        errors.append("visual acceptance must remain pending before review")
    tracks = {item["track_id"]: item for item in product.get("tracks", [])}
    if not args.allow_candidate and set(tracks) != EXPECTED_TRACKS:
        errors.append("ten-track set")
    for track_id, item in tracks.items():
        track_errors = []
        manifest = output / item["manifest"]
        if not manifest.is_file() or sha256(manifest) != item["manifest_sha256"]:
            errors.append(f"{track_id}: manifest hash")
            continue
        data = json.loads(manifest.read_text())
        if data.get("schema") != "pap-h2.reaction-animation-track/v2":
            track_errors.append("schema")
        if data.get("bonding", {}).get("mode") != "exact_per_frame_reacnet_graph":
            track_errors.append("bonding mode")
        continuity = data.get("bonding", {}).get("display_only_continuity", {})
        if (
            continuity.get("kind") != "display-only continuity bond"
            or continuity.get("scientific_bond_count_unchanged") is not True
            or continuity.get("max_consecutive_frames") != 3
            or continuity.get("max_distance_A_by_partner") != {"C": 1.45, "N": 1.40, "O": 1.35}
        ):
            track_errors.append("display-only continuity provenance")
        if data.get("colors", {}).get("mode") != "canonical_heating_hex":
            track_errors.append("color mode")
        if data.get("polyhedra", {}).get("mode") != "target_A_and_shared_B_only":
            track_errors.append("polyhedron mode")
        if data.get("full_panel", {}).get("promotion_mode") != "complete_current_components_intersecting_lineage":
            track_errors.append("full-panel component promotion mode")
        acceptor_ids = sorted(
            int(value)
            for value in str(data["track"].get("acceptor_atom_ids_zero_based") or "").split(";")
            if value != ""
        )
        if data.get("local_panel", {}).get("tracked_acceptor_style") != {
            "mode": "uniform_ball_stick",
            "atom_ids_zero_based": acceptor_ids,
            "atom_radius_scale": 1.0,
            "internal_bond_radius_scale": 1.0,
            "bond_source": "exact_per_frame_reacnet_graph",
        }:
            track_errors.append("tracked acceptor ball-stick provenance")
        selected = list(map(int, data.get("selected_frames", [])))
        if len(selected) != len(set(selected)) or selected != sorted(selected):
            track_errors.append("frame schedule")
        if not selected or selected[0] != 0 or selected[-1] != 10000:
            track_errors.append("animation does not span 0-100 ps")
        event = int(data["track"]["transition_frame"])
        if not set(range(event-2, event+3)).issubset(selected):
            track_errors.append("event window")
        frames_path = manifest.parent / data["frames_csv"]["path"]
        if sha256(frames_path) != data["frames_csv"]["sha256"]:
            track_errors.append("frames CSV hash")
        frames = pd.read_csv(frames_path)
        limits = continuity.get("max_distance_A_by_partner", {})
        if len(frames) != len(selected) or len(data.get("scene_metrics", [])) != len(selected):
            track_errors.append("continuity frame metrics")
        else:
            for index, metrics in enumerate(data["scene_metrics"]):
                hints = metrics.get("display_only_continuity", ())
                if (
                    metrics["frame_index"] != selected[index]
                    or frames.iloc[index]["frame_index"] != selected[index]
                    or metrics["partition"]["bond_count"] != metrics["full"]["bond_count"]
                ):
                    track_errors.append("scientific graph metrics")
                    break
                if (
                    len(hints) != frames.iloc[index]["display_only_continuity_count"]
                    or abs(
                        max((hint["distance_A"] for hint in hints), default=0.0)
                        - frames.iloc[index]["display_only_continuity_max_A"]
                    ) > 1e-7
                ):
                    track_errors.append("continuity count")
                    break
                for hint in hints:
                    element = hint["partner_element"]
                    age = hint["frames_since_real_bond"]
                    if (
                        element not in limits
                        or hint["distance_A"] > float(limits[element]) + 1e-7
                        or not 1 <= age <= 3
                        or index < age
                        or selected[index - age] != selected[index] - age
                        or not hint.get("panels")
                        or not set(hint["panels"]).issubset({"full", "local"})
                    ):
                        track_errors.append("invalid display-only continuity bond")
                        break
                if track_errors and track_errors[-1] == "invalid display-only continuity bond":
                    break
        if frames["potassium_bonds"].max() != 0:
            track_errors.append("K covalent bonds")
        if frames["maximum_full_bond_A"].max() > 2.6:
            track_errors.append("long full-cell bond")
        if frames["maximum_local_bond_A"].max() > 2.6:
            track_errors.append("long local bond")
        # Focus occupancy and viewport clearance are enforced while the tracked
        # A-site cation is intact and is the scientific subject: from the start
        # of the trajectory up to just before the audited transition. Within a
        # few frames of the event the reacting bond breaks and the tracked
        # ReacNet component can transiently fragment (a C-N opening intermittently
        # splits the cation before the persistent transition), and after the
        # event it decomposes to a small fragment; a fixed full-trajectory camera
        # cannot keep those small fragments panel-filling. The gate therefore
        # requires that the large majority (>= 90%) of stable pre-event frames
        # are well framed, tolerating transient single-frame fragmentation, and
        # always requires the first frame (guaranteed intact parent) to pass. The
        # event window itself is validated separately by the reaction-contact
        # check, and post-event frames are exempt.
        stable = frames[frames["frame_index"] <= event - 3]
        if stable.empty:
            stable = frames[frames["frame_index"] <= event]
        first_frame = frames[frames["frame_index"] == 0]
        occupancy_ok = (stable["focus_bbox_fraction"] >= 0.025)
        if occupancy_ok.mean() < 0.90 or bool((first_frame["focus_bbox_fraction"] < 0.025).any()):
            track_errors.append("focus too small")
        stable_margins = np.minimum.reduce([
            stable["focus_bbox_x0"].to_numpy(),
            stable["focus_bbox_y0"].to_numpy(),
            877 - stable["focus_bbox_x1"].to_numpy(),
            1044 - stable["focus_bbox_y1"].to_numpy(),
        ])
        first_margin = np.minimum.reduce([
            first_frame["focus_bbox_x0"].to_numpy(),
            first_frame["focus_bbox_y0"].to_numpy(),
            877 - first_frame["focus_bbox_x1"].to_numpy(),
            1044 - first_frame["focus_bbox_y1"].to_numpy(),
        ])
        if (stable_margins >= 20).mean() < 0.90 or bool((first_margin < 20).any()):
            track_errors.append("focus clipping")
        event_rows = frames[frames["frame_index"].between(event-2, event+2)]
        expected_contacts = 1 if data["track"]["channel"] == "CN" else 2
        if len(event_rows) != 5 or (event_rows["reaction_contact_count"] < expected_contacts).any():
            track_errors.append("event contacts")
        previews = [output / entry["path"] for entry in data["outputs"] if entry["path"].endswith(".png")]
        preview_reports = {}
        for preview in previews:
            preview_errors, preview_report = inspect_preview(preview)
            preview_reports[preview.name] = preview_report
            track_errors.extend(f"{preview.name}: {message}" for message in preview_errors)
            ordinal = int(preview.stem.split("_")[-1])
            frame_row = frames[frames["ordinal"] == ordinal]
            if len(frame_row) == 1 and frame_row.iloc[0]["selection_reason"] == "event_window":
                channel = data["track"]["channel"]
                color_key = (
                    "RO-CN" if channel == "CN" else
                    "HT-NH-ClO4" if channel == "NH" else
                    "HT-C2-ClO4" if "C2" in track_id else
                    "HT-C3a-ClO4" if "C3alpha" in track_id else
                    "HT-C3b-ClO4" if "C3beta" in track_id else "HT-CH-ClO4"
                )
                pixels = color_pixels(
                    np.asarray(Image.open(preview).convert("RGB"))[104:1148, 877:],
                    REACTION_COLORS[color_key],
                    tolerance=45,
                )
                preview_report["event_color_pixels"] = pixels
                if pixels < 80:
                    track_errors.append(f"{preview.name}: event annotation not visible")
        for entry in data["outputs"]:
            path = output / entry["path"]
            if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                track_errors.append(f"output hash {entry['path']}")
        results[track_id] = {
            "passed": not track_errors,
            "errors": track_errors,
            "previews": preview_reports,
            "minimum_focus_fraction": float(frames["focus_bbox_fraction"].min()),
            "minimum_stable_focus_fraction": float(stable["focus_bbox_fraction"].min()),
            "minimum_stable_focus_margin_px": float(stable_margins.min()),
            "maximum_bond_A": float(max(frames["maximum_full_bond_A"].max(), frames["maximum_local_bond_A"].max())),
            "maximum_singleton_atom_count": int(frames["full_singleton_atom_count"].max()),
            "maximum_promoted_singleton_atom_count": int(frames["full_promoted_singleton_atom_count"].max()),
            "display_only_continuity_frames": int((frames["display_only_continuity_count"] > 0).sum()),
        }
        errors.extend(f"{track_id}: {message}" for message in track_errors)
    report = {
        "schema": "pap-h2.reaction-animation-qa/v2",
        "passed": not errors,
        "errors": errors,
        "manifest": str(manifest_path),
        "tracks": results,
    }
    report_path = output / "qa_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
