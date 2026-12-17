#!/usr/bin/env python3
"""Promote the 15 raw snapshot panels into a tracked semantic asset set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib.heating_colors import polyhedron_palette


ROWS = (
    ("DAP-2", "DAP_2", 124, 1920),
    ("PAP-2", "PAP_2", 43, 660),
    ("PAP-H2", "PAP_H2", 40, 1010),
)
ROLES = ("unit-cell", "initial", "event", "closeup", "support")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def asset_name(slug: str, role: str, event_frame: int, support_frame: int) -> str:
    return {
        "unit-cell": f"{slug}.unit-cell.png",
        "initial": f"{slug}.initial-frame-00000.png",
        "event": f"{slug}.event-frame-{event_frame:05d}.png",
        "closeup": f"{slug}.reaction-closeup-{event_frame:05d}.png",
        "support": f"{slug}.support-frame-{support_frame:05d}.png",
    }[role]


def crop_unit_cell_source(path: Path) -> Image.Image:
    """Apply the snapshot renderer's audited unit-cell content crop."""
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)
    ys, xs = np.nonzero(np.any(pixels < 248, axis=2))
    if not len(xs):
        raise ValueError(f"unit-cell source contains no visible content: {path}")
    pad = 24
    return image.crop(
        (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(image.width, int(xs.max()) + pad + 1),
            min(image.height, int(ys.max()) + pad + 1),
        )
    )


def refresh_unit_cells(asset_dir: Path) -> None:
    manifest = asset_dir / "snapshot-assets.manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    records = {record["id"]: record for record in payload["assets"]}
    sources = []
    expected_palette = polyhedron_palette()
    for material, slug, event_frame, support_frame in ROWS:
        source = ROOT / f"figures/structures/_qa/{material}/combined.png"
        receipt_path = source.with_name("combined.receipt.json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("polyhedron_palette") != expected_palette:
            raise ValueError(f"stale unit-cell palette receipt: {receipt_path}")
        target = asset_dir / asset_name(slug, "unit-cell", event_frame, support_frame)
        cropped = crop_unit_cell_source(source)
        cropped.save(target, format="PNG")
        record = records[f"{material}/unit-cell"]
        record.update({
            "bytes": target.stat().st_size,
            "sha256": sha256(target),
            "width_px": cropped.width,
            "height_px": cropped.height,
            "mode": cropped.mode,
        })
        row = next(item for item in payload["rows"] if item["material"] == material)
        row["unit_cell_axes"] = [
            [label, receipt["axis_projection"][label]["screen_x"], receipt["axis_projection"][label]["screen_y"]]
            for label in "abc"
        ]
        sources.append({
            "material": material,
            "image": {"path": os.path.relpath(source, ROOT), "sha256": sha256(source)},
            "receipt": {"path": os.path.relpath(receipt_path, ROOT), "sha256": sha256(receipt_path)},
        })
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    payload["polyhedron_palette"] = expected_palette
    payload["unit_cell_sources"] = sources
    atomic_json(manifest, payload)
    print(manifest)


def refresh_support_panels(source_dir: Path, figure_manifest: Path, asset_dir: Path) -> None:
    """Refresh only the three late support panels and their audited metadata."""
    manifest = asset_dir / "snapshot-assets.manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    source_manifest = json.loads(figure_manifest.read_text(encoding="utf-8"))
    selections = {item["material"]: item for item in source_manifest["selections"]}
    records = {record["id"]: record for record in payload["assets"]}
    for row_index, (material, slug, event_frame, support_frame) in enumerate(ROWS):
        selection = selections[material]
        source = source_dir / f"snapshot_{row_index}_4.source.png"
        target = asset_dir / asset_name(slug, "support", event_frame, support_frame)
        shutil.copy2(source, target)
        with Image.open(target) as image:
            width, height = image.size
            mode = image.mode
        record = records[f"{material}/support"]
        record.update({
            "path": target.name,
            "bytes": target.stat().st_size,
            "sha256": sha256(target),
            "width_px": width,
            "height_px": height,
            "mode": mode,
            "frame": support_frame,
            "time_ps": selection["support_details"]["support_display_time_ps"],
            "camera": selection["support_camera"],
        })
        row = next(item for item in payload["rows"] if item["material"] == material)
        row["support_frame"] = support_frame
        row["support_time_ps"] = selection["support_details"]["support_display_time_ps"]
        row["scientific_metadata"]["support"] = selection["support_details"]
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    renderer = ROOT / "scripts/products/render_polyhedra_reaction_snapshots.py"
    payload["support_panel_refresh"] = {
        "renderer": os.path.relpath(renderer, ROOT),
        "renderer_sha256": sha256(renderer),
        "render_receipt_sha256": sha256(figure_manifest),
    }
    atomic_json(manifest, payload)
    print(manifest)


def refresh_trajectory_polyhedra(source_dir: Path, figure_manifest: Path, asset_dir: Path) -> None:
    """Refresh initial, event, and matched-retention panels from one render."""
    manifest = asset_dir / "snapshot-assets.manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    source_manifest = json.loads(figure_manifest.read_text(encoding="utf-8"))
    selections = {item["material"]: item for item in source_manifest["selections"]}
    expected_palette = polyhedron_palette()
    if source_manifest.get("polyhedron_palette") != expected_palette:
        raise ValueError("trajectory render palette does not match the current canonical palette")
    records = {record["id"]: record for record in payload["assets"]}
    role_columns = {"initial": 1, "event": 2, "support": 4}
    for row_index, (material, slug, event_frame, support_frame) in enumerate(ROWS):
        selection = selections[material]
        row = next(item for item in payload["rows"] if item["material"] == material)
        for role, column_index in role_columns.items():
            source = source_dir / f"snapshot_{row_index}_{column_index}.source.png"
            target = asset_dir / asset_name(slug, role, event_frame, support_frame)
            shutil.copy2(source, target)
            with Image.open(target) as image:
                width, height = image.size
                mode = image.mode
            frame = 0 if role == "initial" else event_frame if role == "event" else support_frame
            time_ps = 0.0 if role == "initial" else selection["time_ps"] if role == "event" else selection["support_details"]["support_display_time_ps"]
            record = records[f"{material}/{role}"]
            record.update({
                "path": target.name,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
                "width_px": width,
                "height_px": height,
                "mode": mode,
                "frame": frame,
                "time_ps": time_ps,
                "camera": selection[f"{role}_camera"],
            })
        row["support_frame"] = support_frame
        row["support_time_ps"] = selection["support_details"]["support_display_time_ps"]
        row["scientific_metadata"]["event"] = selection["event_details"]
        row["scientific_metadata"]["support"] = selection["support_details"]
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    payload["polyhedron_palette"] = expected_palette
    renderer = ROOT / "scripts/products/render_polyhedra_reaction_snapshots.py"
    payload["trajectory_polyhedra_refresh"] = {
        "renderer": os.path.relpath(renderer, ROOT),
        "renderer_sha256": sha256(renderer),
        "render_receipt_sha256": sha256(figure_manifest),
    }
    atomic_json(manifest, payload)
    print(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/_qa",
        help="One-time raw-panel source directory.",
    )
    parser.add_argument(
        "--figure-manifest",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/snapshot.figure.manifest.json",
    )
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/assets",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--refresh-unit-cells-only",
        action="store_true",
        help="Refresh only the three unit-cell assets from their audited combined renders.",
    )
    parser.add_argument(
        "--refresh-support-only",
        action="store_true",
        help="Refresh only the three late support panels from a new raw snapshot render.",
    )
    parser.add_argument(
        "--refresh-trajectory-polyhedra",
        action="store_true",
        help="Refresh initial, event, and matched-retention panels from one raw render.",
    )
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    asset_dir = args.asset_dir.resolve()
    asset_dir.mkdir(parents=True, exist_ok=True)
    if args.refresh_unit_cells_only:
        refresh_unit_cells(asset_dir)
        return
    if args.refresh_support_only:
        refresh_support_panels(source_dir, args.figure_manifest.resolve(), asset_dir)
        return
    if args.refresh_trajectory_polyhedra:
        refresh_trajectory_polyhedra(source_dir, args.figure_manifest.resolve(), asset_dir)
        return
    figure_manifest = json.loads(args.figure_manifest.read_text(encoding="utf-8"))
    if "selections" not in figure_manifest:
        existing_manifest = asset_dir / "snapshot-assets.manifest.json"
        if existing_manifest.is_file():
            payload = json.loads(existing_manifest.read_text(encoding="utf-8"))
            for record in payload.get("assets", []):
                path = asset_dir / record["path"]
                if not path.is_file() or path.stat().st_size != int(record["bytes"]) or sha256(path) != record["sha256"]:
                    raise ValueError(f"existing tracked asset is invalid: {path}")
            print(existing_manifest)
            return
        raise ValueError("source figure manifest lacks selections and no valid asset manifest exists")
    selections = {item["material"]: item for item in figure_manifest["selections"]}
    if set(selections) != {row[0] for row in ROWS}:
        raise ValueError("figure manifest does not contain the canonical three snapshot rows")

    assets = []
    row_records = []
    for row_index, (material, slug, event_frame, support_frame) in enumerate(ROWS):
        selection = selections[material]
        if int(selection["frame"]) != event_frame:
            raise ValueError(f"{material}: unexpected event frame")
        if int(selection["support_details"]["support_display_frame"]) != support_frame:
            raise ValueError(f"{material}: unexpected support frame")
        receipt_path = ROOT / f"figures/structures/_qa/{material}/combined.receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        unit_axes = [
            [label, receipt["axis_projection"][label]["screen_x"], receipt["axis_projection"][label]["screen_y"]]
            for label in "abc"
        ]
        row_assets = {}
        for column_index, role in enumerate(ROLES):
            source = source_dir / f"snapshot_{row_index}_{column_index}.source.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            target = asset_dir / asset_name(slug, role, event_frame, support_frame)
            if target.exists() and not args.overwrite and sha256(target) != sha256(source):
                raise FileExistsError(f"asset differs; pass --overwrite: {target}")
            if not target.exists() or args.overwrite:
                shutil.copy2(source, target)
            with Image.open(target) as image:
                width, height = image.size
                mode = image.mode
            record = {
                "id": f"{material}/{role}",
                "material": material,
                "role": role,
                "path": target.name,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
                "width_px": width,
                "height_px": height,
                "mode": mode,
            }
            if role == "initial":
                record.update({"frame": 0, "time_ps": 0.0, "camera": selection["initial_camera"]})
            elif role == "event":
                record.update({"frame": event_frame, "time_ps": selection["time_ps"], "camera": selection["event_camera"]})
            elif role == "closeup":
                record.update({"frame": event_frame, "time_ps": selection["time_ps"], "camera": selection["closeup_camera"]})
            elif role == "support":
                record.update({
                    "frame": support_frame,
                    "time_ps": selection["support_details"]["support_display_time_ps"],
                    "camera": selection["support_camera"],
                })
            assets.append(record)
            row_assets[role] = record["id"]
        row_records.append({
            "material": material,
            "case_id": selection["case_id"],
            "site": selection["site"],
            "event_frame": event_frame,
            "event_time_ps": selection["time_ps"],
            "support_frame": support_frame,
            "support_time_ps": selection["support_details"]["support_display_time_ps"],
            "target_screen_fraction": selection["target_screen_fraction"],
            "unit_cell_axes": unit_axes,
            "assets": row_assets,
            "scientific_metadata": {
                "event": selection["event_details"],
                "closeup": selection["closeup_details"],
                "support": selection["support_details"],
            },
        })

    payload = {
        "schema": "pap-h2.snapshot-assets/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "asset_root": ".",
        "pane_size_px": [2400, 1530],
        "rows": row_records,
        "assets": assets,
        "source_figure_manifest": {
            "path": os.path.relpath(args.figure_manifest.resolve(), ROOT),
            "sha256": sha256(args.figure_manifest),
        },
        "contract": {
            "asset_count": 15,
            "roles": list(ROLES),
            "assets_are_unannotated": True,
            "composition_annotations": "labels, axes, circles, guides, arrows, legend and time labels are added only by compose-only",
        },
    }
    manifest = asset_dir / "snapshot-assets.manifest.json"
    atomic_json(manifest, payload)
    print(manifest)


if __name__ == "__main__":
    main()
