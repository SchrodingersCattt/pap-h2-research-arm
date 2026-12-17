#!/usr/bin/env python3
"""Strict integrity, coverage, geometry, typography and image QA for review plates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np
import networkx as nx
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import LABELS, apply_edits, sha256
from _lib.heating_colors import ATOM_COLORS, SPECIES_COLORS
from _lib.second_decomp_camera import ORTHO_SCALE, camera_metrics, visibility_rank

REQUIRED_WIDTH_MM = 297.0
TEXT_ROLES = {"row_operation", "column_operation", "operation_label", "status", "candidate_id", "inventory", "empty_state"}
OPERATION_SPECIES = {
    "N-H": "N-H−", "C-H": "C-H−", "C-N": "C-N-open", "C-C": "C-C-open",
    "C2-H": "C2-α-H−", "C3a-H": "C3-α-H−", "C3b-H": "C3-β-H−",
    "C2-CN": "C2-CN-open", "C3-CN": "C3-CN-open",
    "C2-CC": "C2-CC-open", "C3-CC": "C3-CC-open",
}


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def style_failures(product):
    """Independent, unit-testable enforcement of the user's visual contract."""
    failures = []
    if abs(product.get("width_mm", 0) - REQUIRED_WIDTH_MM) > .01:
        failures.append("not A4 landscape width")
    if product.get("minimum_font_pt", 0) < 10:
        failures.append("not preferred 10 pt")
    typography = product.get("typography", {})
    if typography.get("global_title", True) or typography.get("global_footer", True):
        failures.append("global title/footer band")
    for item in product.get("text_boxes", []):
        if item.get("font_pt", 0) < 10:
            failures.append("text below 10 pt")
        if item.get("font_weight") != "normal" or "bold" in item.get("font_style", "").lower():
            failures.append("non-regular text weight")
        if item.get("role") not in TEXT_ROLES:
            failures.append("unapproved prose/text role")
        if item.get("color") != "#000000":
            failures.append("noncanonical text color")
        owner = item.get("owner_box")
        box = item.get("box")
        if owner is None or box is None or box[0] < owner[0] or box[1] < owner[1] or box[2] > owner[2] or box[3] > owner[3]:
            failures.append("text outside owned panel")
        if any(overlap(box, image["box"]) for image in product.get("images", [])):
            failures.append("text overlaps structure image")
    if not product.get("boundary_bands"):
        failures.append("missing panel gutters")
    return failures


def expected_texts(data, product):
    candidates = {c["id"]: c for c in data["candidates"]}
    result = []
    if product["stem"].startswith("pages/"):
        for name in product["candidate_ids"]:
            c = candidates[name]
            status = c["status"] + (" *" if c["first_step_accepted_exit_occurrences"] else "")
            result.extend([LABELS[c["first_class"]] + " → " + LABELS[c["second_class"]],
                           f"v{name.split('-')[-1]}  {status}", f"{c['formula']} · {c['component_count']} component(s)"])
    else:
        result = [LABELS[c] for c in data["operation_classes"]] * 2
        for first in data["operation_classes"]:
            for second in data["operation_classes"]:
                variants = [c for c in data["candidates"] if (c["first_class"], c["second_class"]) == (first, second)]
                if not variants:
                    result.append("not applicable")
                    continue
                chosen = max(variants, key=lambda c: (c["first_step_accepted_exit_occurrences"], c["raw_ordered_occurrences"], -int(c["id"].split("-")[-1])))
                status = chosen["status"] + (" *" if chosen["first_step_accepted_exit_occurrences"] else "")
                count = sum(c["status"] == "detected" for c in variants)
                result.extend([status, f"v{chosen['id'].split('-')[-1]} · {count}/{len(variants)}"])
    return Counter(result)


def check_manifest(manifest_path):
    folder = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text())
    catalog_path = Path(manifest["catalog"]["path"])
    catalog = json.loads(catalog_path.read_text())
    failures, checked, previews = [], [], []
    if manifest.get("schema") != "pap-h2.second-decomp-figure/v2":
        failures.append("missing updated figure style schema")
    def verify(record, base):
        path = base / record["path"]
        if not path.is_file() or sha256(path) != record["sha256"]:
            failures.append("hash mismatch: " + str(path))
        elif "bytes" in record and path.stat().st_size != record["bytes"]:
            failures.append("size mismatch: " + str(path))
    verify(manifest["catalog"], ROOT)
    verify(manifest["renderer"], ROOT)
    verify(manifest["camera_source"], ROOT)
    if "camera_selection_source" not in manifest:
        failures.append("missing H-aware camera provenance")
    else:
        verify(manifest["camera_selection_source"], ROOT)
    palette = manifest.get("palette", {})
    if palette.get("atoms") != ATOM_COLORS or palette.get("operations") != {k: SPECIES_COLORS[v] for k, v in OPERATION_SPECIES.items()}:
        failures.append("noncanonical atom/operation palette")
    for source in palette.get("sources", []):
        verify(source, ROOT)
    font_paths = {str(Path(r["path"]).resolve()) for r in manifest.get("fonts", [])}
    for source in manifest.get("fonts", []):
        verify(source, ROOT)
    for source in catalog["inputs"]:
        verify(source, ROOT)
    for data in catalog["materials"].values():
        for source in data["database_receipts"]:
            verify(source["input"], ROOT)
    for source in manifest["mattervis"]["files"]:
        verify(source, Path(manifest["mattervis"]["path"]))
    candidates = {c["id"]: c for data in catalog["materials"].values() for c in data["candidates"]}
    materials = {d["stem"]: d for d in catalog["materials"].values()}
    parents = {}
    camera_checks = []
    for material, data in catalog["materials"].items():
        graph = nx.Graph()
        graph.add_nodes_from((a["index"], {k: v for k, v in a.items() if k != "index"}) for a in data["atoms"])
        graph.add_edges_from(data["bonds"])
        parents[material] = graph
        selection = manifest.get("cameras", {}).get(material)
        if selection is None:
            failures.append("missing material camera: " + material)
            continue
        center = np.mean([graph.nodes[n]["xyz"] for n in sorted(graph)], axis=0)
        if not np.allclose(center, selection["target"]) or selection["ortho_scale"] != ORTHO_SCALE:
            failures.append("camera moved the molecular target/scale: " + material)
        baseline = camera_metrics(graph, selection["baseline"]["profile"], target=center)
        selected = camera_metrics(graph, selection["selected"]["profile"], target=center)
        if (visibility_rank(selected) >= visibility_rank(baseline)
                or selected["hidden_h_count"] or selected["short_h_bond_count"]
                or selected["canvas_clearance_px"] < 20):
            failures.append("H visibility/framing did not improve: " + material)
        if selected != selection["selected"]["metrics"] or baseline != selection["baseline"]["metrics"]:
            failures.append("stale camera visibility metrics: " + material)
        camera_checks.append({"material": material, "rotation_degrees": selection["selected"]["rotation_degrees"],
                              "baseline_minimum_h_projection": baseline["minimum_h_projected_fraction"],
                              "selected_minimum_h_projection": selected["minimum_h_projected_fraction"],
                              "selected_hidden_h_count": selected["hidden_h_count"],
                              "scope": "geometric visibility proxy, not a replacement for visual review"})
    panels = {p["candidate"]: p for p in manifest["panels"]}
    if set(panels) != set(candidates):
        failures.append("not every candidate has a rendered structure")
    for name, panel in panels.items():
        verify(panel["image"], folder)
        with Image.open(folder / panel["image"]["path"]) as image:
            source_pixels = np.asarray(image.convert("RGB"))
            source_y, source_x = np.where(np.any(source_pixels < 245, axis=2))
            if not len(source_x) or min(source_x.min(), source_y.min(), image.width - 1 - source_x.max(), image.height - 1 - source_y.max()) < 8:
                failures.append("raw source-panel clipping: " + name)
        c = candidates[name]
        selection = manifest.get("cameras", {}).get(c["material"])
        if selection:
            camera = panel.get("camera", {})
            direction = np.asarray(selection["selected"]["profile"]["view_direction"])
            center = np.asarray(selection["target"])
            position = center + 10 * direction / np.linalg.norm(direction)
            if (camera.get("projection") != "orthographic" or camera.get("ortho_scale") != ORTHO_SCALE
                    or not np.allclose(camera.get("position", [0, 0, 0]), position)
                    or not np.allclose(camera.get("target", [0, 0, 0]), center)
                    or not np.allclose(camera.get("up", [0, 0, 0]), selection["selected"]["profile"]["camera_up"])):
                failures.append("candidate camera differs from material camera: " + name)
            graph = apply_edits(parents[c["material"]], c["edits"])
            metrics = camera_metrics(graph, selection["selected"]["profile"], target=center)
            expected_visibility = {k: v for k, v in metrics.items() if k != "atom_visible_fraction_proxy"}
            if panel.get("h_visibility") != expected_visibility or metrics["hidden_h_count"] or metrics["short_h_bond_count"]:
                failures.append("candidate H-visibility proxy: " + name)
        if (panel["retained_atoms"] != len(c["retained_atom_indices"])
                or panel["retained_bonds"] != len(c["retained_bonds"])
                or panel["components"] != c["component_count"]
                or not panel["explicit_bonds_verified"] or not panel["smiles_connectivity_verified"]):
            failures.append("structure integrity: " + name)
        if not panel.get("canonical_atom_colors_verified") or any(ATOM_COLORS.get(e) != color for e, color in panel.get("atom_colors", {}).items()):
            failures.append("source-panel atom palette: " + name)
        if len(panel.get("annotations", [])) != 2:
            failures.append("missing edit annotations: " + name)
        for index, annotation in enumerate(panel.get("annotations", [])):
            operation = c["first_class"] if index == 0 else c["second_class"]
            ring = annotation["kind"] == "removed-H donor circle"
            expected_style = (("dashed", "solid") if ring else ("long-dash", "short-dash"))[index]
            if annotation.get("operation") != operation or annotation.get("color") != SPECIES_COLORS[OPERATION_SPECIES[operation]] or annotation.get("line_style") != expected_style:
                failures.append("source-panel operation annotation: " + name)
            if ring and selection:
                parent = parents[c["material"]]
                a, b = c["edits"][index]
                h, donor = (a, b) if parent.nodes[a]["element"] == "H" else (b, a)
                remaining = sorted(n for n in graph.neighbors(donor) if graph.nodes[n]["element"] == "H")
                if (annotation.get("removed_parent_h") != h or annotation.get("retained_h_neighbors") != remaining
                        or annotation.get("parent_atom") != donor
                        or annotation.get("donor_visible_fraction_proxy", 0) < .6):
                    failures.append("H-loss donor/retained-H annotation: " + name)
    page_members = []
    preview_dir = folder / "_qa" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for product in manifest["products"]:
        failures.extend(product["stem"] + ": " + failure for failure in style_failures(product))
        receipt_path = (folder / product["stem"]).with_suffix(".manifest.json")
        if not receipt_path.is_file() or json.loads(receipt_path.read_text()) != product:
            failures.append("product receipt mismatch: " + product["stem"])
        material_stem = Path(product["stem"]).name.split("_")[0]
        if Counter(b["text"] for b in product["text_boxes"]) != expected_texts(materials[material_stem], product):
            failures.append("missing functional labels or extra global prose: " + product["stem"])
        for output in product["outputs"]:
            verify(output, folder)
        if {Path(r["path"]).suffix for r in product["outputs"]} != {".png", ".pdf", ".svg"}:
            failures.append("missing required output formats: " + product["stem"])
        svg_root = ET.parse((folder / product["stem"]).with_suffix(".svg")).getroot()
        if abs(float(svg_root.attrib["width"].removesuffix("pt")) * 25.4 / 72 - REQUIRED_WIDTH_MM) > .2:
            failures.append("SVG width is not A4 landscape: " + product["stem"])
        pdf = (folder / product["stem"]).with_suffix(".pdf").read_bytes()
        media = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
        if not media or abs(float(media[1]) * 25.4 / 72 - REQUIRED_WIDTH_MM) > .2:
            failures.append("PDF width is not A4 landscape: " + product["stem"])
        image_path = folder / next(r["path"] for r in product["outputs"] if r["path"].endswith(".png"))
        with Image.open(image_path) as source:
            dpi = source.info.get("dpi", (0, 0))
            if any(abs(v - 600) > 1 for v in dpi):
                failures.append("not 600 dpi: " + product["stem"])
            if not dpi[0] or abs(source.width / dpi[0] * 25.4 - REQUIRED_WIDTH_MM) > .2:
                failures.append("physical width mismatch: " + product["stem"])
            pixels = np.asarray(source.convert("RGB"))
            ys, xs = np.where(np.any(pixels < 245, axis=2))
            margins = [xs.min() / source.width, (source.width - 1 - xs.max()) / source.width,
                       ys.min() / source.height, (source.height - 1 - ys.max()) / source.height]
            if min(margins) <= 0 or max(margins) > .04:
                failures.append("outer whitespace/clipping: " + product["stem"])
            boxes = product["text_boxes"]
            for item in boxes:
                x0, y0, x1, y1 = item["box"]
                if min(x0, y0) < 0 or x1 > source.width or y1 > source.height or item["font_pt"] < 8:
                    failures.append("text containment/font: " + product["stem"] + ": " + item["text"])
                if str(Path(item.get("font_file", "")).resolve()) not in font_paths:
                    failures.append("unbound font source: " + product["stem"])
            for box in product.get("boundary_bands", []):
                x0, y0, x1, y1 = box
                band = pixels[math.ceil(y0):math.floor(y1), math.ceil(x0):math.floor(x1)]
                if not band.size or np.any(band < 245):
                    failures.append("nonblank/empty panel gutter: " + product["stem"])
            for placement in product.get("images", []):
                with Image.open(folder / placement["source"]) as panel_image:
                    x0, y0, x1, y1 = placement["box"]
                    if abs((x1 - x0) / panel_image.width - (y1 - y0) / panel_image.height) > 2 / min(panel_image.size):
                        failures.append("anisotropic structure image: " + product["stem"])
            for i, a in enumerate(boxes):
                ax0, ay0, ax1, ay1 = a["box"]
                for b in boxes[i + 1:]:
                    bx0, by0, bx1, by1 = b["box"]
                    if min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0):
                        failures.append("text overlap: " + product["stem"] + ": " + a["text"] + " / " + b["text"])
            if product["stem"].startswith("pages/"):
                page_members.extend(product["candidate_ids"])
                text = {b["text"] for b in boxes}
                for name in product["candidate_ids"]:
                    c = candidates[name]
                    expected = f"v{name.split('-')[-1]}  {c['status']}" + (" *" if c["first_step_accepted_exit_occurrences"] else "")
                    if expected not in text:
                        failures.append("missing exact detection label: " + name)
            preview = source.convert("RGB")
            preview.thumbnail((1600, 2200), Image.Resampling.LANCZOS)
            target = preview_dir / (product["stem"].replace("/", "_") + ".png")
            preview.save(target)
            previews.append({"path": str(target.relative_to(folder)), "sha256": sha256(target)})
            checked.append({"stem": product["stem"], "margins_fraction": margins,
                            "text_boxes_checked": len(boxes), "minimum_font_pt": product["minimum_font_pt"]})
    if len(page_members) != len(candidates) or set(page_members) != set(candidates):
        failures.append("detail pages omit or duplicate candidates")
    report = {"schema": "pap-h2.second-decomp-strict-qa/v2", "passed": not failures,
              "camera_checks": camera_checks,
              "required_width_mm": REQUIRED_WIDTH_MM, "preferred_font_pt": 10,
              "regular_text_only": True, "global_prose_bands_allowed": False,
              "visual_acceptance": "pending",
              "candidate_count": len(candidates), "not_detected_count": sum(c["status"] == "not detected" for c in candidates.values()),
              "products": checked, "previews": previews, "failures": failures,
              "manifest_sha256": sha256(manifest_path), "validator_sha256": sha256(Path(__file__))}
    (folder / "_qa" / "strict_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = check_manifest(args.manifest)
    print(json.dumps({"passed": report["passed"], "candidates": report["candidate_count"],
                      "products": len(report["products"]), "failures": report["failures"]}, indent=2))
    if args.strict and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()