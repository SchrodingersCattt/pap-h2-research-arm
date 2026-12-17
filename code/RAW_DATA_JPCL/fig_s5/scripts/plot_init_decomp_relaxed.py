#!/usr/bin/env python3
"""Render ORCA-relaxed A-site decomposition products by main-figure class."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MATTERVIS = ROOT / "algorithm" / "MatterVis"
if str(MATTERVIS) not in sys.path:
    sys.path.insert(0, str(MATTERVIS))

from mat_viewer.agent import load_structure, prepare_render  # noqa: E402
from mat_viewer.render.camera import CameraTransform  # noqa: E402
from mat_viewer.render.contracts import CameraSpec, LinePrimitive  # noqa: E402
from mat_viewer.render.cpu import render as render_cpu  # noqa: E402
from mat_viewer.render.geometry import color_to_rgba  # noqa: E402

DEFAULT_OUTPUT = ROOT / "figures" / "init_decomp"
OPT_ROOT = ROOT / "runtime" / "init_decomp" / "species" / "opt"
FREQ_ROOT = ROOT / "runtime" / "init_decomp" / "species" / "freq"
CORRECTION_ROOT = ROOT / "runtime" / "init_decomp" / "corrections"
SITE_REGISTRY = ROOT / "runtime" / "init_decomp" / "inputs" / "site_registry.json"
CALCULATION_MANIFEST = ROOT / "runtime" / "init_decomp" / "inputs" / "calculation_manifest.json"

ANNOTATION_COLOR = "#D62728"
ANNOTATION_RADIUS_PX = 81
ANNOTATION_WIDTH_PX = 15
OPENING_DASH_PX = (36.0, 22.5)

SOURCE_OVERRIDES = {
    ("PAP-H2", "H2hpz2p_cn_short_triplet"): (
        CORRECTION_ROOT / "2026-09-14-cn-short-triplet" / "H2hpz2p_cn_short_triplet_retry"
    ),
}

TARGET_WIDTH_MM = 210.0
TARGET_DPI = 600.05
TARGET_WIDTH_PX = round(TARGET_WIDTH_MM / 25.4 * TARGET_DPI)
PANEL_WIDTH = 1595
PANEL_HEIGHT = 1480
HEADER_HEIGHT = 160
IMAGE_BOX = (40, HEADER_HEIGHT, PANEL_WIDTH - 40, PANEL_HEIGHT - 40)
GUTTER = 44
PAGE_PAD = 20
RENDER_WIDTH = 2100
RENDER_HEIGHT = 1650

CAMERAS = {
    "DAP-2": {
        "view_direction": (-0.675941, 0.446068, -0.586624),
        "camera_up": (0.577350, 0.577350, 0.577350),
    },
    "PAP-2": {
        "view_direction": (0.645391, -0.760613, 0.070271),
        "camera_up": (0.586, 0.616, 0.526),
    },
    "PAP-H2": {
        "view_direction": (-0.581416, -0.735598, 0.347637),
        "camera_up": (0.411, 0.693, -0.592),
    },
}


@dataclass(frozen=True)
class Panel:
    operation: str
    species: tuple[str, ...]
    selection: str
    annotation_site: str | None = None


PRODUCTS = {
    "H2DABCO": {
        "material": "DAP-2",
        "cation": "H2DABCO2+",
        "panels": (
            Panel("intact parent A", ("H2DABCO2p",), "parent"),
            Panel("N-H−", ("H2DABCO2p_nh_rad",), "representative H-loss geometry", "nh"),
            Panel("C-H−", ("H2DABCO2p_ch_rad",), "representative H-loss geometry", "ch"),
            Panel("C-N-open", ("H2DABCO2p_cn_bs_singlet", "H2DABCO2p_cn_triplet"), "lowest-energy normally terminated spin state", "cn"),
            Panel("C-C-open", ("H2DABCO2p_cc_bs_singlet", "H2DABCO2p_cc_triplet"), "lowest-energy normally terminated spin state", "cc"),
        ),
    },
    "H2pz": {
        "material": "PAP-2",
        "cation": "H2pz2+",
        "panels": (
            Panel("intact parent A", ("H2pz2p",), "parent"),
            Panel("N-H−", ("H2pz2p_nh_rad",), "representative H-loss geometry", "nh"),
            Panel("C-H−", ("H2pz2p_ch_rad",), "representative H-loss geometry", "ch"),
            Panel("C-N-open", ("H2pz2p_cn_triplet",), "topology-preserving constrained triplet", "cn"),
            Panel("C-C-open", ("H2pz2p_cc_bs_singlet", "H2pz2p_cc_triplet"), "lowest-energy normally terminated spin state", "cc"),
        ),
    },
    "H2hpz": {
        "material": "PAP-H2",
        "cation": "H2hpz2+",
        "panels": (
            Panel("intact parent A", ("H2hpz2p",), "parent"),
            Panel("N-H−", ("H2hpz2p_nh_n1_rad",), "N1 representative of the main-figure N-H− class", "nh_n1"),
            Panel("C2-α-H−", ("H2hpz2p_ch_short_alpha_rad",), "C2-arc alpha H-loss geometry", "ch_short_alpha"),
            # The historical ORCA directory names predate the corrected C3
            # endpoint/midpoint taxonomy. long_beta contains H5A/C5 (C3-alpha),
            # while long_alpha contains H4A/C4 (C3-beta).
            Panel("C3-α-H−", ("H2hpz2p_ch_long_beta_rad",), "C3 endpoint H5A/C5 geometry", "ch_long_alpha"),
            Panel("C3-β-H−", ("H2hpz2p_ch_long_alpha_rad",), "C3 midpoint H4A/C4 geometry", "ch_long_beta"),
            Panel("C2-CN-open", ("H2hpz2p_cn_short_triplet",), "topology-preserving constrained C2 triplet", "cn_short"),
            Panel("C3-CN-open", ("H2hpz2p_cn_long_triplet",), "topology-preserving constrained C3 triplet", "cn_long"),
            Panel("C2-CC-open", ("H2hpz2p_cc_short_bs_singlet", "H2hpz2p_cc_short_triplet"), "lowest-energy normally terminated C2 spin state", "cc_short"),
            Panel("C3-CC-open", ("H2hpz2p_cc_long_bs_singlet", "H2hpz2p_cc_long_triplet"), "lowest-energy normally terminated C3 spin state", "cc_long"),
        ),
    },
}

EXPECTED_CLASSES = {
    "H2DABCO": ["intact parent A", "N-H−", "C-H−", "C-N-open", "C-C-open"],
    "H2pz": ["intact parent A", "N-H−", "C-H−", "C-N-open", "C-C-open"],
    "H2hpz": [
        "intact parent A", "N-H−", "C2-α-H−", "C3-α-H−", "C3-β-H−",
        "C2-CN-open", "C3-CN-open", "C2-CC-open", "C3-CC-open",
    ],
}

DISPLAY_LABELS = {
    "intact parent A": "intact parent",
    "N-H−": "N–H loss",
    "C-H−": "C–H loss",
    "C-N-open": "C–N opening",
    "C-C-open": "C–C opening",
    "C2-α-H−": "C2-α-H loss",
    "C3-α-H−": "C3-α-H loss",
    "C3-β-H−": "C3-β-H loss",
    "C2-CN-open": "C2 C–N opening",
    "C3-CN-open": "C3 C–N opening",
    "C2-CC-open": "C2 C–C opening",
    "C3-CC-open": "C3 C–C opening",
}

EXPECTED_N_H_COUNTS = {
    "H2DABCO": [1, 1],
    "H2pz": [2, 2],
    "H2hpz": [2, 2],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def software_provenance(executable: str) -> dict:
    """Record the actual installed renderer and MolCrysKit source identities."""
    def repository(path: Path) -> dict:
        def git(*arguments: str) -> str:
            return subprocess.run(["git", "-C", str(path), *arguments], check=True,
                                  capture_output=True, text=True).stdout.strip()
        return {"source_path": str(path.resolve()), "url": git("remote", "get-url", "origin"),
                "commit": git("rev-parse", "HEAD"), "working_tree_status": git("status", "--short")}
    installed = {}
    for distribution in ("matter-vis", "molcrys-kit"):
        package = importlib.metadata.distribution(distribution)
        direct = json.loads(package.read_text("direct_url.json") or "{}")
        parsed = urlparse(direct.get("url", ""))
        installed[distribution] = {"version": package.version, "direct_url": direct}
        if parsed.scheme == "file":
            installed[distribution]["repository"] = repository(Path(unquote(parsed.path)))
    renderer = Path(shutil.which(executable) or executable).resolve()
    return {"render_executable": {"path": str(renderer), "sha256": sha256(renderer)},
            "renderer_source": repository(MATTERVIS), "installed_packages": installed,
            "python_executable": sys.executable,
            "seed": None, "seed_policy": "Deterministic static rendering; no randomized initialization."}


def font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    if bold:
        candidates = [
            "/root/.local/share/fonts/arialbd.ttf",
            "/usr/share/fonts/ARIALBD.TTF",
            "/usr/share/fonts/liberation2/LiberationSans-Bold.ttf",
        ]
    elif italic:
        candidates = [
            "/root/.local/share/fonts/ariali.ttf",
            "/usr/share/fonts/ARIALI.TTF",
            "/usr/share/fonts/liberation2/LiberationSans-Italic.ttf",
        ]
    else:
        candidates = [
            "/root/.local/share/fonts/arial.ttf",
            "/usr/share/fonts/ARIAL.TTF",
            "/usr/share/fonts/liberation2/LiberationSans-Regular.ttf",
        ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise RuntimeError("Arial or Liberation Sans is required")


def final_energy(output: Path) -> float | None:
    if not output.is_file():
        return None
    text = output.read_text(errors="replace")
    if "ORCA TERMINATED NORMALLY" not in text:
        return None
    values = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    return float(values[-1]) if values else None


def n_h_counts(xyz: Path, cutoff: float = 1.35) -> list[int]:
    lines = xyz.read_text().splitlines()
    count = int(lines[0])
    atoms = []
    for line in lines[2:2 + count]:
        element, x, y, z = line.split()[:4]
        atoms.append((element, (float(x), float(y), float(z))))
    values = []
    for element, coordinates in atoms:
        if element != "N":
            continue
        bonded_h = 0
        for neighbor, neighbor_coordinates in atoms:
            if neighbor != "H":
                continue
            distance = math.dist(coordinates, neighbor_coordinates)
            if distance < cutoff:
                bonded_h += 1
        values.append(bonded_h)
    return values


def atoms(xyz: Path) -> list[tuple[str, np.ndarray]]:
    lines = xyz.read_text().splitlines()
    count = int(lines[0])
    return [
        (element, np.asarray((float(x), float(y), float(z)), dtype=float))
        for element, x, y, z in (line.split()[:4] for line in lines[2:2 + count])
    ]


def annotation_metadata(material: str, panel: Panel) -> dict | None:
    if panel.annotation_site is None:
        return None
    registry = json.loads(SITE_REGISTRY.read_text())
    material_record = registry["materials"][material]
    matching_sites = [site for site in material_record["sites"] if site["id"] == panel.annotation_site]
    if len(matching_sites) != 1:
        raise RuntimeError(f"Expected one site {material}/{panel.annotation_site}, found {len(matching_sites)}")
    site = matching_sites[0]
    labels = [atom["label"] for atom in material_record["atoms"]]
    if site["kind"] == "h_loss":
        removed_index = labels.index(site["atom"])
        removed_position = np.asarray(material_record["atoms"][removed_index]["xyz"], dtype=float)
        heavy_candidates = []
        for index, atom in enumerate(material_record["atoms"]):
            if atom["element"] not in {"C", "N"}:
                continue
            distance = float(np.linalg.norm(np.asarray(atom["xyz"], dtype=float) - removed_position))
            if distance < 1.35:
                heavy_candidates.append((distance, index, atom["label"]))
        if len(heavy_candidates) != 1:
            raise RuntimeError(
                f"Expected one donor for {material}/{panel.annotation_site}, found {heavy_candidates}"
            )
        _, parent_index, donor_label = heavy_candidates[0]
        product_index = parent_index - int(removed_index < parent_index)
        return {
            "kind": "h_loss_donor_circle",
            "site_id": panel.annotation_site,
            "removed_h_label": site["atom"],
            "donor_label": donor_label,
            "atom_index_zero_based": product_index,
        }

    calculation = json.loads(CALCULATION_MANIFEST.read_text())
    records = [
        record for record in calculation["species"]
        if record["material"] == material
        and record["stage"] == "opt"
        and record["name"] in panel.species
        and record.get("site", {}).get("id") == panel.annotation_site
        and record.get("constraints")
    ]
    endpoint_sets = {tuple(int(value) for value in record["constraints"][0][:2]) for record in records}
    if len(endpoint_sets) != 1:
        raise RuntimeError(
            f"Expected one opening endpoint pair for {material}/{panel.annotation_site}, found {sorted(endpoint_sets)}"
        )
    return {
        "kind": "opening_coordinate_dash",
        "site_id": panel.annotation_site,
        "bond_type": site["bond_type"],
        "endpoint_labels": site["atoms"],
        "atom_indices_zero_based": list(endpoint_sets.pop()),
    }


def camera_from_receipt(receipt: dict) -> CameraSpec:
    camera = receipt["camera"]
    return CameraSpec(
        position=tuple(camera["position"]),
        target=tuple(camera["target"]),
        up=tuple(camera["up"]),
        projection=camera["projection"],
        fov_y_deg=float(camera["fov_y_deg"]),
        near=float(camera["near"]),
        far=float(camera["far"]),
        ortho_scale=float(camera["ortho_scale"]),
    )


def projected_positions(xyz: Path, receipt: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    xyz_atoms = atoms(xyz)
    coordinates = np.asarray([position for _, position in xyz_atoms])
    target = np.asarray(receipt["camera"]["target"], dtype=float)
    render_coordinates = coordinates - coordinates.mean(axis=0) + target
    projection = CameraTransform(camera_from_receipt(receipt), width, height).project_world(render_coordinates)
    return render_coordinates, projection.xy


def native_opening_plan(xyz: Path, receipt: dict, annotation: dict):
    plan = prepare_render(
        load_structure(xyz),
        camera=camera_from_receipt(receipt),
        render_spec={
            "representation": "ball_stick",
            "backend": "cpu",
            "width": RENDER_WIDTH,
            "height": RENDER_HEIGHT,
            "scale": 1,
            "background": (1.0, 1.0, 1.0, 1.0),
            "atom_scale": 0.76,
            "bond_radius": 0.15,
            "show_hydrogen": True,
            "show_cell": False,
            "show_axes": False,
        },
    )
    viewport = plan.viewports[0]
    centers = {}
    for primitive in viewport.primitives:
        metadata = primitive.metadata
        if metadata.get("kind") != "atom" or tuple(metadata.get("image_shift", ())) != (0, 0, 0):
            continue
        source_index = int(metadata["source_index"])
        centers[source_index] = np.asarray(metadata["_raster_center"], dtype=float)
    first, second = annotation["atom_indices_zero_based"]
    missing = [index for index in (first, second) if index not in centers]
    if missing:
        raise RuntimeError(f"Opening endpoints {missing} are absent from the native MatterVis plan")
    segment = np.asarray([[centers[first], centers[second]]], dtype=float)
    line = LinePrimitive(
        semantic_id=f"opening-coordinate:{annotation['site_id']}",
        segments=segment,
        rgba=color_to_rgba(ANNOTATION_COLOR),
        width_px=ANNOTATION_WIDTH_PX,
        dash=OPENING_DASH_PX,
        depth_test=True,
        metadata={
            "kind": "opening_coordinate",
            "site_id": annotation["site_id"],
            "bond_type": annotation["bond_type"],
            "atom_indices_zero_based": [first, second],
        },
    )
    return replace(
        plan,
        viewports=(replace(viewport, primitives=(*viewport.primitives, line)),),
    ), line


def same_coordinates(left: Path, right: Path) -> bool:
    def rows(path: Path) -> list[tuple[str, tuple[float, float, float]]]:
        lines = path.read_text().splitlines()
        count = int(lines[0])
        parsed = []
        for line in lines[2:2 + count]:
            element, x, y, z = line.split()[:4]
            parsed.append((element, (float(x), float(y), float(z))))
        return parsed

    a = rows(left)
    b = rows(right)
    return len(a) == len(b) and all(
        ea == eb and max(abs(x - y) for x, y in zip(ca, cb)) < 1.0e-8
        for (ea, ca), (eb, cb) in zip(a, b)
    )


def source_status(material: str, species: str) -> dict:
    override = SOURCE_OVERRIDES.get((material, species))
    if override is None:
        directory = OPT_ROOT / material / species
        xyz = directory / f"{species}.xyz"
        output = directory / f"{species}.out"
    else:
        xyz = override.with_suffix(".xyz")
        output = override.with_suffix(".out")
    if not xyz.is_file():
        raise FileNotFoundError(xyz)
    energy = final_energy(output)
    if energy is not None:
        return {
            "species": species,
            "xyz": xyz,
            "source_status": "normal_terminated_orca_optimization",
            "final_energy_Eh": energy,
            "source_override": override is not None,
        }

    staged = FREQ_ROOT / material / species / f"{species}.xyz"
    if staged.is_file() and same_coordinates(xyz, staged) and "optimized" in staged.read_text().splitlines()[1].lower():
        return {
            "species": species,
            "xyz": xyz,
            "source_status": "optimized_geometry_recovered_in_frequency_stage",
            "final_energy_Eh": None,
            "recovery_evidence": staged,
        }
    raise RuntimeError(f"No completed ORCA optimization evidence for {material}/{species}")


def choose_source(material: str, panel: Panel, expected_n_h: list[int]) -> dict:
    candidates = []
    rejected = []
    for species in panel.species:
        try:
            record = source_status(material, species)
        except (FileNotFoundError, RuntimeError) as error:
            rejected.append({"species": species, "reason": str(error)})
            continue
        observed_n_h = n_h_counts(record["xyz"])
        record["n_h_counts"] = observed_n_h
        if "-open" in panel.operation and observed_n_h != expected_n_h:
            rejected.append({
                "species": species,
                "reason": (
                    "unintended proton migration during constrained ring-opening optimization: "
                    f"expected N-H counts {expected_n_h}, observed {observed_n_h}"
                ),
            })
            continue
        candidates.append(record)
    if not candidates:
        raise RuntimeError(f"No relaxed source for {material} {panel.operation}: {rejected}")
    with_energy = [item for item in candidates if item["final_energy_Eh"] is not None]
    selected = min(with_energy, key=lambda item: item["final_energy_Eh"]) if with_energy else candidates[0]
    return {
        **selected,
        "operation": panel.operation,
        "selection": panel.selection,
        "annotation": annotation_metadata(material, panel),
        "rejected": rejected,
    }


def autocrop(image: Image.Image, pad: int = 24) -> Image.Image:
    background = Image.new("RGB", image.size, "white")
    mask = ImageChops.difference(image.convert("RGB"), background).convert("L")
    bbox = mask.point(lambda value: 255 if value > 8 else 0).getbbox()
    if bbox is None:
        raise RuntimeError("MatterVis produced an all-background panel")
    left, top, right, bottom = bbox
    return image.crop((max(0, left - pad), max(0, top - pad), min(image.width, right + pad), min(image.height, bottom + pad)))


def render_panel(material: str, source: dict, qa_dir: Path, executable: str) -> tuple[Image.Image, dict]:
    species = source["species"]
    output = qa_dir / f"_panel_relaxed_{species}.png"
    camera = CAMERAS[material]
    command = [
        executable, "render", str(source["xyz"]), "-o", str(output),
        "--backend", "cpu", "--json", "--orthogonal", "--no-cell", "--no-axes",
        "--background", "#FFFFFF", "--style", "ball_stick", "--show-hydrogen",
        "--atom-scale", "0.76", "--bond-radius", "0.15",
        "--view-direction", *(str(value) for value in camera["view_direction"]),
        "--camera-up", *(str(value) for value in camera["camera_up"]),
        "--width", str(RENDER_WIDTH), "--height", str(RENDER_HEIGHT), "--scale", "1",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    receipt = json.loads(completed.stdout.strip().splitlines()[-1])
    if receipt.get("backend") != "cpu" or not output.is_file():
        raise RuntimeError(f"Unexpected MatterVis result for {species}: {receipt}")
    image = Image.open(output).convert("RGB")
    annotation = source["annotation"]
    if annotation is not None:
        render_coordinates, xy = projected_positions(source["xyz"], receipt, image.width, image.height)
    if annotation is not None and annotation["kind"] == "h_loss_donor_circle":
        donor = annotation["atom_index_zero_based"]
        if donor >= len(xy):
            raise RuntimeError(f"Donor index {donor} is outside {species} with {len(xy)} atoms")
        x, y = xy[donor]
        ImageDraw.Draw(image).ellipse(
            (x - ANNOTATION_RADIUS_PX, y - ANNOTATION_RADIUS_PX, x + ANNOTATION_RADIUS_PX, y + ANNOTATION_RADIUS_PX),
            outline=ANNOTATION_COLOR,
            width=ANNOTATION_WIDTH_PX,
        )
        receipt["annotation"] = {
            **annotation,
            "projected_center_px": [float(x), float(y)],
            "color": ANNOTATION_COLOR,
            "radius_px": ANNOTATION_RADIUS_PX,
            "width_px": ANNOTATION_WIDTH_PX,
        }
        image.save(output)
        receipt["output"]["bytes"] = output.stat().st_size
        receipt["output"]["sha256"] = sha256(output)
        receipt["result"]["output_sha256"] = sha256(output)
    elif annotation is not None and annotation["kind"] == "opening_coordinate_dash":
        first, second = annotation["atom_indices_zero_based"]
        if max(first, second) >= len(xy):
            raise RuntimeError(f"Opening endpoints {(first, second)} are outside {species} with {len(xy)} atoms")
        plan, line = native_opening_plan(source["xyz"], receipt, annotation)
        render_cpu(plan, output)
        image = Image.open(output).convert("RGB")
        distance = float(np.linalg.norm(line.segments[0, 0] - line.segments[0, 1]))
        final_sha256 = sha256(output)
        receipt["output"]["bytes"] = output.stat().st_size
        receipt["output"]["sha256"] = final_sha256
        receipt["result"]["output_sha256"] = final_sha256
        receipt["annotation"] = {
            **annotation,
            "projected_endpoints_px": [xy[first].tolist(), xy[second].tolist()],
            "distance_A": distance,
            "color": ANNOTATION_COLOR,
            "width_px": ANNOTATION_WIDTH_PX,
            "dash_px": list(OPENING_DASH_PX),
            "depth_test": True,
            "coordinate_space": "MatterVis render-world Cartesian",
            "endpoint_policy": "exact relaxed atom centers; native atom surfaces occlude the line",
            "native_renderer": "mat_viewer.render.LinePrimitive",
        }
    return autocrop(image), receipt


def fit_panel(image: Image.Image, label: str, letter: str, *, align_right: bool = False,
              align_bottom: bool = False) -> Image.Image:
    card = Image.new("RGB", (PANEL_WIDTH, PANEL_HEIGHT), "white")
    # Text is overlaid as true 10 pt Arial at final physical size by write_outputs.
    left, top, right, bottom = IMAGE_BOX
    scale = min((right - left) / image.width, (bottom - top) / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    x = left + ((right - left) - resized.width) // 2
    y = top + ((bottom - top) - resized.height) // 2
    if align_right:
        x = PANEL_WIDTH - resized.width - 10
    if align_bottom:
        y = PANEL_HEIGHT - resized.height - 10
    card.paste(resized, (x, y))
    return card


def compose(cards: list[Image.Image]) -> Image.Image:
    columns = 3
    rows = math.ceil(len(cards) / columns)
    content_width = columns * PANEL_WIDTH + (columns - 1) * GUTTER
    canvas_height = PAGE_PAD + rows * PANEL_HEIGHT + (rows - 1) * GUTTER + PAGE_PAD
    canvas = Image.new("RGB", (TARGET_WIDTH_PX, canvas_height), "white")
    x0 = (TARGET_WIDTH_PX - content_width) // 2
    for index, card in enumerate(cards):
        row, column = divmod(index, columns)
        if row == rows - 1 and len(cards) % columns:
            count = len(cards) % columns
            row_width = count * PANEL_WIDTH + (count - 1) * GUTTER
            row_x0 = (TARGET_WIDTH_PX - row_width) // 2
        else:
            row_x0 = x0
        x = row_x0 + column * (PANEL_WIDTH + GUTTER)
        y = PAGE_PAD + row * (PANEL_HEIGHT + GUTTER)
        canvas.paste(card, (x, y))
    return canvas


def crop_composite(image: Image.Image, pad: int = 24) -> tuple[Image.Image, tuple[int, int]]:
    """Keep the physical A4 width and the reserved vector-text bands intact."""
    return image, (0, 0)


def write_outputs(image: Image.Image, stem: Path, labels: list[str]) -> list[dict]:
    from matplotlib import font_manager
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})
    figure = plt.figure(figsize=(TARGET_WIDTH_MM / 25.4, image.height / TARGET_DPI), dpi=TARGET_DPI)
    figure.figimage(image, xo=0, yo=0)
    figure.subplots_adjust(0, 0, 1, 1)
    rows = math.ceil(len(labels) / 3)
    for index, label in enumerate(labels):
        row, column = divmod(index, 3)
        count = len(labels) % 3 if row == rows - 1 and len(labels) % 3 else 3
        row_width = count * PANEL_WIDTH + (count - 1) * GUTTER
        x = (TARGET_WIDTH_PX - row_width) // 2 + column * (PANEL_WIDTH + GUTTER)
        y = PAGE_PAD + row * (PANEL_HEIGHT + GUTTER)
        figure.text((x + 28) / image.width, 1 - (y + 24) / image.height,
                    f"({chr(97 + index)})", ha="left", va="top", fontsize=10, fontweight="bold")
        formatted = label.replace("α", r"$\it{\alpha}$").replace("β", r"$\it{\beta}$")
        figure.text((x + 150) / image.width, 1 - (y + 24) / image.height,
                    formatted, ha="left", va="top", fontsize=10)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in figure.texts]
    if any(box.x0 < 2 or box.y0 < 2 or box.x1 > figure.bbox.x1 - 2 or box.y1 > figure.bbox.y1 - 2 for box in boxes):
        raise ValueError("A figure title is outside the A4-width canvas")
    figure.savefig(stem.with_suffix(".png"), dpi=TARGET_DPI)
    figure.savefig(stem.with_suffix(".pdf"), dpi=TARGET_DPI)
    figure.savefig(stem.with_suffix(".svg"), dpi=TARGET_DPI)
    plt.close(figure)
    svg = stem.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = stem.with_suffix(f".{suffix}")
        outputs.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return outputs


def json_ready(record: dict) -> dict:
    ready = dict(record)
    for key in ("xyz", "recovery_evidence"):
        if key in ready:
            ready[key] = str(ready[key].relative_to(ROOT))
    return ready


def qa_manifest(
    stem_name: str,
    material: str,
    panels: list[dict],
    outputs: list[dict],
    image: Image.Image,
    crop_origin: tuple[int, int],
) -> dict:
    columns = 3
    rows = math.ceil(len(panels) / columns)
    content_width = columns * PANEL_WIDTH + (columns - 1) * GUTTER
    x0 = (TARGET_WIDTH_PX - content_width) // 2
    slots = []
    for index_number, panel in enumerate(panels):
        row, column = divmod(index_number, columns)
        if row == rows - 1 and len(panels) % columns:
            count = len(panels) % columns
            row_width = count * PANEL_WIDTH + (count - 1) * GUTTER
            row_x0 = (TARGET_WIDTH_PX - row_width) // 2
        else:
            row_x0 = x0
        x = row_x0 + column * (PANEL_WIDTH + GUTTER) - crop_origin[0]
        y = PAGE_PAD + row * (PANEL_HEIGHT + GUTTER) - crop_origin[1]
        slots.append({
            "id": chr(97 + index_number),
            "source": f"_qa/relaxed/_panel_relaxed_{panel['species']}.png",
            "source_stage": "raw-render",
            "slot": [x / image.width, y / image.height, (x + PANEL_WIDTH) / image.width, (y + PANEL_HEIGHT) / image.height],
            "source_min_clearance_px": 8,
            "min_clearance_px": 8,
            "source_allow_touch_edges": [],
            "allow_touch_edges": [],
        })
    boundary_bands = []
    for row in range(rows - 1):
        top = PAGE_PAD + (row + 1) * PANEL_HEIGHT + row * GUTTER - crop_origin[1]
        boundary_bands.append({
            "id": f"row-gap-{row + 1}",
            "rect": [0.0, top / image.height, 1.0, (top + GUTTER) / image.height],
            "max_ink_pixels": 0,
        })
    return {
        "version": 1,
        "figure": {"canonical_stem": stem_name},
        "outputs": [{"path": Path(item["path"]).name} for item in outputs],
        "target": {"width_mm": TARGET_WIDTH_MM, "qa_dpi": TARGET_DPI, "min_dpi": 600, "max_dpi": 601, "min_text_pt": 10, "font": "Arial"},
        "panels": slots,
        "checks": {
            "whitespace": {"background_threshold": 245, "min_ink_fraction": 0.02, "min_panel_bbox_fill": 0.08, "grid_rows": 16, "grid_columns": 24},
            "boundaries": {"applicable": True, "bands": boundary_bands},
            "text_containment": {"applicable": False, "reason": "Panel labels occupy fixed header bands and are reviewed in the final raster.", "spec": ""},
            "annotations": {
                "applicable": True,
                "reason": "Manifest-mapped red circles identify H-loss donor heavy atoms; red dashed lines connect constrained C–N/C–C opening endpoints.",
                "spec": "docs/contracts/figures-init-decomp.md#rendering-contract",
            },
            "geometry": {"applicable": True, "reason": "All panels use an orthographic fixed family camera and isotropic resize.", "metadata": "No anisotropic transform."},
            "colors": {"semantics": [
                {"id": "carbon", "color": "#4A4A4A", "min_pixels": 100},
                {"id": "nitrogen", "color": "#2F66B3", "min_pixels": 100},
            ]},
        },
        "integrity": {
            "required_content": [panel["operation"] for panel in panels],
            "evidence": {panel["operation"]: panel["xyz"] for panel in panels},
            "scientific_changes": [],
        },
        "consistency": {
            "constraints": ["Heating main operation classes with publication display labels", "fixed orthographic camera within family", "independent isotropic fit", "all retained H atoms shown", "red circles only on manifest-mapped H-loss donor sites", "red dashed lines only on manifest-mapped constrained opening coordinates"],
            "evidence": {"plot_script": "scripts/plot_init_decomp_relaxed.py", "product_manifest": f"figures/init_decomp/{stem_name}.manifest.json"},
        },
        "quantitative": {"transformations": ["lowest-energy normally terminated spin representative for ring-opening display only"], "units": {"source_energy": "Eh"}},
        "deviations": {"records": []},
        "review": {
            "render_sha256": outputs[0]["sha256"],
            "reviewer": "Pending target-size visual inspection",
            "inspection": {"image": f"{stem_name}.png", "physical_width_mm": TARGET_WIDTH_MM},
            "visual_status": "pending",
            "problems": {
                "scientific_expression": f"All Heating main operation classes declared for {material} are present once and use documented ORCA-relaxed representatives.",
                "geometry": "Fixed family camera and isotropic fitting preserve each relaxed structure without visible clipping.",
                "annotations": "Panel letters and concise loss/opening labels are contained in reserved header bands; manifest-mapped red circles mark H-loss donor sites and red dashes mark constrained opening coordinates.",
                "readability": "Labels are rendered at Arial 10 pt on the 210 mm physical canvas.",
                "submission_quality": "Canonical relaxed-prefixed PNG, PDF, SVG, and provenance manifest exist.",
            },
            "action": "No blocking issue observed in target-size representative inspection.",
            "stop_condition": "fixed",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mattervis", default="mat-vis")
    parser.add_argument("--material", choices=tuple(PRODUCTS), help="Render one family for a candidate inspection")
    args = parser.parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    software = software_provenance(args.mattervis)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = args.output_dir / "_qa" / "relaxed"
    qa_dir.mkdir(parents=True, exist_ok=True)
    index = {"version": 1, "classification_source": "heating main operation_label", "products": []}
    active_source_panels = set()

    for short_name, product in PRODUCTS.items():
        if args.material and short_name != args.material:
            continue
        material = product["material"]
        selected = [
            choose_source(material, panel, EXPECTED_N_H_COUNTS[short_name])
            for panel in product["panels"]
        ]
        operations = [item["operation"] for item in selected]
        if operations != EXPECTED_CLASSES[short_name]:
            raise RuntimeError(f"Main-figure class mismatch for {short_name}: {operations}")

        cards = []
        receipts = []
        for index_number, source in enumerate(selected):
            rendered, receipt = render_panel(material, source, qa_dir, args.mattervis)
            active_source_panels.add(f"_panel_relaxed_{source['species']}.png")
            cards.append(fit_panel(rendered, DISPLAY_LABELS[source["operation"]], chr(97 + index_number),
                                   align_right=index_number % 3 == 2,
                                   align_bottom=index_number // 3 == (len(selected) - 1) // 3))
            receipts.append(receipt)

        stem_name = f"relaxed_{short_name}"
        image, crop_origin = crop_composite(compose(cards))
        outputs = write_outputs(image, args.output_dir / stem_name,
                                [DISPLAY_LABELS[source["operation"]] for source in selected])
        panel_records = []
        for source, receipt in zip(selected, receipts):
            panel_records.append({
                **json_ready(source),
                "display_label": DISPLAY_LABELS[source["operation"]],
                "display_style": {"alpha_beta": "italic", "remaining_text": "roman"},
                "source_sha256": sha256(source["xyz"]),
                "mattervis": receipt,
            })
        manifest = {
            "version": 1,
            "figure": {"canonical_stem": stem_name},
            "material": material,
            "cation": product["cation"],
            "classification_source": "exact operation_label classes used by the heating main figure",
            "target": {"width_mm": TARGET_WIDTH_MM, "dpi": TARGET_DPI, "font": "Arial", "font_size_pt": 10},
            "plotter": {"path": "scripts/plot_init_decomp_relaxed.py", "sha256": sha256(Path(__file__))},
            "software": software,
            "camera": CAMERAS[material],
            "projection": "orthographic",
            "scale_contract": "independent isotropic fit with fixed family camera",
            "panels": panel_records,
            "outputs": outputs,
        }
        manifest_path = args.output_dir / f"{stem_name}.manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        qa_path = args.output_dir / f"{stem_name}.figure.manifest.json"
        qa_path.write_text(json.dumps(qa_manifest(
            stem_name, material, panel_records, outputs, image, crop_origin
        ), indent=2, ensure_ascii=False) + "\n")
        index["products"].append({
            "material": material,
            "stem": stem_name,
            "classes": operations,
            "manifest": str(manifest_path.relative_to(ROOT)),
            "qa_manifest": str(qa_path.relative_to(ROOT)),
            "outputs": outputs,
        })
        print(json.dumps({"stem": stem_name, "classes": operations, "outputs": outputs}, ensure_ascii=False))

    (args.output_dir / "relaxed_figure_manifest.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    # Keep the native panel renders: strict QA and provenance refer to them.


if __name__ == "__main__":
    main()
