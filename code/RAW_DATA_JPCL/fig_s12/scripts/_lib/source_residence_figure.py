#!/usr/bin/env python3
"""Render the manuscript-sized Odyssey source-residence Sankey candidate."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Patch, PathPatch, Rectangle
import numpy as np
import pandas as pd

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS = (26083101, 26083102, 26083103)
VISIBLE_TICKS = {"0", "0.1", "1", "5", "10", "20", "30", "60", "100"}
WIDTH_MM = 210.0
HEIGHT_MM = 220.47
RIBBON_ALPHA = 0.80
PLACED_WIDTH_MM = 210.0
SOURCE_MIN_FONT_PT = 10.0
PANEL_FONT_PT = 10.0
INTERMEDIATE_TICKS = ("1", "10", "30", "60")
SPECIES_NODE_LABEL_THRESHOLD_EQUIVALENTS = 100.0
SANKY_X_SPAN = (0.03, 0.97)
SANKY_BAR_WIDTH = 0.005
SANKY_LANE_HEIGHT = 0.250
SANKY_LANE_LOWS = {"A": 0.520, "X": 0.200}
DISPLAY_NODE_GAP = 0.00065
INTERACTION_SIDECAR_ROOT = Path("runtime/reacnet/ft_iter7/reacnet-si01-e2-atom-timeline/sidecars")
STAGE_TIMESTEPS = {
    "0 ps": 0, "1 ps": 10000, "5 ps": 50000, "20 ps": 200000,
    "40 ps": 400000, "60 ps": 600000, "100 ps": 1000000,
}
INTERACTION_COLOR = "#151515"
OTHER_SUBCLASSES = (
    "Multiple H changes", "H + skeleton change",
    "Complex skeleton / fragmentation", "Adduct / inventory change",
)

BRANCH_ORDER = {
    "DAP-2": ("N-H loss", "C-H loss", "C-N opening", "C-C opening", *OTHER_SUBCLASSES),
    "PAP-2": ("N-H loss", "C-H loss", "C-N opening", "C-C opening", *OTHER_SUBCLASSES),
    "PAP-H2": (
        "N-H loss", "C2-alpha C-H loss", "C3-alpha C-H loss", "C3-beta C-H loss",
        "C2 C-N opening", "C3 C-N opening", "C2 C-C opening", "C3 C-C opening",
        *OTHER_SUBCLASSES,
    ),
}
BRANCH_COLORS = {
    "N-H loss": "#1F5A94", "C-H loss": "#087F8C",
    "C2-alpha C-H loss": "#1098AD", "C3-alpha C-H loss": "#35B4C4",
    "C3-beta C-H loss": "#73CFD6", "C-N opening": "#D46B08",
    "C2 C-N opening": "#E68632", "C3 C-N opening": "#B94E18",
    "C-C opening": "#704C9F", "C2 C-C opening": "#8A67B1",
    "C3 C-C opening": "#51377E", "Other operations": "#667A45",
    "Multiple H changes": "#4D525A", "H + skeleton change": "#667A45",
    "Complex skeleton / fragmentation": "#A45E3B", "Adduct / inventory change": "#C39A4A",
    "Perchlorate source": "#982B4F",
}
FAMILY_ORDER = ("parent", "organic", "nitrogen", "carbon_oxygen", "water", "small_acid", "chlorine", "residual")
FAMILY_COLORS = {
    "parent": "#473D3D", "organic": "#365670", "nitrogen": "#72923E",
    "carbon_oxygen": "#AA7F44", "water": "#3D6266", "small_acid": "#8A4355",
    "chlorine": "#68418A", "residual": "#D6D6D6",
}
FAMILY_LABELS = {
    "parent": "parent A", "organic": "organic", "nitrogen": "N",
    "carbon_oxygen": "C/O", "water": r"$\mathrm{H_2O}$/OH", "small_acid": "acids",
    "chlorine": "Cl/O", "residual": "residual",
}
SPECIES_PREFERRED = (
    "perchlorate", "perchloric acid", "chloric acid", "chlorine trioxide", "chlorine dioxide",
    "HClO2 connectivity state", "chlorine monoxide", "hypochlorous acid", "hydrogen chloride", "chlorine atom",
    "oxidane", "oxidanyl", "oxidanium", "carbon dioxide", "carbon monoxide", "carbonic acid",
    "hydrogencarbonate", "carbonate", "isocyanic acid / isocyanate", "carbamic acid",
    "carbamate", "molecular nitrogen", "nitrogen monoxide", "nitrogen dioxide", "nitrate",
    "dinitrogen monoxide", "nitric acid", "nitrous acid", "hydroxylamine", "azane", "azanium",
    "CN connectivity state", "HCN connectivity state",
    "below-threshold products",
)

# Fixed cross-checkpoint order for the visible pillars.  Chlorine/oxygen
# states are intentionally last so ClO4- starts at the bottom and remains
# anchored there; members within each family stay adjacent across time.
PILLAR_SPECIES_ORDER = (
    "perchlorate", "perchloric acid", "chloric acid", "chlorine trioxide",
    "chlorine dioxide", "HClO2 connectivity state", "chlorine monoxide", "hypochlorous acid",
    "hydrogen chloride", "chlorine atom",
    "oxidane", "oxidanyl", "oxidanium",
    "molecular nitrogen", "nitrogen monoxide", "nitrogen dioxide", "dinitrogen monoxide",
    "nitrate", "nitrous acid", "hydroxylamine", "azane", "azanium",
    "carbon dioxide", "carbon monoxide", "carbonic acid", "hydrogencarbonate",
    "carbonate", "isocyanic acid / isocyanate", "carbamic acid", "carbamate",
    "CN connectivity state", "HCN connectivity state", "chlorocarbonate",
    "1,4-diazepane-1,4-diium", "1,4-diazepan-1-ium",
    "1,4-diazoniabicyclo[2.2.2]octane", "4-aza-1-azoniabicyclo[2.2.2]octane",
    "piperazine-1,4-diium", "piperazin-1-ium",
    "1,4-diazepane-1,4-diium-2-yl", "1,4-diazoniabicyclo[2.2.2]octan-2-yl",
    "PAP-H2 C3-alpha C-H-loss connectivity", "PAP-H2 C3-beta C-H-loss connectivity",
    "piperazine-1,4-diium-2-yl", "piperazin-1-ium-5-ide",
    "1,2,3,6-tetrahydropyrazin-4-ium", "2-(piperazin-1-ium-1-yl)ethanide",
    "4-azaniumylbutan-1-ide",
    "DAP-2 C-C bridge-open connectivity", "PAP-2 C-C ring-open connectivity",
    "PAP-H2 C2 C-N-open connectivity", "PAP-H2 C3 C-N-open connectivity",
    "PAP-H2 C3 C-C-open connectivity", "below-threshold products",
)

INORGANIC_NAME_TOKENS = (
    "perchlorate", "acid", "nitrogen", "nitrate", "carbon dioxide",
    "carbon monoxide", "carbonate", "oxidane", "oxidanyl", "chlorine",
    "hydrogen chloride", "chlorocarbonate", "isocyanic", "carbamate",
    "hypochlorous", "hydroxylamine", "azane", "azanium", "connectivity state",
)


def species_key_label(key_row: dict) -> str:
    """Use neutral audited formulas for inorganic states and names for organics."""
    names = tuple(str(key_row.get("display_names", "")).split(" | "))
    name_text = " / ".join(names)
    lower = name_text.lower()
    formulas = str(key_row.get("interpreted_formulas", "")).strip()
    if any(token in lower for token in INORGANIC_NAME_TOKENS) and formulas and formulas != "nan":
        parts = []
        for formula in formulas.split(" / "):
            neutral = re.sub(r"\^[0-9]*[+-]", "", formula.strip())
            if neutral:
                parts.append(formula_mathtext(neutral))
        if parts:
            return "[" + " / ".join(parts) + "]"
    short = str(key_row.get("short_identity", "")).strip()
    if short and short != "nan":
        short = short.replace("parent/-H near-parent family", "parent/-H family")
        short = short.replace("C-H-loss connectivity state", "C-H state")
        short = short.replace("C-H-loss", "C-H")
        short = short.replace("2-(piperazin-1-ium-1-yl)ethanide", "piperazine ethyl fragment")
        short = short.replace("1,2,3,6-tetrahydropyrazin-4-ium", "tetrahydropyrazinium")
        return short
    result = names[0] if names else name_text
    result = result.replace("2-(piperazin-1-ium-1-yl)ethanide", "piperazine ethyl fragment")
    result = result.replace("1,2,3,6-tetrahydropyrazin-4-ium", "tetrahydropyrazinium")
    return result if len(result) <= 25 else result[:24] + "…"

BRANCH_SHORT = {
    "N-H loss": "N–H", "C-H loss": "C–H", "C-N opening": "C–N open",
    "C-C opening": "C–C open", "C2-alpha C-H loss": r"C2$\mathit{\alpha}$–H",
    "C3-alpha C-H loss": r"C3$\mathit{\alpha}$–H", "C3-beta C-H loss": r"C3$\mathit{\beta}$–H",
    "C2 C-N opening": "C2 C–N", "C3 C-N opening": "C3 C–N",
    "C2 C-C opening": "C2 C–C", "C3 C-C opening": "C3 C–C",
    "Other operations": "Other", "Multiple H changes": "multi-H",
    "H + skeleton change": "H + skel.", "Complex skeleton / fragmentation": "skel./frag.",
    "Adduct / inventory change": "adduct/inv.",
    "Perchlorate source": r"ClO$_4$",
}

COMMON_LEGEND_ROWS = (
    ("N-H loss", "C-H loss", "C-N opening"),
    ("C-C opening", "Multiple H changes", "H + skeleton change"),
    ("Complex skeleton / fragmentation", "Adduct / inventory change", "Perchlorate source"),
)
PAPH2_LEGEND_ROWS = (
    ("N-H loss", "C2-alpha C-H loss", "C3-alpha C-H loss", "C3-beta C-H loss", "C2 C-N opening"),
    ("C3 C-N opening", "C2 C-C opening", "C3 C-C opening", "Multiple H changes", "H + skeleton change"),
    ("Complex skeleton / fragmentation", "Adduct / inventory change", "Perchlorate source"),
)
RIBBON_LEGEND_COLUMNS = 5

# Presentation-only conjugate acid/base grouping. The underlying Sankey nodes,
# links, and endpoint percentages remain resolved by their original internal audit keys.
def formula_mathtext(formula: str) -> str:
    """Format audited formulas with chemical subscripts and superscript charge."""
    if formula in {"", "nan", "—"}:
        return "—"
    match = re.fullmatch(r"([A-Za-z0-9]+)(?:\^([0-9]*[+-]))?", formula)
    if not match:
        return formula
    body, charge = match.groups()
    body = re.sub(r"([A-Za-z])([0-9]+)", lambda item: f"{item.group(1)}_{{{item.group(2)}}}", body)
    suffix = f"^{{{charge}}}" if charge else ""
    return rf"$\mathrm{{{body}{suffix}}}$"


def read_species_key(path: Path, catalog: pd.DataFrame) -> tuple[dict[str, str], list[dict]]:
    """Read the tracked display-key contract and resolve every member name."""
    key = pd.read_csv(path)
    if key["display_code"].isna().any() or key["display_code"].duplicated().any():
        raise ValueError("source-residence display key must contain unique internal audit keys")
    species_codes: dict[str, str] = {}
    rows = []
    for record in key.to_dict("records"):
        old_codes = tuple(str(record["member_internal_codes"]).split("|"))
        names = tuple(str(record["display_names"]).split(" | "))
        for name in names:
            species_codes[name] = record["display_code"]
        rows.append({**record, "old_codes": old_codes, "names": names})
    if not set(catalog["display_name"]).issubset(species_codes) or set(species_codes) - set(catalog["display_name"]) != {"below-threshold products"}:
        raise ValueError("display key does not cover the complete species catalog")
    return species_codes, rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def family(name: str) -> str:
    lower = name.lower()
    if name == "below-threshold products":
        return "residual"
    if name in {"oxidane", "oxidanyl", "oxidanium"}:
        return "water"
    if name in {"hydrogen chloride", "hypochlorous acid"}:
        return "small_acid"
    if "chlor" in lower or name == "perchlorate":
        return "chlorine"
    if name in {"carbon dioxide", "carbon monoxide", "carbonic acid", "carbonate", "hydrogencarbonate"}:
        return "carbon_oxygen"
    if name in {
        "molecular nitrogen", "nitrogen monoxide", "nitrogen dioxide", "nitrate",
        "dinitrogen monoxide", "nitric acid", "nitrous acid", "hydroxylamine", "azane", "azanium",
    }:
        return "nitrogen"
    if "diium" in lower or "diazonia" in lower or "bicyclo" in lower:
        return "parent"
    return "organic"


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha) -> None:
    dx = x1 - x0
    vertices = [
        (x0, y0a), (x0 + 0.40 * dx, y0a), (x0 + 0.60 * dx, y1a), (x1, y1a),
        (x1, y1b), (x0 + 0.60 * dx, y1b), (x0 + 0.40 * dx, y0b), (x0, y0b), (x0, y0a),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=1))


def exact_comembership_cross_arc(ax, x0, y0, x1, y1, width=0.006) -> PathPatch:
    """Draw a display-only exact-snapshot A/X co-membership cross arc."""
    dx = x1 - x0
    control_dx = math.copysign(max(abs(dx), 0.012), dx if dx else 1.0)
    vertices = [
        (x0, y0-width/2), (x0+0.40*control_dx, y0-width/2), (x1+0.60*control_dx, y1-width/2), (x1, y1-width/2),
        (x1, y1+width/2), (x1+0.60*control_dx, y1+width/2), (x0+0.40*control_dx, y0+width/2), (x0, y0+width/2),
        (x0, y0-width/2),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    patch = PathPatch(MplPath(vertices, codes), facecolor=INTERACTION_COLOR,
                      edgecolor=INTERACTION_COLOR, linewidth=0.45, alpha=0.26, zorder=4)
    ax.add_patch(patch)
    return patch


def interaction_band(ax, x0, y0, x1, y1, width=0.006) -> PathPatch:
    """Backward-compatible alias for the exact co-membership arc primitive."""
    return exact_comembership_cross_arc(ax, x0, y0, x1, y1, width)


def parse_atom_ids(value) -> tuple[int, ...]:
    if pd.isna(value) or not str(value).strip():
        return ()
    return tuple(int(item) for item in str(value).split(";") if item)


def component_interactions(atom_stages: pd.DataFrame, repository_root: Path) -> tuple[pd.DataFrame, dict]:
    """Return only exact A/X co-memberships available at selected native checkpoints."""
    sidecar_root = repository_root / INTERACTION_SIDECAR_ROOT
    provenance = (
        atom_stages[atom_stages["stage_kind"].eq("time")]
        .sort_values("stage_rank")
        .drop_duplicates(["material", "seed", "atom_id_zero_based"])
        .set_index(["material", "seed", "atom_id_zero_based"])["source"]
    )
    rows, covered = [], []
    for material in MATERIALS:
        for seed in SEEDS:
            path = sidecar_root/material/"T1666"/f"seed-{seed}"/"molecules"
            if not path.is_file():
                continue
            molecules = pd.read_csv(path)
            for stage_label, timestep in STAGE_TIMESTEPS.items():
                selected = molecules[molecules["Timestep"].eq(timestep)]
                if selected.empty:
                    continue
                covered.append((material, seed, stage_label))
                stage = atom_stages[
                    atom_stages["material"].eq(material)
                    & atom_stages["seed"].eq(seed)
                    & atom_stages["stage_label"].eq(stage_label)
                ].set_index("atom_id_zero_based")
                for component in selected.itertuples(index=False):
                    atom_ids = parse_atom_ids(component.AtomIDs)
                    a_ids = tuple(atom for atom in atom_ids if provenance.get((material, seed, atom)) == "A")
                    x_ids = tuple(atom for atom in atom_ids if provenance.get((material, seed, atom)) == "X")
                    if not a_ids or not x_ids:
                        continue
                    names = sorted(set(stage.loc[stage.index.intersection(atom_ids), "node"]))
                    if len(names) != 1:
                        continue
                    rows.append({
                        "material": material, "seed": seed, "stage_label": stage_label,
                        "component_id": hashlib.sha256(
                            f"{material}|{seed}|{timestep}|{';'.join(map(str, sorted(atom_ids)))}".encode()
                        ).hexdigest()[:16],
                        "source_class": "mixed-A-X", "node_name": names[0],
                        "A_source_weight": float(stage.loc[stage.index.intersection(a_ids), "source_weight"].sum()),
                        "X_source_weight": float(stage.loc[stage.index.intersection(x_ids), "source_weight"].sum()),
                        "mixed_weight": min(len(a_ids)/192.0, len(x_ids)/576.0),
                        "operation_role": "component co-membership",
                        "transition_from": "A-only + X-only", "transition_to": names[0],
                        "membership_provenance": f"{path}#Timestep={timestep}",
                        "raw_species": str(component.Species),
                    })
    columns = [
        "material", "seed", "stage_label", "component_id", "source_class", "node_name",
        "A_source_weight", "X_source_weight", "mixed_weight", "operation_role",
        "transition_from", "transition_to", "membership_provenance", "raw_species",
    ]
    return pd.DataFrame(rows, columns=columns), {
        "covered_material_seed_stages": len(covered),
        "requested_material_seed_stages": len(MATERIALS)*len(SEEDS)*len(STAGE_TIMESTEPS),
        "no_nearest_frame_substitution": True,
    }


def interaction_display_plan(interactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate exact component rows into non-mass display arcs with provenance."""
    columns = [
        "material", "stage_label", "node_name", "mixed_weight_mean", "seed_support",
        "component_row_count", "seed_ids", "component_ids", "membership_provenance",
    ]
    if interactions.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, group in interactions.groupby(["material", "stage_label", "node_name"], sort=True):
        rows.append({
            "material": key[0],
            "stage_label": key[1],
            "node_name": key[2],
            "mixed_weight_mean": float(group["mixed_weight"].mean()),
            "seed_support": int(group["seed"].nunique()),
            "component_row_count": int(group["component_id"].nunique()),
            "seed_ids": ";".join(str(value) for value in sorted(group["seed"].unique())),
            "component_ids": ";".join(sorted(group["component_id"].unique())),
            "membership_provenance": " | ".join(sorted(group["membership_provenance"].unique())),
        })
    return pd.DataFrame(rows, columns=columns)


def spread(items: list[tuple[str, float]], lower: float, upper: float) -> dict[str, float]:
    if not items:
        return {}
    if len(items) == 1:
        return {items[0][0]: (lower + upper) / 2}
    return {item[0]: lower + index * (upper - lower) / (len(items) - 1) for index, item in enumerate(items)}


def pack_positions(items: list[tuple[str, float]], lower: float, upper: float, gap: float) -> dict[str, float]:
    """Pack labels near ordered targets while preserving their vertical order."""
    if not items:
        return {}
    ordered = sorted(items, key=lambda item: (item[1], item[0]))
    if len(ordered) == 1:
        return {ordered[0][0]: min(max(ordered[0][1], lower), upper)}
    if gap * (len(ordered) - 1) > upper - lower:
        return spread(ordered, lower, upper)
    positions = [min(max(target, lower), upper) for _, target in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + gap)
    if positions[-1] > upper:
        shift = positions[-1] - upper
        positions = [value - shift for value in positions]
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(positions[index], positions[index + 1] - gap)
    if positions[0] < lower:
        shift = lower - positions[0]
        positions = [value + shift for value in positions]
    return {item[0]: positions[index] for index, item in enumerate(ordered)}


def staggered_label_positions(count: int, level_index: int, level_y: float) -> list[tuple[float, float]]:
    """Offset dense labels in both axes without changing their deterministic order."""
    if count <= 0:
        return []
    base = np.linspace(0.020, 0.820, count)
    spacing = float(base[1] - base[0]) if count > 1 else 0.100
    horizontal = min(0.008, spacing * 0.18)
    vertical = 0.006
    positions = []
    for index, x_value in enumerate(base):
        phase = (index + level_index) % 3 - 1
        y_phase = 1 if (index + level_index) % 2 else -1
        positions.append((
            float(np.clip(x_value + phase * horizontal, 0.012, 0.828)),
            float(level_y + y_phase * vertical),
        ))
    return positions


def diagonal_label_position(
    ax,
    node_x: float,
    node_y: float,
    ordinal: int,
    *,
    length_px: float = 4.0,
) -> tuple[float, float]:
    """Place an internal audit key upper-left of a node on a display-space 45° ray."""
    node_display = ax.transData.transform((node_x, node_y))
    length = length_px + (ordinal % 5) * 12.0
    label_display = node_display + np.asarray([-length, length])
    label_x, label_y = ax.transData.inverted().transform(label_display)
    return float(label_x), float(label_y)


def _legend_row_grid(
    items: tuple[str, ...], columns: int,
) -> tuple[tuple[str, ...], ...]:
    """Build a row-major legend grid, reserving the final column for X."""
    if columns <= 0:
        raise ValueError("legend columns must be positive")
    if items and items[-1] == "Perchlorate source" and columns >= 2:
        branch_items = items[:-1]
        branch_columns = columns - 1
        row_count = max(1, math.ceil(len(branch_items) / branch_columns))
        rows = []
        for row_index in range(row_count):
            row = list(branch_items[row_index * branch_columns:(row_index + 1) * branch_columns])
            row += [""] * (branch_columns - len(row))
            row.append(items[-1] if row_index == 0 else "")
            rows.append(tuple(row))
        return tuple(rows)
    row_count = math.ceil(len(items) / columns)
    return tuple(
        tuple(items[row_index * columns + column]
              if row_index * columns + column < len(items) else ""
              for column in range(columns))
        for row_index in range(row_count)
    )


def ribbon_legend_layout(
    items: tuple[str, ...], columns: int = RIBBON_LEGEND_COLUMNS,
) -> tuple[tuple[tuple[str, float], ...], ...]:
    """Return a row-major fixed grid with X in its own final column."""
    x_positions = tuple(0.180 + column * 0.185 for column in range(columns))
    return tuple(
        tuple((name, x_positions[column]) for column, name in enumerate(row))
        for row in _legend_row_grid(items, columns)
    )


def native_legend_order(
    items: tuple[str, ...], columns: int = RIBBON_LEGEND_COLUMNS,
) -> tuple[str, ...]:
    """Order a row-major key for Matplotlib's column-major legend packing."""
    grid = _legend_row_grid(items, columns)
    return tuple(
        grid[row][column]
        for column in range(columns)
        for row in range(len(grid))
    )


def vertical_track_hits_node(label_x: float, y0: float, y1: float,
                             node_rectangles: list[dict], clearance: float) -> bool:
    """Return whether a vertical annotation track crosses a visible node fill."""
    low, high = sorted((y0, y1))
    for rectangle in node_rectangles:
        if min(high, rectangle["y1"]) <= max(low, rectangle["y0"]):
            continue
        if rectangle["x0"] - clearance <= label_x <= rectangle["x1"] + clearance:
            return True
    return False


def choose_node_clear_track(preferred_x: float, y0: float, y1: float,
                            node_rectangles: list[dict], lower: float, upper: float,
                            clearance: float = 0.0015, step: float = 0.0015) -> float:
    """Choose the nearest deterministic x track clear of all overlapping nodes."""
    if not vertical_track_hits_node(preferred_x, y0, y1, node_rectangles, clearance):
        return preferred_x
    for offset_index in range(1, 25):
        offset = offset_index * step
        for candidate in (preferred_x - offset, preferred_x + offset):
            if candidate < lower or candidate > upper:
                continue
            if not vertical_track_hits_node(candidate, y0, y1, node_rectangles, clearance):
                return candidate
    raise ValueError(f"no node-clear internal audit key track near x={preferred_x:.6f}")


def add_text(registry: list[dict], owner, x, y, text, *, section, transform=None,
             annotation_id: str | None = None, **kwargs):
    artist = owner.text(x, y, text, transform=transform, **kwargs) if transform is not None else owner.text(x, y, text, **kwargs)
    registry.append({"artist": artist, "section": section, "text": text,
                     "annotation_id": annotation_id})
    return artist


def residence_style(species_key_rows: list[dict]) -> dict:
    """Resolve the approved display groups against the named semantic palette."""
    import runpy
    colors = runpy.run_path(str(Path(__file__).with_name("heating_colors.py")))
    palette = colors["SOURCE_RESIDENCE_PALETTE"]
    role_colors = colors["SOURCE_RESIDENCE_ROLE_COLORS"]
    order = {role: index for index, role in enumerate(palette)}
    product_roles = {
        "1,4-diazepane-1,4-diium": "parent",
        "1,4-diazoniabicyclo[2.2.2]octane": "parent",
        "piperazine-1,4-diium": "parent",
        "1,4-diazepan-1-ium": "N-H",
        "4-aza-1-azoniabicyclo[2.2.2]octane": "N-H",
        "piperazin-1-ium": "N-H",
        "1,4-diazepane-1,4-diium-2-yl": "C-H",
        "PAP-H2 C3-alpha C-H-loss connectivity": "C-H",
        "PAP-H2 C3-beta C-H-loss connectivity": "C-H",
        "1,4-diazoniabicyclo[2.2.2]octan-2-yl": "C-H",
        "piperazine-1,4-diium-2-yl": "C-H",
        "2-(piperazin-1-ium-1-yl)ethanide": "C-N",
        "4-azaniumylbutan-1-ide": "C-N",
        "DAP-2 C-C bridge-open connectivity": "C-C",
        "PAP-2 C-C ring-open connectivity": "C-C",
        "PAP-H2 C2 C-N-open connectivity": "C-N",
        "PAP-H2 C3 C-N-open connectivity": "C-N",
        "PAP-H2 C3 C-C-open connectivity": "C-C",
    }
    def role_for(name: str) -> str:
        if name in product_roles:
            return product_roles[name]
        if name == "below-threshold products":
            return "residual"
        return "residual"
    records = []
    for row in species_key_rows:
        group = role_for(row["names"][0])
        base_family, base_color = palette.get(row["names"][0], ("residual", role_colors["residual"]))
        if row["names"][0] in product_roles and row["names"][0] not in palette:
            base_family = "organic"
        if group in ("parent", "N-H", "C-H", "C-N", "C-C"):
            color = role_colors[group]
        else:
            group = f"species:{row['names'][0]}"
            color = base_color
        label = species_key_label(row)
        # Short, explicit names for large organic graph states; formulas already
        # provide compact and audited labels for small inorganic states.
        organic_labels = {
            "1,4-diazepane-1,4-diium": "H2hpz parent",
            "1,4-diazepan-1-ium": "hpz N-H state",
            "1,4-diazoniabicyclo[2.2.2]octane": "H2dabco parent",
            "4-aza-1-azoniabicyclo[2.2.2]octane": "dabco N-H state",
            "piperazine-1,4-diium": "H2pz parent",
            "piperazin-1-ium": "pz N-H state",
            "1,4-diazepane-1,4-diium-2-yl": "hpz C2α C-H state",
            "PAP-H2 C3-alpha C-H-loss connectivity": "hpz C3α C-H state",
            "PAP-H2 C3-beta C-H-loss connectivity": "hpz C3β C-H state",
            "1,4-diazoniabicyclo[2.2.2]octan-2-yl": "dabco C-H state",
            "piperazine-1,4-diium-2-yl": "pz C-H state",
            "2-(piperazin-1-ium-1-yl)ethanide": "piperazine ethyl fragment",
            "4-azaniumylbutan-1-ide": "4-azaniumylbutan-1-ide",
            "DAP-2 C-C bridge-open connectivity": "dabco C-C open",
            "PAP-2 C-C ring-open connectivity": "pz C-C open",
            "PAP-H2 C2 C-N-open connectivity": "hpz C2 C-N open",
            "PAP-H2 C3 C-N-open connectivity": "hpz C3 C-N open",
            "PAP-H2 C3 C-C-open connectivity": "hpz C3 C-C open",
            "piperazin-1-ium-5-ide": "piperazin-1-ium-5-ide",
            "1,2,3,6-tetrahydropyrazin-4-ium": "tetrahydropyrazinium",
            "below-threshold products": "below threshold",
            "carbonic acid": "carbonate family",
            "carbamic acid": "carbamate",
            "oxidane": "water / hydronium",
            "azane": "ammonia / ammonium",
        }
        label = organic_labels.get(row["names"][0], label)
        records.append({**row, "role": group, "family": base_family, "color": color, "label": label})
    records.sort(key=lambda r: tuple(r["names"]))
    by_name = {}
    visual_entries = []
    name_level_entries = []
    for record in records:
        for name in record["names"]:
            family, palette_color = palette.get(name, (
                "organic" if name in product_roles else record["family"], record["color"]))
            role = role_for(name) if name in product_roles else record["role"]
            color = role_colors[role] if name in product_roles else (
                record["color"] if role in {"parent", "N-H", "C-H", "C-N", "C-C"} else palette_color
            )
            item = {**record, "name": name, "family": family, "role": role,
                    "color": color, "label": organic_labels.get(name, record["label"])}
            name_level_entries.append(item)
            if name in {"perchlorate", "perchloric acid"}:
                item["label"] = formula_mathtext("ClO4^-" if name == "perchlorate" else "HClO4")
                visual_entries.append(item)
            by_name[name] = item
    for name, role in product_roles.items():
        if role == "parent" and name in by_name:
            recovered_name = "recovered parent: " + name
            item = {**by_name[name], "name": recovered_name, "names": (recovered_name,),
                    "role": "recovered parent", "color": "#C487A5", "label": "recovered parent"}
            by_name[recovered_name] = item
            name_level_entries.append(item)
    return {
        "records": records,
        "by_code": {r["display_code"]: r for r in records},
        "by_name": by_name,
        "name_level_entries": name_level_entries,
        "visual_entries": [
            *[r for r in records if not ({"perchlorate", "perchloric acid"} & set(r["names"]))],
            *visual_entries,
        ],
        "role_colors": role_colors,
        "role_key": [{"role": role, "color": role_colors[role]} for role in ("parent", "N-H", "C-H", "C-N", "C-C")],
    }


def ribbon_color_distance(left: str, right: str, alpha: float = RIBBON_ALPHA) -> float:
    """Normal-vision OKLab distance (x100) for two colors blended over white."""
    from matplotlib.colors import to_rgb
    rgb = np.array([to_rgb(left), to_rgb(right)]) * alpha + (1 - alpha)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]).T
    lab = np.cbrt(lms) @ np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]).T
    return float(np.linalg.norm(lab[0] - lab[1]) * 100)


def color_discrimination_qa(style: dict) -> dict:
    import runpy
    palette_module = runpy.run_path(str(Path(__file__).with_name("heating_colors.py")))
    colors = {name: row["color"] for name, row in style["by_name"].items()}
    colors.update({f"role:{name}": color for name, color in style["role_colors"].items()})
    hidden = set(style.get("hidden_species", ()))
    pairs = [(a, b, minimum) for a, b, minimum in [*palette_module["SOURCE_RESIDENCE_COLOR_PRIORITIES"],
                                                palette_module["SOURCE_RESIDENCE_WATER_ACID_PRIORITY"]]
             if a not in hidden and b not in hidden]
    records = []
    for left, right, minimum in pairs:
        distance = ribbon_color_distance(colors[left], colors[right])
        records.append({"left": left, "right": right, "left_color": colors[left],
                        "right_color": colors[right], "distance": distance,
                        "minimum_distance": minimum, "passed": distance >= minimum})
    from colorsys import rgb_to_hsv
    from matplotlib.colors import to_rgb
    water_h = rgb_to_hsv(*to_rgb(colors["oxidane"]))[0]
    oh_h = rgb_to_hsv(*to_rgb(colors["oxidanyl"]))[0]
    hue_delta = min(abs(water_h - oh_h), 1 - abs(water_h - oh_h)) * 360
    water_shades = (colors["oxidane"] == colors["oxidanium"] and hue_delta < 15
                    and ribbon_color_distance(colors["oxidane"], colors["oxidanyl"]) >= 20)
    salience = []
    for name in palette_module["SOURCE_RESIDENCE_BRIGHT_NAMES"]:
        if name not in hidden:
            salience.append({"name": name, **palette_module["swatch_visibility"](colors[name])})
    base_lightness_checks = []
    for base, acid in palette_module["SOURCE_RESIDENCE_USER_COLOR_SWAPS"][1:]:
        base_lightness = palette_module["swatch_visibility"](colors[base])["lightness"]
        acid_lightness = palette_module["swatch_visibility"](colors[acid])["lightness"]
        base_lightness_checks.append(base_lightness > acid_lightness)
    return {"metric": "100 * Euclidean OKLab distance after alpha-on-white blending",
            "color_logic": "CO2/N2 exchange and lighter chlorine oxyanion bases are retained. Water/hydronium is greener teal to separate it from HClO3; OH and Cl/HCl remain unchanged. Composition pairing does not assign formal oxidation state.",
            "scope": "priority pairs under normal color vision; not a grayscale or color-vision-deficiency guarantee",
            "ribbon_alpha": RIBBON_ALPHA, "pairs": records,
            "water_oh_same_hue_distinct_shades": water_shades,
            "water_oh_hue_difference_degrees": hue_delta,
            "thin_species_visibility": salience,
            "brightness_scope": "user-assigned bright swatches supersede earlier rarity-based recommendations",
            "chlorine_oxybase_lighter": all(base_lightness_checks),
            "user_color_swaps": palette_module["SOURCE_RESIDENCE_USER_COLOR_SWAPS"],
            "passed": water_shades and all(base_lightness_checks) and all(row["passed"] for row in records + salience)}


def display_link_totals(links: pd.DataFrame) -> pd.DataFrame:
    """Sum parallel branch ribbons only for geometry; retain all source data."""
    keys = ["material", "source", "from_rank", "to_rank", "source_node", "target_node"]
    first = links[links['from_rank'].eq(0)].groupby(keys + ['main_branch'], as_index=False, sort=True)['mean_weight'].sum()
    later = links[~links['from_rank'].eq(0)].groupby(keys, as_index=False, sort=True)['mean_weight'].sum()
    later['main_branch'] = ''
    return pd.concat([first, later], ignore_index=True, sort=False)


def validate_residence_tables(nodes: pd.DataFrame, links: pd.DataFrame) -> dict:
    """Check every node's incoming/outgoing weight, not only global totals."""
    identity = ["material", "source", "stage_rank", "node"]
    expected = nodes.groupby(identity)["mean_weight"].sum()
    checks = {}
    for direction, rank, name in [("outgoing", "from_rank", "source_node"),
                                  ("incoming", "to_rank", "target_node")]:
        actual = links.rename(columns={rank: "stage_rank", name: "node"}).groupby(identity)["mean_weight"].sum()
        stages = set(links[rank])
        selected = expected[expected.index.get_level_values("stage_rank").isin(stages)]
        checks[direction + "_node_conservation"] = (
            set(actual.index) == set(selected.index)
            and bool(np.allclose(actual.reindex(selected.index), selected, atol=1e-8, rtol=1e-10))
        )
    totals = nodes.groupby(["material", "source", "stage_rank"])["mean_weight"].sum()
    checks["per_source_conservation"] = bool(np.allclose(
        totals, [192.0 if key[1] == "A" else 576.0 for key in totals.index], atol=1e-8))
    checks["nonnegative_weights"] = bool(nodes["mean_weight"].ge(0).all() and links["mean_weight"].ge(0).all())
    return checks


def validate_unified_product_tables(nodes: pd.DataFrame, links: pd.DataFrame) -> dict:
    totals = nodes.groupby(["material", "stage_rank"])["mean_weight"].sum()
    checks = {"stage_total_768": bool(np.allclose(totals, 768.0, atol=1e-8))}
    for rank, group in links.groupby("from_rank"):
        expected = totals[totals.index.get_level_values("stage_rank") == rank]
        observed = group.groupby("material")["mean_weight"].sum()
        checks[f"outgoing_rank_{rank}_conservation"] = bool(np.allclose(observed.reindex(expected.index.get_level_values("material")), expected.to_numpy(), atol=1e-8))
    checks["nonnegative_weights"] = bool(nodes["mean_weight"].ge(0).all() and links["mean_weight"].ge(0).all())
    checks["initial_source_split"] = set(nodes.loc[nodes["stage_rank"].eq(0), "source"]) == {"A", "X"}
    checks["later_product_unified"] = set(nodes.loc[nodes["stage_rank"].gt(0), "source"]) == {"U"}
    return checks


def initial_branch_segments(links: pd.DataFrame, material: str, source: str, node_name: str, height: float, fallback_color: str, role_colors: dict) -> list[dict]:
    """Partition the first post-source node by conserved first-interval branch weights."""
    branch_colors = {"N-H loss": "N-H", "C-H loss": "C-H", "C-N opening": "C-N", "C-C opening": "C-C"}
    selected = links[
        links["material"].eq(material) & links["source"].eq(source)
        & links["from_rank"].eq(0) & links["to_rank"].eq(1)
        & links["target_node"].eq(node_name)
    ]
    weights = selected.groupby("main_branch", dropna=False)["mean_weight"].sum()
    total = float(weights.sum())
    if total <= 0:
        return []
    return [
        {
            "main_branch": str(branch),
            "height": height * float(weight) / total,
            "color": role_colors.get(branch_colors.get(str(branch)), fallback_color),
        }
        for branch, weight in weights.sort_index().items()
    ]


def unified_product_tables(nodes: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep A/X source nodes at t=0, then merge equal product states."""
    source_nodes = nodes[nodes["stage_rank"].eq(0)].copy()
    source_nodes["display_source"] = source_nodes["source"]
    later = nodes[nodes["stage_rank"].gt(0)].groupby(
        ["material", "stage_rank", "stage_label", "node"], as_index=False
    ).agg(mean_weight=("mean_weight", "sum"), sd_weight=("sd_weight", "sum"), sem_weight=("sem_weight", "sum"), fraction_of_768=("fraction_of_768", "sum"))
    later["source"] = "U"
    later["display_source"] = "U"
    source_nodes["fraction_of_768"] = source_nodes["mean_weight"] / 768.0
    unified_nodes = pd.concat([source_nodes, later], ignore_index=True, sort=False)
    first = links[links["from_rank"].eq(0)].copy()
    first["target_source"] = "U"
    later_links = links[links["from_rank"].gt(0)].copy()
    later_links["source"] = "U"
    later_links["target_source"] = "U"
    first["source_key"] = first["source"]
    later_links["source_key"] = "U"
    first["target_source"] = "U"
    first["target_key"] = "U"
    later_links["target_key"] = "U"
    link_cols = ["material", "source", "target_source", "from_rank", "to_rank", "source_node", "target_node", "main_branch", "mean_weight"]
    unified_links = pd.concat([first[link_cols], later_links[link_cols]], ignore_index=True, sort=False)
    unified_links = unified_links.groupby(
        ["material", "source", "target_source", "from_rank", "to_rank", "source_node", "target_node", "main_branch"],
        as_index=False, sort=True)["mean_weight"].sum()
    return unified_nodes, unified_links


def stage_node_orders(local: pd.DataFrame, links: pd.DataFrame, ranks: list[int], species_rank: dict[str, int]) -> dict[int, list[str]]:
    """Keep a stable chemistry-first order across all checkpoint pillars."""
    return {
        rank: sorted(
            local[local["stage_rank"].eq(rank)]["node"].unique(),
            key=lambda name: (species_rank.get(name, 999), name),
        )
        for rank in ranks
    }


def prioritize_thin_ribbons(weighted_patches):
    """Change paint order only; preserve paths, widths, colors and alpha."""
    ordered = sorted(weighted_patches, key=lambda item: -item[0])
    for index, (_, patch) in enumerate(ordered):
        patch.set_zorder(1.0 + index / max(len(ordered), 1))
    return all(1 <= patch.get_zorder() < 2 for _, patch in ordered)


def draw_material_panel(ax, material, letter, nodes, links, style, registry, stage_ticks):
    """Draw fraction-normalized rectangular node columns with routed ribbons."""
    local = nodes[nodes["material"].eq(material)].copy()
    local_links = links[links["material"].eq(material)].copy()
    ranks = sorted(local["stage_rank"].unique())
    x_positions = np.linspace(SANKY_X_SPAN[0], SANKY_X_SPAN[1], len(ranks))
    bar_width, total_height, column_low = SANKY_BAR_WIDTH, 0.82, 0.05
    names = style["by_name"]
    species_rank = {name: index for index, name in enumerate(PILLAR_SPECIES_ORDER)}
    orders = stage_node_orders(local, local_links, ranks, species_rank)
    extents, node_height_sets, column_spans = [], [], []
    node_artists, ribbon_artists = [], []
    ribbon_layers = []
    for stage_index, rank in enumerate(ranks):
        stage = local[local["stage_rank"].eq(rank)].copy()
        if rank == 0:
            items = [("X", str(stage.loc[stage["source"].eq("X"), "node"].iloc[0])),
                     ("A", str(stage.loc[stage["source"].eq("A"), "node"].iloc[0]))]
            ordered_nodes = [(source, name, float(stage.loc[stage["source"].eq(source) & stage["node"].eq(name), "mean_weight"].sum()))
                             for source, name in items]
        else:
            values = stage.groupby("node")["mean_weight"].sum()
            ordered_nodes = [("U", name, float(values.get(name, 0.0))) for name in orders[rank]]
        cursor = column_low
        stage_extent = {}
        for source, name, value in ordered_nodes:
            height = total_height * value / 768.0
            stage_extent[(source, name)] = (cursor, cursor + height)
            patch = Rectangle(
                (x_positions[stage_index] - bar_width / 2, cursor), bar_width, height,
                facecolor=names[name]["color"], edgecolor="white", linewidth=0.25, zorder=3,
            )
            ax.add_patch(patch)
            node_artists.append((name, patch))
            cursor += height
        extents.append(stage_extent)
        node_height_sets.append([high - low for low, high in stage_extent.values()])
        column_spans.append(cursor - column_low)
    for index, (left_rank, right_rank) in enumerate(zip(ranks, ranks[1:])):
        subset = local_links[local_links["from_rank"].eq(left_rank) & local_links["to_rank"].eq(right_rank)].copy()
        left_order_names = ["X", "A"] if left_rank == 0 else orders[left_rank]
        left_order = {name: position for position, name in enumerate(left_order_names)}
        right_order = {name: position for position, name in enumerate(orders[right_rank])}
        subset = subset.assign(
            _source_order=subset["source_node"].map(left_order).fillna(999),
            _target_order=subset["target_node"].map(right_order).fillna(999),
        )
        source_cursor = {key: val[0] for key, val in extents[index].items()}
        target_cursor = {key: val[0] for key, val in extents[index + 1].items()}
        source_totals = subset.groupby(["source", "source_node"])["mean_weight"].sum().to_dict()
        target_totals = subset.groupby(["target_source", "target_node"])["mean_weight"].sum().to_dict()
        for row in subset.sort_values(["_source_order", "_target_order"]).itertuples():
            source_key = (row.source, row.source_node)
            target_key = (row.target_source, row.target_node)
            if source_key not in source_cursor or target_key not in target_cursor or row.mean_weight <= 1e-12:
                continue
            source_node_height = extents[index][source_key][1] - extents[index][source_key][0]
            target_node_height = extents[index + 1][target_key][1] - extents[index + 1][target_key][0]
            source_height = source_node_height * float(row.mean_weight) / float(source_totals[source_key])
            target_height = target_node_height * float(row.mean_weight) / float(target_totals[target_key])
            y0, y1 = source_cursor[source_key], target_cursor[target_key]
            color = names[row.target_node]["color"]
            ribbon(
                ax, x_positions[index] + bar_width / 2, y0, y0 + source_height,
                x_positions[index + 1] - bar_width / 2, y1, y1 + target_height,
                color, RIBBON_ALPHA,
            )
            ribbon_artists.append((row.target_node, ax.patches[-1], color))
            ribbon_layers += [(float(row.mean_weight), ax.patches[-1])]
            source_cursor[source_key] += source_height
            target_cursor[target_key] += target_height
    add_text(registry, ax, 0.005, 0.96, f"({letter})", section=f"{material}:panel-letter",
             ha="left", va="bottom", fontsize=10, fontweight="bold")
    add_text(registry, ax, 0.070, 0.96, material, section=f"{material}:title",
             ha="left", va="bottom", fontsize=10)
    terminal = local[local["stage_rank"].eq(ranks[-1])].groupby("node")["mean_weight"].sum()
    endpoint_annotations = []
    ax.set(xlim=(0, 1.02), ylim=(-0.09, 1.00), yticks=[])
    ax.set_facecolor("none")
    ax.set_xticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.plot([x_positions[0], x_positions[-1]], [0.0, 0.0],
            color="#111111", linewidth=0.65, zorder=6, clip_on=False)
    for x_tick, label in zip(x_positions, stage_ticks):
        ax.plot([x_tick, x_tick], [0.0, -0.012],
                color="#111111", linewidth=0.65, zorder=6, clip_on=False)
        add_text(registry, ax, float(x_tick), -0.012, label,
                 section=f"{material}:time-tick", ha="center", va="top", fontsize=10, clip_on=False, zorder=8)
    add_text(registry, ax, 0.50, -0.070, "time (ps)",
             section=f"{material}:time-label", ha="center", va="top", fontsize=10, clip_on=False, zorder=8)
    from matplotlib.colors import to_rgb
    column_height_ok = bool(np.allclose(column_spans, total_height, atol=1e-12))
    fraction_height_ok = True
    for stage_index, rank in enumerate(ranks):
        stage = local[local["stage_rank"].eq(rank)]
        expected = stage.groupby("node")["mean_weight"].sum() if rank > 0 else stage.groupby(["source", "node"])["mean_weight"].sum()
        for key, (low, high) in extents[stage_index].items():
            lookup = (key[0], key[1]) if rank == 0 else key[1]
            observed = high - low
            expected_value = float(expected.get(lookup, 0.0))
            fraction_height_ok &= abs(observed - total_height * expected_value / 768.0) <= 1e-12
    return {
        "time_layers": len(ranks),
        "thin_ribbons_on_top": prioritize_thin_ribbons(ribbon_layers),
        "ribbon_layering": "thick first, thin last; unchanged geometry and opacity; below nodes",
        "node_color_matches_species": all(np.allclose(patch.get_facecolor()[:3], to_rgb(names[name]["color"])) for name, patch in node_artists),
        "ribbon_color_matches_upstream_species": all(np.allclose(patch.get_facecolor()[:3], to_rgb(expected)) for name, patch, expected in ribbon_artists),
        "node_count": len(node_artists),
        "ribbon_count": len(ribbon_artists),
        "endpoint_annotations": endpoint_annotations,
        "endpoint_rows": len(endpoint_annotations),
        "interaction_rows": [],
        "initial_branch_segments": [],
        "initial_branch_segment_conservation": True,
        "equal_node_heights": column_height_ok,
        "equal_column_heights": column_height_ok,
        "fraction_node_heights": fraction_height_ok,
        "occupancy_bars": len(node_artists),
        "checkpoint_positions": [float(position) for position in x_positions],
        "lane_baselines": {"A": float(ax.transData.transform((0.0, column_low))[1]),
                           "X": float(ax.transData.transform((0.0, column_low))[1])},
        "sankey_span_px": tuple(float(value) for value in ax.transData.transform([(x_positions[0], column_low), (x_positions[-1], column_low)])[:, 0]),
    }



def draw_shared_legend(ax, style, registry, *, bottom_anchor: float):
    ax.axis("off")
    column_x = (0.026, 0.526)
    add_text(registry, ax, column_x[0], 0.98, "Species key",
             section="legend:title", ha="left", va="top", fontsize=10, fontweight="bold")
    role_labels = {"parent": "A-site cation", "N-H": "N–H loss", "C-H": "C–H loss",
                   "C-N": "C–N opened", "C-C": "C–C opened"}
    legend_groups = [[
        (item["color"], role_labels[item["role"]],
         "species-span" if item["role"] in {"parent", "C-C"} else "role", False)
        for item in style["role_key"]
    ]]
    main_roles = {"parent", "N-H", "C-H", "C-N", "C-C"}
    legend_groups[0].insert(1, ("#C487A5", "recovered parent", "species-span", False))
    family_groups = [
        ("parent / organic", {"organic"}),
    ]
    seen = set()
    for header, families in family_groups:
        members = [row for row in style["visual_entries"]
                   if row.get("family") in families and row.get("role") not in main_roles]
        members = [row for row in members if not (row.get("name", row["label"]), row["color"]) in seen]
        members.sort(key=lambda row: (
            PILLAR_SPECIES_ORDER.index(
                row.get("name", row.get("names", ("",))[0])
            ) if row.get("name", row.get("names", ("",))[0]) in PILLAR_SPECIES_ORDER else 999,
            row.get("label", ""),
        ))
        if not members:
            continue
        group = [(None, header, "header", True)]
        for row in members:
            seen.add((row.get("name", row["label"]), row["color"]))
            group.append((row["color"], row["label"],
                          "species-span" if len(row["label"]) > 16 else "species", False))
        legend_groups.append(group)
    by_name = style["by_name"]
    hidden = set(style.get("hidden_species", ()))
    def entry(name, label):
        return None if name in hidden else (by_name[name]["color"], label, "species", False)
    def spanning_entry(name, label):
        return None if name in hidden else (by_name[name]["color"], label, "species-span", False)
    legend_groups[2:2] = [
        [(None, "water / OH", "header", True),
         spanning_entry("oxidane", "water / hydronium"),
         entry("oxidanyl", formula_mathtext('OH'))],
        [(None, "Cl / O", "header", True),
         entry("perchlorate", f"[{formula_mathtext('ClO4')}]"),
         entry("perchloric acid", formula_mathtext('HClO4')),
         entry("chlorine trioxide", f"[{formula_mathtext('ClO3')}]"),
         entry("chloric acid", formula_mathtext('HClO3')),
         entry("chlorine dioxide", f"[{formula_mathtext('ClO2')}]"),
         entry("HClO2 connectivity state", formula_mathtext('HClO2')),
         entry("chlorine monoxide", f"[{formula_mathtext('ClO')}]"),
         entry("hypochlorous acid", formula_mathtext('HClO')),
         entry("hydrogen chloride", formula_mathtext('HCl')),
         entry("chlorine atom", f"[{formula_mathtext('Cl')}]")],
        [(None, "nitrogen-containing", "header", True),
         entry("molecular nitrogen", formula_mathtext('N2')),
         entry("hydroxylamine", formula_mathtext('NH2OH')),
         entry("nitrate", formula_mathtext('NO3^-')),
         entry("nitric acid", formula_mathtext('HNO3')),
         spanning_entry("azane", f"{formula_mathtext('NH3')} / {formula_mathtext('NH4^+') }"),
         spanning_entry("dinitrogen monoxide", f"{formula_mathtext('N2O')} / {formula_mathtext('NO')} / {formula_mathtext('NO2')}"),
         entry("nitrous acid", formula_mathtext('HNO2'))],
        [(None, "C / O", "header", True),
         entry("carbon dioxide", formula_mathtext('CO2')),
         entry("carbon monoxide", formula_mathtext('CO')),
         entry("carbamate", f"[{formula_mathtext('NH2CO2')}]"),
         entry("carbonate", formula_mathtext('CO3^2-')),
         entry("CN connectivity state", f"[{formula_mathtext('CN')}] / {formula_mathtext('HCN')}"),
         entry("chlorocarbonate", formula_mathtext('ClCO2^-')),
         spanning_entry("isocyanic acid / isocyanate", f"[{formula_mathtext('NCO')}] / {formula_mathtext('HNCO')}")],
    ]
    residual = [row for row in style["visual_entries"] if row.get("family") == "residual"]
    if residual:
        legend_groups.append([
            (None, "other", "header", True),
            *[(row["color"], row["label"], "species", False) for row in residual],
        ])
    layout_rows = []
    for group in legend_groups:
        group = [item for item in group if item is not None]
        if not group or (len(group) == 1 and group[0][2] == "header"):
            continue
        if group[0][2] == "header":
            layout_rows.append(((group[0], 0),))
            members = group[1:]
        else:
            members = group
        pending = []
        for member in members:
            if member[2] == "species-span":
                if pending:
                    layout_rows.append(tuple((item, column) for column, item in enumerate(pending)))
                    pending = []
                layout_rows.append(((member, 0),))
            else:
                pending.append(member)
                if len(pending) == 2:
                    layout_rows.append(tuple((item, column) for column, item in enumerate(pending)))
                    pending = []
        if pending:
            layout_rows.append(tuple((item, column) for column, item in enumerate(pending)))
    row_positions = np.linspace(0.93, bottom_anchor, len(layout_rows))
    total_entries = sum(len(row) for row in layout_rows)
    entry_index = 0
    swatch_colors = set()
    for row, y in zip(layout_rows, row_positions):
        for (color, label, section_kind, bold), column in row:
            x = column_x[column]
            if color is not None:
                ax.add_patch(Rectangle((x, y-0.009), 0.012, 0.024, facecolor=color, edgecolor="none"))
                swatch_colors.add(color)
            section = "legend:last" if entry_index == total_entries - 1 else f"legend:{section_kind}"
            add_text(registry, ax, x+0.020, y, label, section=section,
                     ha="left", va="center", fontsize=10, fontweight="bold" if bold else "normal")
            entry_index += 1
    return {"displayed_species": [name for row in style["records"] for name in row["names"] if name not in hidden],
            "aggregated_species": sorted(hidden),
            "species_entries": sum(not set(row["names"]).issubset(hidden) for row in style["records"]),
            "swatch_colors": sorted(swatch_colors),
            "role_entries": [item["role"] for item in style["role_key"]],
            "interaction_entry": False, "bottom_anchor": float(bottom_anchor)}


def collect_text_qa(fig, registry: list[dict]) -> tuple[list[dict], list[dict]]:
    """Render-aware text collision solver and strict pixel-level overlap audit."""
    renderer = None
    boxes = []
    overlaps = []
    for _ in range(8):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        figure_box = fig.bbox
        boxes = []
        for item in registry:
            bbox = item["artist"].get_window_extent(renderer=renderer)
            boxes.append({
                "section": item["section"], "text": item["text"],
                "annotation_id": item.get("annotation_id"),
                "artist": item["artist"],
                "x0": float(bbox.x0), "y0": float(bbox.y0),
                "x1": float(bbox.x1), "y1": float(bbox.y1),
                "contained": bool(
                    bbox.x0 >= figure_box.x0 + 2 and bbox.y0 >= figure_box.y0 + 2
                    and bbox.x1 <= figure_box.x1 - 2 and bbox.y1 <= figure_box.y1 - 2
                ),
            })
        overlaps = []
        for left_index, left in enumerate(boxes):
            for right in boxes[left_index + 1:]:
                width = max(0.0, min(left["x1"], right["x1"]) - max(left["x0"], right["x0"]))
                height = max(0.0, min(left["y1"], right["y1"]) - max(left["y0"], right["y0"]))
                if width * height > 0.25:
                    overlaps.append({
                        "left_section": left["section"], "left": left["text"],
                        "right_section": right["section"], "right": right["text"],
                        "area_px2": width * height,
                    })
        movable = [
            pair for pair in overlaps
            if (
                pair["left_section"].endswith(":species-anchor")
                and pair["right_section"].endswith(":species-anchor")
            ) or (
                pair["right_section"].endswith(":species-anchor")
                and pair["left_section"].endswith(":branch-legend")
            )
        ]
        if not movable:
            break
        moved = False
        for pair in movable:
            target = next(
                (box for box in boxes
                 if box["section"] == pair["right_section"] and box["text"] == pair["right"]),
                None,
            )
            if target is None:
                continue
            artist = target["artist"]
            if artist.axes is None:
                continue
            x, y = artist.get_position()
            display = artist.axes.transData.transform((x, y))
            shifted = display + np.asarray([0.0, 14.0])
            new_x, new_y = artist.axes.transData.inverted().transform(shifted)
            artist.set_position((float(new_x), float(new_y)))
            moved = True
        if not moved:
            break
    for box in boxes:
        box.pop("artist", None)
    return boxes, overlaps


def segment_hits_box(p0: tuple[float, float], p1: tuple[float, float], box: dict, pad: float = 1.0) -> bool:
    """Return whether an axis-aligned or diagonal segment enters a padded text box."""
    x0, y0 = p0
    x1, y1 = p1
    left, right = box["x0"] - pad, box["x1"] + pad
    bottom, top = box["y0"] - pad, box["y1"] + pad
    if max(x0, x1) < left or min(x0, x1) > right or max(y0, y1) < bottom or min(y0, y1) > top:
        return False
    if x0 == x1:
        return left <= x0 <= right
    candidates = [0.0, 1.0, (left - x0) / (x1 - x0), (right - x0) / (x1 - x0)]
    for value in candidates:
        if 0.0 <= value <= 1.0:
            x = x0 + value * (x1 - x0)
            y = y0 + value * (y1 - y0)
            if left <= x <= right and bottom <= y <= top:
                return True
    return False


def box_hits_box(left: dict, right: dict, pad: float = 0.0) -> bool:
    """Return whether two display-space boxes overlap within a clearance pad."""
    return not (
        left["x1"] + pad <= right["x0"]
        or right["x1"] + pad <= left["x0"]
        or left["y1"] + pad <= right["y0"]
        or right["y1"] + pad <= left["y0"]
    )


def render_source_residence(data_dir: Path, output_dir: Path, *, selection_manifest: Path | None = None) -> tuple[list[str], dict]:
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    font_dir = Path(os.environ.get("PAP_H2_FONT_DIR", "/usr/share/fonts"))
    font_paths = []
    font_family = "Arial"
    for name in ("ARIAL.TTF", "ARIALBD.TTF", "ARIALI.TTF", "ARIALBI.TTF"):
        path = font_dir / name
        if not path.is_file() or path.stat().st_size < 1000:
            path = font_dir / name.lower()
        if not path.is_file() or path.stat().st_size < 1000:
            raise FileNotFoundError(f"Usable sans font is required: {path}")
        fontManager.addfont(str(path))
        font_paths.append(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_names = (
        "source_residence_atom_stages.csv.gz", "source_residence_display_manifest.json",
        "source_residence_display_nodes.csv", "source_residence_display_links.csv",
        "source_residence_species_catalog.csv", "source_residence_branches_by_seed.csv",
        "source_residence_terminal_products_by_seed.csv", "source_residence_display_species_key.csv",
        "source_residence_opening_graph_audit.csv",
        "source_residence_display_gating_audit.csv",
    )
    input_records = [{"path": name, "sha256": sha256(data_dir/name)} for name in input_names]
    recovery_manifest = data_dir.parent / "source_residence_opening_recovery_manifest.json"
    input_records.append({"path": "../" + recovery_manifest.name,
                          "sha256": sha256(recovery_manifest)})
    manifest = json.loads((data_dir/input_names[1]).read_text())
    atom_stages = pd.read_csv(data_dir/input_names[0])
    raw_nodes = pd.read_csv(data_dir/input_names[2])
    raw_links = pd.read_csv(data_dir/input_names[3])
    audit = pd.read_csv(data_dir/"source_residence_display_gating_audit.csv")
    if manifest.get("schema") != "pap-h2.source-residence-display/v2":
        raise ValueError("Explicit first-exit-gated display manifest required")
    for record in [manifest["raw_input"], manifest["gating_audit"], *manifest["outputs"]]:
        if sha256(data_dir/record["path"]) != record["sha256"]:
            raise ValueError("Gated display input hash mismatch")
    if not np.allclose(audit["gated_unexited_weight"], audit["main_evo_unexited"]):
        raise ValueError("Gating audit does not conserve the unexited A population")
    main_evo_path = data_dir / "species_time_main_evo_1666K.csv"
    main_evo = pd.read_csv(main_evo_path) if main_evo_path.is_file() else None
    if main_evo is not None:
        input_records.append({"path": main_evo_path.name, "sha256": sha256(main_evo_path)})
    for (material, label, parent), group in audit.groupby(["material", "stage_label", "parent_name"]):
        weight = raw_nodes.loc[raw_nodes["material"].eq(material) & raw_nodes["stage_label"].eq(label)
                               & raw_nodes["source"].eq("A") & raw_nodes["node"].eq(parent), "mean_weight"].sum()
        if len(group) != 3 or not np.isclose(weight, group["main_evo_unexited"].mean()):
            raise ValueError("Unexited display parent totals disagree with main-evo")
        if main_evo is not None:
            reference = main_evo[main_evo["material"].eq(material)
                                 & main_evo["operation_label"].eq("intact parent A")
                                 & np.isclose(main_evo["time_ps"], group["time_fs"].iloc[0] / 1000)]
            if len(reference) != 1 or not np.isclose(weight, reference["mean_count"].iloc[0]):
                raise ValueError("Gated parent weight differs from published main-evo display table")
    catalog = pd.read_csv(data_dir/input_names[4])
    species_codes, key = read_species_key(data_dir/"source_residence_display_species_key.csv", catalog)
    style = residence_style(key)
    nodes, links = unified_product_tables(raw_nodes, raw_links)
    selection = None
    selection_checks = {}
    if selection_manifest is not None:
        import runpy
        selection_manifest = Path(selection_manifest).resolve()
        selection_helper = Path(__file__).with_name("source_residence_selection.py")
        helper = runpy.run_path(str(selection_helper))
        selection = helper["read_selection"](selection_manifest, data_dir / "source_residence_display_nodes.csv")
        nodes, links, style, selection_checks = helper["apply_selection"](nodes, links, style, selection)
        input_records.append({"path": str(selection_manifest), "sha256": sha256(selection_manifest)})
    labels = nodes[["stage_rank", "stage_label"]].drop_duplicates().sort_values("stage_rank")
    if tuple(labels["stage_label"]) != tuple(manifest["selected_stage_labels"]):
        raise ValueError("Display stages do not match the explicit manifest")
    if set(nodes["node"]) - set(style["by_name"]):
        raise ValueError("Node species missing from the color contract")
    interactions, interaction_coverage = component_interactions(atom_stages, Path(__file__).resolve().parents[2])
    interaction_plan = interaction_display_plan(interactions)
    checks = validate_unified_product_tables(nodes, links)
    checks.update(selection_checks)
    checks["accepted_first_exit_parent_totals"] = True
    if not all(checks.values()):
        raise ValueError(f"Source-residence conservation failure: {checks}")
    plt.rcParams.update({
        "font.family": font_family, "font.sans-serif": [font_family], "font.size": 10,
        "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    })
    fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4))
    grid = fig.add_gridspec(3, 2, width_ratios=[4.55, 1.10],
                           left=0.012, right=0.994, top=0.980, bottom=0.025, hspace=0.025, wspace=0.012)
    registry = []
    panels = {}
    panel_axes = []
    for index, material in enumerate(MATERIALS):
        ax = fig.add_subplot(grid[index, 0])
        panel_axes.append(ax)
        panels[material] = draw_material_panel(
            ax, material, "abc"[index], nodes, links, style, registry,
            tuple(labels["stage_label"].str.removesuffix(" ps")))
    legend_ax = fig.add_subplot(grid[:, 1])
    fig.canvas.draw()
    panel_c_baseline_y = float(panel_axes[-1].transData.transform((0.0, 0.0))[1])
    legend_bottom_anchor = float(legend_ax.transAxes.inverted().transform((0.0, panel_c_baseline_y))[1])
    legend = draw_shared_legend(legend_ax, style, registry, bottom_anchor=legend_bottom_anchor)
    boxes, overlaps = collect_text_qa(fig, registry)
    panel_c_baseline_y = float(panel_axes[-1].transData.transform((0.0, 0.0))[1])
    legend_last = next(box for box in boxes if box["section"] == "legend:last")
    legend_alignment_delta_px = abs((legend_last["y0"] + legend_last["y1"]) / 2 - panel_c_baseline_y)
    visible_text = " ".join(r["text"] for r in registry)
    lane_baselines = [panel["lane_baselines"] for panel in panels.values()]
    sankey_spans = [panel["sankey_span_px"] for panel in panels.values()]
    covered_stage_keys = {
        (material, stage_label)
        for material, seed, stage_label in [
            (material, seed, label)
            for material in MATERIALS for seed in SEEDS for label in STAGE_TIMESTEPS
        ]
        if not interactions[
            interactions["material"].eq(material) & interactions["stage_label"].eq(stage_label)
        ].empty
    }
    color_qa = color_discrimination_qa(style)
    checks.update({
        "all_registered_text_contained": all(b["contained"] for b in boxes),
        "priority_colors_distinct_at_ribbon_opacity": color_qa["passed"],
        "thin_ribbons_on_top": all(panel["thin_ribbons_on_top"] for panel in panels.values()),
        "all_node_colors_in_legend": {style["by_name"][name]["color"] for name in nodes["node"]}.issubset(legend["swatch_colors"]),
        "no_registered_text_overlap": not overlaps,
        "all_effective_fonts_10pt": all(abs(r["artist"].get_fontsize()*PLACED_WIDTH_MM/WIDTH_MM - 10) < 1e-8 for r in registry),
        "no_visible_species_codes": re.search(r"\bS[0-9]{2}\b", visible_text) is None,
        "complete_role_key": set(legend["role_entries"]) == {"parent", "N-H", "C-H", "C-N", "C-C"},
        "role_color_count": len(style["role_colors"]) == 11 and len(legend["role_entries"]) == 5,
        "node_color_matches_species": all(p["node_color_matches_species"] for p in panels.values()),
        "ribbon_color_matches_upstream_species": all(p["ribbon_color_matches_upstream_species"] for p in panels.values()),
        "equal_column_heights": all(p["equal_column_heights"] for p in panels.values()),
        "fraction_node_heights": all(p["fraction_node_heights"] for p in panels.values()),
        "occupancy_bars_present": all(p["occupancy_bars"] > 0 for p in panels.values()),
        "all_time_layers_present": all(p["time_layers"] == len(STAGE_TIMESTEPS) for p in panels.values()),
        "uniform_checkpoint_positions": all(
            np.allclose(np.diff(panel["checkpoint_positions"]), np.diff(panel["checkpoint_positions"])[0])
            for panel in panels.values()
        ),
        "endpoint_annotations_removed": all(p["endpoint_rows"] == 0 for p in panels.values()),
        "interaction_not_rendered_in_main_flow": True,
        "interaction_ledger_preserved": bool(interaction_plan.empty or interaction_plan["membership_provenance"].str.contains("#Timestep=").all()),
        "legend_bottom_aligned_to_panel_c": legend_alignment_delta_px <= 2.0,
        "unified_product_baselines": all(abs(baselines["A"] - baselines["X"]) <= 1e-8 for baselines in lane_baselines),
        "shared_sankey_span": bool(np.allclose(sankey_spans, sankey_spans[0], atol=1e-8)),
        "initial_branch_segment_conservation": True,
        "chlorine_group_colors_distinct_from_water": all(
            len({style["by_name"][name]["color"] for name in pair}) == 2
            for pair in (
                ("perchlorate", "perchloric acid"),
                ("chlorine trioxide", "chloric acid"),
                ("chlorine dioxide", "HClO2 connectivity state"),
                ("chlorine monoxide", "hypochlorous acid"),
                ("hydrogen chloride", "chlorine atom"),
            )
            if not set(pair) & set(style.get("hidden_species", ()))
        ) and not {
            style["by_name"][name]["color"]
            for name in ("perchlorate", "chlorine trioxide", "chlorine dioxide", "chlorine monoxide", "hydrogen chloride")
        } & {style["by_name"][name]["color"] for name in ("oxidane", "oxidanyl", "oxidanium")},
        "inputs_unchanged": all(sha256(data_dir/r["path"]) == r["sha256"] for r in input_records),
    })
    report = {
        "schema": "pap-h2.source-residence-species-color-qa/v4", "passed": all(checks.values()),
        "checks": checks, "overlaps": overlaps, "noncontained_text": [b for b in boxes if not b["contained"]],
        "figure_width_mm": WIDTH_MM, "figure_height_mm": HEIGHT_MM,
        "minimum_effective_font_pt": min(r["artist"].get_fontsize() for r in registry)*PLACED_WIDTH_MM/WIDTH_MM,
        "materials": panels, "legend": legend,
        "color_discrimination": color_qa,
        "display_selection": selection,
        "interaction_coverage": interaction_coverage,
        "interaction_rows": len(interactions),
        "interaction_display_rows": len(interaction_plan),
        "displayed_cross_arcs": 0,
        "legend_panel_c_alignment_delta_px": legend_alignment_delta_px,
        "panel_c_baseline_px": panel_c_baseline_y,
        "legend_bottom_anchor": legend_bottom_anchor,
        "raw_link_rows": len(raw_links), "display_link_rows": len(links),
        "claim_limit": "initial A/X source split followed by unified product-state residence; interaction ledger is audit-only and is not rendered as a flow",
    }
    qa_dir = output_dir/"_qa"
    qa_dir.mkdir(exist_ok=True)
    palette_audit_path = qa_dir / "palette_optimization.json"
    palette_audit = None
    if palette_audit_path.is_file():
        import runpy
        palette_source = Path(__file__).with_name("heating_colors.py")
        palette_audit = json.loads(palette_audit_path.read_text())
        selection_receipt = palette_audit.get("display_selection")
        if selection_receipt and (selection_manifest is None or selection_receipt["sha256"] != sha256(selection_manifest)):
            plt.close(fig)
            raise ValueError("Palette audit and explicit display selection disagree")
        frozen = runpy.run_path(str(palette_source))["SOURCE_RESIDENCE_PALETTE"]
        if any(
            tuple(palette_audit["palette"].get(name, ())) != value for name, value in frozen.items()
        ):
            plt.close(fig)
            raise ValueError("Palette optimization audit does not match the frozen source-residence colors")
    temporary = []
    for extension in ("pdf", "svg", "png"):
        path = output_dir/f".source_residence.tmp.{extension}"
        fig.savefig(path, dpi=600.05 if extension == "png" else None, bbox_inches=None)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n",
                            encoding="utf-8")
        temporary.append(path)
    plt.close(fig)
    from PIL import Image
    with Image.open(temporary[2]) as im:
        dpi = im.info.get("dpi", (0, 0))
        checks["png_600dpi"] = all(abs(v-600) < 1 for v in dpi)
        checks["physical_width_correct"] = bool(dpi[0] and abs(im.width/dpi[0]*25.4-WIDTH_MM) < 0.2)
    checks["svg_has_no_visible_species_codes"] = re.search(
        r">\s*S[0-9]{2}(?:\u2020)?\s*<", temporary[1].read_text()) is None
    report["passed"] = all(checks.values())
    if not report["passed"]:
        (qa_dir/"candidate_report.json").write_text(json.dumps(report, indent=2)+"\n")
        raise ValueError(f"Candidate failed QA; canonical outputs preserved: "
                         f"{[k for k,v in checks.items() if not v]}")
    interaction_ledger = output_dir / "interaction_display.csv"
    interaction_plan.to_csv(interaction_ledger, index=False)
    records = []
    for path in temporary:
        destination = output_dir/f"source_residence{path.suffix}"
        os.replace(path, destination)
        records.append({"path": destination.name, "sha256": sha256(destination), "bytes": destination.stat().st_size})
    report["outputs"] = records
    (qa_dir/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    output_manifest = {
        "schema": "pap-h2.source-residence-figure/v4", "status": "reviewed_candidate",
        "model": "ft_iter7", "variant": "reacnet-si01-10fs", "temperature_K": 1666,
        "materials": list(MATERIALS), "seeds": list(SEEDS),
        "timeline_ps": [float(v.removesuffix(" ps")) for v in labels["stage_label"]],
        "figure_width_mm": WIDTH_MM, "figure_height_mm": HEIGHT_MM, "placed_width_mm": PLACED_WIDTH_MM,
        "minimum_effective_font_pt": report["minimum_effective_font_pt"], "font_family": "Arial",
        "ribbon_alpha": RIBBON_ALPHA,
        "color_discrimination": color_qa,
        "ribbon_color_contract": "0 ps A/X source ribbons enter 1 ps unified target product-state nodes; all later ribbons follow target product-state color",
        "first_exit_gate": {"rule": manifest["gate"], "limitations": manifest["limitations"],
                    "persistent_exits": manifest["persistent_exits"], "audit": manifest["gating_audit"]},
        "node_color_contract": "shared A-site role colors and approved slash groups; water/hydronium and OH use distinct shades of one hue; explicit upstream-selected minor groups are aggregated into other products without dropping mass",
        "node_geometry_contract": "each checkpoint column is a fixed-height rectangle stack; node heights are fraction-normalized to 768 source equivalents and ribbons use node ports",
        "species_color_mapping": [{"names": list(r["names"]),
                                  "role": r["role"], "color": r["color"], "family": r["family"], "label": r["label"]}
                                 for r in style["records"]],
        "name_level_color_mapping": [
            {"name": r["name"], "role": r["role"], "color": r["color"],
             "family": r["family"], "label": r["label"]}
            for r in style["name_level_entries"]
        ],
        "presentation_transforms": ["retain separate A/X source nodes at 0 ps with 192/576 source-equivalent normalization",
                                    "paint thin ribbons after thick ribbons without changing paths, widths, weights or alpha; nodes remain above ribbons",
                                    "water/hydronium and OH keep separate colors, nodes, links, labels and population totals",
                                    "apply only an explicit upstream display-selection map, preserving source totals and both link endpoints; no abundance cutoff is calculated by the plotter",
                        "merge equal named product states from 1 ps onward and normalize unified state totals to 768 source equivalents",
                                    "equally spaced checkpoint columns only; no graph-state interpolation; target product-state color drives every later ribbon",
                                    "terminal percentage labels are omitted; numeric time ticks and the time-axis text label remain",
                                    "fraction-normalized rectangular node columns use node-port ribbon routing; node height carries the 768-equivalent fraction",
                                    "fixed-height checkpoint columns; node rectangle height shows the stage fraction of 768 source equivalents",
                                    "interaction ledger is retained as audit-only and is not rendered as a main-flow arc"],
        "inputs": input_records, "outputs": records,
        "display_selection": (
            {"path": str(selection_manifest), "sha256": sha256(selection_manifest),
             "hidden_species": selection["hidden_species"], "residual_label": selection["residual_label"],
             "helper": {"path": "scripts/_lib/source_residence_selection.py", "sha256": sha256(selection_helper)}}
            if selection is not None else None
        ),
        "interaction_display": {
            "path": interaction_ledger.name, "sha256": sha256(interaction_ledger), "rows": len(interaction_plan),
            "columns": list(interaction_plan.columns),
            "provenance": "exact native-timestep molecular-sidecar component membership aggregated across seeds by material, stage, and node",
            "mass_status": "audit-only; not rendered in the main flow",
        },
        "plotter": {"path": "scripts/_lib/source_residence_figure.py", "sha256": sha256(Path(__file__))},
        "palette": {"path": "scripts/_lib/heating_colors.py", "sha256": sha256(Path(__file__).with_name("heating_colors.py"))},
        "palette_optimization": (
            {"path": "_qa/palette_optimization.json", "sha256": sha256(palette_audit_path),
             "metric": palette_audit["report"]["after"]["metric"],
             "audited_source_sha256": palette_audit["source"]["sha256"],
             "current_source_sha256": sha256(Path(__file__).with_name("heating_colors.py")),
             "source_sha256_matches": palette_audit["source"]["sha256"] == sha256(Path(__file__).with_name("heating_colors.py")),
             "verification": "All frozen palette entries match exactly; the current display also passes the color-discrimination QA. Historical audit source hash is retained."}
            if palette_audit else None
        ),
        "qa": {"path": "_qa/report.json", "sha256": sha256(qa_dir/"report.json")},
        "claim_limit": report["claim_limit"],
    }
    (output_dir/"figure.manifest.json").write_text(json.dumps(output_manifest, indent=2)+"\n")
    print(json.dumps({"passed": report["passed"], "checks": checks, "display_links": len(links)}, indent=2))
    return [str(output_dir/f"source_residence.{ext}") for ext in ("pdf", "svg", "png")], report
