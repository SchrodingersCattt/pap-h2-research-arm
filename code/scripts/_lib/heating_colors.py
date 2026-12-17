"""Canonical semantic colors for Heating figures.

Edit this file to tune colors.  All Heating static products should import these
mappings instead of defining local palettes.
"""

import hashlib
import json
import colorsys
import random
from pathlib import Path
from itertools import combinations

MATERIAL_COLORS = {
    "DAP-2": "#7e32bf",
    "PAP-2": "#3e358f",
    "PAP-H2": "#78075a",
    "PAP-H4": "#cc0a5b",
}

# Canonical reaction channels used by main and si_arrhenius.
REACTION_COLORS = {
    "HT-NH-ClO4": "#4DA2D2",
    "HT-CH-ClO4": "#008E68",
    # Distinct from the equivalent C-H green so DAP-2/PAP-2 C-H and PAP-H2
    # C2-alpha never share one legend swatch.
    "HT-C2-ClO4": "#4DAF4A",
    "HT-C3a-ClO4": "#729319",
    "HT-C3b-ClO4": "#0D694C",
    "RO-CN": "#BF5400",
    "RO-CN2": "#CF8F00",
    "RO-CN3": "#B76D96",
}

# First-exit species/product labels used by main and si_paph4.
# Matching chemistry reuses the corresponding reaction color.  Note that the
# species labels denote site-resolved first-exit products; the reaction labels
# additionally encode the acceptor or molecularity.
SPECIES_COLORS = {
    "intact parent A": "#333333",
    "N-H−": REACTION_COLORS["HT-NH-ClO4"],
    "C-H−": REACTION_COLORS["HT-CH-ClO4"],
    "C2-α-H−": REACTION_COLORS["HT-C2-ClO4"],
    "C3-α-H−": REACTION_COLORS["HT-C3a-ClO4"],
    "C3-β-H−": REACTION_COLORS["HT-C3b-ClO4"],
    "C-N-open": REACTION_COLORS["RO-CN"],
    "C2-CN-open": REACTION_COLORS["RO-CN2"],
    "C3-CN-open": REACTION_COLORS["RO-CN3"],
    "C-C-open": "#8C564B",
    "C2-CC-open": "#A0522D",
    "C3-CC-open": "#C49C94",
}

# Presentation-only labels. Data contracts retain the operation labels above.
SPECIES_DISPLAY_LABELS = {
    "intact parent A": "intact parent A",
    "N-H−": "N–H loss",
    "C-H−": "C–H loss",
    "C2-α-H−": r"C2–$\alpha$–H loss",
    "C3-α-H−": r"C3–$\alpha$–H loss",
    "C3-β-H−": r"C3–$\beta$–H loss",
    "C-N-open": "C–N opening",
    "C2-CN-open": "C2 C–N opening",
    "C3-CN-open": "C3 C–N opening",
    "C-C-open": "C–C opening",
    "C2-CC-open": "C2 C–C opening",
    "C3-CC-open": "C3 C–C opening",
}

POLYHEDRON_COLORS = {
    "A-X12": "#B39A5A",
    "B-X6": "#7896A8",
}

POLYHEDRON_EDGE_COLORS = {
    "A-X12": "#705B28",
    "B-X6": "#456579",
}

POLYHEDRON_WARNING_COLOR = "#C43C35"


def polyhedron_palette() -> dict:
    payload = {
        "faces": dict(sorted(POLYHEDRON_COLORS.items())),
        "edges": dict(sorted(POLYHEDRON_EDGE_COLORS.items())),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}

ATOM_COLORS = {
    "C": "#5E5E5E",
    "H": "#EEEEEE",
    "N": "#2C61AF",
    "O": "#CC3333",
    "Cl": "#218E6A",
    "K": "#A57BC9"
}

# Source-residence display species, grouped by chemical identity. These colors
# do not encode persistent first-exit mechanisms. Names anchor the mapping even
# if internal S-codes are reordered. Approved slash groups share colors;
# water/hydronium and OH use distinct shades within the same hue family.
# Chlorine oxygen-count/H pairs share a hue family. The final explicit swaps
# make the non-H member lighter; pairing does not assign formal oxidation state.
SOURCE_RESIDENCE_PALETTE = {
    "perchlorate": ("chlorine", "#43551D"),
    "perchloric acid": ("chlorine", "#A5C45E"),
    "chlorate": ("chlorine", "#005B7B"),
    "chlorine trioxide": ("chlorine", "#005B7B"),
    "chloric acid": ("chlorine", "#70BFD7"),
    "chlorine dioxide": ("chlorine", "#543A7B"),
    "HClO2 connectivity state": ("chlorine", "#B299D6"),
    "chlorine monoxide": ("chlorine", "#8A3151"),
    "hypochlorous acid": ("chlorine", "#DB99B2"),
    "chloride": ("chlorine", "#51465E"),
    "hydrogen chloride": ("chlorine", "#B8A6CA"),
    "chlorine atom": ("chlorine", "#51465E"),
    "1,4-diazepane-1,4-diium": ("organic", "#244778"),
    "1,4-diazoniabicyclo[2.2.2]octane": ("organic", "#417DB0"),
    "piperazine-1,4-diium": ("organic", "#73A4CA"),
    "1,4-diazepane-1,4-diium-2-yl": ("organic", "#343E96"),
    "1,4-diazoniabicyclo[2.2.2]octan-2-yl": ("organic", "#6369B5"),
    "piperazine-1,4-diium-2-yl": ("organic", "#9699CD"),
    "2-(piperazin-1-ium-1-yl)ethanide": ("organic", "#386773"),
    "4-azaniumylbutan-1-ide": ("organic", "#7698A6"),
    "piperazin-1-ium-5-ide": ("organic", "#9E883B"),
    "1,2,3,6-tetrahydropyrazin-4-ium": ("organic", "#519E93"),
    "oxidane": ("water", "#36A8DF"),
    "oxidanyl": ("water", "#F18D43"),
    "oxidanium": ("water", "#36A8DF"),
    "carbon dioxide": ("carbon", "#4F1D45"),
    "carbon monoxide": ("carbon", "#A47AAA"),
    "carbonic acid": ("carbon", "#931A67"),
    "isocyanic acid / isocyanate": ("carbon", "#30BF88"),
    "carbamic acid": ("carbon", "#309325"),
    "carbamate": ("carbon", "#309325"),
    "carbonate": ("carbon", "#931A67"),
    "chlorocarbonate": ("carbon", "#CAB4E0"),
    "molecular nitrogen": ("nitrogen", "#7D3B25"),
    "nitrogen monoxide": ("nitrogen", "#E072E0"),
    "nitrogen dioxide": ("nitrogen", "#E072E0"),
    "dinitrogen monoxide": ("nitrogen", "#E072E0"),
    "nitrate": ("nitrogen", "#4A568B"),
    "nitric acid": ("nitrogen", "#ADB9E2"),
    "nitrous acid": ("nitrogen", "#93515C"),
    "hydroxylamine": ("nitrogen", "#889E1A"),
    "azane": ("nitrogen", "#255C3B"),
    "CN connectivity state": ("carbon", "#467E79"),
    "HCN connectivity state": ("carbon", "#467E79"),
    "below-threshold products": ("residual", "#C0C0C0"),
}

# Retain the delivered 2026-09-24 palette as the honest before-comparison.
_PREVIOUS_SPECIES_COLORS = {
    "perchlorate": "#676F2A", "perchloric acid": "#BBC664",
    "chlorine dioxide": "#311D51", "HClO2 connectivity state": "#8064AC",
    "chlorine monoxide": "#67243D", "hypochlorous acid": "#C66488",
    "chlorine atom": "#46375B", "hydrogen chloride": "#9782B3",
    "piperazin-1-ium-5-ide": "#B29963",
    "1,2,3,6-tetrahydropyrazin-4-ium": "#599975",
    "oxidane": "#35A6A0", "oxidanium": "#35A6A0",
    "carbon dioxide": "#4A1B40", "carbon monoxide": "#A75A97",
    "carbonic acid": "#9F319A", "carbonate": "#9F319A",
    "chlorocarbonate": "#3A35AF", "molecular nitrogen": "#5F3D1D",
    "nitrogen monoxide": "#7C41AB", "nitrogen dioxide": "#7C41AB",
    "dinitrogen monoxide": "#7C41AB", "nitrate": "#2A3077",
    "nitric acid": "#7279D2", "nitrous acid": "#963445",
    "azane": "#29652F", "CN connectivity state": "#31756B",
    "HCN connectivity state": "#31756B",
}
SOURCE_RESIDENCE_PALETTE.update({name: (SOURCE_RESIDENCE_PALETTE[name][0], color)
                                 for name, color in _PREVIOUS_SPECIES_COLORS.items()})
_PREVIOUS_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_OPTIMIZER_BASE_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_PALETTE_SEEDS = {
    "perchlorate": "#485D15", "perchloric acid": "#A9C966",
    "chlorine atom": "#68291D", "hydrogen chloride": "#CE7A69",
    "chlorine dioxide": "#54337B", "HClO2 connectivity state": "#CBB0E6",
    "nitrate": "#0C2857", "nitric acid": "#2876D0",
    "molecular nitrogen": "#D7B332", "oxidane": "#075759",
    "oxidanium": "#075759", "oxidanyl": "#075759",
}
_OPTIMIZER_BASE_PALETTE.update({name: (_OPTIMIZER_BASE_PALETTE[name][0], color)
                               for name, color in _PALETTE_SEEDS.items()})

# Previous delivery, retained as a before-comparison below. Optimize OKLab,
# including explicit acid-triplet and CO2/N2 priorities, not CIELab alone.
# HCl is warm red, HClO2 light violet, HNO3 saturated blue, and N2 gold.
# Severe CVD still needs labels; no universal distinguishability is claimed.
_OPTIMIZED_SPECIES_COLORS = {
    "perchlorate": "#465011", "perchloric acid": "#DAF261",
    "chlorate": "#30757C", "chlorine trioxide": "#30757C", "chloric acid": "#86E8F2",
    "chlorine dioxide": "#53307F", "HClO2 connectivity state": "#C6A9EC",
    "chlorine monoxide": "#881E56", "hypochlorous acid": "#E95DA7",
    "chloride": "#6A1C1A", "chlorine atom": "#6A1C1A", "hydrogen chloride": "#E15E5A",
    "piperazin-1-ium-5-ide": "#CCA36A", "1,2,3,6-tetrahydropyrazin-4-ium": "#5C9D87",
    "oxidane": "#06464B", "oxidanyl": "#06464B", "oxidanium": "#06464B",
    "carbon dioxide": "#3C0C34", "carbon monoxide": "#AF54A0",
    "carbonic acid": "#8C38B4", "carbonate": "#8C38B4",
    "isocyanic acid / isocyanate": "#39CB94", "carbamic acid": "#5A8027", "carbamate": "#5A8027",
    "chlorocarbonate": "#363AC2", "molecular nitrogen": "#F0C850",
    "nitrogen monoxide": "#826FCA", "nitrogen dioxide": "#826FCA", "dinitrogen monoxide": "#826FCA",
    "nitrate": "#15235E", "nitric acid": "#4160E1", "nitrous acid": "#BC3639",
    "azane": "#6FC93D", "CN connectivity state": "#6CBEC9", "HCN connectivity state": "#6CBEC9",
}
SOURCE_RESIDENCE_PALETTE.update({name: (SOURCE_RESIDENCE_PALETTE[name][0], color)
                                 for name, color in _OPTIMIZED_SPECIES_COLORS.items()})

# Fixed inventory from the explicit 1.5% upstream selection, not a plot-time
# cutoff. The CLI and renderer bind this inventory to the selection manifest.
SOURCE_RESIDENCE_HIDDEN_SPECIES = (
    "1,2,3,6-tetrahydropyrazin-4-ium", "CN connectivity state", "HCN connectivity state",
    "carbon monoxide", "chlorocarbonate", "dinitrogen monoxide", "hydroxylamine",
    "nitrate", "nitric acid", "nitrogen dioxide", "nitrogen monoxide", "nitrous acid",
    "piperazin-1-ium-5-ide",
)
_PREVIOUS_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_OPTIMIZER_BASE_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_OPTIMIZER_BASE_PALETTE["oxidanyl"] = ("water", "#72C4CA")
_SIMPLIFIED_SPECIES_COLORS = {
    "perchlorate": "#777C26", "chlorate": "#3D70B3", "chlorine trioxide": "#3D70B3",
    "chlorine dioxide": "#472B83", "chloride": "#751C29", "chlorine atom": "#751C29",
    "hydrogen chloride": "#DD586C", "oxidane": "#0D3C39", "oxidanium": "#0D3C39",
    "oxidanyl": "#73F0E9", "carbonic acid": "#793FCC", "carbonate": "#793FCC",
    "isocyanic acid / isocyanate": "#42CAA1", "carbamic acid": "#A3A360", "carbamate": "#A3A360",
    "molecular nitrogen": "#F1E33E", "azane": "#80CC3A",
}
SOURCE_RESIDENCE_PALETTE.update({name: (SOURCE_RESIDENCE_PALETTE[name][0], color)
                                 for name, color in _SIMPLIFIED_SPECIES_COLORS.items()})

# These retained groups have peak <=6% and median displayed ribbon <0.25%.
# Membership is verified against the upstream selection's ribbon-salience audit.
SOURCE_RESIDENCE_SALIENCE_NAMES = (
    "HClO2 connectivity state", "azane", "carbamic acid", "chloric acid",
    "hypochlorous acid", "isocyanic acid / isocyanate", "molecular nitrogen",
    "oxidanyl", "perchloric acid",
)
_PREVIOUS_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_OPTIMIZER_BASE_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
_SALIENCE_SPECIES_COLORS = {
    "perchlorate": "#454F19", "perchloric acid": "#9FB34C",
    "chlorate": "#0F1D43", "chlorine trioxide": "#0F1D43", "chloric acid": "#698DF0",
    "chlorine dioxide": "#351876", "HClO2 connectivity state": "#8B63E7",
    "chlorine monoxide": "#831C62", "hypochlorous acid": "#F060C1",
    "chloride": "#5A1315", "chlorine atom": "#5A1315", "hydrogen chloride": "#DA575B",
    "oxidane": "#173B3F", "oxidanium": "#173B3F", "oxidanyl": "#1ED1E5",
    "carbon dioxide": "#763096", "carbonic acid": "#3B3BCA", "carbonate": "#3B3BCA",
    "isocyanic acid / isocyanate": "#0DCC73", "carbamic acid": "#C58418", "carbamate": "#C58418",
    "molecular nitrogen": "#EEB42E", "azane": "#72D419",
}
SOURCE_RESIDENCE_PALETTE.update({name: (SOURCE_RESIDENCE_PALETTE[name][0], color)
                                 for name, color in _SALIENCE_SPECIES_COLORS.items()})

# Exact user-requested permutations, applied after the reproducible optimization.
# No re-fitting or changes to any other swatch. Cl/HCl and water/OH are unchanged.
SOURCE_RESIDENCE_USER_COLOR_SWAPS = (
    ("carbon dioxide", "molecular nitrogen"),
    ("perchlorate", "perchloric acid"),
    ("chlorine trioxide", "chloric acid"),
    ("chlorine dioxide", "HClO2 connectivity state"),
    ("chlorine monoxide", "hypochlorous acid"),
)
_PRE_SWAP_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()


def apply_user_color_swaps(palette):
    """Permute colors only, preserving names, families and the chlorate alias."""
    result = dict(palette)
    for left, right in SOURCE_RESIDENCE_USER_COLOR_SWAPS:
        result[left] = (palette[left][0], palette[right][1])
        result[right] = (palette[right][0], palette[left][1])
    result["chlorate"] = (result["chlorate"][0], result["chlorine trioxide"][1])
    return result


SOURCE_RESIDENCE_PALETTE = apply_user_color_swaps(SOURCE_RESIDENCE_PALETTE)
_PRE_LIGHTNESS_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
CHLORINE_HSL_LIGHTNESS_INCREMENT = 0.04


def brighten_chlorine_series(palette, increment=CHLORINE_HSL_LIGHTNESS_INCREMENT):
    """Add the same HSL L increment to the four oxygen/H pairs, without clipping.

    Python colorsys orders these channels as H, L, S. Hue and saturation are
    held fixed; group lightness gaps survive up to 8-bit RGB quantization.
    """
    result = dict(palette)
    for pair in SOURCE_RESIDENCE_USER_COLOR_SWAPS[1:]:
        for name in pair:
            color = palette[name][1]
            rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
            hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
            if not 0 < lightness + increment < 1:
                raise ValueError("Uniform HSL lightness shift would clip a chlorine color")
            channels = colorsys.hls_to_rgb(hue, lightness + increment, saturation)
            result[name] = (palette[name][0], "#" + "".join(f"{round(c * 255):02X}" for c in channels))
    result["chlorate"] = (result["chlorate"][0], result["chlorine trioxide"][1])
    return result


SOURCE_RESIDENCE_PALETTE = brighten_chlorine_series(SOURCE_RESIDENCE_PALETTE)
_PRE_WATER_ADJUSTMENT_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
SOURCE_RESIDENCE_WATER_COLOR = "#006C5D"
SOURCE_RESIDENCE_WATER_ACID_PRIORITY = ("oxidane", "chloric acid", 17)
SOURCE_RESIDENCE_WATER_ACID_CVD_MINIMUM = 15


def adjust_water_hydronium(palette):
    """Change only the shared water/hydronium swatch, leaving OH unchanged."""
    result = dict(palette)
    for name in ("oxidane", "oxidanium"):
        result[name] = (palette[name][0], SOURCE_RESIDENCE_WATER_COLOR)
    return result


SOURCE_RESIDENCE_PALETTE = adjust_water_hydronium(SOURCE_RESIDENCE_PALETTE)
_PRE_CARBAMATE_ADJUSTMENT_PALETTE = SOURCE_RESIDENCE_PALETTE.copy()
SOURCE_RESIDENCE_CARBAMATE_COLOR = "#AFA40F"


def adjust_carbamate_family(palette):
    """Shift only the shared NH2CO2 family swatch toward lemon yellow."""
    result = dict(palette)
    for name in ("carbamic acid", "carbamate"):
        result[name] = (palette[name][0], SOURCE_RESIDENCE_CARBAMATE_COLOR)
    return result


SOURCE_RESIDENCE_PALETTE = adjust_carbamate_family(SOURCE_RESIDENCE_PALETTE)
_SWAPPED_NAMES = {a: b for pair in SOURCE_RESIDENCE_USER_COLOR_SWAPS for a, b in (pair, pair[::-1])}
# Upstream rarity recommendations remain intact; the newer explicit color choice
# moves the bright swatches to CO2 and the four chlorine oxyanion bases.
SOURCE_RESIDENCE_BRIGHT_NAMES = tuple(_SWAPPED_NAMES.get(name, name) for name in SOURCE_RESIDENCE_SALIENCE_NAMES)

# Source-residence role colors.  These are the public display semantics for
# the Sankey product; the named-species palette above remains available for audit
# provenance and compatibility with older renders.
SOURCE_RESIDENCE_ROLE_COLORS = {
    "parent": "#4B5563",
    "N-H": REACTION_COLORS["HT-NH-ClO4"],
    "C-H": REACTION_COLORS["HT-CH-ClO4"],
    "C-N": REACTION_COLORS["RO-CN"],
    "C-C": SPECIES_COLORS["C-C-open"],
    "multiple-H": "#667A45",
    "H+skeleton": "#7A7A7A",
    "fragmentation": "#A45E3B",
    "adduct": "#C39A4A",
    "residual": "#BDBDBD",
    "interaction": "#151515",
}

# Only these display names are replaced by role colors in residence_style().
# The remaining palette entries are effective species colors (not first-exit roles).
_ROLE_OVERRIDES = {
    "1,4-diazepane-1,4-diium", "1,4-diazoniabicyclo[2.2.2]octane",
    "piperazine-1,4-diium", "1,4-diazepane-1,4-diium-2-yl",
    "1,4-diazoniabicyclo[2.2.2]octan-2-yl", "piperazine-1,4-diium-2-yl",
    "2-(piperazin-1-ium-1-yl)ethanide", "4-azaniumylbutan-1-ide",
    "below-threshold products", "chlorate", "chloride",  # neither alias is displayed
}
_SHARED_SWATCHES = (
    ("oxidane", "oxidanium"), ("carbonic acid", "carbonate"),
    ("carbamic acid", "carbamate"), ("azane", "azanium"),
    ("CN connectivity state", "HCN connectivity state"),
    ("dinitrogen monoxide", "nitrogen monoxide", "nitrogen dioxide"),
)
_ACID_PAIRS = (
    ("perchlorate", "perchloric acid"),
    ("chlorine trioxide", "chloric acid"),
    ("chlorine dioxide", "HClO2 connectivity state"),
    ("chlorine monoxide", "hypochlorous acid"),
    ("chlorine atom", "hydrogen chloride"),
    ("nitrate", "nitric acid"),
)
_CARBON_OXIDE_PAIR = ("carbon dioxide", "carbon monoxide")
_CHLORINE_OXYGEN_BASES = tuple(pair[0] for pair in _ACID_PAIRS[:4])

_QUARTET = ("perchlorate", "perchloric acid", "chlorine trioxide", "chloric acid")
_REPORTED_CONFLICTS = [(a, b, 18) for a, b in combinations(
    ("hydrogen chloride", "HClO2 connectivity state", "nitric acid"), 2)]
_REPORTED_CONFLICTS += [("carbon dioxide", "molecular nitrogen", 32)]
SOURCE_RESIDENCE_COLOR_PRIORITIES = (
    [(a, b, 20 if (a, b) in _ACID_PAIRS else 10) for a, b in combinations(_QUARTET, 2)]
    + [(a, b, 20) for a, b in _ACID_PAIRS[2:]]
    + [("carbon dioxide", "carbon monoxide", 20), ("role:C-N", "carbon dioxide", 18),
       ("CN connectivity state", "carbon dioxide", 18), ("role:N-H", "oxidane", 18)]
    + _REPORTED_CONFLICTS
)
SOURCE_RESIDENCE_CVD_PRIORITIES = [(a, b, 10 if target == 18 else 28)
                                   for a, b, target in _REPORTED_CONFLICTS]
_WATER_PAIR = ("oxidane", "oxidanyl")
SOURCE_RESIDENCE_COLOR_PRIORITIES = [
    (a, b, target) for a, b, target in SOURCE_RESIDENCE_COLOR_PRIORITIES
    if a not in SOURCE_RESIDENCE_HIDDEN_SPECIES and b not in SOURCE_RESIDENCE_HIDDEN_SPECIES
] + [("oxidane", "oxidanyl", 20)]
SOURCE_RESIDENCE_COLOR_PRIORITIES += [
    ("role:C-N", "isocyanic acid / isocyanate", 20),
    ("role:C-H", "isocyanic acid / isocyanate", 14),
    ("role:N-H", "isocyanic acid / isocyanate", 12),
    ("oxidanyl", "isocyanic acid / isocyanate", 12),
]
SOURCE_RESIDENCE_CVD_PRIORITIES = [
    (a, b, target) for a, b, target in SOURCE_RESIDENCE_CVD_PRIORITIES
    if a not in SOURCE_RESIDENCE_HIDDEN_SPECIES and b not in SOURCE_RESIDENCE_HIDDEN_SPECIES
] + [("oxidane", "oxidanyl", 15)]


def _hex_hsv(color):
    return colorsys.rgb_to_hsv(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))


def _hsv_hex(hue, saturation, value):
    return "#" + "".join(f"{round(255 * channel):02X}" for channel in
                         colorsys.hsv_to_rgb(hue, saturation, value))


def _oklab(rgb):
    """Convert an sRGB array to OKLab x100, matching the renderer's metric."""
    import numpy as np

    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    lms = linear @ np.array([[.4122214708, .5363325363, .0514459929],
                             [.2119034982, .6806995451, .1073969566],
                             [.0883024619, .2817188376, .6299787005]]).T
    return 100 * np.cbrt(lms) @ np.array([[.2104542553, .7936177850, -.0040720468],
                                         [1.9779984951, -2.4285922050, .4505937099],
                                         [.0259040371, .7827717662, -.8086757660]]).T


def palette_distances(palette=SOURCE_RESIDENCE_PALETTE, role_colors=SOURCE_RESIDENCE_ROLE_COLORS,
                      hidden_species=SOURCE_RESIDENCE_HIDDEN_SPECIES):
    """Global effective-swatch OKLab x100 after alpha=.80 over white.

    colorspacious is needed only for this analysis, never to import the palette.
    Hidden species contribute only to residual gray; water/OH remain distinct.
    """
    import numpy as np
    from colorspacious import cspace_convert

    aliases = {member: group[0] for group in _SHARED_SWATCHES for member in group[1:]}
    swatches = {name: palette[name][1] for name in palette
                if name not in _ROLE_OVERRIDES and name not in aliases and name not in hidden_species}
    swatches.update({f"role:{name}": color for name, color in role_colors.items()
                     if name in {"parent", "N-H", "C-H", "C-N", "C-C"}})
    swatches["recovered parent"] = "#C487A5"
    swatches["below-threshold products"] = palette["below-threshold products"][1]
    names = tuple(swatches)
    rgb = np.array([[int(swatches[name][i:i + 2], 16) / 255 for i in (1, 3, 5)]
                    for name in names]) * 0.80 + 0.20
    spaces = {"normal": rgb}
    for name, kind in (("deutan", "deuteranomaly"), ("protan", "protanomaly"),
                       ("tritan", "tritanomaly")):
        spaces[name] = np.clip(cspace_convert(
            rgb, {"name": "sRGB1+CVD", "cvd_type": kind, "severity": 100}, "sRGB1"), 0, 1)
    distances = {}
    for name, values in spaces.items():
        lab = _oklab(values)
        distances[name] = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2)
    return names, distances


def palette_report(palette=SOURCE_RESIDENCE_PALETTE, role_colors=SOURCE_RESIDENCE_ROLE_COLORS,
                   bright_names=SOURCE_RESIDENCE_BRIGHT_NAMES):
    """Measured minima and hardest pairs; no universal CVD threshold is claimed."""
    import numpy as np

    names, distances = palette_distances(palette, role_colors)
    mask = np.triu(np.ones((len(names), len(names)), dtype=bool), 1)
    # Fixed role-role distances cannot be improved by changing species swatches.
    movable = mask & np.array([[not (left.startswith("role:") and right.startswith("role:"))
                                for right in names] for left in names])
    report = {"metric": "100 * Euclidean OKLab distance; severity-100 CVD simulated after 0.80 alpha on white",
              "ribbon_alpha": 0.80, "swatch_count": len(names), "limitations":
              "No guarantee of unique identification for every pair, especially under severe CVD; labels remain necessary."}
    for vision, matrix in distances.items():
        ranked = sorted((float(matrix[i, j]), names[i], names[j])
                        for i, j in zip(*np.where(movable)))
        report[vision] = {"minimum": round(ranked[0][0], 2),
                          "hardest_pairs": [[a, b, round(d, 2)] for d, a, b in ranked[:5]]}
    report["reported_conflicts"] = [
        {"left": a, "right": b, "minimum_normal": target,
         "distances": {vision: round(float(matrix[names.index(a), names.index(b)]), 2)
                       for vision, matrix in distances.items()}}
        for a, b, target in [*_REPORTED_CONFLICTS, ("oxidane", "oxidanyl", 20), SOURCE_RESIDENCE_WATER_ACID_PRIORITY]
        if a in names and b in names
    ]
    report["thin_species_visibility"] = [
        {"name": name, **swatch_visibility(palette[name][1])}
        for name in bright_names
    ]
    report["brightness_scope"] = "user-assigned bright swatches; explicit swaps supersede earlier rarity-based recommendations"
    report["minimum_scope"] = "all represented pairs except fixed role-to-role pairs"
    return report


def swatch_visibility(color):
    """Salience on the actual white background, not brightness alone."""
    import numpy as np
    rgb = np.array([[int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]]) * .8 + .2
    lab = _oklab(rgb)[0]
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = float(linear[0] @ np.array([.2126, .7152, .0722]))
    lightness, chroma, contrast = float(lab[0]), float(np.linalg.norm(lab[1:])), 1.05 / (luminance + .05)
    return {"lightness": lightness, "chroma": chroma, "white_contrast": contrast,
            "passed": 65 <= lightness <= 85 and chroma >= 10 and contrast >= 1.6}


def optimize_source_residence_palette(seed=20260925, iterations=24000):
    """Seeded OKLab search with fixed reaction anchors and explicit confusion targets.

    Retained paired species stay within 11 degrees of their reviewed hue seed,
    with lighter companion shades. Water/OH are an explicit dark/light pair.
    The pre-swap selected inventory and gold N2 have dedicated
    ranges. Strong shortfall penalties allow an initially infeasible palette
    to become feasible instead of rejecting every single-family proposal.
    Final hard acceptance is checked before publishing an audit or figure.
    Returns the user-permuted, uniformly lightened palette and measured audits.
    """
    import numpy as np

    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    rng = random.Random(seed)
    palette = dict(_OPTIMIZER_BASE_PALETTE)
    units = [pair for pair in [*_ACID_PAIRS, _CARBON_OXIDE_PAIR, _WATER_PAIR]
             if not set(pair) & set(SOURCE_RESIDENCE_HIDDEN_SPECIES)]
    paired = {name for pair in units for name in pair}
    aliases = {member for group in _SHARED_SWATCHES for member in group[1:]}
    units += [(name,) for name in palette if name not in paired | aliases | _ROLE_OVERRIDES | set(SOURCE_RESIDENCE_HIDDEN_SPECIES)]
    group_for = {group[0]: group for group in _SHARED_SWATCHES}

    def propose(unit):
        base = unit[0]
        seed_hue = _hex_hsv(_OPTIMIZER_BASE_PALETTE[base][1])[0]
        h = (seed_hue + rng.uniform(-.03, .03) if len(unit) == 2
             else seed_hue + rng.uniform(-.08, .08)) % 1
        if len(unit) == 2:
            s, v = rng.uniform(.45, .80), rng.uniform(.20, .65)
            light_v = rng.uniform(max(v + .28, .65), .95)
            light_s = min(.60, s * rng.uniform(.65, .90))
            if base == "nitrate":
                light_s = rng.uniform(.7, .93)
            if base == "chlorine dioxide":
                light_v, light_s = rng.uniform(.82, .93), rng.uniform(.42, .60)
            if base == "oxidane":
                light_s = rng.uniform(.70, .92)
            colors = (_hsv_hex(h, s, v), _hsv_hex(h, light_s, light_v))
        else:
            s, v = rng.uniform(.40, .72), rng.uniform(.40, .80)
            if base in SOURCE_RESIDENCE_SALIENCE_NAMES:
                s, v = rng.uniform(.60, .90), rng.uniform(.75, .90)
            if base == "isocyanic acid / isocyanate":
                h, s, v = rng.uniform(.37, .47), rng.uniform(.75, .95), rng.uniform(.78, .95)
            if base == "oxidane":
                h, v, s = rng.uniform(.47, .53), rng.uniform(.28, .49), rng.uniform(.55, .94)
            if base == "molecular nitrogen":
                h, v, s = rng.uniform(.115, .155), rng.uniform(.80, .95), rng.uniform(.65, .82)
            colors = (_hsv_hex(h, s, v),)
        result = dict(palette)
        for name, color in zip(unit, colors):
            result[name] = (result[name][0], color)
            for alias in group_for.get(name, ())[1:]:
                if alias in result:
                    result[alias] = (result[alias][0], color)
        if base == "chlorine trioxide":
            result["chlorate"] = (result["chlorate"][0], result[base][1])
        if base == "chlorine atom":
            result["chloride"] = (result["chloride"][0], result[base][1])
        return result

    names, _ = palette_distances(palette)
    eligible = np.triu(np.array([[not (a.startswith("role:") and b.startswith("role:"))
                                  for b in names] for a in names]), 1)
    priorities = [(names.index(a), names.index(b), target)
                  for a, b, target in SOURCE_RESIDENCE_COLOR_PRIORITIES]
    critical = [(names.index(a), names.index(b), target)
                for a, b, target in SOURCE_RESIDENCE_CVD_PRIORITIES]

    def score(candidate):
        _, matrices = palette_distances(candidate)
        # Global shortfall objective; the worst 12 pairs prevent average-only optimization.
        cost = 0.0
        for vision, target, weight in (("normal", 12, 3), ("deutan", 8, 1),
                           ("protan", 8, 1), ("tritan", 8, .8)):
            deficit = np.maximum(target - matrices[vision][eligible], 0)
            cost += weight * (float(np.sum(deficit ** 2)) +
                              3 * float(np.sum(np.sort(deficit)[-12:] ** 2)))
            worst = float(np.min(matrices[vision][eligible]))
            cost += 1000 * max((6 if vision == "normal" else 2.5) - worst, 0) ** 2
        cost += 4000 * sum(max(target + .5 - matrices["normal"][i, j], 0) ** 2
                           for i, j, target in priorities)
        cost += 2000 * sum(max(target + .5 - matrices[vision][i, j], 0) ** 2
                           for i, j, target in critical for vision in ("deutan", "protan", "tritan"))
        for name in SOURCE_RESIDENCE_SALIENCE_NAMES:
            visibility = swatch_visibility(candidate[name][1])
            cost += 2000 * (max(66 - visibility["lightness"], 0) ** 2
                            + max(visibility["lightness"] - 84, 0) ** 2
                            + max(11 - visibility["chroma"], 0) ** 2)
            cost += 10000 * max(1.7 - visibility["white_contrast"], 0) ** 2
        return cost

    before = palette_report(_PREVIOUS_PALETTE, bright_names=SOURCE_RESIDENCE_SALIENCE_NAMES)
    best = score(palette)
    accepted = 0
    for step in range(iterations):
        unit = rng.choice(units)
        candidate = propose(unit)
        value = score(candidate)
        if value < best:
            palette, best = candidate, value
            accepted += 1
    palette = apply_user_color_swaps(palette)
    before_lightness_shift = palette_report(palette)
    before_lightness_colors = {name: palette[name][1] for pair in SOURCE_RESIDENCE_USER_COLOR_SWAPS[1:] for name in pair}
    palette = brighten_chlorine_series(palette)
    previous_water_color = palette["oxidane"][1]
    palette = adjust_water_hydronium(palette)
    previous_carbamate_color = palette["carbamic acid"][1]
    palette = adjust_carbamate_family(palette)
    _, matrices = palette_distances(palette)
    passed = (all(matrices["normal"][i, j] >= target for i, j, target in priorities)
              and all(matrices[vision][i, j] >= target for i, j, target in critical
                      for vision in ("deutan", "protan", "tritan")))
    salience_passed = all(swatch_visibility(palette[name][1])["passed"] for name in SOURCE_RESIDENCE_BRIGHT_NAMES)
    water_name, acid_name, water_minimum = SOURCE_RESIDENCE_WATER_ACID_PRIORITY
    water_distances = {vision: float(matrix[names.index(water_name), names.index(acid_name)])
                       for vision, matrix in matrices.items()}
    water_passed = (water_distances["normal"] >= water_minimum and all(
        water_distances[vision] >= SOURCE_RESIDENCE_WATER_ACID_CVD_MINIMUM
        for vision in ("deutan", "protan", "tritan")))
    return palette, {"seed": seed, "iterations": iterations, "accepted": accepted,
                     "priority_constraints_passed": passed and water_passed,
                     "salience_constraints_passed": salience_passed,
                     "user_color_swaps": [list(pair) for pair in SOURCE_RESIDENCE_USER_COLOR_SWAPS],
                     "postprocessing": "exact user color permutation, uniform chlorine HSL L increase, water/hydronium teal adjustment, then NH2CO2-family lemon yellow; all other swatches unchanged",
                     "carbamate_color_adjustment": {
                         "members": ["carbamic acid", "carbamate"], "before": previous_carbamate_color,
                         "after": SOURCE_RESIDENCE_CARBAMATE_COLOR,
                         "co2_normal_distance": float(matrices["normal"][names.index("carbamic acid"), names.index("carbon dioxide")]),
                     },
                     "water_color_adjustment": {
                         "members": ["oxidane", "oxidanium"], "before": previous_water_color,
                         "after": SOURCE_RESIDENCE_WATER_COLOR, "reference_species": acid_name,
                         "minimum_normal": water_minimum,
                         "minimum_cvd": SOURCE_RESIDENCE_WATER_ACID_CVD_MINIMUM,
                         "distances": water_distances, "passed": water_passed,
                     },
                     "uniform_lightness_shift": {
                         "space": "HSL", "delta_L": CHLORINE_HSL_LIGHTNESS_INCREMENT,
                         "clipping": False, "preserved": ["hue", "saturation", "pairwise L differences"],
                         "colors_before": before_lightness_colors,
                         "colors_after": {name: palette[name][1] for name in before_lightness_colors},
                         "precision": "8-bit RGB rounding only",
                     },
                     "before_uniform_lightness_shift": before_lightness_shift,
                     "baseline": "previous selected-palette colors rescored on the restored chlorine-family inventory",
                     "objective": round(best, 2), "before": before,
                     "after": palette_report(palette)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimize effective source-residence swatches without rendering")
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--iterations", type=int, default=24000)
    parser.add_argument("--output", type=Path, help="Write the frozen-palette comparison and CVD audit JSON")
    parser.add_argument("--display-selection", required=True, type=Path,
                        help="Explicit upstream-selected display inventory to bind to the palette")
    args = parser.parse_args()
    selection = json.loads(args.display_selection.read_text())
    if (selection.get("schema") != "pap-h2.source-residence-selection/v1"
            or selection["hidden_species"] != sorted(SOURCE_RESIDENCE_HIDDEN_SPECIES)
            or sorted(r["group"] for r in selection["ribbon_salience"] if r["bright_color_priority"])
               != sorted(SOURCE_RESIDENCE_SALIENCE_NAMES)):
        raise ValueError("Explicit selection does not match the reviewed color inventory")
    optimized, metrics = optimize_source_residence_palette(args.seed, args.iterations)
    if not metrics["priority_constraints_passed"] or not metrics["salience_constraints_passed"]:
        raise ValueError("Candidate failed the normal/CVD priority constraints; audit not written")
    if optimized != SOURCE_RESIDENCE_PALETTE:
        raise ValueError("Candidate differs from the frozen palette; review and freeze it before publishing an audit")
    payload = {"schema": "pap-h2.source-residence-palette-optimization/v2",
               "source": {"path": "scripts/_lib/heating_colors.py",
                          "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
               "reaction_anchors": REACTION_COLORS,
               "role_colors": SOURCE_RESIDENCE_ROLE_COLORS,
               "display_selection": {"path": str(args.display_selection.resolve()),
                                     "sha256": hashlib.sha256(args.display_selection.read_bytes()).hexdigest()},
               "palette": optimized, "report": metrics}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
