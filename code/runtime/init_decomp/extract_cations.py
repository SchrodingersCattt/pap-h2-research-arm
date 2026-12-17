#!/usr/bin/env python3
"""Extract one validated A-site dication from each experimental CIF.

The CIF asymmetric units contain exactly one explicit A-site molecular
fragment for PAP-2 and PAP-H2.  DAP-2 places the DABCO dication on special
positions, so its full C6H14N2 fragment is reconstructed with the documented
Pa-3 symmetry operators before extraction.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


HERE = Path(__file__).resolve().parent
STRUCTURES = HERE.parent / "structures"
INPUTS = HERE / "inputs"


@dataclass(frozen=True)
class Atom:
    label: str
    element: str
    x: float
    y: float
    z: float


MATERIALS = {
    "DAP-2": {
        "cif": STRUCTURES / "DAP-2" / "ordered.cif",
        "formula": {"C": 6, "H": 14, "N": 2},
        "charge": 2,
        "multiplicity": 1,
        "parent": "H2DABCO2p",
        "symmetry_ops": [
            "x, y, z",
            "-x+1/2, -y, z+1/2",
            "-x, y+1/2, -z+1/2",
            "x+1/2, -y+1/2, -z",
            "z, x, y",
            "z+1/2, -x+1/2, -y",
            "-z+1/2, -x, y+1/2",
            "-z, x+1/2, -y+1/2",
            "y, z, x",
            "-y, z+1/2, -x+1/2",
            "y+1/2, -z+1/2, -x",
            "-y+1/2, -z, x+1/2",
            "-x, -y, -z",
            "x-1/2, y, -z-1/2",
            "x, -y-1/2, z-1/2",
            "-x-1/2, y-1/2, z",
            "-z, -x, -y",
            "-z-1/2, x-1/2, y",
            "z-1/2, x, -y-1/2",
            "z, -x-1/2, y-1/2",
            "-y, -z, -x",
            "y, -z-1/2, x-1/2",
            "-y-1/2, z-1/2, x",
            "y-1/2, z, -x-1/2",
        ],
        "sites": [
            {"id": "nh", "bond_type": "N-H", "kind": "h_loss", "atom": "H1@0", "class": "all N-H"},
            {"id": "ch", "bond_type": "C-H", "kind": "h_loss", "atom": "H1A@0", "class": "all C-H"},
            {"id": "cn", "bond_type": "C-N", "kind": "bond_loss", "atoms": ["N1@0", "C1@0"], "class": "all C-N"},
            {"id": "cc", "bond_type": "C-C", "kind": "bond_loss", "atoms": ["C1@0", "C2@0"], "class": "all C-C"},
        ],
    },
    "PAP-2": {
        "cif": STRUCTURES / "PAP-2" / "ordered.cif",
        "formula": {"C": 4, "H": 12, "N": 2},
        "charge": 2,
        "multiplicity": 1,
        "parent": "H2pz2p",
        "symmetry_ops": ["x, y, z"],
        "sites": [
            {"id": "nh", "bond_type": "N-H", "kind": "h_loss", "atom": "H00A", "class": "all N-H"},
            {"id": "ch", "bond_type": "C-H", "kind": "h_loss", "atom": "H00E", "class": "all C-H"},
            {"id": "cn", "bond_type": "C-N", "kind": "bond_loss", "atoms": ["N00L", "C00N"], "class": "all C-N"},
            {"id": "cc", "bond_type": "C-C", "kind": "bond_loss", "atoms": ["C00N", "C00P"], "class": "all C-C"},
        ],
    },
    "PAP-H2": {
        "cif": STRUCTURES / "PAP-H2" / "ordered.cif",
        "formula": {"C": 5, "H": 14, "N": 2},
        "charge": 2,
        "multiplicity": 1,
        "parent": "H2hpz2p",
        "symmetry_ops": ["x, y, z"],
        "sites": [
            {"id": "nh_n1", "bond_type": "N-H", "kind": "h_loss", "atom": "H1A", "class": "N1-bound N-H"},
            {"id": "nh_n2", "bond_type": "N-H", "kind": "h_loss", "atom": "H2A", "class": "N2-bound N-H"},
            {"id": "ch_short_alpha", "bond_type": "C-H", "kind": "h_loss", "atom": "H1C", "class": "short-arc alpha C-H"},
            {"id": "ch_long_alpha", "bond_type": "C-H", "kind": "h_loss", "atom": "H5A", "class": "long-arc alpha C-H"},
            {"id": "ch_long_beta", "bond_type": "C-H", "kind": "h_loss", "atom": "H4A", "class": "long-arc beta C-H"},
            {"id": "cn_short", "bond_type": "C-N", "kind": "bond_loss", "atoms": ["N1", "C1"], "class": "short-arc C-N"},
            {"id": "cn_long", "bond_type": "C-N", "kind": "bond_loss", "atoms": ["N1", "C5"], "class": "long-arc C-N"},
            {"id": "cc_short", "bond_type": "C-C", "kind": "bond_loss", "atoms": ["C1", "C2"], "class": "short-arc C-C"},
            {"id": "cc_long", "bond_type": "C-C", "kind": "bond_loss", "atoms": ["C4", "C5"], "class": "long-arc C-C"},
        ],
    },
}


def number(token: str) -> float:
    """Parse a CIF numeric token that may include an uncertainty."""
    return float(re.sub(r"\([^)]*\)", "", token))


def parse_atom_sites(cif_path: Path) -> list[Atom]:
    """Read the atom-site loop required by these simple project CIFs."""
    lines = cif_path.read_text().splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "_atom_site_label":
            continue
        headers: list[str] = []
        cursor = index
        while cursor < len(lines) and lines[cursor].lstrip().startswith("_atom_site_"):
            headers.append(lines[cursor].split()[0])
            cursor += 1
        required = [
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        ]
        if not all(header in headers for header in required):
            continue

        columns = {header: headers.index(header) for header in required}
        atoms: list[Atom] = []
        for row in lines[cursor:]:
            fields = row.split()
            if not fields or row.startswith("loop_") or row.startswith("_"):
                break
            if len(fields) < len(headers):
                continue
            atoms.append(
                Atom(
                    label=fields[columns["_atom_site_label"]],
                    element=fields[columns["_atom_site_type_symbol"]],
                    x=number(fields[columns["_atom_site_fract_x"]]),
                    y=number(fields[columns["_atom_site_fract_y"]]),
                    z=number(fields[columns["_atom_site_fract_z"]]),
                )
            )
        return atoms
    raise ValueError(f"No atom-site loop found in {cif_path}")


def parse_cell(cif_path: Path) -> tuple[float, float, float]:
    text = cif_path.read_text()
    values = []
    for field in ("_cell_length_a", "_cell_length_b", "_cell_length_c"):
        match = re.search(rf"^{field}\s+([^\s]+)", text, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing {field} in {cif_path}")
        values.append(number(match.group(1)))
    return tuple(values)


def evaluate_symmetry(expression: str, x: float, y: float, z: float) -> float:
    """Evaluate the restricted arithmetic syntax used by the supplied CIFs."""
    if not re.fullmatch(r"[xyzXYZ0-9+\-*/. ]+", expression):
        raise ValueError(f"Unexpected symmetry expression: {expression}")
    value = eval(expression, {"__builtins__": {}}, {"x": x, "y": y, "z": z})
    return float(value) % 1.0


def apply_symmetry(atom: Atom, operation: str, index: int) -> Atom:
    components = operation.replace(" ", "").split(",")
    if len(components) != 3:
        raise ValueError(f"Malformed symmetry operation: {operation}")
    return Atom(
        label=f"{atom.label}@{index}",
        element=atom.element,
        x=evaluate_symmetry(components[0], atom.x, atom.y, atom.z),
        y=evaluate_symmetry(components[1], atom.x, atom.y, atom.z),
        z=evaluate_symmetry(components[2], atom.x, atom.y, atom.z),
    )


def frac_difference(first: float, second: float) -> float:
    return (first - second + 0.5) % 1.0 - 0.5


def cart_distance(first: Atom, second: Atom, cell: tuple[float, float, float]) -> float:
    return math.sqrt(
        sum(
            (frac_difference(a, b) * length) ** 2
            for a, b, length in zip((first.x, first.y, first.z), (second.x, second.y, second.z), cell)
        )
    )


def unique_atoms(atoms: Iterable[Atom]) -> list[Atom]:
    result: list[Atom] = []
    for atom in atoms:
        if not any(
            atom.element == other.element
            and max(abs(frac_difference(left, right)) for left, right in zip((atom.x, atom.y, atom.z), (other.x, other.y, other.z))) < 1e-5
            for other in result
        ):
            result.append(atom)
    return result


def source_label(atom: Atom) -> str:
    return atom.label.split("@", maxsplit=1)[0]


def symmetry_index(atom: Atom) -> int:
    return int(atom.label.rsplit("@", maxsplit=1)[1])


def molecular_components(atoms: list[Atom], cell: tuple[float, float, float]) -> list[list[Atom]]:
    """Find C/N molecular components with conservative covalent cutoffs."""
    neighbors = [set() for _ in atoms]
    for first, atom in enumerate(atoms):
        for second in range(first + 1, len(atoms)):
            other = atoms[second]
            if cart_distance(atom, other, cell) <= 1.80:
                neighbors[first].add(second)
                neighbors[second].add(first)

    components = []
    unseen = set(range(len(atoms)))
    while unseen:
        todo = [unseen.pop()]
        component = []
        while todo:
            current = todo.pop()
            component.append(atoms[current])
            next_atoms = neighbors[current] & unseen
            unseen -= next_atoms
            todo.extend(next_atoms)
        components.append(component)
    return components


def extract_dap_cation(base: list[Atom], config: dict, cell: tuple[float, float, float]) -> list[Atom]:
    """Reconstruct one H2DABCO2+ from the special-position asymmetric unit."""
    operations = config["symmetry_ops"]
    expanded = [
        apply_symmetry(atom, operation, index)
        for atom in base
        for index, operation in enumerate(operations)
    ]
    physical = unique_atoms(expanded)
    heavy = [atom for atom in physical if atom.element != "H"]
    component = next(
        group for group in molecular_components(heavy, cell)
        if any(atom.label == "C1@0" for atom in group)
    )
    selected: list[Atom] = list(component)
    for heavy_atom in component:
        attached = [
            atom
            for atom in physical
            if atom.element == "H" and cart_distance(atom, heavy_atom, cell) <= 1.20
        ]
        selected.extend(attached)
    return selected


def expanded_cation(material: str, config: dict) -> list[Atom]:
    """Expand the explicit C/H/N asymmetric-unit fragment as necessary."""
    cell = parse_cell(config["cif"])
    if material == "DAP-2":
        expanded = extract_dap_cation(
            [atom for atom in parse_atom_sites(config["cif"]) if atom.element in {"C", "H", "N"}],
            config,
            cell,
        )
    else:
        base = [atom for atom in parse_atom_sites(config["cif"]) if atom.element in {"C", "H", "N"}]
        expanded = list(
            apply_symmetry(atom, operation, index)
            for atom in base
            for index, operation in enumerate(["x, y, z"])
        )
        expanded = unique_atoms(expanded)
        expanded = [Atom(source_label(atom), atom.element, atom.x, atom.y, atom.z) for atom in expanded]
    expected = config["formula"]
    counts = {element: sum(atom.element == element for atom in expanded) for element in expected}
    if counts != expected:
        raise ValueError(f"{material}: formula mismatch after symmetry expansion: {counts} != {expected}")
    return expanded


def translate_near_reference(atoms: list[Atom], cell: tuple[float, float, float]) -> list[tuple[Atom, tuple[float, float, float]]]:
    """Map each atom to the nearest image of the first N atom."""
    reference = next(atom for atom in atoms if atom.element == "N")
    translated = []
    for atom in atoms:
        shifts = tuple(round(reference_coord - coordinate) for coordinate, reference_coord in zip((atom.x, atom.y, atom.z), (reference.x, reference.y, reference.z)))
        translated.append((atom, shifts))
    return translated


def cartesian(atom: Atom, shift: tuple[float, float, float], cell: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple((coordinate + offset) * length for coordinate, offset, length in zip((atom.x, atom.y, atom.z), shift, cell))


def labelled_atoms(material: str, atoms: list[Atom], cell: tuple[float, float, float]) -> list[tuple[str, Atom, tuple[float, float, float]]]:
    """Map all atoms to the nearest periodic image of the first nitrogen."""
    positions = translate_near_reference(atoms, cell)
    return [(atom.label, atom, cartesian(atom, shift, cell)) for atom, shift in positions]


def validate_site_registry(material: str, labelled: list[tuple[str, Atom, tuple[float, float, float]]], config: dict) -> None:
    names = {label for label, _, _ in labelled}
    for site in config["sites"]:
        referenced = [site["atom"]] if site["kind"] == "h_loss" else site["atoms"]
        absent = [atom for atom in referenced if atom not in names]
        if absent:
            raise ValueError(f"{material}: site {site['id']} references absent atoms {absent}")


def write_xyz(path: Path, labelled: list[tuple[str, Atom, tuple[float, float, float]]], comment: str) -> None:
    lines = [str(len(labelled)), comment]
    for label, atom, (x, y, z) in labelled:
        lines.append(f"{atom.element:<2} {x:16.8f} {y:16.8f} {z:16.8f}  # {label}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    INPUTS.mkdir(exist_ok=True)
    registry = {"method": "experimental CIF asymmetric-unit extraction", "materials": {}}
    for material, config in MATERIALS.items():
        cell = parse_cell(config["cif"])
        atoms = expanded_cation(material, config)
        labelled = labelled_atoms(material, atoms, cell)
        validate_site_registry(material, labelled, config)

        xyz_path = INPUTS / f"{material}_parent.xyz"
        write_xyz(
            xyz_path,
            labelled,
            f"{material} {config['parent']} from {config['cif'].relative_to(HERE.parent.parent)}",
        )
        registry["materials"][material] = {
            "parent": config["parent"],
            "source_cif": str(config["cif"].relative_to(HERE.parent.parent)),
            "formula": config["formula"],
            "charge": config["charge"],
            "multiplicity": config["multiplicity"],
            "cell_angstrom": cell,
            "atoms": [
                {"label": label, "element": atom.element, "xyz": [round(value, 8) for value in xyz]}
                for label, atom, xyz in labelled
            ],
            "sites": config["sites"],
        }
        print(f"Wrote {xyz_path.relative_to(HERE)} ({len(labelled)} atoms)")

    (INPUTS / "site_registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Wrote {(INPUTS / 'site_registry.json').relative_to(HERE)}")


if __name__ == "__main__":
    main()