"""Render the protic endpoints with MatterVis and verify the bond census."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "algorithm" / "MatterVis"))
DATA = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "protonated_endpoint"
OUT = ROOT / "figures" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "protonated_endpoint"

VIEW = "asymmetric_unit"  # cluster draws only 299 of 336 bonds and invents bare atoms
STYLE = "ball_stick"
COMMON = [
    "--view",
    VIEW,
    "--style",
    STYLE,
    "--orthogonal",
    "--camera-axis",
    "c",
    "--show-hydrogen",
    "--show-cell",
    "--background",
    "#FFFFFF",
    "--width",
    "1400",
    "--height",
    "1400",
    "--scale",
    "3",
    "--backend",
    "cpu",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def census(path: Path) -> dict:
    from mat_viewer.loader import build_bundle_scene, load_structure_input

    structure = load_structure_input(path, frame_indices=[0])
    bundle = structure.frames[0].bundle
    scene = build_bundle_scene(
        bundle,
        display_mode=VIEW,
        show_hydrogen=True,
        include_boundary_replicas=True,
        include_cross_boundary_bond_endpoints=True,
    )
    atoms = scene["draw_atoms"]
    bonds = scene["bonds"]
    elem = [str(a["elem"]) for a in atoms]
    nb: dict[int, dict[str, int]] = {}
    for b in bonds:
        i, j = int(b["i"]), int(b["j"])
        nb.setdefault(i, {}).setdefault(elem[j], 0)
        nb.setdefault(j, {}).setdefault(elem[i], 0)
        nb[i][elem[j]] += 1
        nb[j][elem[i]] += 1
    cl = [i for i, e in enumerate(elem) if e == "Cl"]
    ox = [i for i, e in enumerate(elem) if e == "O"]
    canonical = len(list(bundle.molcrys_analysis.bond_records))
    return {
        "view": VIEW,
        "canonical_bond_records": canonical,
        "drawn_bonds": len(bonds),
        "all_drawn": len(bonds) == canonical,
        "atoms": len(atoms),
        "cl_total": len(cl),
        "cl_with_four_O": sum(1 for i in cl if nb.get(i, {}).get("O", 0) == 4),
        "o_total": len(ox),
        "o_without_cl": sum(1 for i in ox if nb.get(i, {}).get("Cl", 0) == 0),
        "o_with_no_bond_at_all": sum(1 for i in ox if not nb.get(i)),
    }


def render(src: Path, dst: Path, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "mat_viewer", "render", str(src), "-o", str(dst), *COMMON, *extra]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"render failed for {dst.name}:\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")


def site_geometry(path: Path, site: dict) -> dict:
    from ase.io import read

    atoms = read(str(path), index=0)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pos = np.asarray(atoms.get_positions(), dtype=float)

    def d(i: int, j: int) -> float:
        delta = pos[j] - pos[i]
        frac = np.linalg.solve(cell.T, delta)
        frac -= np.round(frac)
        return float(np.linalg.norm(cell.T @ frac))

    return {
        "N_H_A": round(d(site["donor_nitrogen"], site["transferred_hydrogen"]), 3),
        "O_H_A": round(d(site["acceptor_oxygen"], site["transferred_hydrogen"]), 3),
        "Cl_O_A": round(d(site["chlorine"], site["acceptor_oxygen"]), 3),
    }


def site_centre(path: Path, site: dict) -> np.ndarray:
    from ase.io import read

    atoms = read(str(path), index=0)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    idx = [site["donor_nitrogen"], site["transferred_hydrogen"], site["acceptor_oxygen"], site["chlorine"]]
    return pos[idx].mean(axis=0)


def main() -> None:
    own = json.loads((DATA / "endpoint_manifest.json").read_text(encoding="utf-8"))
    site = own["site"]
    print("site:", {k: v for k, v in site.items() if isinstance(v, int)})

    outputs = []
    censuses = {}
    geometry = {}
    for tag in ("reactant", "product"):
        src = DATA / f"{tag}.extxyz"
        censuses[tag] = census(src)
        geometry[tag] = site_geometry(src, site)
        print(f"\n{tag}: census {censuses[tag]}")
        print(f"{tag}: geometry {geometry[tag]}")

        cell_dst = OUT / f"cell_{tag}.png"
        render(src, cell_dst, [])
        outputs.append(cell_dst)

        centre = site_centre(src, site)
        site_dst = OUT / f"site2_{tag}.png"
        render(
            src,
            site_dst,
            [
                "--camera-target",
                f"{centre[0]:.4f}",
                f"{centre[1]:.4f}",
                f"{centre[2]:.4f}",
                "--ortho-scale",
                "11.0",
            ],
        )
        outputs.append(site_dst)

    manifest = {
        "schema": "pap-h2.figure-manifest/v1",
        "canonical_stem": "protonated_endpoint",
        "renderer": "MatterVis (python -m mat_viewer render)",
        "backend": "cpu",
        "projection": "orthographic",
        "camera_axis": "c",
        "view": VIEW,
        "style": STYLE,
        "show_hydrogen": True,
        "show_cell": True,
        "why_this_view": (
            "cluster draws only 299 of the 336 canonical bond records -- exactly the "
            "records with a nonzero right_image_shift -- and leaves 6 oxygens with no "
            "bond at all, which renders as free spheres. asymmetric_unit draws all 336 "
            "with no bare atoms, so it is the only view used here. See "
            "docs/upstream/2026-11-20-mattervis-drops-cross-cell-bonds.md."
        ),
        "bond_census": censuses,
        "site": {
            "donor_nitrogen": site["donor_nitrogen"],
            "transferred_hydrogen": site["transferred_hydrogen"],
            "acceptor_oxygen": site["acceptor_oxygen"],
            "chlorine": site["chlorine"],
            "margin_from_cell_face_A": site["margin_A"],
        },
        "geometry": geometry,
        "structures": {
            "reactant": "data/heating/ft_iter7/reacnet-si01-10fs/protonated_endpoint/reactant.extxyz",
            "product": "data/heating/ft_iter7/reacnet-si01-10fs/protonated_endpoint/product.extxyz",
            "n_atoms": 296,
            "cell": [9.6351, 14.7473, 20.9607],
            "periodic": True,
            "note": "full symmetry-expanded Pbca cell, all atoms, no cut cluster and no displayed-window cropping",
        },
        "outputs": [
            {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in outputs
        ],
        "claim_boundary": (
            "Built product geometry for the protic endpoint. Both endpoints have since "
            "been relaxed to a minimum on the deep potential (0.0097 and 0.0099 eV/A) and "
            "converge under periodic PBE+D3 at the training level, so they are minima of "
            "those surfaces; they are still not experimental structures for this state."
        ),
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT / 'figure_manifest.json'}")
    for p in outputs:
        print(f"  {p.name:24s} {p.stat().st_size:>8d} bytes")


if __name__ == "__main__":
    main()
