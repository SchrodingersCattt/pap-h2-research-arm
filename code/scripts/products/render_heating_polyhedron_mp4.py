#!/usr/bin/env python3
"""Render a full-atom Heating trajectory from a polyhedron validity ledger."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _lib import legacy_npt300 as nptlib  # noqa: E402
from mat_viewer.loader.lammps_batch import (  # noqa: E402
    index_lammps_dump,
    read_lammps_frame,
)
from mat_viewer.render.animation_time import draw_time_label  # noqa: E402
from mat_viewer.render.batch_pipeline import fit_shared_frame_camera  # noqa: E402
from mat_viewer.render.cpu.batch import render_frame_batch, warm_batch_renderer  # noqa: E402
from mat_viewer.render.cpu.raster import composite_primitives  # noqa: E402
from mat_viewer.render.fast_animation import _mp4_writer  # noqa: E402
from mat_viewer.render.geometry import (  # noqa: E402
    polyhedron_edges_primitive,
    polyhedron_primitive,
)
from molcrys_kit.structures import BondPairs  # noqa: E402


A_COLORS = {"A-X12": "#4A90C4", "B-X6": "#C97A50"}
WARNING_COLOR = "#C43C35"
B_SYMBOLS = {"DAP-2": "K", "PAP-2": "K", "PAP-H2": "K", "PAP-H4": "N"}
ALKALI_NUMBERS = np.asarray([3, 11, 19, 37, 55, 87], dtype=np.uint8)
_WORKER_STATE: dict[str, object] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_proxy(frame):
    return SimpleNamespace(positions=frame.positions, cell=frame.cell)


def _canonical_bond_pairs(a_fragments, x_fragments) -> BondPairs:
    """Build fixed intra-fragment bonds from the verified MolCrysKit topology.

    Heating trajectories contain ionic/coordination contacts whose distances
    are not covalent bonds. The animation must therefore never infer bonds
    from instantaneous distances. Only edges in the canonical A-site and
    perchlorate fragment graphs are rendered.
    """
    pairs = []
    for fragment in (*a_fragments, *x_fragments):
        indices = np.asarray(fragment.indices, dtype=np.int64)
        for left, right in fragment.edges:
            i, j = sorted((int(indices[left]), int(indices[right])))
            pairs.append((i, j))
    unique = np.asarray(sorted(set(pairs)), dtype=np.int32)
    if unique.size == 0:
        unique = np.empty((0, 2), dtype=np.int32)
    else:
        unique = unique.reshape(-1, 2)
    return BondPairs(
        pairs=unique,
        vectors=np.zeros((len(unique), 3), dtype=np.float32),
        distances=np.zeros(len(unique), dtype=np.float32),
    )


def _tracked_shells(
    centers: np.ndarray,
    ligands: np.ndarray,
    cell: np.ndarray,
    *,
    tracked_ligands: np.ndarray,
) -> np.ndarray:
    inverse = np.linalg.inv(cell)
    delta = (ligands[None, :, :] - centers[:, None, :]) @ inverse
    delta -= np.rint(delta)
    delta = delta @ cell
    rows = np.arange(len(centers))[:, None]
    return centers[:, None, :] + delta[rows, tracked_ligands]


def _polyhedron_primitives(
    frame,
    a_batch,
    x_batch,
    b_indices: np.ndarray,
    *,
    frame_index: int,
    ledger: dict[str, np.ndarray],
) -> tuple[tuple[object, ...], dict[str, int]]:
    proxy = _frame_proxy(frame)
    a_centers, _ = nptlib.batch_centers(proxy, a_batch)
    x_centers, _ = nptlib.batch_centers(proxy, x_batch)
    b_centers = frame.positions[b_indices]
    a_shells = _tracked_shells(
        a_centers, x_centers, frame.cell, tracked_ligands=ledger["a_ligands"]
    )
    b_shells = _tracked_shells(
        b_centers, x_centers, frame.cell, tracked_ligands=ledger["b_ligands"]
    )
    grid_position = max(
        0,
        int(np.searchsorted(ledger["grid_frames"], frame_index, side="right") - 1),
    )
    a_scores = ledger["a_cshm"][grid_position]
    b_scores = ledger["b_cshm"][grid_position]
    a_visible = (
        (frame_index < ledger["a_chemical_exit_frame"])
        & (frame_index < ledger["a_shell_loss_frame"])
        & (frame_index < ledger["a_cshm_collapse_frame"])
    )
    b_visible = (
        (frame_index < ledger["b_shell_loss_frame"])
        & (frame_index < ledger["b_cshm_collapse_frame"])
    )
    primitives: list[object] = []
    counts: dict[str, int] = {}
    warnings: dict[str, int] = {}
    for kind, shells, visible, scores in (
        ("A-X12", a_shells, a_visible, a_scores),
        ("B-X6", b_shells, b_visible, b_scores),
    ):
        shown = 0
        warned = 0
        for site_id in np.flatnonzero(visible):
            shell = shells[site_id]
            try:
                faces = ConvexHull(shell).simplices.tolist()
            except Exception:
                continue
            score = float(scores[site_id])
            warning = np.isfinite(score) and score >= 3.0
            moderate = np.isfinite(score) and score >= 0.5
            color = WARNING_COLOR if warning else A_COLORS[kind]
            fill_alpha = 0.03 if warning else (0.08 if moderate else 0.20)
            edge_alpha = 0.90 if warning else (0.48 if moderate else 0.65)
            semantic_id = f"polyhedron:{kind}:{site_id}"
            primitives.append(
                polyhedron_primitive(
                    semantic_id,
                    shell,
                    faces,
                    color,
                    alpha=fill_alpha,
                    metadata={
                        "kind": "polyhedron",
                        "polyhedron_kind": kind,
                        "site_id": int(site_id),
                        "cshm": score,
                    },
                )
            )
            primitives.append(
                polyhedron_edges_primitive(
                    f"{semantic_id}:edges",
                    shell,
                    faces,
                    color,
                    width_px=1.05 if warning else 0.75,
                    alpha=edge_alpha,
                )
            )
            shown += 1
            warned += int(warning)
        counts[kind] = shown
        warnings[f"{kind}_warning"] = warned
    return tuple(primitives), {**counts, **warnings}


def _b_indices(frame, material: str, elements: list[str], a_batch) -> np.ndarray:
    from ase.data import atomic_numbers

    b_number = atomic_numbers[B_SYMBOLS[material]]
    indices = np.flatnonzero(frame.atomic_numbers == b_number)
    if material == "PAP-H4":
        a_indices = set(np.asarray(a_batch.indices).reshape(-1).tolist())
        indices = np.asarray([index for index in indices if index not in a_indices])
    expected = 192
    if len(indices) != expected:
        raise ValueError(f"{material}: expected {expected} B centers, got {len(indices)}")
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=tuple(B_SYMBOLS))
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--validity-ledger", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--frame-range", default="0:10001:10")
    parser.add_argument(
        "--time-scale",
        choices=("linear", "log"),
        default="linear",
        help="Map output frames linearly or logarithmically over the selected source frames.",
    )
    parser.add_argument(
        "--output-frames",
        type=int,
        default=0,
        help="Output frame count for logarithmic sampling; zero keeps the linear selection count.",
    )
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--atom-scale", type=float, default=0.70)
    parser.add_argument("--bond-radius", type=float, default=0.07)
    parser.add_argument("--bond-skin", type=float, default=0.5)
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def _frame_indices(
    spec: str,
    total: int,
    *,
    time_scale: str = "linear",
    output_frames: int = 0,
) -> list[int]:
    values = [int(value) if value else None for value in spec.split(":")]
    if len(values) not in (2, 3):
        raise ValueError("frame range must be START:STOP[:STEP]")
    selected = list(range(*slice(*values).indices(total)))
    if len(selected) < 2:
        raise ValueError("animation requires at least two frames")
    if time_scale == "linear":
        if output_frames not in (0, len(selected)):
            raise ValueError("--output-frames is only configurable with --time-scale log")
        return selected
    if time_scale != "log":
        raise ValueError(f"unsupported time scale: {time_scale}")
    count = output_frames or len(selected)
    if count < 2:
        raise ValueError("logarithmic animation requires at least two output frames")
    if count > len(selected):
        raise ValueError(
            "logarithmic animation cannot contain more output frames than "
            "available source frames"
        )
    # Equal output intervals approximately cover equal intervals of
    # log(1 + source ordinal). Project the rounded targets onto a strictly
    # increasing sequence so every video frame is a distinct trajectory frame;
    # dense early frames are rendered rather than simulated by frozen repeats.
    positions = np.expm1(
        np.linspace(0.0, np.log1p(len(selected) - 1), count)
    )
    ordinals = np.rint(positions).astype(int)
    ordinals = np.maximum(ordinals, np.arange(count))
    ordinals = np.minimum(
        ordinals,
        (len(selected) - count) + np.arange(count),
    )
    ordinals[0] = 0
    ordinals[-1] = len(selected) - 1
    selected = [selected[index] for index in ordinals]
    if len(set(selected)) != len(selected):
        raise RuntimeError("logarithmic frame projection produced duplicate frames")
    return selected


def _worker_init(state: dict[str, object]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = state
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass
    warm_batch_renderer()


def _render_frame_worker(
    task: tuple[int, int],
) -> tuple[int, bytes, dict[str, int]]:
    if _WORKER_STATE is None:
        raise RuntimeError("render worker was not initialized")
    ordinal, frame_index = task
    state = _WORKER_STATE
    frame = read_lammps_frame(state["dump"], frame_index, sort_by_id=True)
    canonical_pairs = np.asarray(state["bond_pairs"], dtype=np.int32)
    if len(canonical_pairs):
        direct_vectors = (
            frame.positions[canonical_pairs[:, 1]]
            - frame.positions[canonical_pairs[:, 0]]
        )
        direct_distances = np.linalg.norm(direct_vectors, axis=1)
        keep = direct_distances <= float(state["bond_display_cutoff_A"])
        display_pairs = canonical_pairs[keep]
        display_distances = direct_distances[keep]
    else:
        display_pairs = np.empty((0, 2), dtype=np.int32)
        display_distances = np.empty((0,), dtype=np.float32)
    bonds = BondPairs(
        pairs=display_pairs,
        vectors=np.zeros((len(display_pairs), 3), dtype=np.float32),
        distances=np.asarray(display_distances, dtype=np.float32),
    )
    rendered = render_frame_batch(
        frame,
        state["camera"],
        width=int(state["width"]) * int(state["scale"]),
        height=int(state["height"]) * int(state["scale"]),
        atom_scale=float(state["atom_scale"]),
        show_hydrogen=True,
        show_cell=True,
        bonds=bonds,
        bond_radius=float(state["bond_radius"]),
    )
    overlays, frame_counts = _polyhedron_primitives(
        frame,
        state["a_batch"],
        state["x_batch"],
        state["b_indices"],
        frame_index=frame_index,
        ledger=state["ledger"],
    )
    rgba, _ = composite_primitives(
        rendered.rgba,
        rendered.depth,
        state["camera"],
        overlays,
    )
    if int(state["scale"]) != 1:
        from PIL import Image

        rgba = np.asarray(
            Image.fromarray(rgba).resize(
                (int(state["width"]), int(state["height"])),
                resample=Image.Resampling.LANCZOS,
            )
        )
    from PIL import Image

    time_ps = frame.timestep * float(state["timestep_fs"]) / 1000.0
    image = draw_time_label(Image.fromarray(rgba), f"t = {time_ps:.4g} ps")
    rgb = np.ascontiguousarray(np.asarray(image)[:, :, :3])
    return ordinal, rgb.tobytes(), {
        "frame_index": frame_index,
        "timestep": frame.timestep,
        "display_bond_count": int(len(display_pairs)),
        **frame_counts,
    }


def _ordered_results(
    pool: ProcessPoolExecutor,
    tasks: list[tuple[int, int, np.ndarray]],
    *,
    window: int,
):
    futures: dict[int, Future[tuple[int, bytes, dict[str, int]]]] = {}
    next_submit = 0
    for expected in range(len(tasks)):
        while next_submit < len(tasks) and len(futures) < window:
            futures[next_submit] = pool.submit(
                _render_frame_worker,
                tasks[next_submit],
            )
            next_submit += 1
        yield futures.pop(expected).result()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    trajectory = Path(args.trajectory).resolve()
    structures_manifest = Path(args.structures_manifest).resolve()
    output = Path(args.output).resolve()
    receipt = Path(args.receipt).resolve()
    if not trajectory.is_file() or not structures_manifest.is_file():
        raise FileNotFoundError("trajectory and structures manifest must exist")
    if args.width <= 0 or args.height <= 0 or args.scale <= 0:
        raise ValueError("width, height, and scale must be positive")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if (
        args.fps <= 0.0
        or args.atom_scale <= 0.0
        or args.bond_radius <= 0.0
    ):
        raise ValueError("fps, atom scale, and bond radius must be positive")
    manifest = yaml.safe_load(structures_manifest.read_text(encoding="utf-8"))
    item = manifest["materials"][args.material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        args.material,
        Path(item["supercell_cif"]),
        Path(item["lammps_data"]),
        elements,
    )
    a_batch = nptlib.fragment_batch(a_fragments)
    x_batch = nptlib.fragment_batch(x_fragments)
    ledger_path = Path(args.validity_ledger).resolve()
    if not ledger_path.is_file():
        raise FileNotFoundError(ledger_path)
    with np.load(ledger_path) as source:
        ledger = {name: source[name] for name in source.files}
    dump = index_lammps_dump(trajectory)
    indices = _frame_indices(
        args.frame_range,
        len(dump.records),
        time_scale=args.time_scale,
        output_frames=args.output_frames,
    )
    first = read_lammps_frame(dump, indices[0], sort_by_id=True)
    expected_atoms = int(item["atom_count"])
    if first.natoms != expected_atoms:
        raise ValueError(
            f"{args.material}: expected {expected_atoms} full-supercell atoms, "
            f"got {first.natoms}"
        )
    b_indices = _b_indices(first, args.material, elements, a_batch)
    camera_indices = tuple(dict.fromkeys((indices[0], indices[len(indices) // 2], indices[-1])))
    camera = fit_shared_frame_camera(
        tuple(
            read_lammps_frame(dump, index, sort_by_id=False)
            for index in camera_indices
        ),
        width=args.width,
        height=args.height,
        projection="orthographic",
        camera_axis=None,
        view_direction=None,
        camera_position=None,
        camera_up=None,
        fit_multiplier=1.8,
        zoom=1.0,
        framing_margin=1.12,
        ortho_scale=None,
        show_cell=True,
        show_hydrogen=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    partial = receipt.parent / f"{output.stem}.partial.mp4"
    partial.unlink(missing_ok=True)
    writer = _mp4_writer(partial, width=args.width, height=args.height, fps=args.fps)
    counts: list[dict[str, int]] = []
    canonical_bonds = _canonical_bond_pairs(a_fragments, x_fragments)
    worker_state = {
        "dump": dump,
        "camera": camera,
        "a_batch": a_batch,
        "x_batch": x_batch,
        "b_indices": b_indices,
        "bond_pairs": canonical_bonds.pairs,
        "bond_display_cutoff_A": 2.5,
        "ledger": ledger,
        "width": args.width,
        "height": args.height,
        "scale": args.scale,
        "atom_scale": args.atom_scale,
        "bond_radius": args.bond_radius,
        "bond_skin": args.bond_skin,
        "workers": args.workers,
        "timestep_fs": args.timestep_fs,
    }
    tasks = [
        (ordinal, frame_index)
        for ordinal, frame_index in enumerate(indices)
    ]
    try:
        start_methods = multiprocessing.get_all_start_methods()
        context = multiprocessing.get_context(
            "fork" if "fork" in start_methods else "spawn"
        )
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=context,
            initializer=_worker_init,
            initargs=(worker_state,),
        ) as pool:
            for ordinal, rgb, frame_counts in _ordered_results(
                pool,
                tasks,
                window=max(2, args.workers * 2),
            ):
                writer.send(
                    np.frombuffer(rgb, dtype=np.uint8).reshape(
                        args.height,
                        args.width,
                        3,
                    )
                )
                counts.append(frame_counts)
                if ordinal % 10 == 0:
                    print(
                        f"{args.material}: {ordinal + 1}/{len(indices)} "
                        f"A-X12={frame_counts['A-X12']} "
                        f"B-X6={frame_counts['B-X6']}",
                        flush=True,
                    )
    finally:
        writer.close()
    partial.replace(output)
    payload = {
        "schema": "pap-h2.heating-polyhedron-animation/v1",
        "material": args.material,
        "trajectory": str(trajectory),
        "trajectory_sha256": sha256(trajectory),
        "structures_manifest": str(structures_manifest),
        "structures_manifest_sha256": sha256(structures_manifest),
        "output": str(output),
        "output_sha256": sha256(output),
        "output_bytes": output.stat().st_size,
        "selected_frames": indices,
        "time_scale": args.time_scale,
        "output_frames": len(indices),
        "unique_source_frames": len(set(indices)),
        "full_atom_count": expected_atoms,
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "scale": args.scale,
        "atom_scale": args.atom_scale,
        "bond_radius": args.bond_radius,
        "bond_skin": args.bond_skin,
        "hull_visibility_rule": "precomputed late-NPT tracked shell; A before persistent chemical exit; shell complete; before persistent CShM>=3 collapse",
        "workers": args.workers,
        "validity_ledger": str(ledger_path),
        "validity_ledger_sha256": sha256(ledger_path),
        "cshm_visual_states": {
            "clean": "S < 0.5; original color and fill",
            "distorted": "0.5 <= S < 3; original color with reduced fill",
            "warning": "S >= 3 before 500 fs persistence; red edge",
            "collapsed": "S >= 3 for 500 fs; hidden from onset",
        },
        "camera": asdict(camera),
        "bonding": {
            "mode": "fixed_canonical_topology",
            "source": "structures_manifest supercell topology via build_fragments",
            "bond_count": int(len(canonical_bonds.pairs)),
            "display_cutoff_A": 2.5,
            "distance_inference": False,
            "inter_fragment_bonds": False,
            "cross_boundary_display_bonds_omitted": True,
        },
        "polyhedron_counts": counts,
        "elapsed_s": time.perf_counter() - started,
    }
    receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("material", "output", "output_bytes", "output_sha256", "elapsed_s")}, indent=2))


if __name__ == "__main__":
    main()
