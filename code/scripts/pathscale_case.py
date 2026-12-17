"""Case-study adapter. Reads sealed generation banks and reports path counts.

The library never sees material names. This script does: it chooses the focus
atoms and the cutoff, then asks pathscale for radii 0, 1, and 2.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithm" / "pathscale" / "src"))

from pathscale.graph import BondGraph  # noqa: E402
from pathscale.history import Frame, History  # noqa: E402
from pathscale.trace import project  # noqa: E402


ELEMENTS = ("H", "C", "N", "O", "Cl", "K")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radii", default="0,1,2")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many histories per bank; 0 means all")
    args = parser.parse_args()
    radii = tuple(int(part) for part in args.radii.split(",") if part != "")
    banks = sorted((args.runtime_root / "runtime" / "chemical").glob("*.generation.sqlite"))
    if len(banks) != 9:
        raise SystemExit(f"expected 9 generation banks, found {len(banks)}")
    grouped: dict[tuple[str, str, int], list] = defaultdict(list)
    members: dict[tuple[str, str], int] = defaultdict(int)
    for bank in banks:
        started = time.perf_counter()
        material = consume_bank(bank, args.limit, radii, grouped, members)
        print(f"{bank.stem}: {material} in {time.perf_counter() - started:.1f}s", flush=True)
    report = {
        "schema": "pathscale-case-counts-v1",
        "radii": list(radii),
        "history_count": sum(members.values()),
        "focus": "atom ids in final_origins, the terminal molecule",
        "cutoff": "first_generation_trace_index; later events stay out of the trace",
        "groups": [],
    }
    products = sorted({(material, formula) for material, formula, _radius in grouped})
    for material, formula in products:
        block = {"material": material, "product": formula, "members": members[(material, formula)], "by_radius": []}
        previous = None
        for radius in radii:
            started = time.perf_counter()
            keys = grouped[(material, formula, radius)]
            lengths = [len(key[1]) for key in keys]
            path_count = len(set(keys))
            if previous is not None and path_count < previous:
                monotone = False
            else:
                monotone = True
            previous = path_count
            block["by_radius"].append({
                "radius": radius,
                "paths": path_count,
                "members": len(keys),
                "steps": _steps(lengths),
                "paths_do_not_decrease_from_previous_radius": monotone if radius != radii[0] else True,
            })
            print(
                f"  {material} {formula} r={radius}: {path_count} paths / {len(keys)} "
                f"in {time.perf_counter() - started:.1f}s",
                flush=True,
            )
        report["groups"].append(block)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output, flush=True)
    return 0


def _steps(lengths: list[int]) -> dict:
    if not lengths:
        return {"min": 0, "median": 0, "max": 0}
    return {
        "min": min(lengths),
        "median": statistics.median(lengths),
        "max": max(lengths),
    }


def consume_bank(path: Path, limit: int, radii: tuple[int, ...], grouped, members) -> str:
    generation = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    generation.execute("pragma query_only=on")
    meta = dict(generation.execute("select key, value from metadata"))
    record = json.loads(meta["record"])
    types = atom_types(record["trajectory"])
    source = sqlite3.connect(f"file:{meta['source']}?mode=ro", uri=True)
    source.execute("pragma query_only=on")
    needed: set[int] = set()
    seen = 0
    for _component, _formula, _cutoff, witness, _origins in _cases(generation):
        seen += 1
        if limit and seen > limit:
            break
        for step in witness:
            needed.update(int(item) for item in step["before"])
            needed.update(int(item) for item in step["after"])
    components = load_components(source, needed)
    seen = 0
    for component, formula, cutoff, witness, origins in _cases(generation):
        seen += 1
        if limit and seen > limit:
            break
        history = build_history(f"{record['id']}:{component}", cutoff, witness, origins, components, types)
        members[(record["material"], formula)] += 1
        for radius in radii:
            grouped[(record["material"], formula, radius)].append(project(history, radius).key)
        if seen % 100 == 0:
            print(f"  {path.stem} {seen}", flush=True)
    source.close()
    generation.close()
    return str(record["material"])


def _cases(generation: sqlite3.Connection):
    rows = generation.execute(
        "select component, json_extract(evidence, '$.formula'), "
        "json_extract(evidence, '$.first_generation_trace_index'), "
        "json_extract(evidence, '$.witness'), "
        "json_extract(evidence, '$.final_origins') from cases order by component"
    )
    for component, formula, cutoff, witness_text, origins_text in rows:
        yield int(component), str(formula), int(cutoff), json.loads(witness_text), json.loads(origins_text)


def load_components(db: sqlite3.Connection, needed: set[int]) -> dict[int, tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]]:
    found: dict[int, tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]] = {}
    ids = sorted(needed)
    for start in range(0, len(ids), 4000):
        chunk = ids[start:start + 4000]
        marks = ",".join("?" for _ in chunk)
        for cid, atoms_text, bonds_text in db.execute(
            f"select id, atoms, bonds from components where id in ({marks})", chunk
        ):
            atoms = tuple(int(atom) for atom in json.loads(atoms_text))
            bonds = tuple(tuple(int(part) for part in text.split("-")) for text in json.loads(bonds_text))
            found[int(cid)] = (atoms, bonds)
    missing = needed - set(found)
    if missing:
        raise RuntimeError(f"missing {len(missing)} components, for example {min(missing)}")
    return found


def build_history(history_id, cutoff, witness, origins, components, types) -> History:
    focus = tuple(sorted(int(row["atom"]) for row in origins))
    if not focus:
        raise RuntimeError(f"{history_id} has no focus atoms")
    frames: list[Frame] = []
    rest = [int(item) for item in witness[0]["after"]]
    frames.append(snapshot(rest, components, types, focus))
    generation_frame = 0 if cutoff == 0 else None
    for index, step in enumerate(witness[1:], start=1):
        before_ids = [int(item) for item in step["before"]]
        consumed = set(before_ids)
        stay = [cid for cid in rest if cid not in consumed]
        before = _unique(stay + before_ids)
        after = _unique(stay + [int(item) for item in step["after"]])
        before_frame = snapshot(before, components, types, focus)
        after_frame = snapshot(after, components, types, focus)
        if before_frame.graph.bonds != frames[-1].graph.bonds or before_frame.graph.elements != frames[-1].graph.elements:
            frames.append(before_frame)
        frames.append(after_frame)
        if index == cutoff:
            generation_frame = len(frames) - 1
        rest = [cid for cid in after if _holds(cid, components, focus)]
    if generation_frame is None:
        raise RuntimeError(f"{history_id} never reached its cutoff frame {cutoff}")
    return History(history_id, focus, tuple(frames), until=generation_frame)


def snapshot(comp_ids, components, types, focus) -> Frame:
    atoms: dict[int, tuple[str, str]] = {}
    bonds = []
    for cid in comp_ids:
        members, stored = components[cid]
        for atom in members:
            atoms[atom] = (types[atom], "")
        bonds.extend(stored)
    for atom in focus:
        atoms.setdefault(atom, (types[atom], ""))
    return Frame(BondGraph.build(atoms, bonds))


def _holds(cid, components, focus) -> bool:
    members, _bonds = components[cid]
    return any(atom in focus for atom in members)


def _unique(values: list[int]) -> list[int]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def atom_types(dump_path: str) -> dict[int, str]:
    symbols = ELEMENTS
    result = {}
    with open(dump_path, encoding="utf-8", errors="replace") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise RuntimeError(f"invalid dump header: {dump_path}")
        if int(handle.readline()) != 0:
            raise RuntimeError(f"initial dump timestep is not zero: {dump_path}")
        if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise RuntimeError(f"invalid atom header: {dump_path}")
        count = int(handle.readline())
        if not handle.readline().startswith("ITEM: BOX BOUNDS"):
            raise RuntimeError(f"invalid box header: {dump_path}")
        for _ in range(3):
            handle.readline()
        columns = handle.readline().split()[2:]
        id_column = columns.index("id")
        type_column = columns.index("type")
        for _ in range(count):
            row = handle.readline().split()
            atom = int(row[id_column]) - 1
            kind = int(row[type_column])
            if atom in result or not 1 <= kind <= len(symbols):
                raise RuntimeError(f"invalid dump identity in {dump_path}")
            result[atom] = symbols[kind - 1]
    return result


if __name__ == "__main__":
    raise SystemExit(main())
