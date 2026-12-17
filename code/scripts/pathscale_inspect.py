"""List every radius-0 path, with the local equation a chemist can read.

Counts alone are in radius_counts.json. This pass keeps one row per distinct
trace: how many molecules share it, the equation, and whether the terminal
atoms are the same atoms that were in the molecule at generation.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pathscale_case as case  # noqa: E402
from pathscale.equation import equations, sketch
from pathscale.graph import ball, induced
from pathscale.trace import project


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=0)
    args = parser.parse_args()
    banks = sorted((args.runtime_root / "runtime" / "chemical").glob("*.generation.sqlite"))
    if len(banks) != 9:
        raise SystemExit(f"expected 9 generation banks, found {len(banks)}")
    grouped: dict[tuple[str, str, str], dict] = {}
    for bank in banks:
        started = time.perf_counter()
        material = inspect_bank(bank, args.radius, grouped)
        print(f"{bank.stem}: {material} in {time.perf_counter() - started:.1f}s", flush=True)
    report = _report(args.radius, grouped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output, flush=True)
    for block in report["groups"]:
        print(
            f"  {block['material']} {block['product']}: {block['paths']} paths, "
            f"{block['equation_texts']} equation texts, {block['singletons']} singletons",
            flush=True,
        )
    return 0


def inspect_bank(path: Path, radius: int, grouped: dict) -> str:
    generation = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    generation.execute("pragma query_only=on")
    meta = dict(generation.execute("select key, value from metadata"))
    record = json.loads(meta["record"])
    types = case.atom_types(record["trajectory"])
    source = sqlite3.connect(f"file:{meta['source']}?mode=ro", uri=True)
    source.execute("pragma query_only=on")
    needed: set[int] = set()
    packed = []
    for component, formula, cutoff, witness, origins in case._cases(generation):
        witness = witness[: cutoff + 1]
        packed.append((component, formula, cutoff, witness, origins))
        for step in witness:
            needed.update(int(item) for item in step["before"])
            needed.update(int(item) for item in step["after"])
    components = case.load_components(source, needed)
    for index, (component, formula, cutoff, witness, origins) in enumerate(packed, start=1):
        history = case.build_history(
            f"{record['id']}:{component}", cutoff, witness, origins, components, types
        )
        born = _born_atoms(witness, cutoff, components)
        focus = set(history.focus)
        trace = project(history, radius)
        text = " ; ".join(equations(trace)) if trace.steps else _resting(history, radius)
        labels = [_label(step.label) for step in trace.steps]
        identity = json.dumps(_plain(trace.key), ensure_ascii=False)
        slot = grouped.get((record["material"], formula, identity))
        if slot is None:
            slot = {
                "material": record["material"],
                "product": formula,
                "members": 0,
                "same_atoms": 0,
                "replaced_atoms": 0,
                "steps": len(trace.steps),
                "text": text,
                "labels": labels,
            }
            grouped[(record["material"], formula, identity)] = slot
        slot["members"] += 1
        if focus == born:
            slot["same_atoms"] += 1
        else:
            slot["replaced_atoms"] += 1
        if index % 200 == 0:
            print(f"  {path.stem} {index}", flush=True)
    source.close()
    generation.close()
    return str(record["material"])


def _born_atoms(witness, cutoff, components) -> set[int]:
    present: set[int] = set()
    for cid in witness[cutoff]["after"]:
        members, _bonds = components[int(cid)]
        present.update(members)
    return present


def _resting(history, radius: int) -> str:
    frame = history.active_frames()[-1]
    seen = ball(frame.graph, history.focus, radius)
    return sketch(induced(frame.graph, seen), history.focus) or "."


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _label(label) -> str:
    parts = []
    for action, left_el, left_lab, right_el, right_lab, order in label:
        left = left_el + (":" + left_lab if left_lab else "")
        right = right_el + (":" + right_lab if right_lab else "")
        bond = {1: "-", 2: "=", 3: "#"}.get(order, f":{order}")
        parts.append(f"{action} {left}{bond}{right}")
    return " & ".join(parts)


def _report(radius: int, grouped: dict) -> dict:
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for slot in grouped.values():
        buckets[(slot["material"], slot["product"])].append(slot)
    groups = []
    for material, product in sorted(buckets):
        rows = sorted(buckets[(material, product)], key=lambda row: (-row["members"], row["text"], row["labels"]))
        texts: dict[str, int] = defaultdict(int)
        for row in rows:
            texts[row["text"]] += row["members"]
        groups.append({
            "material": material,
            "product": product,
            "members": sum(row["members"] for row in rows),
            "paths": len(rows),
            "equation_texts": len(texts),
            "singletons": sum(1 for row in rows if row["members"] == 1),
            "same_atoms": sum(row["same_atoms"] for row in rows),
            "replaced_atoms": sum(row["replaced_atoms"] for row in rows),
            "paths_detail": [
                {
                    "members": row["members"],
                    "steps": row["steps"],
                    "same_atoms": row["same_atoms"],
                    "replaced_atoms": row["replaced_atoms"],
                    "text": row["text"],
                    "labels": row["labels"],
                }
                for row in rows
            ],
        })
    return {
        "schema": "pathscale-r0-inspection-v1",
        "radius": radius,
        "focus": "atom ids in final_origins, the terminal molecule",
        "cutoff": "first_generation_trace_index; later events stay out of the trace",
        "groups": groups,
    }


if __name__ == "__main__":
    raise SystemExit(main())
