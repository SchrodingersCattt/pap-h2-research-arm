"""Name the molecule that holds the product carbon just before CO2 appears.

The generation step's reactant component is read from the sealed banks. Its
bond graph becomes a SMILES string, then MolCrysKit's systematic namer on
feat/systematic-iupac assigns a name. Heavy reading stays on the machine that
holds the banks; naming can run wherever that MolCrysKit checkout is imported.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ELEMENTS = ("H", "C", "N", "O", "Cl", "K")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "name"))
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--graphs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        if args.runtime_root is None:
            raise SystemExit("extract requires --runtime-root")
        report = extract(args.runtime_root)
    else:
        if args.graphs is None:
            raise SystemExit("name requires --graphs")
        report = name(json.loads(args.graphs.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output, flush=True)
    return 0


def extract(runtime_root: Path) -> dict:
    banks = sorted((runtime_root / "runtime" / "chemical").glob("*.generation.sqlite"))
    if len(banks) != 9:
        raise SystemExit(f"expected 9 generation banks, found {len(banks)}")
    grouped: dict[tuple, dict] = {}
    for bank in banks:
        started = time.perf_counter()
        consume_bank(bank, grouped)
        print(f"{bank.stem} in {time.perf_counter() - started:.1f}s", flush=True)
    rows = sorted(grouped.values(), key=lambda row: (-row["count"], row["formula"], row["smiles"]))
    return {
        "schema": "pathscale-co2-precursor-graphs-v1",
        "cases": sum(row["count"] for row in rows),
        "distinct": len(rows),
        "graphs": rows,
    }


def consume_bank(path: Path, grouped: dict) -> None:
    generation = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    generation.execute("pragma query_only=on")
    meta = dict(generation.execute("select key, value from metadata"))
    record = json.loads(meta["record"])
    types = atom_types(record["trajectory"])
    source = sqlite3.connect(f"file:{meta['source']}?mode=ro", uri=True)
    source.execute("pragma query_only=on")
    packed = []
    needed: set[int] = set()
    for cutoff, witness_text, origins_text in generation.execute(
        "select json_extract(evidence, '$.first_generation_trace_index'), "
        "json_extract(evidence, '$.witness'), json_extract(evidence, '$.final_origins') "
        "from cases where json_extract(evidence, '$.formula') = 'CO2'"
    ):
        witness = json.loads(witness_text)
        origins = json.loads(origins_text)
        carbons = [int(row["atom"]) for row in origins if row["element"] == "C" and row["role"] == "A"]
        step = witness[int(cutoff)]
        before = [int(item) for item in step["before"]]
        needed.update(before)
        packed.append((carbons, before))
    components = load_components(source, needed)
    for carbons, before in packed:
        if len(carbons) != 1:
            remember(grouped, record["material"], f"carbons:{len(carbons)}", "", 0, ())
            continue
        atom = carbons[0]
        holders = [cid for cid in before if atom in components[cid][0]]
        if len(holders) != 1:
            remember(grouped, record["material"], f"holders:{len(holders)}", "", 0, ())
            continue
        atoms, bonds, formula = components[holders[0]]
        smiles, symbols, remapped = graph_smiles(atoms, bonds, types)
        remember(grouped, record["material"], formula, smiles, symbols, remapped)
    source.close()
    generation.close()


def remember(grouped, material, formula, smiles, symbols, bonds) -> None:
    key = (material, formula, smiles, symbols, bonds)
    slot = grouped.get(key)
    if slot is None:
        slot = {
            "material": material,
            "formula": formula,
            "smiles": smiles,
            "symbols": list(symbols),
            "bonds": [list(bond) for bond in bonds],
            "count": 0,
        }
        grouped[key] = slot
    slot["count"] += 1


def load_components(db, needed: set[int]):
    found = {}
    ids = sorted(needed)
    for start in range(0, len(ids), 4000):
        chunk = ids[start:start + 4000]
        marks = ",".join("?" for _ in chunk)
        for cid, atoms_text, bonds_text, formula in db.execute(
            f"select id, atoms, bonds, formula from components where id in ({marks})", chunk
        ):
            atoms = tuple(int(atom) for atom in json.loads(atoms_text))
            bonds = tuple(tuple(int(part) for part in text.split("-")) for text in json.loads(bonds_text))
            found[int(cid)] = (atoms, bonds, formula)
    missing = needed - set(found)
    if missing:
        raise RuntimeError(f"missing {len(missing)} components, for example {min(missing)}")
    return found


def graph_smiles(atoms, bonds, types) -> tuple[str, tuple]:
    order = tuple(sorted(atoms))
    index = {atom: position for position, atom in enumerate(order)}
    symbols = tuple(types[atom] for atom in order)
    remapped = tuple(sorted(
        (index[a], index[b], order_) if index[a] < index[b] else (index[b], index[a], order_)
        for a, b, order_ in bonds
    ))
    try:
        from rdkit import Chem
    except ImportError:
        return "", symbols, remapped
    mol = Chem.RWMol()
    for symbol in symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a, b, order_ in remapped:
        mol.AddBond(int(a), int(b), orders[int(order_)])
    return Chem.MolToSmiles(mol, canonical=True), symbols, remapped


def atom_types(dump_path: str) -> dict[int, str]:
    result = {}
    with open(dump_path, encoding="utf-8", errors="replace") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise RuntimeError(f"invalid dump header: {dump_path}")
        handle.readline()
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
            result[atom] = ELEMENTS[kind - 1]
    return result


def name(report: dict) -> dict:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "algorithm" / "MolCrysKit"))
    from molcrys_kit.chemistry import NamingIndeterminateError, smiles_to_iupac

    return name_with_namer(report, smiles_to_iupac, NamingIndeterminateError)


def name_with_namer(report: dict, namer, error_type) -> dict:
    """Preserve the diagnostic and the legacy formula-fallback views separately."""

    named = []
    for row in report["graphs"]:
        smiles = row["smiles"] or smiles_from_graph(row["symbols"], row["bonds"])
        row = {**row, "smiles": smiles}
        label, kind = assign(smiles, namer, error_type)
        if label == "substituted molecule outside the naming rules":
            fallback, fallback_kind = row["formula"], "formula-only"
        else:
            fallback, fallback_kind = label, kind
        named.append({**row, "name": label, "name_kind": kind,
                      "formula_fallback_name": fallback,
                      "formula_fallback_kind": fallback_kind})
    totals = Counter()
    formula_totals = Counter()
    fallback_totals = Counter()
    by_material: dict[str, Counter] = {}
    by_material_formula: dict[str, Counter] = {}
    by_material_fallback: dict[str, Counter] = {}
    for row in named:
        totals[row["name"]] += row["count"]
        formula_totals[row["formula"]] += row["count"]
        fallback_totals[row["formula_fallback_name"]] += row["count"]
        by_material.setdefault(row["material"], Counter())[row["name"]] += row["count"]
        by_material_formula.setdefault(row["material"], Counter())[row["formula"]] += row["count"]
        by_material_fallback.setdefault(row["material"], Counter())[row["formula_fallback_name"]] += row["count"]
    return {
        "schema": "pathscale-co2-precursor-names-v2",
        "namer": "molcrys_kit.chemistry.smiles_to_iupac",
        "branch": "feat/systematic-iupac",
        "cases": report["cases"],
        "distinct_graphs": report["distinct"],
        "distinct_names": len(totals),
        "by_name": [{"name": name_, "count": count} for name_, count in totals.most_common()],
        "by_formula": [{"formula": formula, "count": count} for formula, count in formula_totals.most_common()],
        "by_formula_fallback_name": [
            {"name": name_, "count": count} for name_, count in fallback_totals.most_common()
        ],
        "by_material": {
            material: [{"name": name_, "count": count} for name_, count in counts.most_common()]
            for material, counts in sorted(by_material.items())
        },
        "by_material_formula": {
            material: [{"formula": formula, "count": count} for formula, count in counts.most_common()]
            for material, counts in sorted(by_material_formula.items())
        },
        "by_material_formula_fallback_name": {
            material: [{"name": name_, "count": count} for name_, count in counts.most_common()]
            for material, counts in sorted(by_material_fallback.items())
        },
        "rows": named,
    }


def smiles_from_graph(symbols, bonds) -> str:
    from rdkit import Chem

    mol = Chem.RWMol()
    for symbol in symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a, b, order_ in bonds:
        mol.AddBond(int(a), int(b), orders[int(order_)])
    return Chem.MolToSmiles(mol, canonical=True)


def assign(smiles, smiles_to_iupac, error_type) -> tuple[str, str]:
    if not smiles:
        return "unnamed graph", "missing-smiles"
    try:
        result = smiles_to_iupac(smiles, strict=False)
    except error_type as exc:
        return f"unnamed ({exc})", "indeterminate"
    except Exception as exc:
        return f"unnamed ({type(exc).__name__})", "error"
    if str(result.kind.value) == "iupac_composition_description" or result.name.startswith("substituted-molecule-"):
        return result.name if not result.name.startswith("substituted-molecule-") else "substituted molecule outside the naming rules", result.kind.value
    return result.name, result.kind.value


if __name__ == "__main__":
    raise SystemExit(main())
