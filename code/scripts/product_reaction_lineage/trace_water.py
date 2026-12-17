"""Audit initial A/X origins of newly formed water in an atom-resolved timeline."""
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path

from verify_existing import ROOT, TABLE, OUT, formula, load


MATERIAL = "PAP-H2"
SEED = 26083103
STAGES = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_atom_stages.csv.gz"
ROUTE = ROOT / f"runtime/reacnet/ft_iter7/reacnet-si01-10fs/sidecars/{MATERIAL}/T1666/seed-{SEED}/route"


def main():
    origin = {}
    with gzip.open(STAGES, "rt") as handle:
        for row in csv.DictReader(handle):
            if row["material"] == MATERIAL and int(row["seed"]) == SEED and row["stage_rank"] == "0":
                origin[int(row["atom_id_zero_based"])] = row["source"]
    frames = load()
    first = frames[0]
    initial = {atom: row for row in first for atom in row[1]}
    all_water = {atom for rows in frames.values() for graph, atoms in rows if formula(graph) == "H2O" for atom in atoms}
    elements = {}
    with ROUTE.open() as handle:
        for line in handle:
            header = line.split(":", 1)[0].split()
            atom = int(header[1]) - 1
            if atom in all_water:
                elements[atom] = header[2]
    if set(elements) != all_water:
        raise ValueError("some water atom elements were not recovered")
    provenance = Counter()
    records = []
    for frame, rows in sorted(frames.items()):
        before = frames.get(frame - 1)
        if before is None:
            continue
        previous = set(before)
        owner = {atom: row for row in before for atom in row[1]}
        for graph, atoms in rows:
            if formula(graph) != "H2O" or (graph, atoms) in previous:
                continue
            hydrogens = sorted(a for a in atoms if elements[a] == "H")
            oxygen = [a for a in atoms if elements[a] == "O"]
            if len(hydrogens) != 2 or len(oxygen) != 1:
                raise ValueError(f"unexpected water composition at frame {frame}")
            sources = tuple(origin.get(a) for a in (*hydrogens, *oxygen))
            if sources != ("A", "A", "X"):
                raise ValueError(f"non-A/A/X water at frame {frame}: {sources}")
            precursors = sorted({owner[a][0] for a in atoms})
            h_parents = sorted(formula(initial[a][0]) for a in hydrogens)
            x_parent = formula(initial[oxygen[0]][0])
            provenance[(*h_parents, x_parent)] += 1
            records.append({"frame": frame, "water_atom_ids": ";".join(map(str, sorted(atoms))),
                            "A_hydrogen_precursors": ";".join(formula(owner[a][0]) for a in hydrogens),
                            "X_oxygen_precursor": formula(owner[oxygen[0]][0]),
                            "immediate_component_graphs": ";".join(precursors),
                            "A_hydrogen_initial_parents": ";".join(h_parents),
                            "X_oxygen_initial_parent": x_parent})
    path = OUT / "water_origin_audit.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print("water formations with verified A+A+X atoms:", len(records))
    print("initial parent formulas:", provenance)
    print("distinct immediate A-H + X-O precursor pairs:", len({
        (r["A_hydrogen_precursors"], r["X_oxygen_precursor"]) for r in records}))


if __name__ == "__main__":
    main()