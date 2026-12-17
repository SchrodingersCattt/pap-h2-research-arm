"""Stream full frame-resolved components: identify A/X-origin water and its forming step."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import groupby
from pathlib import Path
import re

from verify_existing import ROOT, OUT, formula, side


STAGES = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_atom_stages.csv.gz"


def frames(handle):
    reader = csv.DictReader(handle)
    for timestep, rows in groupby(reader, key=lambda row: int(row["Timestep"])):
        yield timestep // 100, [(row["Species"], frozenset(int(atom) for atom in row["AtomIDs"].split(";") if atom))
                               for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=("DAP-2", "PAP-2", "PAP-H2"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    path = OUT / "timeline" / args.material / str(args.seed) / "dump_nvt_freq-100.lammpstrj.molecules.csv"
    origins = {}
    with gzip.open(STAGES, "rt") as handle:
        for row in csv.DictReader(handle):
            if row["material"] == args.material and int(row["seed"]) == args.seed and row["stage_rank"] == "0":
                origins[int(row["atom_id_zero_based"])] = (row["source"], row["source_unit_id"])
    found = Counter()
    output = OUT / f"water_events_{args.material}_{args.seed}.csv"
    with path.open(newline="") as source, output.open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("frame", "water_atoms", "A_H_initial_units", "X_O_initial_unit", "A_H_precursors",
                         "X_O_precursor", "equation"))
        previous = None
        previous_frame = None
        for frame, current in frames(source):
            if previous is None:
                if frame != 0:
                    raise ValueError(f"first recorded frame is {frame}, not 0")
                previous = current
                previous_frame = frame
                continue
            if frame != previous_frame + 1:
                raise ValueError(f"missing analyzed frame between {previous_frame} and {frame}")
            old = set(previous)
            left = {atom: component for component in previous for atom in component[1]}
            right = {atom: component for component in current for atom in component[1]}
            for water in current:
                if formula(water[0]) != "H2O":
                    continue
                a = sorted(atom for atom in water[1] if origins.get(atom, (None,))[0] == "A")
                x = sorted(atom for atom in water[1] if origins.get(atom, (None,))[0] == "X")
                if len(a) != 2 or len(x) != 1 or len(water[1]) != 3:
                    raise ValueError(f"water with unexpected A/X origin: {args.material}/{args.seed}/{frame}: {water}")
                if water in old:
                    continue
                affected = set(water[1])
                while True:
                    expanded = affected | {atom for owner in (left, right) for member in affected
                                           for atom in owner[member][1]}
                    if expanded == affected:
                        break
                    affected = expanded
                reactants = {left[atom] for atom in affected}
                products = {right[atom] for atom in affected}
                if set().union(*(row[1] for row in reactants)) != set().union(*(row[1] for row in products)):
                    raise ValueError(f"atom IDs not conserved at {args.material}/{args.seed}/{frame}")
                left_elements = Counter(element for graph, _ in reactants for element in re.findall(r"\[([A-Z][a-z]?)", graph))
                right_elements = Counter(element for graph, _ in products for element in re.findall(r"\[([A-Z][a-z]?)", graph))
                if left_elements != right_elements:
                    raise ValueError(f"formula elements not conserved at {args.material}/{args.seed}/{frame}")
                before = Counter(formula(row[0]) for row in reactants)
                after = Counter(formula(row[0]) for row in products)
                common = before & after
                before.subtract(common)
                after.subtract(common)
                if after["H2O"] <= 0:
                    found["atom_exchange_without_net_water"] += 1
                    continue
                equation = side(before) + " -> " + side(after)
                writer.writerow((frame, ";".join(map(str, sorted(water[1]))),
                                 ";".join(origins[atom][1] for atom in a), origins[x[0]][1],
                                 ";".join(formula(left[atom][0]) for atom in a),
                                 formula(left[x[0]][0]), equation))
                found["water_formed"] += 1
                found[("oxygen_precursor", formula(left[x[0]][0]))] += 1
            previous = current
            previous_frame = frame
    print(args.material, args.seed, dict(found), "->", output, flush=True)


if __name__ == "__main__":
    main()