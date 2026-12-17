"""Audit actual adjacent-frame target formation in an existing sparse molecule table."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "runtime/reacnet/ft_iter7/reacnet-si01-e2-atom-timeline/sidecars/PAP-H2/T1666/seed-26083103/molecules"
from lineage_paths import ANALYSIS_DIR

OUT = ANALYSIS_DIR
TARGETS = {"CO2", "H2O", "N2", "NO2"}


def formula(species):
    elements = Counter(re.findall(r"\[([A-Z][a-z]?)", species))
    if elements.get("C"):
        order = ("C", "H", "N", "O", "Cl", "K")
    elif elements.get("Cl") and not elements.get("N"):
        order = ("H", "Cl", "O", "K")
    elif elements.get("N"):
        order = ("N", "H", "O", "Cl", "K")
    else:
        order = ("H", "O", "K")
    return "".join(e + (str(elements[e]) if elements[e] > 1 else "") for e in order if elements[e])


def side(rows):
    return " + ".join((f"{n} " if n > 1 else "") + key
                      for key, n in sorted(rows.items()) if n > 0)


def load():
    frames = defaultdict(list)
    with TABLE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            atoms = frozenset(int(atom) for atom in row["AtomIDs"].split(";") if atom)
            frames[int(row["Timestep"]) // 100].append((row["Species"], atoms))
    return frames


def main():
    frames = load()
    verified = defaultdict(set)
    events = Counter()
    for frame in sorted(frames):
        if frame - 1 not in frames:
            continue
        left, right = frames[frame - 1], frames[frame]
        previous = set(left)
        left_owner = {atom: row for row in left for atom in row[1]}
        right_owner = {atom: row for row in right for atom in row[1]}
        if len(left_owner) != sum(len(row[1]) for row in left) or len(right_owner) != sum(len(row[1]) for row in right):
            raise ValueError(f"overlapping components at frame {frame}")
        for product in right:
            name = formula(product[0])
            if name not in TARGETS or product in previous:
                continue
            atoms = set(product[1])
            while True:
                expanded = atoms | {a for owner in (left_owner, right_owner) for key in atoms for a in owner[key][1]}
                if expanded == atoms:
                    break
                atoms = expanded
            reactants = {left_owner[atom] for atom in atoms}
            products = {right_owner[atom] for atom in atoms}
            if set().union(*(row[1] for row in reactants)) != set().union(*(row[1] for row in products)):
                raise ValueError(f"unbalanced atom IDs at frame {frame}")
            before = Counter(formula(row[0]) for row in reactants)
            after = Counter(formula(row[0]) for row in products)
            common = before & after
            before.subtract(common)
            after.subtract(common)
            if after[name] <= 0:
                continue
            reaction = side(before) + " -> " + side(after)
            verified[name].add(reaction)
            events[name] += 1
    (OUT / "verified_steps.md").write_text("\n".join(
        f"## {name}\n\n" + "\n".join(sorted(verified[name])) + "\n"
        for name in ("CO2", "H2O", "N2", "NO2")
    ))
    print("adjacent-frame entries:", dict(events), "distinct equations:", {k: len(v) for k, v in verified.items()})


if __name__ == "__main__":
    main()