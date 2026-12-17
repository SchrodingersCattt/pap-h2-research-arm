"""Parent-mapped two-edit connectivity candidates, not electronic mechanisms."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
import hashlib
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem


LABELS = {
    "N-H": "N–H", "C-H": "C–H", "C-N": "C–N open", "C-C": "C–C open",
    "C2-H": "C2-α–H", "C3a-H": "C3-α–H", "C3b-H": "C3-β–H",
    "C2-CN": "C2 C–N", "C3-CN": "C3 C–N", "C2-CC": "C2 C–C", "C3-CC": "C3 C–C",
}
CLASSES = {
    "DAP-2": ["N-H", "C-H", "C-N", "C-C"],
    "PAP-2": ["N-H", "C-H", "C-N", "C-C"],
    "PAP-H2": ["N-H", "C2-H", "C3a-H", "C3b-H", "C2-CN", "C3-CN", "C2-CC", "C3-CC"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def edge(a, b):
    return tuple(sorted((int(a), int(b))))


def edges(graph):
    return {edge(a, b) for a, b in graph.edges}


def graph_smiles(graph, *, mapped=False):
    """Explicit-atom, single-edge graph SMILES; no assigned charge/spin/bond order."""
    mol = Chem.RWMol()
    indices = {}
    for i in sorted(graph):
        atom = Chem.Atom(graph.nodes[i]["element"])
        atom.SetNoImplicit(True)
        if mapped:
            atom.SetAtomMapNum(int(i) + 1)
        indices[i] = mol.AddAtom(atom)
    for a, b in sorted(edges(graph)):
        mol.AddBond(indices[a], indices[b], Chem.BondType.SINGLE)
    return Chem.MolToSmiles(mol.GetMol(), allHsExplicit=True, canonical=True)


def smiles_graph(text):
    mol = Chem.MolFromSmiles(text, sanitize=False)
    if mol is None:
        raise ValueError("invalid explicit-atom graph SMILES")
    graph = nx.Graph()
    graph.add_nodes_from((a.GetIdx(), {"element": a.GetSymbol()}) for a in mol.GetAtoms())
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    return graph


def isomorphic(left, right):
    return nx.is_isomorphic(left, right, node_match=lambda a, b: a["element"] == b["element"])


def formula(graph):
    counts = Counter(d["element"] for _, d in graph.nodes(data=True))
    return "".join(e + (str(counts[e]) if counts[e] > 1 else "") for e in ("C", "H", "N") if counts[e])


def parent_graph(xyz_path, registry, reference_smiles):
    lines = Path(xyz_path).read_text().splitlines()
    atoms = [line.split()[:4] for line in lines[2:2 + int(lines[0])]]
    if len(atoms) != len(registry["atoms"]) or [a[0] for a in atoms] != [a["element"] for a in registry["atoms"]]:
        raise ValueError("parent XYZ does not preserve registered atom ordering")
    graph = nx.Graph()
    for i, (element, x, y, z) in enumerate(atoms):
        graph.add_node(i, element=element, xyz=[float(x), float(y), float(z)], label=registry["atoms"][i]["label"])
    # Perceive the intact parent ONCE, then validate against the authoritative
    # explicit-H parent SMILES. All later bonds are exact graph deletions.
    for a in graph:
        for b in range(a):
            ea, eb = graph.nodes[a]["element"], graph.nodes[b]["element"]
            if ea == eb == "H":
                continue
            cutoff = 1.35 if "H" in (ea, eb) else 1.95
            if np.linalg.norm(np.array(graph.nodes[a]["xyz"]) - graph.nodes[b]["xyz"]) < cutoff:
                graph.add_edge(a, b)
    if not isomorphic(graph, smiles_graph(reference_smiles)):
        raise ValueError("parent geometry connectivity disagrees with parent SMILES")
    if any(graph.degree(n) != 1 for n in graph if graph.nodes[n]["element"] == "H"):
        raise ValueError("parent must have singly bonded explicit H atoms")
    return graph


def classify_parent_edges(graph, material):
    # Site taxonomy is computed on the intact parent, never recomputed after opening.
    from pathway_classifier import seven_ring_labels
    heavy = graph.subgraph(n for n in graph if graph.nodes[n]["element"] != "H").copy()
    sites, arcs = seven_ring_labels(heavy) if material == "PAP-H2" else ({}, {})
    result = {}
    for a, b in sorted(edges(graph)):
        elements = {graph.nodes[a]["element"], graph.nodes[b]["element"]}
        if "H" in elements:
            donor = b if graph.nodes[a]["element"] == "H" else a
            if graph.nodes[donor]["element"] == "N":
                label = "N-H"
            elif material == "PAP-H2":
                label = {"short_alpha": "C2-H", "long_alpha": "C3a-H", "long_beta": "C3b-H"}[sites[donor]]
            else:
                label = "C-H"
        else:
            kind = "CN" if elements == {"C", "N"} else "CC"
            label = ("C2-" if arcs[frozenset((a, b))] == "short" else "C3-") + kind if material == "PAP-H2" else "C-" + kind[-1]
        result[a, b] = label
    return result


def apply_edits(parent, edits):
    graph = parent.copy()
    for a, b in edits:
        if not graph.has_edge(a, b):
            raise ValueError("cannot delete the same H or bond twice")
        graph.remove_edge(a, b)
        for node in (a, b):
            if graph.nodes[node]["element"] == "H":
                graph.remove_node(node)
    return graph


def enumerate_candidates(parent, material):
    operations = classify_parent_edges(parent, material)
    automorphisms = list(nx.algorithms.isomorphism.GraphMatcher(
        parent, parent, node_match=lambda a, b: a["element"] == b["element"]).isomorphisms_iter())
    representatives, pair_lookup = {}, {}
    for first, second in permutations(sorted(operations), 2):
        key = min((edge(m[first[0]], m[first[1]]), edge(m[second[0]], m[second[1]])) for m in automorphisms)
        pair_lookup[first, second] = key
        if key in representatives:
            representatives[key]["equivalent_ordered_atom_edits"] += 1
            continue
        intermediate, product = apply_edits(parent, [key[0]]), apply_edits(parent, key)
        product_smiles = graph_smiles(product)
        representatives[key] = {
            "material": material, "first_class": operations[key[0]], "second_class": operations[key[1]],
            "edits": [list(e) for e in key], "equivalent_ordered_atom_edits": 1,
            "intermediate_graph_smiles": graph_smiles(intermediate),
            "product_graph_smiles": product_smiles, "mapped_product_graph_smiles": graph_smiles(product, mapped=True),
            "final_graph_id": hashlib.sha256(product_smiles.encode()).hexdigest()[:12],
            "formula": formula(product), "retained_atom_indices": sorted(product),
            "retained_bonds": [list(e) for e in sorted(edges(product))],
            "component_count": nx.number_connected_components(product),
            "raw_ordered_occurrences": 0, "first_step_accepted_exit_occurrences": 0,
            "examples": [],
        }
    ordered = sorted(representatives, key=lambda k: (CLASSES[material].index(operations[k[0]]), CLASSES[material].index(operations[k[1]]), k))
    candidates = []
    for index, key in enumerate(ordered, 1):
        item = representatives[key]
        item["id"] = f"{material}-S2-{index:03d}"
        candidates.append(item)
    lookup = {pair: representatives[key] for pair, key in pair_lookup.items()}
    return candidates, lookup, len(automorphisms)


def atom_types_from_lammps(path, elements):
    lines = Path(path).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Atoms # atomic")) + 1
    result = {}
    for line in lines[start:]:
        values = line.split()
        if not values:
            continue
        if not values[0].isdigit():
            break
        result[int(values[0]) - 1] = elements[int(values[1]) - 1]
    if not result:
        raise ValueError("missing atomic-style LAMMPS atom inventory")
    return result


def graph_from_component(component, elements):
    graph = nx.Graph()
    graph.add_nodes_from((i, {"element": elements[i]}) for i in component["atoms"])
    for bond in component["bonds"]:
        a, b, order = map(int, bond.split("-"))
        if a not in graph or b not in graph:
            raise ValueError("bond endpoint missing from component")
        graph.add_edge(a, b)
    return graph