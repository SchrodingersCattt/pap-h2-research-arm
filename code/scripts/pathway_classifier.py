#!/usr/bin/env python3
"""Topology-aware labels and operation-complete graph changes."""

from __future__ import annotations

from collections import Counter
from itertools import permutations, product

import networkx as nx
from rdkit import Chem

from postprocess_common import split_reaction_side


PARENT_ELEMENTS = frozenset({"C", "N"})


def smiles_graph(smiles: str) -> nx.Graph | None:
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return None
    graph = nx.Graph()
    for atom in molecule.GetAtoms():
        graph.add_node(atom.GetIdx(), element=atom.GetSymbol())
    for bond in molecule.GetBonds():
        graph.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return graph


def counts(graph: nx.Graph) -> Counter:
    return Counter(data["element"] for _, data in graph.nodes(data=True))


def heavy(graph: nx.Graph) -> nx.Graph:
    nodes = [node for node, data in graph.nodes(data=True) if data["element"] != "H"]
    return graph.subgraph(nodes).copy()


def reactive_heavy(graph: nx.Graph) -> nx.Graph:
    """Return the C/N skeleton and retain explicit-H coordination per node."""
    nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data["element"] in PARENT_ELEMENTS
    ]
    result = graph.subgraph(nodes).copy()
    for node in result:
        result.nodes[node]["h_count"] = sum(
            graph.nodes[neighbor]["element"] == "H"
            for neighbor in graph.neighbors(node)
        )
    return result


def best_mapping(source: nx.Graph, target: nx.Graph) -> dict | None:
    """Small-molecule element mapping minimizing heavy-edge disagreement."""
    source_groups: dict[str, list[int]] = {}
    target_groups: dict[str, list[int]] = {}
    for node, data in source.nodes(data=True):
        source_groups.setdefault(data["element"], []).append(node)
    for node, data in target.nodes(data=True):
        target_groups.setdefault(data["element"], []).append(node)
    if {key: len(value) for key, value in source_groups.items()} != {
        key: len(value) for key, value in target_groups.items()
    }:
        return None
    elements = sorted(source_groups)
    choices = [permutations(target_groups[element]) for element in elements]
    best: tuple[int, dict] | None = None
    target_edges = {frozenset(edge) for edge in target.edges}
    for assignments in product(*choices):
        mapping = {}
        for element, targets in zip(elements, assignments):
            mapping.update(zip(source_groups[element], targets))
        mapped_edges = {
            frozenset((mapping[left], mapping[right])) for left, right in source.edges
        }
        score = len(mapped_edges.symmetric_difference(target_edges))
        if best is None or score < best[0]:
            best = score, mapping
    return None if best is None else best[1]


def seven_ring_labels(graph: nx.Graph) -> tuple[dict[int, str], dict[frozenset, str]]:
    cycles = [cycle for cycle in nx.cycle_basis(graph) if len(cycle) == 7]
    if not cycles:
        return {}, {}
    ring = graph.subgraph(cycles[0]).copy()
    nitrogens = [node for node, data in ring.nodes(data=True) if data["element"] == "N"]
    if len(nitrogens) != 2:
        return {}, {}
    paths = list(nx.all_simple_paths(ring, nitrogens[0], nitrogens[1], cutoff=6))
    paths = sorted(paths, key=len)
    if len(paths) != 2:
        return {}, {}
    site_labels: dict[int, str] = {}
    edge_labels: dict[frozenset, str] = {}
    for arc, path in zip(("short", "long"), paths):
        for left, right in zip(path, path[1:]):
            edge_labels[frozenset((left, right))] = arc
        carbons = path[1:-1]
        for index, node in enumerate(carbons):
            if arc == "short":
                site_labels[node] = "short_alpha"
            else:
                middle = len(carbons) // 2
                site_labels[node] = "long_beta" if index == middle else "long_alpha"
    return site_labels, edge_labels


def _site_label(
    graph: nx.Graph,
    node: int,
    topology: str,
    site_labels: dict[int, str],
) -> str:
    if graph.nodes[node]["element"] == "N":
        return "N"
    if topology == "seven_ring":
        return f"C_{site_labels.get(node, 'unassigned')}"
    return "C"


def _edge_label(
    graph: nx.Graph,
    edge: frozenset,
    topology: str,
    edge_labels: dict[frozenset, str],
) -> str:
    elements = sorted(graph.nodes[node]["element"] for node in edge)
    bond = "-".join(elements)
    if topology == "seven_ring":
        return f"{bond}_{edge_labels.get(edge, 'unassigned')}_arc"
    if topology == "dabco":
        return f"{bond}_bridge"
    return f"{bond}_equivalent"


def _empty_details(pathway: str, operation: str, resolution: str) -> dict:
    return {
        "pathway": pathway,
        "operation": operation,
        "resolution": resolution,
        "h_lost": [],
        "h_gained": [],
        "broken_edges": [],
        "formed_edges": [],
        "product_components": 0,
        "external_elements": {},
    }


def classify_pathway_details(
    reaction: str,
    parent_formula: dict,
    topology: str,
    b_site: str,
    parent_smiles: set[str] | None = None,
) -> dict:
    """Return a broad pathway plus every mapped C/N/H graph operation.

    Events with more than one H change or bond change remain explicit instead
    of being collapsed into an unclassified bucket. The mapping is graph-level
    and does not assert a transition state or resolve changes faster than the
    input frame spacing.
    """
    if "->" not in reaction:
        return _empty_details("unclassified", "missing_arrow", "parse_error")
    left, right = reaction.split("->", 1)
    reactants = [
        (item, smiles_graph(item)) for item in split_reaction_side(left)
    ]
    products = [
        (item, smiles_graph(item)) for item in split_reaction_side(right)
    ]
    reactants = [(item, graph) for item, graph in reactants if graph is not None]
    products = [(item, graph) for item, graph in products if graph is not None]
    parent_matches = [
        (item, graph)
        for item, graph in reactants
        if (
            item in parent_smiles
            if parent_smiles is not None
            else counts(graph) == Counter(parent_formula)
        )
    ]
    if not parent_matches:
        ammonium_reactant = any(
            counts(graph) == Counter({"N": 1, "H": 4}) for _, graph in reactants
        )
        ammonia_product = any(
            counts(graph) == Counter({"N": 1, "H": 3}) for _, graph in products
        )
        if b_site == "ammonium" and ammonium_reactant and ammonia_product:
            return _empty_details(
                "ammonium_h_transfer",
                "H-:ammonium",
                "graph_mapped",
            )
        return _empty_details(
            "not_parent_initiated",
            "no_exact_parent_reactant",
            "not_applicable",
        )

    parent_item, parent_graph = parent_matches[0]
    parent_skeleton = reactive_heavy(parent_graph)
    product_graphs = [
        graph
        for _, graph in products
        if any(
            data["element"] in PARENT_ELEMENTS
            for _, data in graph.nodes(data=True)
        )
    ]
    if not product_graphs:
        return _empty_details(
            "fragmentation_unmapped",
            "no_C_N_descendant",
            "inventory_mismatch",
        )

    product_skeletons = [reactive_heavy(graph) for graph in product_graphs]
    descendant = nx.disjoint_union_all(product_skeletons)
    parent_inventory = counts(parent_skeleton)
    descendant_inventory = counts(descendant)
    external = Counter(
        data["element"]
        for graph in product_graphs
        for _, data in graph.nodes(data=True)
        if data["element"] not in PARENT_ELEMENTS | {"H"}
    )
    if descendant_inventory != parent_inventory:
        direction = (
            "intermolecular_cn_adduct"
            if all(
                descendant_inventory[element] >= parent_inventory[element]
                for element in parent_inventory
            )
            else "fragmentation_unmapped"
        )
        details = _empty_details(
            direction,
            "CN_inventory:"
            + ",".join(
                f"{element}{descendant_inventory[element]}"
                for element in sorted(PARENT_ELEMENTS)
            ),
            "inventory_mismatch",
        )
        details["product_components"] = len(product_graphs)
        details["external_elements"] = dict(sorted(external.items()))
        return details

    mapping = best_mapping(parent_skeleton, descendant)
    if mapping is None:
        return _empty_details("unclassified", "mapping_failed", "mapping_failed")
    inverse = {value: key for key, value in mapping.items()}
    site_labels, edge_labels = (
        seven_ring_labels(parent_skeleton)
        if topology == "seven_ring"
        else ({}, {})
    )

    h_lost: list[str] = []
    h_gained: list[str] = []
    for node in parent_skeleton:
        delta = (
            descendant.nodes[mapping[node]].get("h_count", 0)
            - parent_skeleton.nodes[node].get("h_count", 0)
        )
        label = _site_label(parent_skeleton, node, topology, site_labels)
        if delta < 0:
            h_lost.extend([label] * -delta)
        elif delta > 0:
            h_gained.extend([label] * delta)

    parent_edges = {frozenset(edge) for edge in parent_skeleton.edges}
    descendant_edges = {
        frozenset((inverse[left], inverse[right]))
        for left, right in descendant.edges
        if left in inverse and right in inverse
    }
    broken = sorted(
        _edge_label(parent_skeleton, edge, topology, edge_labels)
        for edge in parent_edges - descendant_edges
    )
    formed = sorted(
        "-".join(
            sorted(parent_skeleton.nodes[node]["element"] for node in edge)
        )
        + "_new"
        for edge in descendant_edges - parent_edges
    )

    operations = []
    if h_lost:
        operations.append("H-:" + ",".join(sorted(h_lost)))
    if h_gained:
        operations.append("H+:" + ",".join(sorted(h_gained)))
    if broken:
        operations.append("break:" + ",".join(broken))
    if formed:
        operations.append("form:" + ",".join(formed))
    if len(product_graphs) > 1:
        operations.append(f"fragments:{len(product_graphs)}")
    if external:
        operations.append(
            "external:"
            + ",".join(
                f"{element}{external[element]}" for element in sorted(external)
            )
        )
    operation = ";".join(operations) if operations else "graph_isomer"

    if (
        len(h_lost) == 1
        and not h_gained
        and not broken
        and not formed
        and len(product_graphs) == 1
        and not external
    ):
        site = h_lost[0]
        if site == "N":
            pathway = "n_h"
        elif topology == "seven_ring":
            pathway = f"c_h_{site[2:].lower()}"
        else:
            pathway = "c_h_equivalent"
        perchlorate = any(
            counts(graph)["Cl"] == 1 and counts(graph)["O"] == 4
            for _, graph in reactants
        )
        if perchlorate:
            pathway += "_to_perchlorate"
    elif len(broken) == 1 and not formed:
        pathway = broken[0].lower().replace("-", "_")
        if h_lost or h_gained:
            pathway += "_with_h_change"
    elif broken or formed:
        pathway = "multi_bond_rearrangement"
    elif h_lost or h_gained:
        pathway = "multi_h_change"
    elif external:
        pathway = "external_adduct"
    elif len(product_graphs) > 1:
        pathway = "fragmentation"
    else:
        pathway = "graph_isomer"

    return {
        "pathway": pathway,
        "operation": operation,
        "resolution": "graph_mapped",
        "h_lost": sorted(h_lost),
        "h_gained": sorted(h_gained),
        "broken_edges": broken,
        "formed_edges": formed,
        "product_components": len(product_graphs),
        "external_elements": dict(sorted(external.items())),
        "parent_smiles": parent_item,
    }


def classify_pathway(
    reaction: str,
    parent_formula: dict,
    topology: str,
    b_site: str,
    parent_smiles: set[str] | None = None,
) -> str:
    return classify_pathway_details(
        reaction,
        parent_formula,
        topology,
        b_site,
        parent_smiles=parent_smiles,
    )["pathway"]
