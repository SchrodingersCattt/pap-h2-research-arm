"""Read-only occurrence statistics, distinct from ordered-candidate event counts."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3

import networkx as nx
import numpy as np

from _lib.second_decomp import apply_edits, graph_smiles, sha256


def ids(value):
    return frozenset(int(v) for v in str(value).split(";") if v)


@dataclass(frozen=True)
class Component:
    cid: int
    born: int
    death: int
    producer: int
    consumer: int
    atoms: frozenset
    bonds: frozenset
    raw_graph: str


def union_state(components):
    atoms, bonds = set(), set()
    for component in components:
        if atoms & component.atoms:
            raise ValueError("simultaneously live carriers share atoms")
        atoms.update(component.atoms)
        bonds.update(component.bonds)
    return frozenset(atoms), frozenset(bonds)


def state_graph(components, elements):
    atoms, bonds = union_state(components)
    graph = nx.Graph()
    graph.add_nodes_from((n, {"element": elements[n]}) for n in atoms)
    graph.add_edges_from(bonds)
    return graph


def next_event_set(carriers, horizon):
    available = [c for c in carriers if c.consumer and c.death <= horizon]
    if not available:
        return None, ()
    first = min(c.death for c in available)
    return first, tuple(sorted({c.consumer for c in available if c.death == first}))


class ReadOnlyDAG:
    """One streaming consumer-index pass; retain only requested live intervals."""
    def __init__(self, path, elements, horizon):
        self.path = Path(path).resolve()
        self.stamp = (self.path.stat().st_size, self.path.stat().st_mtime_ns)
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        self.elements, self.horizon = elements, horizon
        self.metadata = {k: json.loads(v) for k, v in self.db.execute("SELECT key,value FROM metadata")}
        self.sources = {int(a): {"root": int(r), "source": s, "unit": u}
                        for a, r, s, u in self.db.execute("SELECT atom,initial_component,source,source_unit FROM sources")}
        self.root_atoms = defaultdict(set)
        for atom, source in self.sources.items():
            if source["source"] == "A":
                self.root_atoms[source["root"]].add(atom)
        self.heavy_owner = {a: r for r, atoms in self.root_atoms.items() for a in atoms if elements[a] in {"C", "N"}}
        counts = Counter((s["source"], s["root"]) for s in self.sources.values())
        self.weights = {a: 1 / counts[s["source"], s["root"]] for a, s in self.sources.items() if s["source"] in {"A", "X"}}
        maximum = int(self.db.execute("SELECT MAX(id) FROM components").fetchone()[0])
        self.death = np.full(maximum + 1, horizon + 1, dtype=np.int32)
        self.consumer = np.zeros(maximum + 1, dtype=np.int32)
        self.cache = {}
        self.indexed_events = 0
        for eid, frame, before in self.db.execute("SELECT id,frame,before_ids FROM events ORDER BY id"):
            if frame > horizon:
                continue
            for cid in json.loads(before):
                if self.consumer[cid]:
                    raise ValueError("component occurrence consumed twice")
                self.consumer[cid], self.death[cid] = eid, frame
            self.indexed_events += 1

    def close(self):
        self.db.close()
        if self.stamp != (self.path.stat().st_size, self.path.stat().st_mtime_ns):
            raise ValueError("source database changed during analysis")

    def parse(self, row, atoms=None):
        cid, born, producer, atom_json, bond_json, raw_graph = row
        if self.death[cid] < born:
            raise ValueError("component consumed before birth")
        bonds = frozenset(tuple(sorted(map(int, b.split("-")[:2]))) for b in json.loads(bond_json))
        return Component(cid, born, int(self.death[cid]), int(producer or 0), int(self.consumer[cid]),
                         atoms if atoms is not None else frozenset(json.loads(atom_json)), bonds, raw_graph)

    def comp(self, cid):
        if cid not in self.cache:
            row = self.db.execute("SELECT id,born_frame,producer,atoms,bonds,graph FROM components WHERE id=?", (int(cid),)).fetchone()
            if row is None:
                raise ValueError(f"unknown component {cid}")
            self.cache[cid] = self.parse(row)
        return self.cache[cid]

    def event(self, eid):
        row = self.db.execute("SELECT frame,before_ids,after_ids FROM events WHERE id=?", (int(eid),)).fetchone()
        return {"id": int(eid), "frame": row[0], "before": json.loads(row[1]), "after": json.loads(row[2])}

    def snapshots(self, requests, checkpoints):
        times = sorted(requests)
        carriers, full = defaultdict(list), {f: [] for f in checkpoints}
        sql = "SELECT id,born_frame,producer,atoms,bonds,graph FROM components ORDER BY id"
        for row in self.db.execute(sql):
            cid, born = row[:2]
            low, high = bisect_left(times, born), bisect_left(times, int(self.death[cid]))
            if low == high:
                continue
            atoms = frozenset(json.loads(row[3]))
            owners = {self.heavy_owner[a] for a in atoms if a in self.heavy_owner}
            needed = [f for f in times[low:high] if f in full or owners & requests[f]]
            if not needed:
                continue
            c = self.parse(row, atoms)
            self.cache[cid] = c
            for frame in needed:
                if frame in full:
                    full[frame].append(cid)
                for root in owners & requests[frame]:
                    carriers[root, frame].append(cid)
        for frame, cids in full.items():
            atoms, _ = union_state([self.comp(cid) for cid in cids])
            if atoms != frozenset(self.sources):
                raise ValueError(f"checkpoint {frame} does not cover the source atom partition")
        return carriers, full


class StateClassifier:
    def __init__(self, data, elements, heavy_owner):
        self.elements, self.heavy_owner = elements, heavy_owner
        parent = nx.Graph()
        parent.add_nodes_from((a["index"], {"element": a["element"]}) for a in data["atoms"])
        parent.add_edges_from(data["bonds"])
        self.parent_smiles = graph_smiles(parent)
        self.parent_reference_smiles = data.get("parent_reference_smiles", self.parent_smiles)
        self.parent_heavy_smiles = graph_smiles(parent.subgraph(n for n in parent if parent.nodes[n]["element"] != "H"))
        self.parent_h = sum(a["element"] == "H" for a in data["atoms"])
        self.states = {}
        for candidate in data["candidates"]:
            text = candidate["product_graph_smiles"]
            if text not in self.states:
                h_losses = self.parent_h - sum(parent.nodes[n]["element"] == "H" for n in candidate["retained_atom_indices"])
                family = {2: "two_H_losses", 1: "H_loss_plus_opening", 0: "two_openings"}[h_losses]
                self.states[text] = {"state_id": candidate["final_graph_id"], "state_family": family,
                                     "component_count": candidate["component_count"], "smiles": text, "candidate_ids": []}
            self.states[text]["candidate_ids"].append(candidate["id"])
        if len({s["state_id"] for s in self.states.values()}) != len(self.states):
            raise ValueError("truncated final-graph hash collision")
        self.single_states = set(graph_smiles(apply_edits(parent, [edge])) for edge in parent.edges)

    def classify(self, root, components):
        atoms, bonds = union_state(components)
        own_heavy = {a for a, owner in self.heavy_owner.items() if owner == root}
        if not own_heavy <= atoms:
            raise ValueError("site carrier union lost original heavy atoms")
        owners = {self.heavy_owner[a] for a in atoms if a in self.heavy_owner}
        common = {"state_id": "", "state_family": "", "component_count": len(components),
                  "external_elements": sorted({self.elements[a] for a in atoms} - {"C", "H", "N"}),
                  "mixed_A_heavy": len(owners) > 1}
        if len(owners) > 1:
            return {**common, "state_class": "mixed_A_carriers"}
        if common["external_elements"]:
            return {**common, "state_class": "oxygenated_carriers" if "O" in common["external_elements"] else "other_adduct_carriers"}
        graph = state_graph(components, self.elements)
        text = graph_smiles(graph)
        if text == self.parent_smiles:
            exact_raw = len(components) == 1 and components[0].raw_graph == self.parent_reference_smiles
            return {**common, "state_class": "parent_connectivity" if exact_raw else "parent_like_graph"}
        if text in self.states:
            state = self.states[text]
            return {**common, "state_class": "two_edit_like", "state_id": state["state_id"], "state_family": state["state_family"]}
        if text in self.single_states:
            return {**common, "state_class": "one_edit_like"}
        if len(components) > 1:
            return {**common, "state_class": "fragmented_other_CHN"}
        heavy = graph.subgraph(n for n in graph if self.elements[n] != "H")
        if graph_smiles(heavy) == self.parent_heavy_smiles and sum(self.elements[n] == "H" for n in graph) < self.parent_h:
            return {**common, "state_class": "other_H_depleted_intact_skeleton"}
        return {**common, "state_class": "other_rearranged_CHN"}


def transition(before, after, own_heavy, elements, after_state, event_count=1):
    ba, bb = union_state(before)
    aa, ab = union_state(after)
    removed = {b for b in bb - ab if set(b) & own_heavy}
    added = {b for b in ab - bb if set(b) & own_heavy}
    def h_bonds(bonds):
        return [elements[b if elements[a] == "H" else a] for a, b in bonds if "H" in (elements[a], elements[b])]
    h_lost, h_gained = h_bonds(removed), h_bonds(added)
    broken_heavy = [b for b in removed if set(b) <= own_heavy]
    formed_heavy = [b for b in added if set(b) <= own_heavy]
    non_h_inventory = {a for a in ba ^ aa if elements[a] != "H"}
    if after_state["state_class"] == "parent_connectivity":
        category = "parent_connectivity_recovery"
    elif event_count > 1:
        category = "simultaneous_carrier_events"
    elif after_state["mixed_A_heavy"]:
        category = "mixed_A_carrier_change"
    elif non_h_inventory:
        category = "non_H_adduct_or_inventory_change"
    elif h_lost and h_gained:
        category = "H_exchange_or_rearrangement"
    elif added:
        category = "H_gain" if len(added) == len(h_gained) and not removed else "bond_addition_or_rearrangement"
    elif h_lost and broken_heavy:
        category = "H_loss_plus_opening"
    elif h_lost and len(removed) == len(h_lost):
        category = ("N-H_loss" if h_lost == ["N"] else "C-H_loss" if h_lost == ["C"] else "multiple_H_loss")
    elif broken_heavy and len(removed) == len(broken_heavy):
        kinds = {"C-N" if {elements[a], elements[b]} == {"C", "N"} else "C-C" for a, b in broken_heavy}
        category = next(iter(kinds)) + "_opening" if len(broken_heavy) == 1 else "multiple_skeletal_openings"
    elif not removed and not added:
        category = "carrier_context_or_identity_change"
    else:
        category = "other_carrier_change"
    return {"change_class": category, "H_lost_donor_elements": sorted(h_lost), "H_gained_donor_elements": sorted(h_gained),
            "removed_A_incident_bonds": [list(b) for b in sorted(removed)],
            "added_A_incident_bonds": [list(b) for b in sorted(added)],
            "non_H_inventory_changed": bool(non_h_inventory), "atom_identity_changed": ba != aa,
            "simultaneous_event_count": event_count}


def gated_class(state, frame, exit_frame, censored):
    if censored or frame < exit_frame:
        return "unexited_A", "", ""
    if state["state_class"] == "parent_connectivity":
        return "recovered_parent", "", ""
    return state["state_class"], state["state_id"], state["state_family"]