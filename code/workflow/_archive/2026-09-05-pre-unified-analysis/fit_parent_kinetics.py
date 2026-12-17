#!/usr/bin/env python3
"""Persistent A-site first-passage kinetics and operation-complete audit.

The default workflow reconstructs frame-zero A-site cations with the same ASE
natural-cutoff graph used by ReacNetGenerator (K edges removed), then tracks
their exact molecular identities. An exit is accepted only after a continuous
absence window. The legacy species-count fit remains available.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.stats import linregress

from pathway_classifier import (best_mapping, classify_pathway_details, counts,
    reactive_heavy, seven_ring_labels, smiles_graph)
from postprocess_common import (calculate_rate, csv_values, discover_trajectories,
    get_cell, load_yaml, rate_unit, reaction_molecularity, read_reactions,
    read_species, split_reaction_side)

R_KJ = 8.31446261815324
MATERIALS = ["DAP-2","PAP-2","PAP-H2","PAP-H4"]
COLORS = {"DAP-2":"#4A90C4","PAP-2":"#C97A50",
          "PAP-H2":"#3DA882","PAP-H4":"#C490AA"}
LINESTYLES = {"DAP-2":"-","PAP-2":"--","PAP-H2":"-.",
              "PAP-H4":(0,(1,1))}
MARKERS = {"DAP-2":"o","PAP-2":"^","PAP-H2":"D","PAP-H4":"s"}
SITE_DEGENERACY = {
    "PAP-H2":{"N":2,"C_short_alpha":2,"C_long_alpha":2,"C_long_beta":1,
              "C-N_short_arc":2,"C-N_long_arc":2,
              "C-C_short_arc":1,"C-C_long_arc":2},
    "PAP-H4":{"N":2,"C_short_alpha":2,"C_long_alpha":2,"C_long_beta":1,
              "C-N_short_arc":2,"C-N_long_arc":2,
              "C-C_short_arc":1,"C-C_long_arc":2},
}

PERC_SMILES = "[O][Cl]([O])([O])[O]"
HPERC_SMILES = "[H][O][Cl]([O])([O])[O]"
H2HPZ_MATERIALS = ["PAP-H2", "PAP-H4"]
H2HPZ_CHANNELS = [
    {"channel_id":"PT-NH-ClO4","species_id":"S1",
     "standard_name":"N-H proton transfer to perchlorate",
     "short_name":r"N-H $\rightarrow$ ClO$_4^-$",
     "reaction_class":"bimolecular proton transfer","pathway":"n_h_to_perchlorate",
     "operation":"H-:N","molecularity":2},
    {"channel_id":"DH-NH","species_id":"S1",
     "standard_name":"N-H homolytic loss","short_name":"N-H loss",
     "reaction_class":"unimolecular dehydrogenation","pathway":"n_h",
     "operation":"H-:N","molecularity":1},
    {"channel_id":"DH-C2","species_id":"S2",
     "standard_name":"two-carbon-bridge alpha-C-H loss",
     "short_name":r"2C-bridge $\alpha$-C-H loss",
     "reaction_class":"unimolecular dehydrogenation","pathway":"c_h_short_alpha",
     "operation":"H-:C_short_alpha","molecularity":1},
    {"channel_id":"DH-C3a","species_id":"S3",
     "standard_name":"three-carbon-bridge alpha-C-H loss",
     "short_name":r"3C-bridge $\alpha$-C-H loss",
     "reaction_class":"unimolecular dehydrogenation","pathway":"c_h_long_alpha",
     "operation":"H-:C_long_alpha","molecularity":1},
    {"channel_id":"DH-C3b","species_id":"S4",
     "standard_name":"three-carbon-bridge beta-C-H loss",
     "short_name":r"3C-bridge $\beta$-C-H loss",
     "reaction_class":"unimolecular dehydrogenation","pathway":"c_h_long_beta",
     "operation":"H-:C_long_beta","molecularity":1},
    {"channel_id":"PT-C2-ClO4","species_id":"S2",
     "standard_name":"two-carbon-bridge alpha-C-H transfer to perchlorate",
     "short_name":r"2C $\alpha$-C-H $\rightarrow$ ClO$_4^-$",
     "reaction_class":"bimolecular hydrogen transfer","pathway":"c_h_short_alpha_to_perchlorate",
     "operation":"H-:C_short_alpha","molecularity":2},
    {"channel_id":"PT-C3a-ClO4","species_id":"S3",
     "standard_name":"three-carbon-bridge alpha-C-H transfer to perchlorate",
     "short_name":r"3C $\alpha$-C-H $\rightarrow$ ClO$_4^-$",
     "reaction_class":"bimolecular hydrogen transfer","pathway":"c_h_long_alpha_to_perchlorate",
     "operation":"H-:C_long_alpha","molecularity":2},
    {"channel_id":"PT-C3b-ClO4","species_id":"S4",
     "standard_name":"three-carbon-bridge beta-C-H transfer to perchlorate",
     "short_name":r"3C $\beta$-C-H $\rightarrow$ ClO$_4^-$",
     "reaction_class":"bimolecular hydrogen transfer","pathway":"c_h_long_beta_to_perchlorate",
     "operation":"H-:C_long_beta","molecularity":2},
    {"channel_id":"RO-CN2","species_id":"S5",
     "standard_name":"C-N cleavage on the two-carbon bridge",
     "short_name":"2C-bridge C-N cleavage",
     "reaction_class":"unimolecular ring opening","pathway":"c_n_short_arc",
     "operation":"break:C-N_short_arc","molecularity":1},
    {"channel_id":"RO-CN3","species_id":"S6",
     "standard_name":"C-N cleavage on the three-carbon bridge",
     "short_name":"3C-bridge C-N cleavage",
     "reaction_class":"unimolecular ring opening","pathway":"c_n_long_arc",
     "operation":"break:C-N_long_arc","molecularity":1},
    {"channel_id":"RO-CC2","species_id":"S7",
     "standard_name":"C-C cleavage on the two-carbon bridge",
     "short_name":"2C-bridge C-C cleavage",
     "reaction_class":"unimolecular ring opening","pathway":"c_c_short_arc",
     "operation":"break:C-C_short_arc","molecularity":1},
    {"channel_id":"RO-CC3","species_id":"S8",
     "standard_name":"C-C cleavage on the three-carbon bridge",
     "short_name":"3C-bridge C-C cleavage",
     "reaction_class":"unimolecular ring opening","pathway":"c_c_long_arc",
     "operation":"break:C-C_long_arc","molecularity":1},
]
H2HPZ_CHANNEL_BY_ID = {item["channel_id"]: item for item in H2HPZ_CHANNELS}
H2HPZ_DONORS = {
    "H-:N": ("N-H", "N-H"),
    "H-:C_short_alpha": ("C2-alpha", "2C-bridge alpha-C-H"),
    "H-:C_long_alpha": ("C3-alpha", "3C-bridge alpha-C-H"),
    "H-:C_long_beta": ("C3-beta", "3C-bridge beta-C-H"),
}
H2HPZ_CHANNEL_COLORS = {
    "PT-NH-ClO4":"#4C78A8", "DH-NH":"#7A7A7A",
    "DH-C2":"#59A14F", "DH-C3a":"#F28E2B", "DH-C3b":"#E15759",
    "PT-C2-ClO4":"#8CD17D", "PT-C3a-ClO4":"#FFBE7D",
    "PT-C3b-ClO4":"#FF9D9A",
    "RO-CN2":"#B279A2", "RO-CN3":"#76B7B2",
    "RO-CC2":"#9C755F", "RO-CC3":"#BAB0AC",
}


def fit_seed(group, lower, upper, minimum_points):
    curve = group.groupby("time_ps",as_index=False)["count"].sum().sort_values("time_ps")
    initial = float(curve["count"].iloc[0])
    if initial <= 0:
        return None
    curve["fraction"] = curve["count"] / initial
    window = curve[(curve["fraction"] <= upper) & (curve["fraction"] >= lower)]
    if len(window) < minimum_points:
        return None
    fit = linregress(window["time_ps"],np.log(window["fraction"]))
    if fit.slope >= 0:
        return None
    return {"initial_count":initial,"fit_start_ps":float(window["time_ps"].min()),
            "fit_end_ps":float(window["time_ps"].max()),"fit_points":len(window),
            "rate_ps^-1":float(-fit.slope),"rate_s^-1":float(-fit.slope*1e12),
            "r_squared":float(fit.rvalue**2)}


def bootstrap_ea(group, samples, rng):
    by_t = {int(t):g["rate_s^-1"].to_numpy(float) for t,g in group.groupby("temperature_K")}
    temperatures = np.array(sorted(by_t),float)
    values = []
    for _ in range(samples):
        rates = [np.mean(rng.choice(by_t[int(t)],len(by_t[int(t)]),replace=True)) for t in temperatures]
        values.append(-linregress(1000/temperatures,np.log(rates)).slope*R_KJ)
    return np.asarray(values)


def parse_first_frame(path):
    with Path(path).open(encoding="utf-8",errors="replace") as handle:
        if next(handle).strip() != "ITEM: TIMESTEP":
            raise ValueError(f"{path}: missing TIMESTEP")
        next(handle)
        if next(handle).strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"{path}: missing atom count")
        atom_count = int(next(handle))
        header = next(handle).strip()
        if not header.startswith("ITEM: BOX BOUNDS"):
            raise ValueError(f"{path}: missing box")
        bounds = [list(map(float,next(handle).split())) for _ in range(3)]
        if all(len(row) >= 3 for row in bounds):
            xlo_b,xhi_b,xy = bounds[0][:3]
            ylo_b,yhi_b,xz = bounds[1][:3]
            zlo,zhi,yz = bounds[2][:3]
            xlo = xlo_b-min(0,xy,xz,xy+xz); xhi = xhi_b-max(0,xy,xz,xy+xz)
            ylo = ylo_b-min(0,yz); yhi = yhi_b-max(0,yz)
        else:
            (xlo,xhi),(ylo,yhi),(zlo,zhi) = [row[:2] for row in bounds]
            xy=xz=yz=0
        cell = np.array([[xhi-xlo,0,0],[xy,yhi-ylo,0],[xz,yz,zhi-zlo]],float)
        origin = np.array([xlo,ylo,zlo])
        fields = next(handle).split()[2:]
        columns = {name:i for i,name in enumerate(fields)}
        xyz = ("xu","yu","zu") if all(x in columns for x in ("xu","yu","zu")) else ("x","y","z")
        rows = [next(handle).split() for _ in range(atom_count)]
    ids = np.array([int(row[columns["id"]]) for row in rows])
    order = np.argsort(ids)
    if not np.array_equal(ids[order],np.arange(1,atom_count+1)):
        raise ValueError(f"{path}: atom IDs are not 1..N")
    symbols = [rows[i][columns["element"]] for i in order]
    positions = np.array([[float(rows[i][columns[x]]) for x in xyz] for i in order])-origin
    frac = positions@np.linalg.inv(cell); positions = (frac-np.floor(frac))@cell
    return symbols,positions,cell


def initial_a_sites(dump, formula, cutoff_mult):
    symbols,positions,cell = parse_first_frame(dump)
    atoms = Atoms(symbols=symbols,positions=positions,cell=cell,pbc=True)
    left,right = neighbor_list("ij",atoms,natural_cutoffs(atoms,mult=cutoff_mult))
    graph = nx.Graph(); graph.add_nodes_from(range(len(atoms)))
    graph.add_edges_from((int(i),int(j)) for i,j in zip(left,right)
                         if i < j and symbols[i] != "K" and symbols[j] != "K")
    target = Counter(formula)
    sites = [tuple(sorted(map(int,c))) for c in nx.connected_components(graph)
             if Counter(symbols[i] for i in c) == target]
    if len(sites) != 192:
        raise ValueError(f"{dump}: expected 192 frame-zero A sites, found {len(sites)}")
    return sorted(sites),symbols


def read_moname(path):
    by_atoms = {}
    with Path(path).open(encoding="utf-8",errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                atoms = frozenset(int(v) for v in fields[1].split(";") if v)
                by_atoms.setdefault(atoms,set()).add(fields[0])
    return by_atoms


def read_routes(path,wanted):
    routes = {}
    with Path(path).open(encoding="utf-8",errors="replace") as handle:
        for line in handle:
            head,sep,body = line.partition(": ")
            if not sep:
                continue
            fields = head.split()
            atom = int(fields[1])-1
            if atom not in wanted:
                continue
            changes = []
            for item in body.rstrip().split(" -> "):
                frame,smiles = item.split(" ",1)
                changes.append((int(frame),smiles))
            routes[atom] = changes
    if wanted-routes.keys():
        raise ValueError(f"{path}: {len(wanted-routes.keys())} requested routes missing")
    return routes


def expand_route(changes,frame_count):
    values = np.empty(frame_count,dtype=object)
    for index,(start,smiles) in enumerate(changes):
        stop = changes[index+1][0] if index+1 < len(changes) else frame_count
        if start >= frame_count:
            break
        values[start:min(stop,frame_count)] = smiles
    return values


def absence_run(values,parent,threshold):
    start = None
    for frame,value in enumerate(values):
        if value == parent:
            start = None
        elif start is None:
            start = frame
        if start is not None and frame-start+1 >= threshold:
            stop = frame+1
            while stop < len(values) and values[stop] != parent:
                stop += 1
            return start,stop-start,str(values[start])
    return None


def site_series(site,symbols,routes,frame_count):
    heavy = [atom for atom in site if symbols[atom] in {"C","N"}]
    arrays = [expand_route(routes[atom],frame_count) for atom in heavy]
    result = np.empty(frame_count,dtype=object)
    cn_cache = {}
    for frame in range(frame_count):
        route_counts = Counter(array[frame] for array in arrays)
        identities = []
        for smiles in sorted(route_counts):
            if smiles not in cn_cache:
                graph = smiles_graph(smiles)
                cn_cache[smiles] = (
                    counts(graph)["C"] + counts(graph)["N"]
                    if graph is not None else 0
                )
            cn_count = cn_cache[smiles]
            multiplicity = max(1, route_counts[smiles] // cn_count) if cn_count else 1
            identities.extend([smiles] * multiplicity)
        result[frame] = "+".join(identities)
    return result


def site_absence_runs(site, symbols, routes, frame_count, cn_cache):
    """Return exact non-parent intervals without expanding every trajectory frame."""
    heavy = [atom for atom in site if symbols[atom] in {"C", "N"}]
    events = defaultdict(list)
    for atom in heavy:
        changes = routes[atom]
        if not changes or changes[0][0] != 0:
            raise ValueError(f"atom {atom}: route does not start at frame zero")
        for frame, smiles in changes:
            if frame >= frame_count:
                break
            events[frame].append((atom, smiles))

    frames = sorted(events)
    if not frames or frames[0] != 0:
        raise ValueError("site routes do not start at frame zero")
    current = {}

    def identity():
        route_counts = Counter(current.values())
        identities = []
        for smiles in sorted(route_counts):
            if smiles not in cn_cache:
                graph = smiles_graph(smiles)
                cn_cache[smiles] = (
                    counts(graph)["C"] + counts(graph)["N"]
                    if graph is not None else 0
                )
            cn_count = cn_cache[smiles]
            multiplicity = max(1, route_counts[smiles] // cn_count) if cn_count else 1
            identities.extend([smiles] * multiplicity)
        return "+".join(identities)

    intervals = []
    for index, frame in enumerate(frames):
        for atom, smiles in events[frame]:
            current[atom] = smiles
        stop = frames[index + 1] if index + 1 < len(frames) else frame_count
        if stop > frame:
            intervals.append((frame, stop, identity()))
    parent = intervals[0][2]
    runs = []
    start = None
    descendant = None
    for left, right, value in intervals:
        if value == parent:
            if start is not None:
                runs.append((start, left - start, descendant))
                start = descendant = None
        elif start is None:
            start, descendant = left, value
    if start is not None:
        runs.append((start, frame_count - start, descendant))
    return heavy, parent, runs


def analyze_trajectory(payload):
    dump = Path(payload["dump"])
    sites,symbols = initial_a_sites(dump,payload["formula"],payload["cutoff_mult"])
    sidecar_stem = str(dump) + payload.get("sidecar_suffix", "")
    moname = read_moname(sidecar_stem+".moname")
    wanted = {atom for site in sites for atom in site if symbols[atom] in {"C","N"}}
    routes = read_routes(sidecar_stem+".route",wanted)
    parents = []
    site_heavy = []
    for site in sites:
        if frozenset(site) not in moname:
            raise ValueError(f"{dump}: frame-zero site absent from .moname")
        heavy = [atom for atom in site if symbols[atom] in {"C","N"}]
        frame_zero = Counter(routes[atom][0][1] for atom in heavy)
        parent = max(frame_zero,key=lambda key:(frame_zero[key],len(key),key))
        if frame_zero[parent] != len(heavy):
            raise ValueError(f"{dump}: inconsistent frame-zero route identity")
        if parent not in moname[frozenset(site)]:
            raise ValueError(f"{dump}: frame-zero route identity absent from .moname")
        parents.append(parent)
        site_heavy.append(heavy)
    rows = []
    cn_cache = {}
    for site_index,(site,parent,heavy) in enumerate(zip(sites,parents,site_heavy)):
        event_heavy,event_parent,runs = site_absence_runs(
            site,symbols,routes,payload["frame_count"],cn_cache)
        if event_heavy != heavy or event_parent != parent:
            raise ValueError(f"{dump}: event-sweep parent identity mismatch")
        base = {"material":payload["material"],"temperature_K":payload["temperature"],
                "seed":payload["seed"],"site":site_index,"parent_smiles":parent,
                "parent_atom_ids_zero_based":";".join(map(str,site)),
                "parent_heavy_ids_zero_based":";".join(map(str,heavy)),
                "trajectory":str(dump.parent)}
        for threshold in payload["thresholds"]:
            result = next((run for run in runs if run[1] >= threshold), None)
            row = {**base,"persistence_frames":threshold,
                   "persistence_fs":threshold*payload["frame_fs"]}
            if result is None:
                row.update({"exit_frame":np.nan,"exit_time_fs":np.nan,
                            "absence_run_frames":0,"descendant":"","censored":True})
            else:
                start,run_length,descendant = result
                row.update({"exit_frame":start,"exit_time_fs":start*payload["frame_fs"],
                            "absence_run_frames":run_length,"descendant":descendant,
                            "censored":False})
            rows.append(row)
    check = {"material":payload["material"],"temperature_K":payload["temperature"],
             "seed":payload["seed"],"site_count":len(sites),
             "unique_parent_smiles":len(set(parents)),"route_heavy_atoms":len(routes),
             "frame_count":payload["frame_count"],"status":"passed"}
    return rows,check


def classify_selected(selected,config):
    records = []
    for row in selected.to_dict("records"):
        if row["censored"]:
            details = {"pathway":"censored","operation":"censored","resolution":"censored",
                       "h_lost":[],"h_gained":[],"broken_edges":[],"formed_edges":[],
                       "product_components":0,"external_elements":{}}
        else:
            mc = config["materials"][row["material"]]
            reaction = f'{row["parent_smiles"]}->{row["descendant"]}'
            details = classify_pathway_details(reaction,mc["parent_formula"],mc["topology"],
                                               mc["b_site"],parent_smiles={row["parent_smiles"]})
        row.update({"synthetic_reaction":f'{row["parent_smiles"]}->{row["descendant"]}',
                    "pathway":details["pathway"],"operation":details["operation"],
                    "resolution":details["resolution"],
                    "h_lost":json.dumps(details["h_lost"],separators=(",",":")),
                    "h_gained":json.dumps(details["h_gained"],separators=(",",":")),
                    "broken_edges":json.dumps(details["broken_edges"],separators=(",",":")),
                    "formed_edges":json.dumps(details["formed_edges"],separators=(",",":")),
                    "product_components":details["product_components"],
                    "external_elements":json.dumps(details["external_elements"],separators=(",",":")),
                    "frame_resolution_limited":True,
                    "audit_status":"passed" if details["resolution"] in {"graph_mapped","inventory_mismatch"} else details["resolution"]})
        records.append(row)
    return pd.DataFrame(records)


def survival_rates(selected,frame_count,frame_fs,lower,upper,minimum_points):
    rate_rows=[]; survival_rows=[]; grid=np.arange(frame_count); time_ps=grid*frame_fs/1000
    for (material,temp,seed),group in selected.groupby(["material","temperature_K","seed"]):
        exits = group["exit_frame"].fillna(frame_count).to_numpy(int)
        survival = np.array([(exits>frame).mean() for frame in grid])
        survival_rows.extend({"material":material,"temperature_K":temp,"seed":seed,
                              "frame":int(frame),"time_ps":time,"parent_fraction":fraction}
                             for frame,time,fraction in zip(grid,time_ps,survival))
        mask=(survival<=upper)&(survival>=lower)&(survival>0)
        if mask.sum() < minimum_points:
            continue
        fit=linregress(time_ps[mask],np.log(survival[mask]))
        if fit.slope<0:
            rate_rows.append({"material":material,"temperature_K":temp,"seed":seed,
                              "persistence_frames":int(group["persistence_frames"].iloc[0]),
                              "persistence_fs":int(group["persistence_fs"].iloc[0]),
                              "initial_sites":len(group),"censored_sites":int(group["censored"].sum()),
                              "fit_start_ps":float(time_ps[mask].min()),"fit_end_ps":float(time_ps[mask].max()),
                              "fit_points":int(mask.sum()),"rate_ps^-1":float(-fit.slope),
                              "rate_s^-1":float(-fit.slope*1e12),"r_squared":float(fit.rvalue**2)})
    return pd.DataFrame(rate_rows),pd.DataFrame(survival_rows)


def arrhenius_table(rates,samples,random_seed,minimum_temperatures):
    rng=np.random.default_rng(random_seed); rows=[]
    for material,group in rates.groupby("material"):
        means=group.groupby("temperature_K")["rate_s^-1"].mean().sort_index()
        if len(means)<minimum_temperatures:
            continue
        fit=linregress(1000/means.index.to_numpy(float),np.log(means.to_numpy(float)))
        boots=bootstrap_ea(group,samples,rng)
        rows.append({"material":material,"valid_temperatures":len(means),
                     "activation_energy_kJ_mol":float(-fit.slope*R_KJ),
                     "activation_energy_ci_low":float(np.percentile(boots,2.5)),
                     "activation_energy_ci_high":float(np.percentile(boots,97.5)),
                     "ln_A":float(fit.intercept),"r_squared":float(fit.rvalue**2),
                     "bootstrap_samples":samples,
                     "interpretation":"apparent first-passage slope; not an elementary barrier"})
    return pd.DataFrame(rows)


def broad_family(operation,pathway):
    if pathway in {"intermolecular_cn_adduct","external_adduct"}:
        return "Adduct / inventory change"
    has_h="H-:" in operation or "H+:" in operation
    has_bond="break:" in operation or "form:" in operation
    if has_h and has_bond: return "Coupled H + skeleton"
    if has_bond: return "Skeleton change"
    if has_h: return "H transfer / loss"
    return "Other graph change"


def operation_tables(selected):
    data=selected[~selected["censored"]].copy()
    data["broad_family"]=[broad_family(o,p) for o,p in zip(data["operation"],data["pathway"])]
    counts=data.groupby(["material","temperature_K","seed","operation","pathway","broad_family"],as_index=False).size().rename(columns={"size":"site_count"})
    counts["fraction"]=counts["site_count"]/counts.groupby(["material","temperature_K","seed"])["site_count"].transform("sum")
    entropy=[]
    for key,group in counts.groupby(["material","temperature_K","seed"]):
        p=group["fraction"].to_numpy(float); h=float(-(p*np.log(p)).sum())
        entropy.append({"material":key[0],"temperature_K":key[1],"seed":key[2],
                        "shannon_entropy":h,"effective_operations":math.exp(h),
                        "distinct_operations":len(group)})
    branch=data.groupby(["material","temperature_K","seed","broad_family"],as_index=False).size().rename(columns={"size":"site_count"})
    branch["fraction"]=branch["site_count"]/branch.groupby(["material","temperature_K","seed"])["site_count"].transform("sum")
    return counts,pd.DataFrame(entropy),branch


def extract_site(operation):
    if operation.startswith("H-:") and ";" not in operation:
        values=operation[3:].split(",")
        if len(values)==1: return values[0]
    if operation.startswith("break:") and ";" not in operation:
        values=operation[6:].split(",")
        if len(values)==1: return values[0]
    return None


def site_propensity(selected):
    data=selected[selected["material"].isin(["PAP-H2","PAP-H4"]) & ~selected["censored"]].copy()
    data["site_label"]=data["operation"].map(extract_site); data=data[data["site_label"].notna()]
    grouped=data.groupby(["material","temperature_K","seed","site_label"],as_index=False).size().rename(columns={"size":"events"})
    runs=data[["material","temperature_K","seed"]].drop_duplicates().copy()
    labels=pd.DataFrame({"site_label":sorted(SITE_DEGENERACY["PAP-H2"])})
    runs["_join"]=1; labels["_join"]=1
    complete=runs.merge(labels,on="_join").drop(columns="_join")
    grouped=complete.merge(grouped,on=["material","temperature_K","seed","site_label"],how="left")
    grouped["events"]=grouped["events"].fillna(0).astype(int)
    grouped["degeneracy"]=[SITE_DEGENERACY[m].get(label,np.nan)
                           for m,label in zip(grouped["material"],grouped["site_label"])]
    grouped=grouped[grouped["degeneracy"].notna()].copy()
    grouped["events_per_site"]=grouped["events"]/grouped["degeneracy"]
    grouped["propensity"]=grouped["events_per_site"]/grouped.groupby(["material","temperature_K","seed"])["events_per_site"].transform("sum")
    return grouped



def sensitivity_tables(raw,args):
    arr_rows=[]; compare_rows=[]
    key=["material","temperature_K","seed","site"]
    base=raw[raw["persistence_frames"]==args.persistence_frames][key+["exit_frame","descendant"]]
    for threshold,group in raw.groupby("persistence_frames"):
        rates,_=survival_rates(group,args.frame_count,args.reacnet_frame_fs,
                               args.lower_fraction,args.upper_fraction,args.minimum_points)
        arr=arrhenius_table(rates,args.bootstrap_samples,args.random_seed,args.minimum_temperatures)
        if not arr.empty:
            arr.insert(1,"persistence_frames",int(threshold))
            arr.insert(2,"persistence_fs",float(threshold*args.reacnet_frame_fs))
            arr_rows.append(arr)
        other=group[key+["exit_frame","descendant"]]
        joined=base.merge(other,on=key,suffixes=("_selected","_comparison"),validate="one_to_one")
        for material,subset in joined.groupby("material"):
            exit_diff=(subset["exit_frame_selected"].fillna(args.frame_count)!=
                       subset["exit_frame_comparison"].fillna(args.frame_count))
            desc_diff=(subset["descendant_selected"].fillna("")!=
                       subset["descendant_comparison"].fillna(""))
            compare_rows.append({"material":material,
                "selected_persistence_frames":args.persistence_frames,
                "comparison_persistence_frames":int(threshold),"sites":len(subset),
                "exit_frame_disagreements":int(exit_diff.sum()),
                "exit_frame_disagreement_fraction":float(exit_diff.mean()),
                "descendant_disagreements":int(desc_diff.sum()),
                "descendant_disagreement_fraction":float(desc_diff.mean())})
    return (pd.concat(arr_rows,ignore_index=True) if arr_rows else pd.DataFrame(),
            pd.DataFrame(compare_rows))


def compare_sampling_ledgers(current,reference_path,current_frame_fs):
    reference=pd.read_csv(reference_path)
    keys=["material","temperature_K","seed","site"]
    required=set(keys+["censored","exit_time_fs","descendant","operation"])
    for name,data in [("current",current),("reference",reference)]:
        missing=required-set(data.columns)
        if missing:
            raise ValueError(f"{name} ledger missing columns: {sorted(missing)}")
        if data.duplicated(keys).any():
            raise ValueError(f"{name} ledger has duplicate site keys")
    joined=current.merge(reference,on=keys,suffixes=("_current","_reference"),
                         validate="one_to_one")
    if len(joined)!=len(current) or len(joined)!=len(reference):
        raise ValueError("sampling ledgers do not contain identical site keys")
    ref_frames=reference.loc[reference["exit_frame"].fillna(0)>0,
        ["exit_time_fs","exit_frame"]].dropna()
    reference_frame_fs=float(np.median(
        ref_frames["exit_time_fs"]/ref_frames["exit_frame"]))
    rows=[]
    for (material,temperature),group in joined.groupby(
            ["material","temperature_K"]):
        current_event=~group["censored_current"].astype(bool)
        reference_event=~group["censored_reference"].astype(bool)
        both=current_event & reference_event
        delta=(group.loc[both,"exit_time_fs_current"]-
               group.loc[both,"exit_time_fs_reference"]).to_numpy(float)
        operation_agreement=(group.loc[both,"operation_current"]==
                             group.loc[both,"operation_reference"])
        descendant_agreement=(group.loc[both,"descendant_current"]==
                              group.loc[both,"descendant_reference"])
        reference_count=int(reference_event.sum())
        rows.append({"material":material,"temperature_K":int(temperature),
            "sites":len(group),"current_frame_fs":float(current_frame_fs),
            "reference_frame_fs":reference_frame_fs,
            "persistence_fs":float(group["persistence_fs_current"].iloc[0]),
            "current_events":int(current_event.sum()),
            "reference_events":reference_count,
            "current_event_fraction":float(current_event.mean()),
            "reference_event_fraction":float(reference_event.mean()),
            "event_count_ratio":(float(current_event.sum()/reference_count)
                                 if reference_count else np.nan),
            "event_status_agreement_fraction":float(
                (current_event==reference_event).mean()),
            "both_events":int(both.sum()),
            "median_signed_exit_delta_fs":(float(np.median(delta))
                                            if len(delta) else np.nan),
            "median_absolute_exit_delta_fs":(float(np.median(np.abs(delta)))
                                              if len(delta) else np.nan),
            "p90_absolute_exit_delta_fs":(float(np.percentile(np.abs(delta),90))
                                           if len(delta) else np.nan),
            "exit_within_reference_frame_fraction":(float(
                (np.abs(delta)<=reference_frame_fs).mean())
                if len(delta) else np.nan),
            "operation_agreement_fraction":(float(operation_agreement.mean())
                                             if len(delta) else np.nan),
            "descendant_agreement_fraction":(float(descendant_agreement.mean())
                                              if len(delta) else np.nan)})
    return pd.DataFrame(rows)


def exact_parent_reactions(trajectories,config,selected,args):
    support=selected.groupby(["material","temperature_K","seed","operation","pathway"],as_index=False).size().rename(columns={"size":"persistent_site_count"})
    rows=[]
    for trajectory in trajectories:
        run=selected[(selected.material==trajectory.material)&
                     (selected.temperature_K==trajectory.temperature)&
                     (selected.seed==trajectory.seed)]
        parents=set(run["parent_smiles"])
        sidecar_stem = str(trajectory.dump) + args.sidecar_suffix
        rates=calculate_rate(sidecar_stem+".species",
                     sidecar_stem+".reactionabcd",
                             get_cell(trajectory.dump),args.timestep_fs,
                             max_stat=args.minimum_occurrence-1)
        mc=config["materials"][trajectory.material]
        for reaction,(rate,occurrence) in rates.items():
            reactants=split_reaction_side(reaction.split("->",1)[0])
            if not parents.intersection(reactants):
                continue
            details=classify_pathway_details(reaction,mc["parent_formula"],mc["topology"],
                                             mc["b_site"],parent_smiles=parents)
            molecularity=reaction_molecularity(reaction)
            unit=rate_unit(molecularity)
            linked=support[(support.material==trajectory.material)&
                           (support.temperature_K==trajectory.temperature)&
                           (support.seed==trajectory.seed)&
                           (support.operation==details["operation"])&
                           (support.pathway==details["pathway"])]
            rows.append({"material":trajectory.material,
                "temperature_K":trajectory.temperature,"seed":trajectory.seed,
                "reaction":reaction,"occurrence":occurrence,
                "molecularity":molecularity,"rate_constant":rate,"rate_unit":unit,
                "pathway":details["pathway"],"operation":details["operation"],
                "resolution":details["resolution"],
                "persistent_operation_supported":not linked.empty,
                "persistent_site_count":int(linked["persistent_site_count"].sum()),
                "link_scope":"same trajectory + mapped operation; not occurrence identity",
                "minimum_occurrence":args.minimum_occurrence})
    return pd.DataFrame(rows)


def _is_direct_perchlorate_transfer(reaction, parents):
    left,right=reaction.split("->",1)
    reactants=Counter(split_reaction_side(left))
    products=split_reaction_side(right)
    parent_hits=[parent for parent in parents if reactants[parent]==1]
    return (len(parent_hits)==1 and sum(reactants.values())==2 and
            reactants[PERC_SMILES]==1 and HPERC_SMILES in products)


def _standard_channel_rows(exact, channel):
    data=exact[
        exact["material"].isin(H2HPZ_MATERIALS) &
        (exact["pathway"]==channel["pathway"]) &
        (exact["operation"]==channel["operation"]) &
        (exact["molecularity"]==channel["molecularity"])
    ].copy()
    if channel["channel_id"].startswith("PT-"):
        data=data[data["reaction"].map(
            lambda value:_is_direct_perchlorate_transfer(value,
                set(split_reaction_side(value.split("->",1)[0]))-{PERC_SMILES}))]
    if data.empty:
        return data
    duplicates=data.groupby(["material","temperature_K","seed"]).size()
    if int(duplicates.max())>1:
        raise ValueError(f'{channel["channel_id"]}: multiple exact reactions in one trajectory')
    for key,value in channel.items():
        data[key]=value
    return data


def _bootstrap_channel_ea(group, samples, rng):
    by_t={int(t):part["rate_constant"].to_numpy(float)
          for t,part in group.groupby("temperature_K")}
    temperatures=np.array(sorted(by_t),float); values=[]
    for _ in range(samples):
        rates=[np.mean(rng.choice(by_t[int(t)],len(by_t[int(t)]),replace=True))
               for t in temperatures]
        values.append(-linregress(1000/temperatures,np.log(rates)).slope*R_KJ)
    return np.asarray(values)


def standard_h2hpz_tables(exact,args):
    selected=[]
    for channel in H2HPZ_CHANNELS:
        rows=_standard_channel_rows(exact,channel)
        if not rows.empty:
            selected.append(rows)
    rates=pd.concat(selected,ignore_index=True) if selected else pd.DataFrame()
    if rates.empty:
        return rates,pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    columns=["material","temperature_K","seed","channel_id","species_id",
        "standard_name","short_name","reaction_class","reaction","occurrence",
        "molecularity","rate_constant","rate_unit","pathway","operation",
        "minimum_occurrence"]
    rates=rates[columns].sort_values(["material","channel_id","temperature_K","seed"])
    rates["branch_fraction"]=rates["occurrence"]/rates.groupby(
        ["material","temperature_K","seed"])["occurrence"].transform("sum")
    branching=rates[["material","temperature_K","seed","channel_id",
        "standard_name","occurrence","branch_fraction"]].copy()

    rng=np.random.default_rng(args.random_seed); arr=[]
    for (material,channel_id),group in rates.groupby(["material","channel_id"]):
        means=group.groupby("temperature_K")["rate_constant"].mean().sort_index()
        if len(means)<2:
            channel=H2HPZ_CHANNEL_BY_ID[channel_id]
            coverage=len(group)
            arr.append({"material":material,"channel_id":channel_id,
                "standard_name":channel["standard_name"],"short_name":channel["short_name"],
                "reaction_class":channel["reaction_class"],
                "temperature_count":len(means),"trajectory_cells":coverage,
                "activation_energy_kJ_mol":np.nan,
                "activation_energy_ci_low":np.nan,
                "activation_energy_ci_high":np.nan,
                "ln_A":np.nan,"A":np.nan,
                "r_squared":np.nan,
                "rate_unit":group["rate_unit"].iloc[0],
                "minimum_occurrence":int(group["occurrence"].min()),
                "maximum_occurrence":int(group["occurrence"].max()),
                "arrhenius_supported":False,
                "interpretation":"fit unavailable: fewer than two observed temperatures"})
            continue
        fit=linregress(1000/means.index.to_numpy(float),np.log(means.to_numpy(float)))
        boots=_bootstrap_channel_ea(group,args.bootstrap_samples,rng)
        channel=H2HPZ_CHANNEL_BY_ID[channel_id]
        coverage=len(group); r2=float(fit.rvalue**2)
        supported=(len(means)==5 and coverage==15 and r2>=0.80)
        arr.append({"material":material,"channel_id":channel_id,
            "standard_name":channel["standard_name"],"short_name":channel["short_name"],
            "reaction_class":channel["reaction_class"],
            "temperature_count":len(means),"trajectory_cells":coverage,
            "activation_energy_kJ_mol":float(-fit.slope*R_KJ),
            "activation_energy_ci_low":float(np.percentile(boots,2.5)),
            "activation_energy_ci_high":float(np.percentile(boots,97.5)),
            "ln_A":float(fit.intercept),"A":float(np.exp(fit.intercept)),
            "r_squared":r2,
            "rate_unit":group["rate_unit"].iloc[0],
            "minimum_occurrence":int(group["occurrence"].min()),
            "maximum_occurrence":int(group["occurrence"].max()),
            "arrhenius_supported":supported,
            "interpretation":("reportable ReacNet apparent Arrhenius slope"
                if supported else "descriptive only: incomplete coverage and/or poor linearity")})
    arrhenius=pd.DataFrame(arr).sort_values(["channel_id","material"])

    primary=[]
    parent_smiles=next(iter(split_reaction_side(rates.iloc[0]["reaction"].split("->",1)[0])))
    primary.append({"species_id":"S0","standard_name":"1,4-diazepane-1,4-diium (H2homoPZ2+)",
        "structural_definition":"intact seven-membered N-C-C-N-C-C-C ring",
        "formation_channels":"parent","reacnet_smiles":parent_smiles})
    for species_id,group in rates.groupby("species_id"):
        product_candidates=[]
        channel_ids=[]
        for row in group.itertuples():
            channel_ids.append(row.channel_id)
            for value in split_reaction_side(row.reaction.split("->",1)[1]):
                graph=smiles_graph(value)
                if graph is not None and counts(graph)["C"]==5 and counts(graph)["N"]==2:
                    product_candidates.append(value)
        product=Counter(product_candidates).most_common(1)[0][0]
        channel=H2HPZ_CHANNEL_BY_ID[sorted(set(channel_ids))[0]]
        primary_names={
            "S1":"N-dehydrogenated intact-ring product",
            "S2":"two-carbon-bridge alpha-C-H-loss product",
            "S3":"three-carbon-bridge alpha-C-H-loss product",
            "S4":"three-carbon-bridge beta-C-H-loss product",
            "S5":"two-carbon-bridge C-N ring-opening product",
            "S7":"two-carbon-bridge C-C ring-opening product",
            "S8":"three-carbon-bridge C-C ring-opening product",
            "S6":"three-carbon-bridge C-N ring-opening product",
        }
        primary.append({"species_id":species_id,
            "standard_name":primary_names.get(species_id,channel["standard_name"]+" product"),
            "structural_definition":channel["operation"],
            "formation_channels":";".join(sorted(set(channel_ids))),
            "reacnet_smiles":product})
    return rates,arrhenius,branching,pd.DataFrame(primary).drop_duplicates("species_id")


def direct_perchlorate_transfers(trajectories,config,selected,args):
    records=[]
    for trajectory in trajectories:
        if trajectory.material not in H2HPZ_MATERIALS:
            continue
        run=selected[(selected.material==trajectory.material)&
                     (selected.temperature_K==trajectory.temperature)&
                     (selected.seed==trajectory.seed)]
        parents=set(run["parent_smiles"]); mc=config["materials"][trajectory.material]
        sidecar_stem = str(trajectory.dump) + args.sidecar_suffix
        for occurrence,_,reaction in read_reactions(sidecar_stem+".reactionabcd"):
            if not _is_direct_perchlorate_transfer(reaction,parents):
                continue
            details=classify_pathway_details(reaction,mc["parent_formula"],mc["topology"],
                mc["b_site"],parent_smiles=parents)
            if details["operation"] not in H2HPZ_DONORS:
                continue
            donor_id,donor_name=H2HPZ_DONORS[details["operation"]]
            records.append({"material":trajectory.material,
                "temperature_K":trajectory.temperature,"seed":trajectory.seed,
                "donor_id":donor_id,"donor_name":donor_name,
                "reaction":reaction,"occurrence":occurrence,
                "pathway":details["pathway"],"operation":details["operation"],
                "trajectory_cell":f"{trajectory.temperature}:{trajectory.seed}",
                "definition":"exact parent + ClO4 -> dehydrogenated parent + HClO4"})
    events=pd.DataFrame(records)
    if events.empty:
        return events,pd.DataFrame()
    events=events.sort_values(["material","donor_id","temperature_K","seed"])
    summary=events.groupby(["material","donor_id","donor_name"],as_index=False).agg(
        reaction_rows=("reaction","size"),total_occurrence=("occurrence","sum"),
        maximum_single_reaction_occurrence=("occurrence","max"),
        trajectory_cells=("trajectory_cell","nunique"),temperatures=("temperature_K","nunique"))
    summary["total_trajectory_cells"]=15
    summary["occurrence_fraction"]=summary["total_occurrence"]/summary.groupby(
        "material")["total_occurrence"].transform("sum")
    return events,summary


def observed_h2hpz_species(trajectories,config,selected,primary,args):
    primary_lookup=dict(zip(primary["reacnet_smiles"],primary["species_id"]))
    standard_lookup=dict(zip(primary["reacnet_smiles"],primary["standard_name"]))
    aggregate={}
    for trajectory in trajectories:
        if trajectory.material not in H2HPZ_MATERIALS:
            continue
        run=selected[(selected.material==trajectory.material)&
                     (selected.temperature_K==trajectory.temperature)&
                     (selected.seed==trajectory.seed)]
        parents=set(run["parent_smiles"]); parent=next(iter(parents))
        sidecar_stem = str(trajectory.dump) + args.sidecar_suffix
        _,species=read_species(sidecar_stem+".species")
        mc=config["materials"][trajectory.material]
        for smiles,series in species.items():
            graph=smiles_graph(smiles)
            if graph is None:
                continue
            inventory=counts(graph)
            if inventory["C"]!=5 or inventory["N"]!=2 or any(
                inventory[element] for element in inventory if element not in {"C","N","H"}):
                continue
            if smiles in parents:
                continue
            details=classify_pathway_details(f"{parent}->{smiles}",mc["parent_formula"],
                mc["topology"],mc["b_site"],parent_smiles=parents)
            if "H-:" not in details["operation"] and "break:C-N_" not in details["operation"]:
                continue
            key=(trajectory.material,smiles,details["pathway"],details["operation"])
            item=aggregate.setdefault(key,{"runs":set(),"temperatures":set(),
                "frames_present":0,"integrated_count_frames":0,"maximum_count":0})
            item["runs"].add((trajectory.temperature,trajectory.seed))
            item["temperatures"].add(trajectory.temperature)
            item["frames_present"]+=int(np.count_nonzero(series))
            item["integrated_count_frames"]+=int(np.sum(series))
            item["maximum_count"]=max(item["maximum_count"],int(np.max(series)))
    rows=[]
    for (material,smiles,pathway,operation),item in aggregate.items():
        rows.append({"material":material,
            "primary_species_id":primary_lookup.get(smiles,""),
            "standard_name":standard_lookup.get(smiles,
                "combined or multi-step H2homoPZ-derived species"),
            "reacnet_smiles":smiles,"pathway":pathway,"operation":operation,
            "runs_observed":len(item["runs"]),"temperatures_observed":len(item["temperatures"]),
            "frames_present":item["frames_present"],
            "integrated_count_frames":item["integrated_count_frames"],
            "maximum_count":item["maximum_count"],
            "name_scope":"operation-based name; raw ReacNet SMILES is authoritative"})
    return pd.DataFrame(rows).sort_values(
        ["material","primary_species_id","integrated_count_frames"],ascending=[True,True,False])


def _ring_positions(graph):
    cycles=[cycle for cycle in nx.cycle_basis(graph) if len(cycle)==7]
    if cycles:
        ring=graph.subgraph(cycles[0]).copy()
        nitrogens=[node for node,data in ring.nodes(data=True) if data["element"]=="N"]
        paths=sorted(nx.all_simple_paths(ring,nitrogens[0],nitrogens[1],cutoff=6),key=len)
        short,long=paths
        pos={nitrogens[0]:(-1.0,0.0),nitrogens[1]:(1.0,0.0)}
        for node,x in zip(short[1:-1],[-0.34,0.34]): pos[node]=(x,0.82)
        for node,x in zip(long[1:-1],[-0.52,0.0,0.52]): pos[node]=(x,-0.88)
        return pos
    endpoints=[node for node in graph if graph.degree(node)==1]
    if len(endpoints)==2:
        path=nx.shortest_path(graph,endpoints[0],endpoints[1])
        return {node:(1.22*(index-(len(path)-1)/2),0.32*(-1)**index)
                for index,node in enumerate(path)}
    return nx.spring_layout(graph,seed=260831)


def _draw_reacnet_graph(ax,smiles,parent_smiles=None,annotate_sites=False,title=""):
    graph=reactive_heavy(smiles_graph(smiles)); pos=_ring_positions(graph)
    elements=nx.get_node_attributes(graph,"element")
    colors=["#8EC8E8" if elements[node]=="N" else "#D4D4D4" for node in graph]
    highlights=[]
    if parent_smiles is not None:
        parent=reactive_heavy(smiles_graph(parent_smiles)); mapping=best_mapping(parent,graph)
        if mapping:
            for node,target in mapping.items():
                if graph.nodes[target].get("h_count",0)<parent.nodes[node].get("h_count",0):
                    highlights.append(target)
    nx.draw_networkx_edges(graph,pos,ax=ax,width=1.2,edge_color="#303030")
    nx.draw_networkx_nodes(graph,pos,ax=ax,node_color=colors,node_size=300,
        edgecolors=["#C0392B" if node in highlights or graph.degree(node)==1 else "#303030"
                    for node in graph],linewidths=[2.0 if node in highlights else 0.8 for node in graph])
    nx.draw_networkx_labels(graph,pos,ax=ax,labels=elements,font_size=8)
    if annotate_sites:
        site_labels,_=seven_ring_labels(graph)
        for node,(x,y) in pos.items():
            if elements[node]=="N":
                text="N-H"
                text_x,text_y=x*1.42,y*1.10
            else:
                text={"short_alpha":r"2C $\alpha$", "long_alpha":r"3C $\alpha$",
                      "long_beta":r"3C $\beta$"}.get(site_labels.get(node),"")
                text_x,text_y=x*1.18,y*1.18
            ax.text(text_x,text_y,text,ha="center",va="center",fontsize=7)
    xs=np.asarray([xy[0] for xy in pos.values()],float)
    ys=np.asarray([xy[1] for xy in pos.values()],float)
    dx=max(float(np.ptp(xs)),1.0); dy=max(float(np.ptp(ys)),1.0)
    ax.set_xlim(float(xs.min())-max(.35,.12*dx),float(xs.max())+max(.35,.12*dx))
    ax.set_ylim(float(ys.min())-max(.48,.25*dy),float(ys.max())+max(.48,.25*dy))
    if title:
        ax.set_title(title,pad=3,fontsize=7)
    ax.set_aspect("equal"); ax.axis("off")


def plot_h2hpz_reaction_map(primary,direct_summary,output,dpi):
    import matplotlib.pyplot as plt
    jacs_style(); fig=plt.figure(figsize=(6.75,5.75))
    grid=fig.add_gridspec(2,2,wspace=.27,hspace=.38)
    parent=primary.loc[primary.species_id=="S0","reacnet_smiles"].iloc[0]
    axa=fig.add_subplot(grid[0,0]); _draw_reacnet_graph(axa,parent,annotate_sites=True,
        title="1,4-Diazepane-1,4-diium site map")
    axa.text(-.18,1.05,"(a)",transform=axa.transAxes,fontweight="bold",fontsize=9)

    axb=fig.add_subplot(grid[0,1]); axb.axis("off")
    axb.text(.5,1.04,"Primary dehydrogenated species",transform=axb.transAxes,
        ha="center",va="bottom",fontsize=8)
    axb.text(-.18,1.05,"(b)",transform=axb.transAxes,fontweight="bold",fontsize=9)
    sub=grid[0,1].subgridspec(2,2,wspace=.10,hspace=.42)
    for index,species_id in enumerate(["S1","S2","S3","S4"]):
        axis=fig.add_subplot(sub[index//2,index%2])
        row=primary[primary.species_id==species_id].iloc[0]
        short={"S1":"N-dehydrogenated","S2":r"2C $\alpha$-dehydrogenated",
               "S3":r"3C $\alpha$-dehydrogenated","S4":r"3C $\beta$-dehydrogenated"}[species_id]
        _draw_reacnet_graph(axis,row.reacnet_smiles,parent_smiles=parent,
            title="")
        axis.text(.5,-.06,f"{species_id}  {short}",transform=axis.transAxes,
            ha="center",va="top",fontsize=7)

    axc=fig.add_subplot(grid[1,0]); axc.axis("off")
    axc.text(.5,1.04,"Primary ring-opening species",transform=axc.transAxes,
        ha="center",va="bottom",fontsize=8)
    axc.text(-.18,1.05,"(c)",transform=axc.transAxes,fontweight="bold",fontsize=9)
    subc=grid[1,0].subgridspec(2,2,wspace=.10,hspace=.42)
    ring_names={"S5":"2C C-N cleavage","S6":"3C C-N cleavage",
                "S7":"2C C-C cleavage","S8":"3C C-C cleavage"}
    for index,species_id in enumerate(["S5","S6","S7","S8"]):
        axis=fig.add_subplot(subc[index//2,index%2])
        row=primary[primary.species_id==species_id].iloc[0]
        _draw_reacnet_graph(axis,row.reacnet_smiles,title="")
        axis.text(.5,-.10,f"{species_id}\n{ring_names[species_id]}",transform=axis.transAxes,
            ha="center",va="top",fontsize=7,linespacing=1.1)

    axd=fig.add_subplot(grid[1,1]); donor_order=["N-H","C2-alpha","C3-alpha","C3-beta"]
    x=np.arange(len(donor_order)); width=.34
    for offset,material in [(-width/2,"PAP-H2"),(width/2,"PAP-H4")]:
        group=direct_summary[direct_summary.material==material].set_index("donor_id").reindex(donor_order)
        values=group["total_occurrence"].fillna(0).to_numpy(float)
        bars=axd.bar(x+offset,values,width,color=COLORS[material],label=material)
        for bar,cells in zip(bars,group["trajectory_cells"].fillna(0).astype(int)):
            axd.text(bar.get_x()+bar.get_width()/2,max(bar.get_height()*1.12,1.25),
                f"{cells}/15",ha="center",va="bottom",fontsize=7,rotation=90)
    axd.set_yscale("log"); axd.set_xticks(x,["N-H",r"2C $\alpha$",r"3C $\alpha$",r"3C $\beta$"])
    axd.set(ylabel="Direct-transfer occurrences",title=r"H transfer to ClO$_4^-$")
    axd.legend(title="bar labels: cells / 15",title_fontsize=7)
    axd.text(-.18,1.05,"(d)",transform=axd.transAxes,fontweight="bold",fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.10,top=.94)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"h2hpz_reaction_map.pdf")
    fig.savefig(output/"h2hpz_reaction_map.png",dpi=dpi)
    plt.close(fig)


def plot_h2hpz_arrhenius(rates,arrhenius,output,dpi):
    import matplotlib.pyplot as plt
    jacs_style(); fig,axes=plt.subplots(4,3,figsize=(6.75,8.6))
    channel_ids=[channel["channel_id"] for channel in H2HPZ_CHANNELS]
    for ax,channel_id in zip(axes.ravel(),channel_ids):
        channel=H2HPZ_CHANNEL_BY_ID[channel_id]
        plotted=False
        for material in H2HPZ_MATERIALS:
            group=rates[(rates.channel_id==channel_id)&(rates.material==material)]
            if group.empty:
                continue
            mean=group.groupby("temperature_K")["rate_constant"].mean().sort_index()
            sem=group.groupby("temperature_K")["rate_constant"].sem().reindex(mean.index)
            x=1000/mean.index.to_numpy(float); y=np.log(mean.to_numpy(float))
            fit_row=arrhenius[(arrhenius.channel_id==channel_id)&
                (arrhenius.material==material)]
            if fit_row.empty:
                label=f"{material} (fit unavailable)"
            else:
                fit_row=fit_row.iloc[0]
                label=(f"{material} ($R^2$={fit_row.r_squared:.3f}, "
                       f"n={int(fit_row.trajectory_cells)}/15)")
            ax.errorbar(x,y,yerr=np.nan_to_num(sem.to_numpy()/mean.to_numpy()),
                fmt=MARKERS[material],color=COLORS[material],capsize=2,label=label)
            if len(x)>=2:
                fit=linregress(x,y); order=np.argsort(x)
                ax.plot(x[order],(fit.intercept+fit.slope*x)[order],
                    color=COLORS[material],linestyle=LINESTYLES[material])
            plotted=True
        ax.set(xlabel=r"1000/$T$ (K$^{-1}$)",ylabel=r"ln $k$",
               title=channel["short_name"])
        if plotted:
            ax.legend(loc="best",fontsize=7)
    panel_labels(axes); fig.tight_layout(pad=.8)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"h2hpz_pathway_arrhenius.pdf")
    fig.savefig(output/"h2hpz_pathway_arrhenius.png",dpi=dpi)
    plt.close(fig)


def jacs_style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family":"sans-serif",
        "font.sans-serif":["Arial","Helvetica","Liberation Sans","DejaVu Sans"],
        "font.size":8,"axes.labelsize":8,"axes.titlesize":8,
        "legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
        "axes.linewidth":0.75,"axes.spines.top":False,"axes.spines.right":False,
        "xtick.direction":"in","ytick.direction":"in","xtick.top":False,
        "ytick.right":False,"xtick.major.width":0.75,"ytick.major.width":0.75,
        "xtick.minor.width":0.5,"ytick.minor.width":0.5,
        "xtick.major.size":3.0,"ytick.major.size":3.0,
        "xtick.minor.size":1.5,"ytick.minor.size":1.5,
        "xtick.minor.visible":True,"ytick.minor.visible":True,
        "lines.linewidth":1.0,"lines.markersize":3.5,"patch.linewidth":0.5,
        "legend.frameon":False,"legend.handlelength":1.5,
        "legend.handletextpad":0.4,"legend.borderaxespad":0.3,
        "legend.labelspacing":0.3,"pdf.fonttype":42,"ps.fonttype":42,
        "savefig.bbox":None,"savefig.pad_inches":0.02})


def panel_labels(axes):
    for label,ax in zip("abcd",np.ravel(axes)):
        ax.text(-0.18,1.05,f"({label})",transform=ax.transAxes,
                fontweight="bold",fontsize=9,va="bottom")


def plot_kinetics(survival,rates,sensitivity,output,dpi):
    import matplotlib.pyplot as plt
    jacs_style(); fig,axes=plt.subplots(2,2,figsize=(6.75,5.0))
    low_t=int(survival.temperature_K.min())
    for material in MATERIALS:
        group=survival[(survival.material==material)&(survival.temperature_K==low_t)]
        mean=group.groupby("time_ps")["parent_fraction"].mean()
        std=group.groupby("time_ps")["parent_fraction"].std().fillna(0)
        x=mean.index.to_numpy()
        axes[0,0].plot(x,mean,color=COLORS[material],
                         linestyle=LINESTYLES[material],label=material)
        axes[0,0].fill_between(x,mean-std,mean+std,color=COLORS[material],alpha=.13,linewidth=0)
    axes[0,0].set(xlabel="Time (ps)",ylabel="Intact A-site fraction",
                  xlim=(0,45),ylim=(0,1.02),
                  title=f"Persistent first exit at {low_t} K")
    axes[0,0].legend(frameon=False,ncol=2)

    for material in MATERIALS:
        group=rates[rates.material==material]
        mean=group.groupby("temperature_K")["rate_s^-1"].mean().sort_index()
        sem=group.groupby("temperature_K")["rate_s^-1"].sem().reindex(mean.index)
        x=1000/mean.index.to_numpy(float); y=np.log(mean.to_numpy(float))
        axes[0,1].errorbar(x,y,yerr=sem.to_numpy()/mean.to_numpy(),
                           fmt=MARKERS[material],color=COLORS[material],capsize=2)
        fit=linregress(x,y); order=np.argsort(x)
        axes[0,1].plot(x[order],(fit.intercept+fit.slope*x)[order],
                       color=COLORS[material],linestyle=LINESTYLES[material],
                       label=material)
    axes[0,1].set(xlabel=r"1000/$T$ (K$^{-1}$)",
                  ylabel=r"ln($k$/s$^{-1}$)",title="Apparent Arrhenius relation")
    axes[0,1].legend(frameon=False,ncol=2)

    pivot=rates.pivot_table(index=["temperature_K","seed"],
                            columns="material",values="rate_ps^-1")
    for numerator,marker in [("PAP-H2","o"),("PAP-H4","s"),("PAP-2","^")]:
        ratio=pivot[numerator]/pivot["DAP-2"]
        axes[1,0].scatter(ratio.index.get_level_values("temperature_K"),ratio,
                          color=COLORS[numerator],marker=marker,
                          label=f"{numerator}/DAP-2")
    axes[1,0].axhline(1,color="#777777",linestyle="--",linewidth=.8)
    axes[1,0].set(xlabel="Temperature (K)",ylabel="Paired-seed rate ratio",
                  title="Topology-dependent initiation clock")
    axes[1,0].legend(frameon=False)

    for material in MATERIALS:
        group=sensitivity[sensitivity.material==material].sort_values("persistence_fs")
        axes[1,1].plot(group.persistence_fs,group.activation_energy_kJ_mol,
                       marker=MARKERS[material],linestyle=LINESTYLES[material],
                       color=COLORS[material],label=material)
    axes[1,1].axvline(500,color="#777777",linestyle="--",linewidth=.8)
    axes[1,1].set(xlabel="Persistence window (fs)",
        ylabel=r"Apparent $E_a$ (kJ mol$^{-1}$)",xscale="log",
        title="Persistence-window sensitivity")
    panel_labels(axes); fig.tight_layout(pad=.7)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"persistent_initiation_kinetics.pdf")
    fig.savefig(output/"persistent_initiation_kinetics.png",dpi=dpi)
    plt.close(fig)


def plot_landscape(entropy,branches,prop,output,dpi):
    import matplotlib.pyplot as plt
    jacs_style(); fig,axes=plt.subplots(2,2,figsize=(6.75,5.2))
    for material in MATERIALS:
        group=entropy[entropy.material==material].groupby("temperature_K")["effective_operations"].agg(["mean","sem"])
        axes[0,0].errorbar(group.index,group["mean"],yerr=group["sem"],
                           fmt=MARKERS[material],linestyle=LINESTYLES[material],
                           color=COLORS[material],capsize=2,label=material)
    axes[0,0].set(xlabel="Temperature (K)",ylabel=r"Effective operations, exp($H$)",
                  title="Initiation-pathway diversity")
    axes[0,0].legend(frameon=False,ncol=2)

    order=["H transfer / loss","Skeleton change","Coupled H + skeleton",
           "Adduct / inventory change","Other graph change"]
    family_colors=["#4C78A8","#F2CF5B","#E07B39","#B279A2","#9D9D9D"]
    summary=branches.groupby(["material","broad_family"])["fraction"].mean().unstack(fill_value=0).reindex(MATERIALS)
    bottom=np.zeros(len(summary))
    for family,color in zip(order,family_colors):
        values=summary[family].to_numpy() if family in summary else np.zeros(len(summary))
        axes[0,1].bar(np.arange(len(summary)),values,bottom=bottom,color=color,
                      width=.72,label=family); bottom+=values
    axes[0,1].set_xticks(np.arange(len(summary)),summary.index,rotation=20,ha="right")
    axes[0,1].set(ylabel="Persistent-exit fraction",ylim=(0,1),title="Operation families")
    axes[0,1].legend(frameon=False,fontsize=7,loc="upper left",bbox_to_anchor=(1.0,1.02))

    site_order=["N","C_short_alpha","C_long_alpha","C_long_beta",
                "C-N_short_arc","C-N_long_arc","C-C_short_arc","C-C_long_arc"]
    site_names=["N-H","C-H short alpha","C-H long alpha","C-H long beta",
                "C-N short","C-N long","C-C short","C-C long"]
    x=np.arange(len(site_order))
    for offset,material in [(-.12,"PAP-H2"),(.12,"PAP-H4")]:
        group=prop[prop.material==material].groupby("site_label")["propensity"].agg(["mean","sem"]).reindex(site_order)
        axes[1,0].errorbar(x+offset,group["mean"],yerr=group["sem"],
                           fmt=MARKERS[material],color=COLORS[material],
                           capsize=2,label=material)
    axes[1,0].set_xticks(x,site_names,rotation=25,ha="right")
    axes[1,0].set(ylabel="Site-normalized propensity",title="Seven-ring local selectivity")
    axes[1,0].legend(frameon=False)

    paired=prop.pivot_table(index=["temperature_K","seed","site_label"],
                            columns="material",values="propensity").dropna()
    axes[1,1].scatter(paired["PAP-H2"],paired["PAP-H4"],s=12,
                      facecolor="#666666",edgecolor="none")
    limit=float(max(paired["PAP-H2"].max(),paired["PAP-H4"].max())*1.06)
    axes[1,1].plot([0,limit],[0,limit],color="#777777",linestyle="--",linewidth=.8)
    r=float(np.corrcoef(paired["PAP-H2"],paired["PAP-H4"])[0,1])
    axes[1,1].text(.05,.92,f"$r$ = {r:.3f}",transform=axes[1,1].transAxes)
    axes[1,1].set(xlabel="PAP-H2 propensity",ylabel="PAP-H4 propensity",
                  xlim=(0,limit),ylim=(0,limit),
                  title="Conserved site ranking")
    panel_labels(axes); fig.tight_layout(rect=(0,0,0.86,1),pad=.7)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"persistent_initiation_landscape.pdf")
    fig.savefig(output/"persistent_initiation_landscape.png",dpi=dpi)
    plt.close(fig)

def write_csv(data,path):
    target=Path(path); target.parent.mkdir(parents=True,exist_ok=True); data.to_csv(target,index=False)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--analysis",choices=["persistent","species"],default="persistent")
    p.add_argument("--input",default="results/species_counts.csv")
    p.add_argument("--runs-root",default="runtime/heating/zero-shot"); p.add_argument("--config",default="configs/postprocess.yaml")
    p.add_argument("--dump-name",default="dump_nvt_freq-100.lammpstrj")
    p.add_argument("--sidecar-suffix",default="")
    p.add_argument("--materials",default=""); p.add_argument("--temperatures",default=""); p.add_argument("--seeds",default="")
    p.add_argument("--workers",type=int,default=6); p.add_argument("--persistence-frames",type=int,default=25)
    p.add_argument("--sensitivity-frames",default="1,2,3,5,10,25,50")
    p.add_argument("--frame-count",type=int,default=5001); p.add_argument("--reacnet-frame-fs",type=float,default=20)
    p.add_argument("--cutoff-mult",type=float,default=1.2)
    p.add_argument("--lower-fraction",type=float,default=.15); p.add_argument("--upper-fraction",type=float,default=.90)
    p.add_argument("--minimum-points",type=int,default=5); p.add_argument("--minimum-temperatures",type=int,default=4)
    p.add_argument("--bootstrap-samples",type=int,default=2000); p.add_argument("--random-seed",type=int,default=260831)
    p.add_argument("--raw-exits-output",default="results/persistent_parent_exits_all_windows.csv")
    p.add_argument("--ledger-output",default="results/persistent_parent_exits.csv")
    p.add_argument("--checks-output",default="results/persistent_parent_checks.csv")
    p.add_argument("--rates-output",default="results/persistent_parent_rates.csv")
    p.add_argument("--survival-output",default="results/persistent_parent_survival.csv")
    p.add_argument("--arrhenius-output",default="results/persistent_parent_arrhenius.csv")
    p.add_argument("--operation-output",default="results/persistent_parent_operations.csv")
    p.add_argument("--entropy-output",default="results/persistent_parent_operation_entropy.csv")
    p.add_argument("--branch-output",default="results/persistent_parent_branching.csv")
    p.add_argument("--site-output",default="results/persistent_parent_site_propensity.csv")
    p.add_argument("--sensitivity-output",default="results/persistent_parent_sensitivity.csv")
    p.add_argument("--comparison-output",default="results/persistent_parent_window_comparison.csv")
    p.add_argument("--reference-ledger")
    p.add_argument("--interval-comparison-output",default="results/persistent_parent_interval_comparison.csv")
    p.add_argument("--reaction-output",default="results/exact_parent_reactions.csv")
    p.add_argument("--h2hpz-rates-output",default="results/h2hpz_primary_pathway_rates.csv")
    p.add_argument("--h2hpz-arrhenius-output",default="results/h2hpz_primary_pathway_arrhenius.csv")
    p.add_argument("--h2hpz-branching-output",default="results/h2hpz_primary_pathway_branching.csv")
    p.add_argument("--h2hpz-primary-output",default="results/h2hpz_primary_species.csv")
    p.add_argument("--h2hpz-direct-output",default="results/h2hpz_direct_perchlorate_transfers.csv")
    p.add_argument("--h2hpz-direct-summary-output",default="results/h2hpz_direct_perchlorate_summary.csv")
    p.add_argument("--h2hpz-species-output",default="results/h2hpz_observed_species.csv")
    p.add_argument("--figures-dir",default="figures")
    p.add_argument("--dpi",type=int,default=600)
    p.add_argument("--minimum-occurrence",type=int,default=11)
    p.add_argument("--timestep-fs",type=float,default=.1)
    p.add_argument("--postprocess-only",action="store_true")
    p.add_argument("--no-exact-reactions",action="store_true")
    p.add_argument("--no-h2hpz-analysis",action="store_true")
    p.add_argument("--no-plot",action="store_true")
    return p.parse_args()


def legacy_species(args):
    species=pd.read_csv(args.input); parent=species[species["role"]=="parent_A"]; rows=[]
    for (m,t,s),group in parent.groupby(["material","temperature_K","seed"]):
        result=fit_seed(group,args.lower_fraction,args.upper_fraction,args.minimum_points)
        if result: rows.append({"material":m,"temperature_K":t,"seed":s,**result})
    rates=pd.DataFrame(rows); write_csv(rates,args.rates_output)
    write_csv(arrhenius_table(rates,args.bootstrap_samples,args.random_seed,args.minimum_temperatures),args.arrhenius_output)


def persistent_main(args):
    config=load_yaml(args.config)
    trajectories=discover_trajectories(args.runs_root,args.dump_name,csv_values(args.materials),
                                       csv_values(args.temperatures,int),csv_values(args.seeds,int))
    if not trajectories: raise ValueError("No trajectories selected")
    thresholds=sorted(csv_values(args.sensitivity_frames,int) or {args.persistence_frames})
    if args.persistence_frames not in thresholds: thresholds=sorted(thresholds+[args.persistence_frames])
    if args.postprocess_only:
        raw=pd.read_csv(args.raw_exits_output)
    else:
        payloads=[{"material":t.material,"temperature":t.temperature,"seed":t.seed,"dump":str(t.dump),
                   "formula":config["materials"][t.material]["parent_formula"],"cutoff_mult":args.cutoff_mult,
                   "thresholds":thresholds,"frame_count":args.frame_count,"frame_fs":args.reacnet_frame_fs,
                   "sidecar_suffix":args.sidecar_suffix}
                  for t in trajectories]
        rows=[]; checks=[]
        if args.workers==1:
            iterator=(analyze_trajectory(x) for x in payloads)
            for result,check in iterator:
                rows.extend(result); checks.append(check); print("completed",check,flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures=[pool.submit(analyze_trajectory,x) for x in payloads]
                for future in as_completed(futures):
                    result,check=future.result(); rows.extend(result); checks.append(check); print("completed",check,flush=True)
        raw=pd.DataFrame(rows).sort_values(["material","temperature_K","seed","site","persistence_frames"])
        write_csv(raw,args.raw_exits_output); write_csv(pd.DataFrame(checks),args.checks_output)
    selected=classify_selected(raw[raw["persistence_frames"]==args.persistence_frames].copy(),config)
    if args.reference_ledger:
        interval=compare_sampling_ledgers(selected,args.reference_ledger,args.reacnet_frame_fs)
        write_csv(interval,args.interval_comparison_output)
    write_csv(selected,args.ledger_output)
    rates,survival=survival_rates(selected,args.frame_count,args.reacnet_frame_fs,args.lower_fraction,args.upper_fraction,args.minimum_points)
    arr=arrhenius_table(rates,args.bootstrap_samples,args.random_seed,args.minimum_temperatures)
    operations,entropy,branch=operation_tables(selected); prop=site_propensity(selected)
    sensitivity,comparison=sensitivity_tables(raw,args)
    for data,path in [(rates,args.rates_output),(survival,args.survival_output),(arr,args.arrhenius_output),
                      (operations,args.operation_output),(entropy,args.entropy_output),
                      (branch,args.branch_output),(prop,args.site_output),
                      (sensitivity,args.sensitivity_output),(comparison,args.comparison_output)]:
        write_csv(data,path)
    h2hpz_rates=h2hpz_arrhenius=h2hpz_primary=direct_summary=pd.DataFrame()
    if not args.no_exact_reactions:
        exact=exact_parent_reactions(trajectories,config,selected,args)
        write_csv(exact,args.reaction_output)
        if not args.no_h2hpz_analysis:
            h2hpz_rates,h2hpz_arrhenius,h2hpz_branching,h2hpz_primary=(
                standard_h2hpz_tables(exact,args))
            direct,direct_summary=direct_perchlorate_transfers(
                trajectories,config,selected,args)
            observed=observed_h2hpz_species(
                trajectories,config,selected,h2hpz_primary,args)
            for data,path in [
                (h2hpz_rates,args.h2hpz_rates_output),
                (h2hpz_arrhenius,args.h2hpz_arrhenius_output),
                (h2hpz_branching,args.h2hpz_branching_output),
                (h2hpz_primary,args.h2hpz_primary_output),
                (direct,args.h2hpz_direct_output),
                (direct_summary,args.h2hpz_direct_summary_output),
                (observed,args.h2hpz_species_output)]:
                write_csv(data,path)
    if not args.no_plot:
        root=Path(args.figures_dir)
        plot_kinetics(survival,rates,sensitivity,root/"persistent_initiation_kinetics",args.dpi)
        plot_landscape(entropy,branch,prop,root/"persistent_initiation_landscape",args.dpi)
        if not args.no_h2hpz_analysis and not h2hpz_rates.empty:
            plot_h2hpz_reaction_map(h2hpz_primary,direct_summary,
                root/"h2hpz_reaction_map",args.dpi)
            plot_h2hpz_arrhenius(h2hpz_rates,h2hpz_arrhenius,
                root/"h2hpz_pathway_arrhenius",args.dpi)
    print(f"persistent ledger rows: {len(selected)}")
    print(arr.to_string(index=False))


def main():
    args=parse_args()
    legacy_species(args) if args.analysis=="species" else persistent_main(args)


if __name__=="__main__":
    main()
