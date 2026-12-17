#!/usr/bin/env python3
"""Short NVT run in the 296-atom cell to sample thermally populated protic states.

The NEB samples a 0 K reference path. This samples what the dynamics actually
visits at 1666 K in the same cell, so the DFT comparison can be repeated on
thermally relevant geometries instead of on a minimum-energy path.
"""
import json, pathlib, time
import numpy as np
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase import units
from deepmd.calculator import DP

T = 1666.0
DT_FS = 1.0
N_STEPS = 30000
SAMPLE_EVERY = 10
SEED = 20261119

base = pathlib.Path("data/heating/ft_iter7/reacnet-si01-10fs")
source = base / "reaction_paths_cell/relaxation_tight/N-H-transfer-to-perchlorate.reactant.relaxed.extxyz"
out_dir = base / "hot_probe"
out_dir.mkdir(parents=True, exist_ok=True)

atoms = read(str(source))
atoms.calc = DP(model="runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/frozen_iter7_0.pt2")
MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(SEED))
Stationary(atoms)

cell = np.asarray(atoms.get_cell(), dtype=float)
symbols = np.array(atoms.get_chemical_symbols())
iN = [i for i, s in enumerate(symbols) if s == "N"]
iO = [i for i, s in enumerate(symbols) if s == "O"]
iH = [i for i, s in enumerate(symbols) if s == "H"]
iCl = [i for i, s in enumerate(symbols) if s == "Cl"]

def mic(v):
    return v - np.round(v @ np.linalg.inv(cell)) @ cell

trace = []
def record():
    # The calculator is dropped by copy(), so take the energy from the live object
    # and never from a stored frame.
    p = np.asarray(atoms.get_positions(), dtype=float)
    d_cl = np.linalg.norm(mic(p[iO, None, :] - p[None, iCl, :]), axis=-1)
    oxo = np.array(iO)[d_cl.min(axis=1) < 1.60]
    closest = 9.9; protic = 0
    if oxo.size:
        d_oh = np.linalg.norm(mic(p[oxo, None, :] - p[None, iH, :]), axis=-1)
        protic = int((d_oh < 1.20).sum())
        closest = float(d_oh.min())
    d_nh = np.linalg.norm(mic(p[iN, None, :] - p[None, iH, :]), axis=-1)
    trace.append({
        "frame": len(trace),
        "t_ps": len(trace) * SAMPLE_EVERY * DT_FS / 1000.0,
        "n_h_min_A": float(d_nh.min()),
        "h_o_min_A": closest,
        "n_protic_O": protic,
        "potential_energy_eV": float(atoms.get_potential_energy()),
        "temperature_K": float(atoms.get_kinetic_energy() / (1.5 * len(atoms) * units.kB)),
    })
    snapshots.append(atoms.copy())

snapshots = []
dyn = Langevin(atoms, timestep=DT_FS * units.fs, temperature_K=T, friction=0.01 / units.fs,
               rng=np.random.default_rng(SEED + 1))
dyn.attach(record, interval=SAMPLE_EVERY)
t0 = time.time()
dyn.run(N_STEPS)
print(f"MD done in {time.time()-t0:.0f} s, {len(trace)} frames, mean T={np.mean([r['temperature_K'] for r in trace]):.0f} K", flush=True)

with (out_dir / "hot_probe_frames.jsonl").open("w", encoding="utf-8") as h:
    for r in trace:
        h.write(json.dumps(r) + "\n")

protic = [r for r in trace if r["n_protic_O"] > 0]
print(f"frames with a proton on perchlorate: {len(protic)} / {len(trace)}")
for r in protic[:25]:
    print("  ", r["frame"], round(r["t_ps"],2), "ps  H-O", round(r["h_o_min_A"],3),
          " N-H", round(r["n_h_min_A"],3), " n_protic", r["n_protic_O"])
if protic:
    write(str(out_dir / "hot_probe_protic.extxyz"), [snapshots[r["frame"]] for r in protic])
    print("wrote", out_dir / "hot_probe_protic.extxyz")
write(str(out_dir / "hot_probe_all.extxyz"), snapshots[::10])
print("wrote", out_dir / "hot_probe_all.extxyz (every 10th frame)")
