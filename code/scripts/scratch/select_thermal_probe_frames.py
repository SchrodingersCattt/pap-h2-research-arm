#!/usr/bin/env python3
"""Pick thermal frames for the DFT comparison and write them as one band file.

Selection is deliberately balanced: six frames with no proton on a perchlorate
(the reference group) and nine frames that carry the motif, interleaved by time so
the two groups sample the same trajectory and the same temperature.
"""
import csv, json, pathlib
import numpy as np
from ase.io import read, write

base = pathlib.Path("data/heating/ft_iter7/reacnet-si01-10fs")
probe = base / "hot_probe"
rows = [json.loads(line) for line in (probe / "hot_probe_frames.jsonl").read_text().splitlines()]
all_frames = read(str(probe / "hot_probe_all.extxyz"), index=":")   # every 10th frame

prot = [r for r in rows if r["n_protic_O"] > 0]
plain = [r for r in rows if r["n_protic_O"] == 0]

def spread(items, count):
    idx = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]

reference = spread(plain[: len(plain) // 2], 6)          # first half: mostly unreacted
carriers = spread(prot, 9)
selection = reference + carriers

out = base / "cp2k-thermal-probe"
out.mkdir(exist_ok=True)
frames = [all_frames[r["frame"] // 10] for r in selection]
write(str(out / "thermal_probe.extxyz"), frames)

with (base / "plots/thermal_probe_selection.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.writer(h)
    w.writerow(["image", "source_frame", "t_ps", "group", "n_protic_O", "h_o_min_A", "n_h_min_A", "dp_potential_energy_eV"])
    for image, r in enumerate(selection):
        w.writerow([image, r["frame"], round(r["t_ps"], 3), "protic" if r["n_protic_O"] else "reference",
                    r["n_protic_O"], round(r["h_o_min_A"], 4), round(r["n_h_min_A"], 4),
                    round(r["potential_energy_eV"], 6)])

e0 = selection[0]["potential_energy_eV"]
print(f"selected {len(selection)} frames: {len(reference)} reference + {len(carriers)} protic")
print("image  t_ps  group      H-O    N-H    dE_DP(eV)")
for image, r in enumerate(selection):
    print(f"{image:>5} {r['t_ps']:>5.2f} {('protic' if r['n_protic_O'] else 'reference'):<10} "
          f"{r['h_o_min_A']:.3f} {r['n_h_min_A']:.3f}  {r['potential_energy_eV'] - e0:+.3f}")
print("wrote", out / "thermal_probe.extxyz")
