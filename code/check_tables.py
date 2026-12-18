"""Check published SI cells against the released source tables. Run from code/."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, "scripts")
from _lib.channel_fit_range import calculate

root = Path("data/heating/ft_iter7/reacnet-si01-10fs")
plots = root / "plots"
tables = root / "tables"


def rows(number):
    lines = Path(f"tables/S{number}.md").read_text(encoding="utf8").splitlines()
    return [[cell.strip() for cell in line.split("|")[1:-1]] for line in lines[2:]]


def check(actual, expected):
    if actual != expected:
        raise ValueError(f"{actual} differs from {expected}")


sys.path.insert(0, "../scripts")
from reproduce import branch_shares

events = pd.read_csv("data/exit_operations.csv", keep_default_na=False)
for material, temp, *cells in rows(5):
    subset = events[(events.material == material) & (events.temperature_K == int(temp))]
    if subset.duplicated(["seed", "site"]).any() or len(subset) != 576:
        raise ValueError((material, temp))
    shares = pd.DataFrame([branch_shares(material, list(g.operation)) for _,g in subset.groupby("seed")]) * 100
    check([f"{shares[c].mean():.1f} ± {shares[c].sem():.1f}" for c in shares], [v for v in cells if v != "–"])

sweep = pd.read_csv("data/cshm_sweep.csv")
for material, shell, thresholds, collapsed, maximum in rows(11):
    subset = sweep[(sweep.material == material) & (sweep.shell == ("A-X12" if "AX" in shell else "B-X6"))]
    means = subset.groupby(["persistence_fs","quantile"]).fraction_collapsed.mean() * 100
    check(" / ".join(f"{v:.1f}" for v in means.loc[500]), collapsed)
    check(f"{means.max():.1f}", maximum)
    check(" / ".join(f"{v:.2f}" for v in subset.groupby("quantile").threshold_excess_cshm.mean()), thresholds)

window = pd.read_csv(tables / "si_ea_window_sensitivity.csv")
for width, material, *cells in rows(7):
    frame = window[(window.window_fs == int(width)) & (window.material == material)]
    for method, cell in zip(["graph_count_lifetime_filter", "persistent_first_exit", "first_order_decay"], cells, strict=True):
        channel = "PX-TOTAL" if method == "first_order_decay" else "PX-NH"
        record, = frame[(frame.method == method) & (frame.channel_id == channel)].itertuples()
        check(f"{record.ea_kJ_mol:.1f} ± {record.ea_se_kJ_mol:.1f}", cell.replace("−", "-"))

dest = pd.read_csv(tables / "h_destination.csv")
for material, label, count, *cells in rows(8):
    frame = dest[(dest.temperature_K == "all") & (dest.material == material) & (dest.transferred_h == int(count))]
    for species, cell in zip(["HClO4 (intact ClO4)", "ClOx", "water/OH", "own site", "other organic", "H/H2"], cells, strict=True):
        records = frame[frame.destination == species].sort_values("time_after_exit_fs")
        check(" → ".join(f"{100*r.h_atoms/int(count):.1f}" for r in records.itertuples()), cell)

timing = pd.read_csv(tables / "si_event_ordering_temperature.csv")
for r, row in zip(timing.itertuples(), rows(9), strict=True):
    check([str(r.temperature_K), r.material.replace("all", "All"),
           f"{r.chemistry_first_pct:.1f} ± {r.chemistry_first_se_pct:.1f}",
           f"{r.lag_median_ps:.2f}", f"{r.t_chem_median_ps:.2f}", f"{r.t_support_median_ps:.2f}",
           " / ".join(f"{x:.1f}" for x in r[-3:])], row)

grid = pd.read_csv(tables / "si_event_ordering_window_grid.csv")
for r, row in zip(grid.itertuples(index=False), rows(10), strict=True):
    check([str(v) for v in r[1:]], row)

fits = calculate(pd.read_csv(plots / "persistent_channel_arrhenius.csv"))
differences = {}
for material, label, *cells in rows(12):
    channel = "PX-" + label.replace("–", "")
    frame = fits[(fits.material == material) & (fits.channel_id == channel)]
    source = pd.read_csv(plots / "channel_fit_range_sensitivity.csv")
    source = source[(source.material == material) & (source.channel_id == channel)]
    for a, b in zip(frame.itertuples(), source.itertuples(), strict=True):
        check(a.fit_window_K, b.fit_window_K)
        if abs(a.ea_kJ_mol - b.ea_kJ_mol) > 0.00001:
            raise ValueError((a,b))
    check(f"{frame.r2.iloc[0]:.4f}", cells[-1])
    for r, cell in zip(frame.itertuples(), cells[:3], strict=True):
        if f"{r.ea_kJ_mol:.1f}" != cell:
            print("S12 difference", material, label, r.fit_window_K, r.ea_kJ_mol, "SI", cell)
            differences[(material,label,r.fit_window_K)] = (f"{r.ea_kJ_mol:.1f}", cell)
check(differences, {
    ("PAP-2","C–H","1818-2500"): ("92.0","92.1"),
    ("PAP-2","C–N","1818-2500"): ("144.3","144.4"),
    ("PAP-H2","N–H","1666-2222"): ("85.3","85.4"),
    ("PAP-H2","C–H","1818-2500"): ("108.7","108.8"),
})

final = pd.read_csv(plots / "product_species_final_all_temperatures.csv")
order = "H2O CO2 HCl HNCO NH3 HCN N2 CO NO HClO4 ClO2 NH4 NCO".split()
for material, temp, *cells in rows(14):
    frame = final[(final.material == material) & (final.temperature_K == int(temp))]
    means = frame.set_index("species").filter(regex="^seed_").mean(axis=1)
    check([f"{means[name]:.1f}" for name in order], cells)
print("Verified S5, S7–S11 and S14 at published precision. S12 fits checked against source CSV.")
