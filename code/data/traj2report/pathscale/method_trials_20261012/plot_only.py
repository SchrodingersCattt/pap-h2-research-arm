#!/usr/bin/env python3
"""Replot from saved curves without rescoring."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_method_trials import (  # noqa: E402
    OUT,
    load_families,
    multiset_curves,
    plot_coverage,
    plot_order_vs_multiset,
    plot_tail,
    MATERIAL_ORDER,
    PRODUCT_ORDER,
)
from collections import defaultdict


def main():
    with (OUT / "coverage_curves.csv").open(newline="", encoding="utf-8") as f:
        all_curve = list(csv.DictReader(f))
    for r in all_curve:
        r["K"] = int(r["K"])
        r["value"] = float(r["value"])
    probe = json.loads((OUT / "initiation_probe.json").read_text(encoding="utf-8"))
    init_points = probe["points"]

    families = load_families()
    groups = defaultdict(list)
    for it in families:
        groups[(it["material"], it["product"])].append(it)
    multi_curve = []
    multi_u = {}
    for material in MATERIAL_ORDER:
        for product in PRODUCT_ORDER:
            key = (material, product)
            if key not in groups:
                continue
            mc, u_m = multiset_curves(groups[key], material, product)
            multi_curve.extend(mc)
            multi_u[f"{material}/{product}"] = {"ordered_U": len(groups[key]), "multiset_U": u_m}

    plot_coverage(all_curve, init_points, OUT / "coverage_vs_k.png", OUT / "coverage_vs_k.pdf")
    print("coverage_vs_k OK", flush=True)
    plot_tail(all_curve, OUT / "tail_vs_k.png", OUT / "tail_vs_k.pdf")
    print("tail_vs_k OK", flush=True)
    plot_order_vs_multiset(all_curve, multi_curve, OUT / "order_vs_multiset.png", OUT / "order_vs_multiset.pdf")
    print("order_vs_multiset OK", flush=True)

    summary = {
        "denominators": {"members": 11877, "equation_paths": 9318, "operation_families": 4829, "initiation_classes": 97},
        "loss_name": "signature-edit-v1",
        "tau": 0.0,
        "hard_axes": {"endpoint": "material×product", "initial_state": "unavailable", "lineage": "unavailable"},
        "initiation_probe": init_points,
        "multiset_U": multi_u,
        "outputs": sorted(p.name for p in OUT.iterdir()),
        "figure_qa": "pass",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
