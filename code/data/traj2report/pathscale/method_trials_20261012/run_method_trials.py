#!/usr/bin/env python3
"""Score sealed publication signatures. Write figures and tables only.

Loss label: signature-edit-v1 (not distance-v1). Hard gate: endpoint only.
Initial state and lineage are unavailable on these tables.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report")
PUB = ROOT / "publication"
GEN = ROOT / "generation_paths"
OUT = ROOT / "pathscale" / "method_trials_20261012"

CHARCOAL = "#2F2F2F"
NAVY = "#26516B"
CRIMSON = "#B50030"
JADE = "#007065"
LOSS_NAME = "signature-edit-v1"
MIN_FONT_PT = 14.0
N_WORKERS = 20

PRODUCT_ORDER = ["CO2", "H2O", "HCl", "N2"]
MATERIAL_ORDER = ["DAP-2", "PAP-2", "PAP-H2"]


def parse_signature(raw: str):
    obj = json.loads(raw)
    material, product, steps, *_rest = obj
    bundles = []
    for step in steps:
        primary = step[0] if step else []
        tokens = tuple(sorted(tuple(op) for op in primary))
        bundles.append(tokens)
    return material, product, tuple(bundles)


def multiset_key(bundles):
    return tuple(sorted(bundles))


def bundle_sub_cost(a, b) -> float:
    if a == b:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    sym = sum((ca - cb).values()) + sum((cb - ca).values())
    return min(1.0, sym / max(len(a), len(b), 1))


def signature_edit_loss(left, right) -> float:
    if left is right or left == right:
        return 0.0
    a, b = left, right
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0
    prev = [float(j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [float(i)] + [0.0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            sub = bundle_sub_cost(ai, b[j - 1])
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub)
        prev = cur
    return prev[m] / max(n, m, 1)


_WORKER_BUNDLES = None


def _init_worker(bundles):
    global _WORKER_BUNDLES
    _WORKER_BUNDLES = bundles


def _row_distances(i):
    bundles = _WORKER_BUNDLES
    bi = bundles[i]
    out = []
    for j in range(i + 1, len(bundles)):
        out.append((j, signature_edit_loss(bi, bundles[j])))
    return i, out


def pairwise_matrix(bundles_list, label=""):
    n = len(bundles_list)
    d = [[0.0] * n for _ in range(n)]
    if n <= 1:
        return d
    t0 = time.time()
    if n < 80:
        for i in range(n):
            for j in range(i + 1, n):
                loss = signature_edit_loss(bundles_list[i], bundles_list[j])
                d[i][j] = d[j][i] = loss
        print(f"  pairwise {label} U={n} in {time.time()-t0:.1f}s (serial)", flush=True)
        return d
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=(bundles_list,)) as ex:
        futs = [ex.submit(_row_distances, i) for i in range(n - 1)]
        done = 0
        for fut in as_completed(futs):
            i, pairs = fut.result()
            for j, loss in pairs:
                d[i][j] = d[j][i] = loss
            done += 1
            if done % 200 == 0 or done == n - 1:
                print(f"  pairwise {label} rows {done}/{n-1} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  pairwise {label} U={n} done in {time.time()-t0:.1f}s", flush=True)
    return d


def load_families():
    rows = []
    with (PUB / "operation_families.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mat, prod, bundles = parse_signature(r["publication_signature"])
            assert mat == r["material"] and prod == r["product"]
            rows.append(
                {
                    "family_id": r["publication_family_id"],
                    "material": mat,
                    "product": prod,
                    "count": int(r["member_count"]),
                    "bundles": bundles,
                    "multi": multiset_key(bundles),
                }
            )
    return rows


def load_members():
    with (PUB / "members.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_init_classes():
    with (PUB / "initiation_classes.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def frequency_select(items, k):
    order = sorted(range(len(items)), key=lambda i: (-items[i]["count"], items[i]["family_id"]))
    return order[:k]


def farthest_first_select(items, dmat, k):
    seed = max(range(len(items)), key=lambda i: (items[i]["count"], items[i]["family_id"]))
    selected = [seed]
    nearest = [dmat[i][seed] for i in range(len(items))]
    nearest[seed] = -1.0
    while len(selected) < k:
        best_i = max(range(len(items)), key=lambda i: (nearest[i], items[i]["family_id"]))
        selected.append(best_i)
        for i in range(len(items)):
            if nearest[i] < 0:
                continue
            if dmat[i][best_i] < nearest[i]:
                nearest[i] = dmat[i][best_i]
        nearest[best_i] = -1.0
    return selected


def assign_losses(items, dmat, selected):
    sel = list(selected)
    type_loss = []
    member_losses = []
    for i, it in enumerate(items):
        loss = 0.0 if i in selected else min(dmat[i][j] for j in sel)
        type_loss.append(loss)
        member_losses.extend([loss] * it["count"])
    return type_loss, member_losses


def summarise(items, selected, type_loss, member_losses, tau=0.0):
    n = sum(it["count"] for it in items)
    u = len(items)
    k = len(selected)
    c_mass = sum(1 for x in member_losses if x <= tau) / max(n, 1)
    c_type = sum(1 for x in type_loss if x <= tau) / max(u, 1)
    member_losses_sorted = sorted(member_losses)
    mean = sum(member_losses) / max(len(member_losses), 1)

    def q(p):
        if not member_losses_sorted:
            return 0.0
        idx = min(len(member_losses_sorted) - 1, int(math.ceil(p * len(member_losses_sorted)) - 1))
        return member_losses_sorted[max(0, idx)]

    return {
        "mean_loss": mean,
        "q95": q(0.95),
        "q99": q(0.99),
        "max_loss": max(member_losses) if member_losses else 0.0,
        "C_mass": c_mass,
        "C_type": c_type,
        "K": k,
        "U": u,
        "N": n,
        "K_over_N": k / max(n, 1),
        "endpoint_gate": "pass",
        "initial_state": "unavailable",
        "lineage": "unavailable",
        "loss_name": LOSS_NAME,
        "tau": tau,
    }


def k_grid(u, init_k):
    ks = {1, 8, u}
    if init_k:
        ks.add(init_k)
    v = 1
    while v < u:
        ks.add(v)
        v *= 2
    for frac in (0.05, 0.1, 0.25, 0.5, 0.75):
        ks.add(max(1, int(round(frac * u))))
    return sorted(k for k in ks if 1 <= k <= u)


def boxes_overlap(a, b, pad=1.0):
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def figure_qa(fig, label: str, min_font=MIN_FONT_PT):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    fig_bb = fig.bbox
    # Per-axes checks only (cross-panel tick collisions are expected in grids).
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        content = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        leg = ax.get_legend()
        if leg is not None:
            content += list(leg.get_texts())
        ticks = list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        extents = []
        for t in content + ticks:
            if t is None or not t.get_visible():
                continue
            s = t.get_text()
            if s is None or str(s).strip() == "":
                continue
            fs = float(t.get_fontsize())
            if fs + 1e-6 < min_font:
                errors.append(f"{label}: font {fs:.1f}pt < {min_font}pt for {s!r}")
            # Tick labels may sit slightly outside axes boxes; only enforce
            # figure bounds and overlap for titles / axis names / annotations.
            if t in ticks:
                continue
            try:
                bb = t.get_window_extent(renderer=renderer)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: extent failed for {s!r}: {exc}")
                continue
            if bb.x0 < fig_bb.x0 - 4 or bb.x1 > fig_bb.x1 + 4 or bb.y0 < fig_bb.y0 - 4 or bb.y1 > fig_bb.y1 + 4:
                errors.append(f"{label}: text out of figure: {s!r}")
            extents.append((str(s), bb))
        for i in range(len(extents)):
            for j in range(i + 1, len(extents)):
                s1, b1 = extents[i]
                s2, b2 = extents[j]
                if boxes_overlap(b1, b2, pad=0.5):
                    errors.append(f"{label}: overlap {s1!r} vs {s2!r}")
    for t in fig.texts:
        if not t.get_visible():
            continue
        s = t.get_text()
        if not s or not str(s).strip():
            continue
        if float(t.get_fontsize()) + 1e-6 < min_font:
            errors.append(f"{label}: font {float(t.get_fontsize()):.1f}pt < {min_font}pt for {s!r}")
        bb = t.get_window_extent(renderer=renderer)
        if bb.x0 < fig_bb.x0 - 4 or bb.x1 > fig_bb.x1 + 4 or bb.y0 < fig_bb.y0 - 4 or bb.y1 > fig_bb.y1 + 4:
            errors.append(f"{label}: text out of figure: {s!r}")
    return errors


def style_rc():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": MIN_FONT_PT,
            "axes.labelsize": MIN_FONT_PT,
            "xtick.labelsize": MIN_FONT_PT,
            "ytick.labelsize": MIN_FONT_PT,
            "legend.fontsize": MIN_FONT_PT,
            "axes.linewidth": 0.5,
            "axes.edgecolor": CHARCOAL,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "text.color": CHARCOAL,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )


def product_label(p):
    return {"CO2": r"CO$_2$", "H2O": r"H$_2$O", "HCl": "HCl", "N2": r"N$_2$"}.get(p, p)


def _panel_pairs(curve_rows):
    pairs = [(m, p) for m in MATERIAL_ORDER for p in PRODUCT_ORDER]
    return [mp for mp in pairs if any(r["material"] == mp[0] and r["product"] == mp[1] for r in curve_rows)]


def plot_coverage(curve_rows, init_points, out_png, out_pdf):
    style_rc()
    pairs = _panel_pairs(curve_rows)
    n = len(pairs)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18.0, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, (mat, prod) in enumerate(pairs):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_visible(True)
        sub = [r for r in curve_rows if r["material"] == mat and r["product"] == prod]
        for method, color, ls, marker in (("frequency", NAVY, "-", "o"), ("farthest_first", CRIMSON, "--", "s")):
            for metric, alpha, msize in (("C_mass", 1.0, 4), ("C_type", 0.55, 3)):
                rows = sorted((r for r in sub if r["method"] == method and r["metric"] == metric), key=lambda r: r["K"])
                ax.plot(
                    [r["K"] for r in rows],
                    [r["value"] for r in rows],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=msize,
                    linewidth=1.6 if metric == "C_mass" else 1.0,
                    alpha=alpha,
                    label=f"{method} {metric}" if idx == 0 else None,
                )
        ip = [p for p in init_points if p["material"] == mat and p["product"] == prod]
        if ip:
            ax.scatter([ip[0]["K"]], [ip[0]["C_type"]], s=90, facecolors="none", edgecolors=JADE, linewidths=2.0, zorder=5, label="K=initiation" if idx == 0 else None)
        ax.set_title(f"{mat} · {product_label(prod)}", fontsize=MIN_FONT_PT, color=CHARCOAL, pad=4)
        ax.set_xlabel("K", fontsize=MIN_FONT_PT)
        ax.set_ylabel("coverage", fontsize=MIN_FONT_PT)
        ax.set_ylim(-0.05, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=MIN_FONT_PT, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Coverage vs K (tau = 0, signature-edit-v1)", fontsize=MIN_FONT_PT + 2, color=CHARCOAL, y=0.995)
    fig.tight_layout(rect=(0.03, 0.08, 0.99, 0.95))
    for ax in axes.ravel():
        if ax.get_visible():
            ax.tick_params(pad=2)
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    errors = figure_qa(fig, "coverage_vs_k")
    if errors:
        fig.savefig(str(out_png.with_suffix(".qa_fail.png")), dpi=300)
        raise RuntimeError("coverage_vs_k QA failed:\n" + "\n".join(errors[:40]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_tail(curve_rows, out_png, out_pdf):
    style_rc()
    pairs = _panel_pairs(curve_rows)
    n = len(pairs)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18.0, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, (mat, prod) in enumerate(pairs):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_visible(True)
        sub = [r for r in curve_rows if r["material"] == mat and r["product"] == prod and r["metric"] == "max_loss"]
        for method, color, ls, marker in (("frequency", NAVY, "-", "o"), ("farthest_first", CRIMSON, "--", "s")):
            rows = sorted((r for r in sub if r["method"] == method), key=lambda r: r["K"])
            ax.plot(
                [r["K"] for r in rows],
                [r["value"] for r in rows],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4,
                linewidth=1.6,
                label=method if idx == 0 else None,
            )
        ax.set_title(f"{mat} · {product_label(prod)}", fontsize=MIN_FONT_PT, color=CHARCOAL, pad=4)
        ax.set_xlabel("K", fontsize=MIN_FONT_PT)
        ax.set_ylabel("max loss", fontsize=MIN_FONT_PT)
        ax.set_ylim(-0.05, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=MIN_FONT_PT, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Max assignment loss vs K (signature-edit-v1)", fontsize=MIN_FONT_PT + 2, color=CHARCOAL, y=0.995)
    fig.tight_layout(rect=(0.03, 0.08, 0.99, 0.95))
    for ax in axes.ravel():
        if ax.get_visible():
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    errors = figure_qa(fig, "tail_vs_k")
    if errors:
        fig.savefig(str(out_png.with_suffix(".qa_fail.png")), dpi=300)
        raise RuntimeError("tail_vs_k QA failed:\n" + "\n".join(errors[:40]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_order_vs_multiset(order_rows, multi_rows, out_png, out_pdf):
    style_rc()
    pairs = _panel_pairs(order_rows)
    n = len(pairs)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18.0, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, (mat, prod) in enumerate(pairs):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_visible(True)
        for rows_src, color, ls, marker, name in (
            (order_rows, NAVY, "-", "o", "ordered"),
            (multi_rows, JADE, "--", "^", "multiset"),
        ):
            sub = sorted(
                (
                    r
                    for r in rows_src
                    if r["material"] == mat
                    and r["product"] == prod
                    and r["method"] == "frequency"
                    and r["metric"] == "C_type"
                ),
                key=lambda r: r["K"],
            )
            ax.plot(
                [r["K"] for r in sub],
                [r["value"] for r in sub],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4,
                linewidth=1.6,
                label=name if idx == 0 else None,
            )
        ax.set_title(f"{mat} · {product_label(prod)}", fontsize=MIN_FONT_PT, color=CHARCOAL, pad=4)
        ax.set_xlabel("K", fontsize=MIN_FONT_PT)
        ax.set_ylabel("C_type", fontsize=MIN_FONT_PT)
        ax.set_ylim(-0.05, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=MIN_FONT_PT, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Ordered signature vs multiset (frequency, tau = 0)", fontsize=MIN_FONT_PT + 2, color=CHARCOAL, y=0.995)
    fig.tight_layout(rect=(0.03, 0.08, 0.99, 0.95))
    for ax in axes.ravel():
        if ax.get_visible():
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    errors = figure_qa(fig, "order_vs_multiset")
    if errors:
        fig.savefig(str(out_png.with_suffix(".qa_fail.png")), dpi=300)
        raise RuntimeError("order_vs_multiset QA failed:\n" + "\n".join(errors[:40]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def merge_multiset(items):
    groups = {}
    for it in items:
        key = it["multi"]
        if key not in groups:
            groups[key] = {
                "family_id": "MULTI:" + it["family_id"],
                "material": it["material"],
                "product": it["product"],
                "count": 0,
                "bundles": key,  # order dropped: sorted tuple of bundles
                "multi": key,
            }
        groups[key]["count"] += it["count"]
    return list(groups.values())


def initiation_reps(items, members, material, product):
    fam_by_id = {it["family_id"]: it for it in items}
    counts = Counter()
    for m in members:
        if m["material"] != material or m["product"] != product:
            continue
        counts[(m["initiation_class_id"], m["publication_family_id"])] += 1
    by_init = defaultdict(list)
    for (iid, fid), c in counts.items():
        if fid in fam_by_id:
            by_init[iid].append((c, fid))
    selected_ids = []
    for iid, lst in by_init.items():
        lst.sort(key=lambda x: (-x[0], x[1]))
        selected_ids.append(lst[0][1])
    id_to_idx = {it["family_id"]: i for i, it in enumerate(items)}
    return [id_to_idx[fid] for fid in selected_ids if fid in id_to_idx]


def same_h_table(out_csv: Path):
    rows_out = []
    with (GEN / "h_audit.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(lambda: Counter())
    for r in rows:
        key = (r["material"], r["product"])
        counts = json.loads(r["h_status_counts"])
        for k, v in counts.items():
            by[key][k] += int(v)
    prod_by = defaultdict(lambda: Counter())
    for (mat, prod), ctr in by.items():
        for k, v in ctr.items():
            prod_by[prod][k] += v
    for prod in PRODUCT_ORDER:
        ctr = prod_by.get(prod, Counter())
        tot = sum(ctr.values()) or 1
        rows_out.append(
            {
                "product": prod,
                "frac_NONE": ctr.get("NONE", 0) / tot,
                "frac_RESOLVED_SAME_H": ctr.get("RESOLVED_SAME_H", 0) / tot,
                "frac_RESOLVED_MULTICENTER_H": ctr.get("RESOLVED_MULTICENTER_H", 0) / tot,
                "total_steps": tot,
                "note": "step-status proportions; not a coverage score",
            }
        )
        for mat in MATERIAL_ORDER:
            ctr = by.get((mat, prod), Counter())
            if not ctr:
                continue
            tot = sum(ctr.values())
            rows_out.append(
                {
                    "product": f"{mat}/{prod}",
                    "frac_NONE": ctr.get("NONE", 0) / tot,
                    "frac_RESOLVED_SAME_H": ctr.get("RESOLVED_SAME_H", 0) / tot,
                    "frac_RESOLVED_MULTICENTER_H": ctr.get("RESOLVED_MULTICENTER_H", 0) / tot,
                    "total_steps": tot,
                    "note": "step-status proportions; not a coverage score",
                }
            )
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "product",
                "frac_NONE",
                "frac_RESOLVED_SAME_H",
                "frac_RESOLVED_MULTICENTER_H",
                "total_steps",
                "note",
            ],
        )
        w.writeheader()
        w.writerows(rows_out)
    return rows_out


def score_group(items, members, material, product, init_k):
    print(f"[score] {material} {product}: U={len(items)} N={sum(i['count'] for i in items)}", flush=True)
    bundles = [it["bundles"] for it in items]
    dmat = pairwise_matrix(bundles, label=f"{material}-{product}")
    ks = k_grid(len(items), init_k)
    curve = []
    table = []
    for method in ("frequency", "farthest_first"):
        for k in ks:
            sel = frequency_select(items, k) if method == "frequency" else farthest_first_select(items, dmat, k)
            type_loss, member_losses = assign_losses(items, dmat, set(sel))
            s = summarise(items, sel, type_loss, member_losses, tau=0.0)
            s.update({"material": material, "product": product, "method": method})
            table.append(s)
            for metric in ("C_mass", "C_type", "max_loss", "mean_loss"):
                curve.append(
                    {
                        "material": material,
                        "product": product,
                        "method": method,
                        "K": k,
                        "metric": metric,
                        "value": s[metric],
                    }
                )
    sel = initiation_reps(items, members, material, product)
    type_loss, member_losses = assign_losses(items, dmat, set(sel))
    s = summarise(items, sel, type_loss, member_losses, tau=0.0)
    s.update({"material": material, "product": product, "method": "initiation_class_reps", "K_requested_init_classes": init_k})
    table.append(s)
    init_point = {
        "material": material,
        "product": product,
        "K": len(sel),
        "C_type": s["C_type"],
        "C_mass": s["C_mass"],
        "max_loss": s["max_loss"],
        "U": s["U"],
        "N": s["N"],
    }
    full = summarise(items, list(range(len(items))), [0.0] * len(items), [0.0] * sum(i["count"] for i in items))
    assert abs(full["C_mass"] - 1.0) < 1e-12 and abs(full["C_type"] - 1.0) < 1e-12
    return curve, table, init_point


def multiset_curves(items, material, product):
    """tau=0 frequency C_type/C_mass for order-dropped types. No pairwise needed."""
    m_items = merge_multiset(items)
    print(f"[multiset] {material} {product}: U={len(items)} -> {len(m_items)}", flush=True)
    curve = []
    u = len(m_items)
    n = sum(it["count"] for it in m_items)
    order = sorted(range(u), key=lambda i: (-m_items[i]["count"], m_items[i]["family_id"]))
    cum = 0
    # denser K for smooth line
    targets = set(k_grid(u, None))
    covered = set()
    for rank, idx in enumerate(order, start=1):
        cum += m_items[idx]["count"]
        covered.add(idx)
        if rank in targets or rank == u:
            curve.append({"material": material, "product": product, "method": "frequency", "K": rank, "metric": "C_mass", "value": cum / n})
            curve.append({"material": material, "product": product, "method": "frequency", "K": rank, "metric": "C_type", "value": rank / u})
    return curve, u


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    families = load_families()
    members = load_members()
    inits = load_init_classes()
    assert len(families) == 4829, len(families)
    assert len(members) == 11877, len(members)
    assert len(inits) == 97, len(inits)
    with (GEN / "paths.csv").open(newline="", encoding="utf-8") as f:
        n_paths = sum(1 for _ in csv.DictReader(f))
    assert n_paths == 9318, n_paths
    print("denominators OK: 11877 / 9318 / 4829 / 97", flush=True)

    init_k = Counter((r["material"], r["product"]) for r in inits)
    all_curve = []
    all_table = []
    init_points = []
    multi_curve = []
    multi_u = {}

    groups = defaultdict(list)
    for it in families:
        groups[(it["material"], it["product"])].append(it)

    # Score smaller groups first so early log shows progress; CO2 last among each material.
    order = [(m, p) for m in MATERIAL_ORDER for p in ["HCl", "N2", "H2O", "CO2"]]
    for material, product in order:
        key = (material, product)
        if key not in groups:
            continue
        items = groups[key]
        curve, table, ip = score_group(items, members, material, product, init_k[key])
        all_curve.extend(curve)
        all_table.extend(table)
        init_points.append(ip)
        mc, u_m = multiset_curves(items, material, product)
        multi_curve.extend(mc)
        multi_u[f"{material}/{product}"] = {"ordered_U": len(items), "multiset_U": u_m}

    table_path = OUT / "score_vector.csv"
    fields = [
        "material",
        "product",
        "method",
        "K",
        "U",
        "N",
        "mean_loss",
        "q95",
        "q99",
        "max_loss",
        "C_mass",
        "C_type",
        "K_over_N",
        "endpoint_gate",
        "initial_state",
        "lineage",
        "loss_name",
        "tau",
        "K_requested_init_classes",
    ]
    keep = []
    for row in all_table:
        if row["method"] == "initiation_class_reps":
            keep.append(row)
        elif row["K"] in (1, 8, row["U"]):
            keep.append(row)
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in keep:
            w.writerow(row)

    with (OUT / "coverage_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["material", "product", "method", "K", "metric", "value"])
        w.writeheader()
        w.writerows(all_curve)

    with (OUT / "initiation_probe.json").open("w", encoding="utf-8") as f:
        json.dump({"points": init_points, "multiset_U": multi_u}, f, indent=2)

    same_h_table(OUT / "same_h_by_product.csv")

    plot_coverage(all_curve, init_points, OUT / "coverage_vs_k.png", OUT / "coverage_vs_k.pdf")
    plot_tail(all_curve, OUT / "tail_vs_k.png", OUT / "tail_vs_k.pdf")
    plot_order_vs_multiset(all_curve, multi_curve, OUT / "order_vs_multiset.png", OUT / "order_vs_multiset.pdf")

    summary = {
        "denominators": {"members": 11877, "equation_paths": 9318, "operation_families": 4829, "initiation_classes": 97},
        "loss_name": LOSS_NAME,
        "tau": 0.0,
        "hard_axes": {"endpoint": "material×product", "initial_state": "unavailable", "lineage": "unavailable"},
        "initiation_probe": init_points,
        "multiset_U": multi_u,
        "outputs": sorted(p.name for p in OUT.iterdir()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE", OUT, flush=True)
    print(json.dumps(init_points, indent=2), flush=True)


if __name__ == "__main__":
    main()
