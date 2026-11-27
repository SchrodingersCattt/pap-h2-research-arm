"""Independently recompute PAP-H2 1200 K Figure S22 from bundled inputs.

The support clock is a median of eight 500 fs K-shell loss starts. An absent
onset is right-censored rather than assigned an invented time. This script
requires only the Python standard library after the inputs have been exported.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

SEEDS = (26083101, 26083102, 26083103)
BRANCH = {
    "H-:N": "N-H",
    "H-:C_short_alpha": "C-H",
    "H-:C_long_alpha": "C-H",
    "H-:C_long_beta": "C-H",
    "break:C-N_short_arc": "C-N",
    "break:C-N_long_arc": "C-N",
}
OBSERVED_FRAME_LIMIT = 20001
CHEMISTRY_CENSOR_FRAME = 19951
SUPPORT_CENSOR_FRAME = 19950


def read_rows(path, key_field):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = {}
        for row in reader:
            key = (row["material"], int(row["temperature_K"]), int(row["seed"]), int(row[key_field]))
            if key in rows:
                raise ValueError(f"duplicate site {path.name}: {key}")
            rows[key] = row
    expected = {("PAP-H2", 1200, seed, i) for seed in SEEDS for i in range(192)}
    if set(rows) != expected:
        raise ValueError(f"1200 K {path.name}: incomplete site coverage")
    return rows


def ids(row):
    return {int(part) for part in row.split(";")}


def midpoint(values):
    ordered = sorted(values)
    return (ordered[3] + ordered[4]) / 2


def classify(chemical, support, support_lower):
    if chemical is not None and support is not None:
        return "chemistry_first" if chemical < support else "support_first" if chemical > support else "tie"
    if chemical is not None and support_lower > chemical:
        return "chemistry_first"
    if chemical is None and support is not None and support <= CHEMISTRY_CENSOR_FRAME:
        return "support_first"
    return "unresolved"


def slope_intercept(xs, ys):
    xmean, ymean = mean(xs), mean(ys)
    slope = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys)) / sum((x - xmean)**2 for x in xs)
    return slope, ymean - slope * xmean


def reproduce(inputs, output):
    exits = read_rows(inputs / "exits.csv", "site")
    maps = read_rows(inputs / "neighborhoods.csv", "a_site")
    shells = read_rows(inputs / "k_sites.csv", "k_row")
    first_exits = []
    branch = Counter()
    ordering = Counter()
    per_seed = []
    finite_lags = []
    for seed in SEEDS:
        seen = Counter()
        exposure = 0
        for site in range(192):
            key = ("PAP-H2", 1200, seed, site)
            event, mapping = exits[key], maps[key]
            if event["censored"] not in ("True", "False"):
                raise ValueError("invalid chemistry censoring flag")
            censored = event["censored"] == "True"
            chem = None if censored else int(float(event["exit_frame"]))
            if censored and event["exit_frame"]:
                raise ValueError("censored chemistry has an exit frame")
            if not censored and (chem is None or not 0 <= chem <= CHEMISTRY_CENSOR_FRAME):
                raise ValueError("invalid chemistry exit frame")
            exposure += chem if chem is not None else OBSERVED_FRAME_LIMIT
            anchors = ids(mapping["anchor_cl_ids"])
            k_rows = [int(v) for v in mapping["k_rows"].split(";")]
            if len(anchors) != 12 or len(k_rows) != 8 or len(set(k_rows)) != 8:
                raise ValueError("invalid fixed A-K neighborhood")
            inferred = {k for k in range(192) if anchors & ids(shells[("PAP-H2", 1200, seed, k)]["tracked_cl_ids"])}
            if inferred != set(k_rows):
                raise ValueError("A-K neighborhood disagrees with anchor identities")
            onsets = []
            for k_row in k_rows:
                frame = shells[("PAP-H2", 1200, seed, k_row)]["loss_500fs_start_frame"]
                onset = int(frame) if frame else None
                if onset is not None and (onset < 0 or onset > SUPPORT_CENSOR_FRAME or onset % 10):
                    raise ValueError("invalid support-loss frame")
                onsets.append(onset)
            support = midpoint([math.inf if value is None else value for value in onsets])
            support_lower = midpoint([SUPPORT_CENSOR_FRAME if value is None else value for value in onsets])
            support = None if not math.isfinite(support) else support
            result = classify(chem, support, support_lower)
            seen[result] += 1
            ordering[result] += 1
            class_name = "censored" if censored else BRANCH.get(event["operation"], "other")
            if not censored:
                branch[class_name] += 1
            lag = None if chem is None or support is None else (support - chem) * 0.01
            if lag is not None:
                finite_lags.append(lag)
            first_exits.append({"material": "PAP-H2", "temperature_K": 1200, "seed": seed, "site": site,
                                "chemistry_onset_ps": "" if chem is None else chem * 0.01,
                                "chemistry_censored": censored,
                                "support_onset_ps": "" if support is None else support * 0.01,
                                "support_censored": support is None,
                                "support_lower_bound_ps": support_lower * 0.01,
                                "ordering": result, "first_exit_operation": event["operation"],
                                "branch": class_name, "lag_ps": "" if lag is None else lag})
        n_h = sum(row["seed"] == seed and row["branch"] == "N-H" for row in first_exits)
        per_seed.append({"seed": seed, "observed_exits": sum(row["seed"] == seed and row["branch"] != "censored" for row in first_exits),
                         "chemistry_first": seen["chemistry_first"], "support_first": seen["support_first"],
                         "unresolved": seen["unresolved"], "n_h_events": n_h,
                         "n_h_at_risk_rate_s_inverse": n_h / (exposure * 10e-15)})

    with (inputs / "nh_fit.csv").open(newline="", encoding="utf-8") as handle:
        fit_rows = list(csv.DictReader(handle))
    if [int(r["temperature_K"]) for r in fit_rows] != [1666, 1818, 2000, 2222, 2500]:
        raise ValueError("five-temperature N-H fit coverage changed")
    xs = [1000 / float(r["temperature_K"]) for r in fit_rows]
    ys = [math.log(float(r["mean_rate_s_inverse"])) for r in fit_rows]
    slope, intercept = slope_intercept(xs, ys)
    projected = math.exp(intercept + slope * 1000 / 1200)
    observed_rate = mean(row["n_h_at_risk_rate_s_inverse"] for row in per_seed)
    summary = {
        "material": "PAP-H2", "temperature_K": 1200, "initial_sites": 576,
        "observed_exits": sum(row["observed_exits"] for row in per_seed),
        "branch_counts": dict(branch), "ordering_counts": dict(ordering),
        "exact_carbon_chemistry_first": sum(row["ordering"] == "chemistry_first" and row["branch"] in ("C-H", "C-N") for row in first_exits),
        "finite_lag_count": len(finite_lags), "finite_lag_min_ps": min(finite_lags),
        "finite_lag_max_ps": max(finite_lags), "per_seed": per_seed,
        "n_h_rate_s_inverse": observed_rate, "fit_extrapolated_n_h_rate_s_inverse": projected,
        "extrapolated_over_observed": projected / observed_rate,
        "claim_boundary": "Conditional 1200 K first exits and site-paired local support timing, not an experimental-temperature mechanism. Censored onsets have bounds but no assigned event times.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "site_events_1200.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=first_exits[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(first_exits)
    (output / "summary_1200.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parents[1] / "task" / "data" / "1200")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    reproduce(args.inputs, args.output)
