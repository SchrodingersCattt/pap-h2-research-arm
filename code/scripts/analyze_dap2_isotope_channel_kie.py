"""Compare DAP-2 H/D apparent rates and first-exit branches by channel.

All input tables and their source analysis manifests are explicit in the input
configuration. The analysis keeps the 500 fs persistent first-exit cause-
specific channel rates distinct from the full-trajectory exact N-H-to-ClO4
reaction-graph rate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import isotope_kinetics  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_table(table: Path, manifest_path: Path, required_item: str, relative_table: str) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if required_item not in manifest.get("items", []):
        raise ValueError(f"{manifest_path} does not declare required analysis item {required_item}")
    if relative_table == "audit/channel_rates_by_seed.csv":
        window = manifest.get("scientific_contract", {}).get("persistent_window_fs")
        if float(window or 0) != 500.0:
            raise ValueError(f"{manifest_path} is not a 500 fs persistent first-exit analysis")
    matches = [row for row in manifest.get("tables", []) if row.get("path") == relative_table]
    if len(matches) != 1 or not table.is_file() or sha256(table) != matches[0].get("sha256"):
        raise ValueError(f"input table does not match its source analysis manifest: {table}")
    return manifest


def verify_direct_coverage(rate_path: Path, direct_manifest_path: Path,
                           coverage_manifest_path: Path) -> dict:
    direct = json.loads(direct_manifest_path.read_text(encoding="utf-8"))
    coverage = json.loads(coverage_manifest_path.read_text(encoding="utf-8"))
    if "asite_perchlorate" not in direct.get("items", []):
        raise ValueError(f"not an exact A-site/perchlorate analysis: {direct_manifest_path}")
    direct_rows = [x for x in direct.get("tables", [])
                   if x.get("path") == "audit/asite_perchlorate_rates.csv"]
    if len(direct_rows) != 1 or sha256(rate_path) != direct_rows[0].get("sha256"):
        raise ValueError(f"direct-transfer rates do not match their manifest: {rate_path}")
    if "isotope_direct_coverage" not in coverage.get("items", []):
        raise ValueError(f"missing direct-transfer occurrence coverage: {coverage_manifest_path}")
    evidence = coverage.get("isotope_direct_coverage_sources", {})
    if (evidence.get("rates", {}).get("sha256") != sha256(rate_path) or
            evidence.get("analysis_manifest", {}).get("sha256") != sha256(direct_manifest_path)):
        raise ValueError(f"direct-transfer coverage is not bound to its rate source: {coverage_manifest_path}")
    coverage_root = Path(coverage.get("output_dir", ""))
    coverage_table = coverage_root / "tables/isotope_direct_coverage_by_seed.csv"
    # Mirror paths in an analysis manifest name the remote workspace; resolve the
    # copy beside the local manifest when the remote absolute path is unavailable.
    if not coverage_table.is_file():
        coverage_table = coverage_manifest_path.parent / "tables/isotope_direct_coverage_by_seed.csv"
    rows = [x for x in coverage.get("tables", [])
            if x.get("path") == "tables/isotope_direct_coverage_by_seed.csv"]
    if (len(rows) != 1 or not coverage_table.is_file() or
            sha256(coverage_table) != rows[0].get("sha256")):
        raise ValueError(f"direct-transfer coverage table hash mismatch: {coverage_manifest_path}")
    frame = pd.read_csv(coverage_table)
    if frame.empty or (frame["status"] != "passed").any():
        raise ValueError(f"direct-transfer occurrence coverage is incomplete: {coverage_manifest_path}")
    if sorted(coverage.get("input_identity", [])) != sorted(direct.get("input_identity", [])):
        raise ValueError("direct-transfer coverage and reaction analysis have different trajectory sets")
    return {"manifest": coverage, "table": coverage_table,
            "statuses": sorted(set(frame["status"]))}


def selected_rates(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    needed = {"material", "method", "window_frames", "channel_id", "temperature_K",
              "seed", "rate_s^-1", "events"}
    if needed - set(frame.columns):
        raise ValueError(f"channel-rate table lacks fields: {sorted(needed - set(frame.columns))}")
    selected = frame[(frame["material"] == config["material"]) &
                     (frame["method"] == "persistent_first_exit") &
                     (frame["window_frames"] == int(config["persistent_window_frames"]))].copy()
    if selected.empty:
        raise ValueError("no rows match the configured material and persistent window")
    if set(selected["temperature_K"].astype(int)) != set(map(int, config["temperatures_K"])):
        raise ValueError("selected first-exit rates do not contain the full configured temperature set")
    return selected


def branch_fraction_table(h_rates: pd.DataFrame, d_rates: pd.DataFrame,
                          config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    channels = [x["channel_id"] for x in config["channels"] if x["channel_id"] != "PX-TOTAL"]
    other = config["other_channel_id"]
    seed_rows = []
    matrices = {}
    for isotope, frame in (("H", h_rates), ("D", d_rates)):
        pivot = frame.pivot(index=["temperature_K", "seed"], columns="channel_id", values="events")
        if pivot.isna().any().any() or "PX-TOTAL" not in pivot.columns:
            raise ValueError(f"{isotope} event-count matrix is incomplete")
        pivot = pivot.sort_index()
        if (pivot[channels].sum(axis=1) > pivot["PX-TOTAL"]).any():
            raise ValueError(f"{isotope} channel counts exceed total first exits")
        pivot[other] = pivot["PX-TOTAL"] - pivot[channels].sum(axis=1)
        matrices[isotope] = pivot
        for (temperature, seed), row in pivot.iterrows():
            denominator = float(row["PX-TOTAL"])
            for channel in channels + [other]:
                seed_rows.append({"isotope": isotope, "temperature_K": int(temperature),
                    "seed": int(seed), "channel_id": channel,
                    "first_exits": int(row[channel]), "total_first_exits": int(denominator),
                    "fraction": float(row[channel] / denominator) if denominator else np.nan})

    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(int(config["bootstrap_seed"])).spawn(3)[0]
    ))
    output = []
    samples = int(config["bootstrap_replicates"])
    for temperature in map(int, config["temperatures_K"]):
        h = matrices["H"].loc[temperature]
        d = matrices["D"].loc[temperature]
        if len(h) < 2 or len(d) < 2:
            raise ValueError(f"at least two independent seed trajectories per isotope are required at {temperature} K")
        for channel in channels + [other]:
            def pooled_share(frame: pd.DataFrame, indices: np.ndarray) -> float:
                selected = frame.iloc[indices]
                denominator = float(selected["PX-TOTAL"].sum())
                return float(selected[channel].sum() / denominator) if denominator else np.nan

            point_h = pooled_share(h, np.arange(len(h)))
            point_d = pooled_share(d, np.arange(len(d)))
            boot_h, boot_d, boot_delta, boot_ratio = [], [], [], []
            for _ in range(samples):
                hi = rng.integers(0, len(h), size=len(h))
                di = rng.integers(0, len(d), size=len(d))
                hs, ds = pooled_share(h, hi), pooled_share(d, di)
                if np.isfinite(hs): boot_h.append(hs)
                if np.isfinite(ds): boot_d.append(ds)
                if np.isfinite(hs) and np.isfinite(ds):
                    boot_delta.append(ds - hs)
                    if hs > 0:
                        boot_ratio.append(ds / hs)
            limits_h = np.percentile(boot_h, [2.5, 97.5])
            limits_d = np.percentile(boot_d, [2.5, 97.5])
            limits_delta = np.percentile(boot_delta, [2.5, 97.5])
            limits_ratio = np.percentile(boot_ratio, [2.5, 97.5]) if boot_ratio else [np.nan, np.nan]
            output.append({
                "temperature_K": temperature, "channel_id": channel,
                "h_first_exits": int(h[channel].sum()), "h_total_first_exits": int(h["PX-TOTAL"].sum()),
                "d_first_exits": int(d[channel].sum()), "d_total_first_exits": int(d["PX-TOTAL"].sum()),
                "h_fraction": point_h, "h_fraction_ci_2p5": limits_h[0], "h_fraction_ci_97p5": limits_h[1],
                "d_fraction": point_d, "d_fraction_ci_2p5": limits_d[0], "d_fraction_ci_97p5": limits_d[1],
                "d_minus_h_fraction_pp": 100.0 * (point_d - point_h),
                "d_minus_h_ci_2p5_pp": 100.0 * limits_delta[0],
                "d_minus_h_ci_97p5_pp": 100.0 * limits_delta[1],
                "d_over_h_branch_fraction": point_d / point_h if point_h > 0 else np.nan,
                "d_over_h_ci_2p5": limits_ratio[0], "d_over_h_ci_97p5": limits_ratio[1],
                "bootstrap_replicates": samples, "h_seed_count": len(h), "d_seed_count": len(d),
                "definition": "share of all classified persistent first exits; seed-cluster bootstrap within temperature",
            })
    return pd.DataFrame(output), pd.DataFrame(seed_rows)


def channel_outputs(h_frame: pd.DataFrame, d_frame: pd.DataFrame, config: dict):
    observed_rows, fit_rows = [], []
    for item in config["channels"]:
        channel_config = dict(config)
        channel_config["channel_id"] = item["channel_id"]
        result = isotope_kinetics.compare_persistent_rates(h_frame, d_frame, channel_config)
        observed = result["observed"].copy()
        observed.insert(1, "channel_id", item["channel_id"])
        observed.insert(2, "channel_label", item["label"])
        observed_rows.append(observed)
        fits = result["fits"].set_index("isotope")
        boot = result["bootstrap"]
        delta = boot["ea_d_kJ_mol"] - boot["ea_h_kJ_mol"]
        ln_a_delta = boot["ln_A_h"] - boot["ln_A_d"]
        d_ea_limits = np.percentile(delta, [2.5, 97.5])
        fit_rows.append({
            "channel_id": item["channel_id"], "channel_label": item["label"],
            "ea_h_apparent_kJ_mol": float(fits.loc["H", "ea_kJ_mol"]),
            "ea_h_boot_ci_2p5": float(np.percentile(boot["ea_h_kJ_mol"], 2.5)),
            "ea_h_boot_ci_97p5": float(np.percentile(boot["ea_h_kJ_mol"], 97.5)),
            "ea_d_apparent_kJ_mol": float(fits.loc["D", "ea_kJ_mol"]),
            "ea_d_boot_ci_2p5": float(np.percentile(boot["ea_d_kJ_mol"], 2.5)),
            "ea_d_boot_ci_97p5": float(np.percentile(boot["ea_d_kJ_mol"], 97.5)),
            "ea_d_minus_h_apparent_kJ_mol": float(fits.loc["D", "ea_kJ_mol"] - fits.loc["H", "ea_kJ_mol"]),
            "ea_d_minus_h_boot_ci_2p5": float(d_ea_limits[0]),
            "ea_d_minus_h_boot_ci_97p5": float(d_ea_limits[1]),
            "lnA_h_minus_lnA_d": float(fits.loc["H", "ln_A"] - fits.loc["D", "ln_A"]),
            "lnA_h_minus_lnA_d_boot_ci_2p5": float(np.percentile(ln_a_delta, 2.5)),
            "lnA_h_minus_lnA_d_boot_ci_97p5": float(np.percentile(ln_a_delta, 97.5)),
            "r2_h": float(fits.loc["H", "r2"]), "r2_d": float(fits.loc["D", "r2"]),
            "bootstrap_valid": int(len(boot)),
            "claim_limit": "apparent first-exit Arrhenius slope; not an elementary barrier or DSC activation energy",
        })
    return pd.concat(observed_rows, ignore_index=True), pd.DataFrame(fit_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="explicit channel comparison input configuration")
    parser.add_argument("--output-dir", required=True, help="new analysis output directory; must not exist")
    args = parser.parse_args()
    config_path = resolve(args.config)
    output = resolve(args.output_dir)
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.dap2-channel-resolved-isotope-comparison/v1":
        raise ValueError("unsupported analysis configuration schema")
    inputs = {key: resolve(value) for key, value in config["inputs"].items()}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    h_manifest = verify_table(inputs["h_rates"], inputs["h_manifest"], "channel_rates", "audit/channel_rates_by_seed.csv")
    d_manifest = verify_table(inputs["d_rates"], inputs["d_manifest"], "channel_rates", "audit/channel_rates_by_seed.csv")
    h_direct_manifest = verify_table(inputs["h_direct_rates"], inputs["h_direct_manifest"],
                                     "asite_perchlorate", "audit/asite_perchlorate_rates.csv")
    d_direct_manifest = verify_table(inputs["d_direct_rates"], inputs["d_direct_manifest"],
                                     "asite_perchlorate", "audit/asite_perchlorate_rates.csv")
    h_coverage = verify_direct_coverage(inputs["h_direct_rates"], inputs["h_direct_manifest"], inputs["h_direct_coverage_manifest"])
    d_coverage = verify_direct_coverage(inputs["d_direct_rates"], inputs["d_direct_manifest"], inputs["d_direct_coverage_manifest"])
    if sorted(h_manifest.get("input_identity", [])) != sorted(d_manifest.get("input_identity", [])):
        raise ValueError("H and D channel-rate inputs do not have matching temperature/seed identities")

    h_all, d_all = pd.read_csv(inputs["h_rates"]), pd.read_csv(inputs["d_rates"])
    h_rates, d_rates = selected_rates(h_all, config), selected_rates(d_all, config)
    observed, fits = channel_outputs(h_rates, d_rates, config)
    branches, branch_seeds = branch_fraction_table(h_rates, d_rates, config)
    direct_config = dict(config)
    direct_config["material"] = config["material"]
    direct_config["direct_transfer"] = config["direct_transfer"]
    direct_config["minimum_fit_temperatures"] = int(config["minimum_fit_temperatures"])
    direct_config["bootstrap_replicates"] = int(config["bootstrap_replicates"])
    direct_config["bootstrap_seed"] = int(config["bootstrap_seed"])
    direct_config["temperatures_K"] = list(config["temperatures_K"])
    direct = isotope_kinetics.compare_direct_transfer(
        pd.read_csv(inputs["h_direct_rates"]), pd.read_csv(inputs["d_direct_rates"]), direct_config
    )["observed"]

    output.mkdir(parents=True, exist_ok=False)
    (output / "tables").mkdir()
    (output / "audit").mkdir()
    results = {
        "tables/persistent_channel_kie_by_temperature.csv": observed,
        "tables/persistent_channel_arrhenius_fits.csv": fits,
        "tables/first_exit_branch_fractions.csv": branches,
        "audit/first_exit_branch_fractions_by_seed.csv": branch_seeds,
        "tables/direct_nh_to_perchlorate_kie_by_temperature.csv": direct,
    }
    for relative, frame in results.items():
        frame.to_csv(output / relative, index=False)

    inputs_manifest = []
    for label, path in inputs.items():
        inputs_manifest.append({"role": label, "path": str(path), "bytes": path.stat().st_size,
                                "sha256": sha256(path)})
    analysis_manifest = {
        "schema": "pap-h2.dap2-channel-resolved-isotope-analysis/v1",
        "campaign": "heating", "model": config["model"], "material": config["material"],
        "output_dir": str(output), "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "analysis_software": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "input_identity": sorted(h_manifest.get("input_identity", [])),
        "temperatures_K": list(map(int, config["temperatures_K"])),
        "seed_count_per_isotope_temperature": min(int(h_rates.groupby("temperature_K")["seed"].nunique().min()),
                                                   int(d_rates.groupby("temperature_K")["seed"].nunique().min())),
        "bootstrap_replicates": int(config["bootstrap_replicates"]),
        "persistent_window_fs": float(config["persistent_window_frames"]) * float(config["frame_fs"]),
        "sources": inputs_manifest,
        "direct_transfer_coverage": {
            "h_statuses": h_coverage["statuses"],
            "d_statuses": d_coverage["statuses"],
            "h_table_sha256": sha256(h_coverage["table"]),
            "d_table_sha256": sha256(d_coverage["table"]),
        },
        "claim_boundary": config["claim_boundary"],
        "tables": [{"path": relative, "bytes": (output / relative).stat().st_size,
                    "sha256": sha256(output / relative)} for relative in results],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Coverage output paths in the source manifests are remote paths; local mirrors
    # were verified by verify_direct_coverage. Store statuses from those verified copies.
    for key in ("h_statuses", "d_statuses"):
        if not analysis_manifest["direct_transfer_coverage"][key] or analysis_manifest["direct_transfer_coverage"][key] != ["passed"]:
            raise ValueError(f"direct transfer coverage did not pass: {key}={analysis_manifest['direct_transfer_coverage'][key]}")
    (output / "analysis_manifest.json").write_text(
        json.dumps(analysis_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output), "tables": list(results),
                      "analysis_manifest": str(output / "analysis_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
