#!/usr/bin/env python3
"""Create auditable and plot-ready Heating tables from a ReacNet manifest."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import linregress

from _lib.contracts import (
    as_int,
    atomic_write_json,
    file_record,
    load_records,
    parse_items,
    repository_root,
    resolve_manifest_path,
    resolve_path,
    require_columns,
    sha256_file,
)

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from _lib import event_ordering  # noqa: E402
from _lib import kcl6_geometry  # noqa: E402
from _lib import legacy_heating as legacy  # noqa: E402
from postprocess_common import Trajectory  # noqa: E402
from _lib.fast_lammps import sample_lammps_dump  # noqa: E402


ITEMS = {
    "channel_rates", "isotope_compare", "isotope_scenario", "isotope_labels", "isotope_mixture", "isotope_deviation", "isotope_single_temperature", "isotope_direct_coverage",
    "species", "persistent", "pathways", "h2hpz", "polyhedra", "qa",
    "asite_perchlorate", "event_support", "event_ordering", "censored_ordering", "product_species_evolution", "channel_fit_range", "revision_controls", "all",
}
# Items that never stage trajectory files; direct coverage reads existing sidecars.
TABLE_ONLY_ITEMS = {"event_support", "event_ordering", "isotope_compare", "isotope_scenario", "isotope_labels", "isotope_mixture", "isotope_deviation", "isotope_single_temperature", "isotope_direct_coverage"}
MATERIALS = ("DAP-2", "PAP-2", "PAP-H2", "PAP-H4")
REQUIRED_COLUMNS = {
    "campaign",
    "model",
    "variant",
    "material",
    "temperature_K",
    "seed",
    "trajectory",
}


def read_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping config: {path}")
    return payload


def science_config(path: Path) -> dict[str, Any]:
    payload = read_config(path)
    if "materials" not in payload:
        raise ValueError(f"Heating config must include materials and analysis parameters: {path}")
    return payload


def normalise_run_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8")) if path.suffix.lower() == ".json" else None
    if payload is not None and isinstance(payload, dict):
        records = [dict(row) for row in payload.get("records", [])]
        metadata = {
            "campaign": payload.get("campaign"),
            "model": payload.get("model"),
            "variant": payload.get("variant"),
            "parameters": payload.get("parameters", {}),
            "output_root": payload.get("output_root", str(path.parent)),
        }
    else:
        records = load_records(path)
        metadata = {"parameters": {}}
    if not records:
        raise ValueError(f"Heating manifest is empty: {path}")
    for row in records:
        if isinstance(row.get("trajectory"), dict):
            row["trajectory"] = row["trajectory"]["path"]
        if isinstance(row.get("sidecars"), dict):
            row["sidecars"] = {
                key: str(
                    Path(metadata["output_root"]) / value["path"]
                    if isinstance(value, dict) and not Path(value["path"]).is_absolute()
                    else value["path"]
                ) if isinstance(value, dict) else value
                for key, value in row["sidecars"].items()
            }
        if isinstance(row.get("sidecars"), str):
            row["sidecars"] = json.loads(row["sidecars"])
    require_columns(records, REQUIRED_COLUMNS, "Heating manifest")
    return metadata, records


def resolve_manifest_file(value: str | Path, manifest_path: Path) -> Path:
    return resolve_manifest_path(manifest_path.parent, value, "manifest path")


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_named(output: Path, name: str, frame: pd.DataFrame) -> Path:
    target = output / "audit" / f"{name}.csv"
    write_frame(target, frame)
    return target


def stage_record(record: dict[str, Any], manifest_path: Path, root: Path) -> Trajectory:
    source = resolve_manifest_file(str(record["trajectory"]), manifest_path)
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    work = root / f"{record['material']}_{record['temperature_K']}_{record['seed']}"
    work.mkdir()
    dump = work / "trajectory.lammpstrj"
    dump.symlink_to(source)
    sidecars = record.get("sidecars") or {}
    for role, suffix in {
        "species": ".species",
        "reactions": ".reactionabcd",
        "route": ".route",
        "moname": ".moname",
    }.items():
        value = sidecars.get(role)
        if not value:
            continue
        candidate = resolve_manifest_file(str(value), manifest_path)
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise FileNotFoundError(candidate)
        (work / f"trajectory.lammpstrj{suffix}").symlink_to(candidate)
    return Trajectory(
        str(record["material"]),
        as_int(record["temperature_K"], "temperature_K"),
        as_int(record["seed"], "seed"),
        work,
        dump,
    )


def namespace_for(
    variant: dict[str, Any],
    metadata: dict[str, Any],
    output: Path,
    science: dict[str, Any],
) -> SimpleNamespace:
    persistent = variant.get("persistent", {})
    reacnet = variant.get("reacnet", {})
    return SimpleNamespace(
        cutoff_mult=float(reacnet.get("ase_cutoff_mult", 1.2)),
        thresholds=sorted(
            int(item) for item in persistent.get("sensitivity_frames", [50])
        ),
        frame_count=int(persistent.get("frame_count", 10001)),
        frame_fs=float(persistent.get("frame_fs", 10.0)),
        persistence_frames=int(persistent.get("persistence_frames", 50)),
        reacnet_frame_fs=float(persistent.get("frame_fs", 10.0)),
        workers=1,
        sidecar_suffix="",
        minimum_occurrence=int(science.get("rates", {}).get("minimum_path_occurrence", 11)),
        timestep_fs=float(science.get("rates", {}).get("timestep_fs", 0.1)),
        bootstrap_samples=int(science.get("arrhenius", {}).get("bootstrap_samples", 2000)),
        random_seed=int(science.get("arrhenius", {}).get("random_seed", 260831)),
        minimum_temperatures=int(
            science.get("arrhenius", {}).get("minimum_valid_temperatures", 4)
        ),
        lower_fraction=0.15,
        upper_fraction=0.90,
        minimum_points=5,
        raw_exits_output=str(output / "audit" / "persistent_exits_all_windows.csv"),
        ledger_output=str(output / "audit" / "persistent_exits.csv"),
        checks_output=str(output / "audit" / "persistent_checks.csv"),
        rates_output=str(output / "audit" / "rates.csv"),
        survival_output=str(output / "audit" / "survival.csv"),
        arrhenius_output=str(output / "audit" / "arrhenius.csv"),
        operation_output=str(output / "audit" / "operations.csv"),
        entropy_output=str(output / "audit" / "operation_entropy.csv"),
        branch_output=str(output / "audit" / "branching.csv"),
        site_output=str(output / "audit" / "site_propensity.csv"),
        sensitivity_output=str(output / "audit" / "sensitivity.csv"),
        comparison_output=str(output / "audit" / "window_comparison.csv"),
        interval_comparison_output=str(output / "audit" / "interval_comparison.csv"),
        reaction_output=str(output / "audit" / "exact_parent_reactions.csv"),
        h2hpz_rates_output=str(output / "audit" / "h2hpz_primary_pathway_rates.csv"),
        h2hpz_arrhenius_output=str(output / "audit" / "h2hpz_primary_pathway_arrhenius.csv"),
        h2hpz_branching_output=str(output / "audit" / "h2hpz_primary_pathway_branching.csv"),
        h2hpz_primary_output=str(output / "audit" / "h2hpz_primary_species.csv"),
        h2hpz_direct_output=str(output / "audit" / "h2hpz_direct_perchlorate_transfers.csv"),
        h2hpz_direct_summary_output=str(output / "audit" / "h2hpz_direct_perchlorate_summary.csv"),
        h2hpz_species_output=str(output / "audit" / "h2hpz_observed_species.csv"),
    )


def analyse_species(
    trajectories: list[Trajectory], science: dict[str, Any], output: Path
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    from _lib.legacy_species import formula_counts, role_for

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for trajectory in trajectories:
        species_file = trajectory.dump.with_suffix(trajectory.dump.suffix + ".species")
        if not species_file.is_file():
            raise FileNotFoundError(species_file)
        steps, species = legacy.read_species(species_file)
        formula = science["materials"][trajectory.material]["parent_formula"]
        candidates = []
        for smiles, series in species.items():
            inventory = formula_counts(smiles)
            role = role_for(smiles, formula)
            if not any(inventory.get(element, 0) for element in ("C", "N")):
                continue
            score = float(np.sum(series))
            candidates.append((score, smiles, role))
        candidates.sort(reverse=True)
        selected = [item[1] for item in candidates[:20]]
        for rank, smiles in enumerate(selected, start=1):
            series = species[smiles]
            role = next(item[2] for item in candidates if item[1] == smiles)
            summaries.append(
                {
                    "material": trajectory.material,
                    "temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "smiles": smiles,
                    "role": role,
                    "selection_score": float(np.sum(series)),
                    "selection_rank_within_run": rank,
                }
            )
            for index, step in enumerate(steps):
                rows.append(
                    {
                        "material": trajectory.material,
                        "temperature_K": trajectory.temperature,
                        "seed": trajectory.seed,
                        "frame": index,
                        "step": int(step),
                        "time_ps": float((step - steps[0]) * 0.1e-3),
                        "smiles": smiles,
                        "role": role,
                        "count": int(series[index]),
                    }
                )
    frame = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    write_named(output, "species_counts", frame)
    write_named(output, "species_selection", summary)
    return frame, summaries


def make_species_plot_table(frame: pd.DataFrame, output: Path, top_n: int = 3) -> list[dict[str, Any]]:
    """Write the diagnostic top-species table without replacing main-panel data.

    The canonical ``species_time.csv`` is produced later from persistent
    first-exit classifications.  Keeping this table under an explicit audit
    name prevents a partial ``--items all`` run from temporarily corrupting
    panel (b).
    """
    if frame.empty:
        result = pd.DataFrame(
            columns=["material", "temperature_K", "time_ps", "smiles", "role", "rank", "mean_count", "sem_count"]
        )
        write_frame(output / "plots" / "species_time_top_species.csv", result)
        return []
    ranking = (
        frame.groupby(["material", "smiles", "role"], as_index=False)["count"]
        .sum()
        .sort_values(["material", "count"], ascending=[True, False])
    )
    selected_rows = []
    for material, group in ranking.groupby("material"):
        parent = group[group["role"] == "parent_A"].head(1)
        others = group[group["role"] != "parent_A"].head(top_n)
        selected_rows.extend(
            [
                {
                    "material": material,
                    "smiles": row["smiles"],
                    "role": row["role"],
                    "rank": 0 if row["role"] == "parent_A" else index + 1,
                    "selection_scope": "all temperatures and seeds",
                }
                for index, (_, row) in enumerate(pd.concat([parent, others]).iterrows())
            ]
        )
    selected = pd.DataFrame(selected_rows)
    merged = frame.merge(selected[["material", "smiles", "role", "rank"]], on=["material", "smiles", "role"], how="inner")
    plot = (
        merged.groupby(["material", "temperature_K", "time_ps", "smiles", "role", "rank"], as_index=False)["count"]
        .agg(mean_count="mean", sem_count=lambda value: value.std(ddof=1) / np.sqrt(value.notna().sum()) if value.notna().sum() > 1 else 0.0)
    )
    write_frame(output / "plots" / "species_time_top_species.csv", plot)
    return selected_rows


def make_reaction_map_tables(
    summaries: list[dict[str, Any]], output: Path
) -> list[dict[str, Any]]:
    """Materialise the three independent A-site topologies for MatterVis.

    Coordinates and bonds are an analysis product, not a plot-time inference.
    PAP-H2 and PAP-H4 deliberately share the same H2hpz topology row.
    """
    topology_material = {"H2DABCO": "DAP-2", "H2pz": "PAP-2", "H2hpz": "PAP-H2"}
    parents = {
        material: next(
            (row["smiles"] for row in summaries if row["material"] == material and row["role"] == "parent_A"),
            None,
        )
        for material in {"DAP-2", "PAP-2", "PAP-H2", "PAP-H4"}
    }
    atom_rows: list[dict[str, Any]] = []
    bond_rows: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for cation_id, material in topology_material.items():
        smiles = parents.get(material)
        if not smiles:
            continue
        raw_graph = legacy.smiles_graph(smiles)
        if raw_graph is None:
            continue
        graph = legacy.reactive_heavy(raw_graph)
        if graph.number_of_nodes() == 0:
            continue
        positions = legacy._ring_positions(graph)
        selected.append({"cation_id": cation_id, "material": material, "smiles": smiles})
        for atom_index, attrs in graph.nodes(data=True):
            x, y = positions[atom_index]
            atom_rows.append(
                {
                    "cation_id": cation_id,
                    "material": material,
                    "smiles": smiles,
                    "atom_index": int(atom_index),
                    "element": attrs["element"],
                    "x_A": float(x),
                    "y_A": float(y),
                    "z_A": 0.0,
                }
            )
        for left, right in graph.edges:
            bond_rows.append(
                {
                    "cation_id": cation_id,
                    "atom_i": int(left),
                    "atom_j": int(right),
                    "bond_type": "topology",
                }
            )
    write_frame(output / "plots" / "reaction_map_atoms.csv", pd.DataFrame(atom_rows))
    write_frame(output / "plots" / "reaction_map_bonds.csv", pd.DataFrame(bond_rows))
    write_frame(output / "plots" / "reaction_map_selection.csv", pd.DataFrame(selected))
    return selected


def make_arrhenius_plot_table(rates: pd.DataFrame, output: Path) -> None:
    rows = []
    if not rates.empty:
        from scipy.stats import linregress

        for material, group in rates.groupby("material"):
            means = group.groupby("temperature_K")["rate_s^-1"].mean().sort_index()
            sem = group.groupby("temperature_K")["rate_s^-1"].sem().reindex(means.index).fillna(0.0)
            if len(means) >= 2:
                x = 1000.0 / means.index.to_numpy(float)
                y = np.log(means.to_numpy(float))
                fit = linregress(x, y)
            else:
                fit = None
            for temperature, mean in means.items():
                x = 1000.0 / float(temperature)
                rows.append(
                    {
                        "material": material,
                        "temperature_K": int(temperature),
                        "x_1000_over_T_K": x,
                        "mean_rate_s^-1": float(mean),
                        "sem_rate_s^-1": float(sem.loc[temperature]),
                        "log_mean_rate": float(np.log(mean)),
                        "fit_slope": float(fit.slope) if fit else np.nan,
                        "fit_intercept": float(fit.intercept) if fit else np.nan,
                        "fit_log_rate": float(fit.intercept + fit.slope * x) if fit else np.nan,
                    }
                )
    write_frame(output / "plots" / "arrhenius.csv", pd.DataFrame(rows))


def make_canonical_asite_arrhenius_table(
    frame: pd.DataFrame,
    output: Path,
    exact_parent_reactions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate canonical H-transfer channels and unimolecular C-N openings."""
    columns = [
        "material", "channel_id", "display_label", "reaction_class",
        "temperature_K", "x_1000_over_T_K", "mean_rate", "rate_unit",
        "log_rate", "log_rate_sem", "rate_n", "fit_log_rate", "fit_slope",
        "fit_intercept", "fit_ln_A_se", "fit_ea_kJ_mol", "fit_ea_se_kJ_mol", "fit_r2",
        "reaction_count", "reaction_occurrence_total", "valid_temperature_count",
    ]
    if frame.empty:
        result = pd.DataFrame(columns=columns)
        write_frame(output / "plots" / "canonical_asite_arrhenius.csv", result)
        return result

    def canonical_transfer(pathway: str) -> tuple[str, str, str] | None:
        transfers = {
            "n_h_to_perchlorate": ("HT-NH-ClO4", r"N-H $\rightarrow$ ClO$_4^-$", "proton transfer"),
            "c_h_equivalent_to_perchlorate": ("HT-CH-ClO4", r"C-H $\rightarrow$ ClO$_4^-$", "proton transfer"),
            "c_h_short_alpha_to_perchlorate": ("HT-C2-ClO4", r"C2-$\alpha$-H $\rightarrow$ ClO$_4^-$", "proton transfer"),
            "c_h_long_alpha_to_perchlorate": ("HT-C3a-ClO4", r"C3-$\alpha$-H $\rightarrow$ ClO$_4^-$", "proton transfer"),
            "c_h_long_beta_to_perchlorate": ("HT-C3b-ClO4", r"C3-$\beta$-H $\rightarrow$ ClO$_4^-$", "proton transfer"),
        }
        return transfers.get(pathway)

    def direct_perchlorate_transfer(reaction: str) -> bool:
        left, right = reaction.split("->", 1)
        reactants = legacy.split_reaction_side(left)
        products = legacy.split_reaction_side(right)
        return (
            len(reactants) == 2
            and reactants.count(legacy.PERC_SMILES) == 1
            and len(products) == 2
            and products.count(legacy.HPERC_SMILES) == 1
        )

    selected = frame.copy()
    mapped = [canonical_transfer(str(pathway)) for pathway in selected["pathway"]]
    keep = [
        item is not None
        and (not str(pathway).endswith("_to_perchlorate") or direct_perchlorate_transfer(reaction))
        for item, pathway, reaction in zip(mapped, selected["pathway"], selected["reaction"])
    ]
    selected = selected[keep].copy()
    mapped = [item for item, retain in zip(mapped, keep) if retain]
    selected[["channel_id", "display_label", "reaction_class"]] = pd.DataFrame(
        mapped, index=selected.index
    )

    if exact_parent_reactions is not None and not exact_parent_reactions.empty:
        opening_map = {
            "break:C-N_bridge": ("RO-CN", "C-N-open", "C-N ring opening"),
            "break:C-N_equivalent": ("RO-CN", "C-N-open", "C-N ring opening"),
            "break:C-N_short_arc": ("RO-CN2", "C2-CN-open", "C-N ring opening"),
            "break:C-N_long_arc": ("RO-CN3", "C3-CN-open", "C-N ring opening"),
        }
        openings = exact_parent_reactions[
            (pd.to_numeric(exact_parent_reactions["molecularity"], errors="coerce") == 1)
            & exact_parent_reactions["operation"].isin(opening_map)
        ].copy()
        if not openings.empty:
            metadata = openings["operation"].map(opening_map)
            openings[["channel_id", "display_label", "reaction_class"]] = pd.DataFrame(
                metadata.tolist(), index=openings.index
            )
            selected = pd.concat([selected, openings], ignore_index=True, sort=False)

    # Parallel exact reactions contribute additively to the canonical channel.
    per_seed = selected.groupby(
        ["material", "channel_id", "display_label", "reaction_class",
         "temperature_K", "seed", "rate_unit"],
        as_index=False,
    ).agg(
        rate_constant=("rate_constant", "sum"),
        occurrence=("occurrence", "sum"),
        reaction_count=("reaction", "nunique"),
    )
    per_seed["log_seed_rate"] = np.log(per_seed["rate_constant"])

    rows = []
    for (material, channel_id), group in per_seed.groupby(["material", "channel_id"], sort=False):
        by_temperature = group.groupby("temperature_K", sort=True)
        summary = by_temperature.agg(
            mean_rate=("rate_constant", "mean"),
            log_rate_sem=("log_seed_rate", lambda values: float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0),
            rate_n=("rate_constant", "size"),
            reaction_count=("reaction_count", "max"),
        ).reset_index()
        summary["log_rate"] = np.log(summary["mean_rate"])
        x = 1000.0 / summary["temperature_K"].to_numpy(float)
        fit = linregress(x, summary["log_rate"].to_numpy(float)) if len(summary) >= 3 else None
        metadata = group.iloc[0]
        total_occurrence = int(group["occurrence"].sum())
        for row in summary.itertuples(index=False):
            x_value = 1000.0 / float(row.temperature_K)
            rows.append({
                "material": material,
                "channel_id": channel_id,
                "display_label": metadata["display_label"],
                "reaction_class": metadata["reaction_class"],
                "temperature_K": int(row.temperature_K),
                "x_1000_over_T_K": x_value,
                "mean_rate": float(row.mean_rate),
                "rate_unit": metadata["rate_unit"],
                "log_rate": float(row.log_rate),
                "log_rate_sem": float(row.log_rate_sem),
                "rate_n": int(row.rate_n),
                "fit_log_rate": float(fit.intercept + fit.slope * x_value) if fit else np.nan,
                "fit_slope": float(fit.slope) if fit else np.nan,
                "fit_intercept": float(fit.intercept) if fit else np.nan,
                "fit_ln_A_se": float(fit.intercept_stderr) if fit else np.nan,
                "fit_ea_kJ_mol": float(-fit.slope * 8.31446261815324) if fit else np.nan,
                "fit_ea_se_kJ_mol": float(fit.stderr * 8.31446261815324) if fit and fit.stderr is not None else np.nan,
                "fit_r2": float(fit.rvalue ** 2) if fit else np.nan,
                "reaction_count": int(row.reaction_count),
                "reaction_occurrence_total": total_occurrence,
                "valid_temperature_count": len(summary),
            })
    result = pd.DataFrame(rows, columns=columns).sort_values(
        ["material", "reaction_occurrence_total", "channel_id", "temperature_K"],
        ascending=[True, False, True, True],
    )
    write_frame(output / "plots" / "canonical_asite_arrhenius.csv", result)
    return result


INITIAL_PRODUCT_LABELS = {
    "n_h": "N-H−",
    "c_h_equivalent": "C-H−",
    "c_n_equivalent": "C-N-open",
    "c_n_bridge": "C-N-open",
    "c_c_equivalent": "C-C-open",
    "c_c_bridge": "C-C-open",
    "c_h_short_alpha": "C2-α-H−",
    "c_h_long_alpha": "C3-α-H−",
    "c_h_long_beta": "C3-β-H−",
    "c_n_short_arc": "C2-CN-open",
    "c_n_long_arc": "C3-CN-open",
    "c_c_short_arc": "C2-CC-open",
    "c_c_long_arc": "C3-CC-open",
}
INITIAL_PRODUCT_CATALOG = {
    "DAP-2": ["N-H−", "C-H−", "C-N-open", "C-C-open"],
    "PAP-2": ["N-H−", "C-H−", "C-N-open", "C-C-open"],
    "PAP-H2": [
        "N-H−", "C2-α-H−", "C3-α-H−", "C3-β-H−",
        "C2-CN-open", "C3-CN-open", "C2-CC-open", "C3-CC-open",
    ],
    "PAP-H4": [
        "N-H−", "C2-α-H−", "C3-α-H−", "C3-β-H−",
        "C2-CN-open", "C3-CN-open", "C2-CC-open", "C3-CC-open",
    ],
}


def make_initial_product_plot_table(
    selected: pd.DataFrame,
    frame_count: int,
    frame_fs: float,
    output: Path,
) -> pd.DataFrame:
    """Build full-grid parent survival and product yields as initial-site %."""
    times = np.arange(frame_count, dtype=float) * frame_fs / 1000.0
    seed_rows = []
    for (material, temperature, seed), group in selected.groupby(
        ["material", "temperature_K", "seed"], sort=True
    ):
        exits = group["exit_frame"].fillna(frame_count).to_numpy(int)
        labels = group["pathway"].map(INITIAL_PRODUCT_LABELS).fillna("").to_numpy(str)
        catalog = ["intact parent A", *INITIAL_PRODUCT_CATALOG[material]]
        for label in catalog:
            if label == "intact parent A":
                counts = np.asarray([(exits > frame).sum() for frame in range(frame_count)])
            else:
                counts = np.asarray([
                    ((exits <= frame) & (labels == label)).sum()
                    for frame in range(frame_count)
                ])
            seed_rows.append(pd.DataFrame({
                "material": material,
                "temperature_K": int(temperature),
                "seed": int(seed),
                "time_ps": times,
                "operation_label": label,
                "count": counts,
                "fraction_percent": counts / len(group) * 100.0,
            }))
    per_seed = pd.concat(seed_rows, ignore_index=True) if seed_rows else pd.DataFrame()
    if per_seed.empty:
        result = pd.DataFrame(columns=[
            "material", "temperature_K", "time_ps", "operation_label",
            "mean_count", "sem_count", "mean_percent", "sem_percent",
        ])
    else:
        result = per_seed.groupby(
            ["material", "temperature_K", "time_ps", "operation_label"],
            as_index=False,
        ).agg(
            mean_count=("count", "mean"),
            sem_count=(
                "count",
                lambda values: values.std(ddof=1) / np.sqrt(len(values))
                if len(values) > 1 else 0.0,
            ),
            mean_percent=("fraction_percent", "mean"),
            sem_percent=(
                "fraction_percent",
                lambda values: values.std(ddof=1) / np.sqrt(len(values))
                if len(values) > 1 else 0.0,
            ),
        )
    write_frame(output / "plots" / "species_time.csv", result)
    main_evo = result[
        result["material"].isin(("DAP-2", "PAP-2", "PAP-H2"))
        & (result["temperature_K"] == 1666)
    ].copy()
    write_frame(output / "plots" / "species_time_main_evo_1666K.csv", main_evo)
    return result


def analyse_event_support(
    event_structure_path: Path,
    output: Path,
    persistence_fs: int = 500,
) -> pd.DataFrame:
    """Build the plot-ready chemistry-to-local-support lag ECDF.

    The input is the audited, one-row-per-A-site event/structure join. Seed is
    the independent unit; the plotted curve is the equal-weight seed mean.
    """
    events = pd.read_csv(event_structure_path)
    lag_column = f"neighborhood_median_loss_{persistence_fs}fs_lag_ps"
    required = {"material", "temperature_K", "seed", "site", lag_column}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"event-support input missing columns {missing}: {event_structure_path}")
    selected = events[events["material"].isin(("DAP-2", "PAP-2", "PAP-H2"))].copy()
    duplicate = selected.duplicated(["material", "temperature_K", "seed", "site"])
    if duplicate.any():
        raise ValueError("event-support input contains duplicate A-site events")
    grid = np.round(np.arange(-15.0, 25.0 + 1.0e-9, 0.1), 1)
    seed_rows: list[dict[str, Any]] = []
    for (material, temperature, seed), group in selected.groupby(
        ["material", "temperature_K", "seed"], sort=True
    ):
        values = pd.to_numeric(group[lag_column], errors="coerce").dropna().to_numpy(float)
        if not len(values):
            raise ValueError(f"no observed {persistence_fs} fs support-loss lags for {material}/{seed}")
        chemistry_first = float(np.mean(values > 0.0))
        for lag_ps in grid:
            seed_rows.append({
                "material": material,
                "temperature_K": int(temperature),
                "seed": int(seed),
                "lag_ps": float(lag_ps),
                "cumulative_fraction": float(np.mean(values <= lag_ps)),
                "chemistry_first_fraction": chemistry_first,
                "events": int(len(values)),
            })
    by_seed = pd.DataFrame(seed_rows)
    write_frame(output / "audit" / f"chemistry_support_lag_ecdf_{persistence_fs}fs_by_seed.csv", by_seed)
    result = by_seed.groupby(
        ["material", "temperature_K", "lag_ps"], as_index=False
    ).agg(
        cumulative_fraction_mean=("cumulative_fraction", "mean"),
        cumulative_fraction_sem=(
            "cumulative_fraction",
            lambda values: values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0,
        ),
        chemistry_first_fraction_mean=("chemistry_first_fraction", "mean"),
        chemistry_first_fraction_min=("chemistry_first_fraction", "min"),
        chemistry_first_fraction_max=("chemistry_first_fraction", "max"),
        seed_count=("seed", "nunique"),
        events_per_seed_min=("events", "min"),
        events_per_seed_max=("events", "max"),
    )
    write_frame(output / "plots" / f"chemistry_support_lag_ecdf_{persistence_fs}fs.csv", result)
    return result


def load_kcl6_geometry_manifest(root: Path, temperature: int) -> dict[str, Any]:
    """Read one per-temperature K-Cl6 ledger manifest and verify its ledgers."""
    path = root / f"T{temperature}" / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != kcl6_geometry.SCHEMA or int(payload.get("temperature_K", -1)) != temperature:
        raise ValueError(f"unexpected K-Cl6 geometry manifest: {path}")
    for entry in payload["ledgers"]:
        ledger = root / entry["ledger"]["path"]
        if sha256_file(ledger) != entry["ledger"]["sha256"]:
            raise ValueError(f"K-Cl6 ledger hash differs from its manifest: {ledger}")
    return payload


def analyse_event_ordering(
    output: Path,
    settings: dict[str, Any],
    frame_fs: float,
) -> dict[str, pd.DataFrame]:
    """Chemistry-before-collapse ordering of A-site events (``event_ordering``).

    ``t_chem`` is the persistent first exit of each A site (the persistent
    item's ``persistent_exits_all_windows.csv``); ``t_support`` is the
    neighborhood median of persistent local K-Cl6 support-loss onsets read
    from the tracked geometry ledgers (``scripts/build_kcl6_geometry_ledger.py``).
    The primary windows and the chemistry x framework window grid come from
    the variant's ``event_ordering`` config block.  Random-pairing nulls are
    computed for the primary windows only and are supplementary controls.
    """
    exits_path = output / "audit" / "persistent_exits_all_windows.csv"
    if not exits_path.is_file():
        raise FileNotFoundError(f"run the persistent item first: {exits_path}")
    geometry_root = resolve_path(repository_root(), settings["geometry_root"])
    materials = tuple(settings["materials"])
    interval_fs = float(settings["sample_interval_fs"])
    endpoint = str(settings["neighborhood_endpoint"])
    primary = (int(settings["chemistry_persistence_fs"]), int(settings["framework_loss_fs"]))
    chemistry_windows = sorted({*map(int, settings["chemistry_windows_fs"]), primary[0]})
    framework_windows = sorted({*map(int, settings["framework_windows_fs"]), primary[1]})
    chemistry_frames = {}
    for window in chemistry_windows:
        frames = window / frame_fs
        if abs(frames - round(frames)) > 1.0e-9:
            raise ValueError(f"chemistry window {window} fs is not a multiple of {frame_fs} fs")
        chemistry_frames[window] = int(round(frames))
    nulls = settings.get("nulls", {})
    replicates = int(nulls.get("replicates", 0))
    exits = pd.read_csv(exits_path, usecols=[
        "material", "temperature_K", "seed", "site", "persistence_frames", "exit_frame", "censored",
    ])
    exits = exits[exits["material"].isin(materials) & exits["persistence_frames"].isin(chemistry_frames.values())]
    seed_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    for temperature in map(int, settings["temperatures_K"]):
        manifest = load_kcl6_geometry_manifest(geometry_root, temperature)
        for entry in manifest["ledgers"]:
            material, seed = str(entry["material"]), int(entry["seed"])
            if material not in materials:
                continue
            ledger = kcl6_geometry.load_ledger(geometry_root / entry["ledger"]["path"])
            trajectory = exits[
                (exits["material"] == material)
                & (exits["temperature_K"] == temperature)
                & (exits["seed"] == seed)
            ]
            rows, sites = event_ordering.trajectory_ordering(
                trajectory, ledger, chemistry_frames, framework_windows, interval_fs, frame_fs, endpoint,
            )
            identity = {"material": material, "temperature_K": temperature, "seed": seed}
            for row in rows:
                if (row["chemistry_window_fs"], row["framework_window_fs"]) == primary and replicates:
                    arrays = sites[primary]
                    rng = np.random.default_rng([
                        int(nulls["random_seed"]), temperature, seed, materials.index(material),
                    ])
                    draws = event_ordering.random_pairing_nulls(
                        arrays["onsets"], arrays["neighbors"], arrays["t_chem_frame"], rng, replicates, endpoint,
                    )
                    for name, values in draws.items():
                        row[f"null_{name}_mean"] = float(values.mean())
                        row[f"null_{name}_lo"] = float(np.percentile(values, 2.5))
                        row[f"null_{name}_hi"] = float(np.percentile(values, 97.5))
                seed_rows.append({**identity, **row})
            arrays = sites[primary]
            for site, (t_chem, t_support, lag) in enumerate(zip(
                arrays["t_chem_frame"], arrays["t_support_frame"], arrays["lag_ps"]
            )):
                site_rows.append({
                    **identity,
                    "site": site,
                    "t_chem_ps": t_chem * frame_fs / 1000.0,
                    "t_support_ps": t_support * frame_fs / 1000.0 if np.isfinite(t_support) else np.nan,
                    "support_right_censored": not np.isfinite(t_support),
                    "lag_ps": lag if np.isfinite(lag) else np.nan,
                    "chemistry_first": bool(lag > 0.0),
                })
    if not seed_rows:
        raise ValueError("event_ordering found no K-Cl6 ledgers for the configured materials")
    by_seed = pd.DataFrame(seed_rows).sort_values(
        ["temperature_K", "chemistry_window_fs", "framework_window_fs", "material", "seed"]
    )
    summary = event_ordering.summarize_by_group(
        by_seed, ["temperature_K", "chemistry_window_fs", "framework_window_fs", "framework_samples"]
    )
    summary["primary"] = (
        (summary["chemistry_window_fs"] == primary[0]) & (summary["framework_window_fs"] == primary[1])
    )
    outputs = {
        "event_ordering_sites": pd.DataFrame(site_rows),
        "event_ordering_by_seed": by_seed,
        "event_ordering_summary": summary,
    }
    for name, frame in outputs.items():
        write_named(output, name, frame)
    return outputs


def analyse_censored_ordering(
    trajectories: list[Trajectory], science: dict[str, Any], variant: dict[str, Any], output: Path,
) -> dict[str, pd.DataFrame]:
    """Compute persistent first exits and local support with censoring bounds."""
    settings = variant["event_ordering"]
    frame_fs = float(variant["persistent"]["frame_fs"])
    frame_count = int(variant["persistent"]["frame_count"])
    chemistry_fs = int(settings["chemistry_persistence_fs"])
    chemistry_frames = int(round(chemistry_fs / frame_fs))
    if chemistry_frames * frame_fs != chemistry_fs:
        raise ValueError("chemical persistence is not a multiple of the trajectory frame spacing")
    geometry_root = resolve_path(repository_root(), settings["geometry_root"])
    geometry_manifests: dict[int, dict[str, Any]] = {}
    raw_rows: list[dict[str, Any]] = []
    check_rows: list[dict[str, Any]] = []
    sites_by_seed: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    if len(trajectories) != int(variant["expected"]["selected_trajectories"]):
        raise ValueError("trajectory count does not match the variant manifest")
    for trajectory in trajectories:
        payload = {
            "material": trajectory.material, "temperature": trajectory.temperature,
            "seed": trajectory.seed, "dump": str(trajectory.dump),
            "formula": science["materials"][trajectory.material]["parent_formula"],
            "cutoff_mult": float(variant["reacnet"]["ase_cutoff_mult"]),
            "thresholds": [chemistry_frames], "frame_count": frame_count, "frame_fs": frame_fs,
        }
        rows, check = legacy.analyze_trajectory(payload)
        if int(check["site_count"]) != int(variant["expected"]["sites_per_trajectory"]):
            raise ValueError("A-site count does not match the variant manifest")
        raw_rows.extend(rows)
        check_rows.append(check)
        if trajectory.temperature not in geometry_manifests:
            geometry_manifests[trajectory.temperature] = load_kcl6_geometry_manifest(geometry_root, trajectory.temperature)
        entries = [entry for entry in geometry_manifests[trajectory.temperature]["ledgers"]
                   if str(entry["material"]) == trajectory.material and int(entry["seed"]) == trajectory.seed]
        if len(entries) != 1:
            raise ValueError("expected one matching K-Cl6 geometry ledger per trajectory")
        if entries[0]["nvt_trajectory"]["sha256"] != sha256_file(trajectory.dump.resolve()):
            raise ValueError("K-Cl6 and chemical ledgers refer to different NVT trajectories")
        ledger = kcl6_geometry.load_ledger(geometry_root / entries[0]["ledger"]["path"])
        if ledger["neighborhood_k_rows"].shape[1] != 8:
            raise ValueError("expected eight fixed K-Cl6 neighbors for every A site")
        sites, summary = event_ordering.censor_aware_trajectory_ordering(
            pd.DataFrame(rows), ledger, chemistry_frames, int(settings["framework_loss_fs"]),
            float(settings["sample_interval_fs"]), frame_fs, frame_count,
        )
        identity = {"material": trajectory.material, "temperature_K": trajectory.temperature, "seed": trajectory.seed}
        for key, value in identity.items():
            sites[key] = value
        sites_by_seed.append(sites)
        summaries.append({**identity, **summary})
    raw = pd.DataFrame(raw_rows).sort_values(["material", "temperature_K", "seed", "site"])
    outputs = {
        "persistent_exits_all_windows": raw,
        "persistent_exits": legacy.classify_selected(raw.copy(), science),
        "persistent_checks": pd.DataFrame(check_rows),
        "event_ordering_censored_sites": pd.concat(sites_by_seed, ignore_index=True),
        "event_ordering_censored_by_seed": pd.DataFrame(summaries),
    }
    for name, frame in outputs.items():
        write_named(output, name, frame)
    return outputs


def analyse_bx6_inset(
    per_site_path: Path,
    output: Path,
    persistence_ps: float = 0.1,
    minimum_supported_fraction: float = 0.1,
) -> pd.DataFrame:
    """Build the plot-ready persistent BX6 excess-CShM inset table."""
    source = pd.read_csv(per_site_path)
    required = {
        "material", "temperature_K", "seed", "k_row", "time_ps",
        "geometry_complete", "excess_cshm",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"BX6 inset input missing columns {missing}: {per_site_path}")
    source = source[
        source["material"].isin(("DAP-2", "PAP-2", "PAP-H2"))
        & (source["temperature_K"] == 1666)
    ].copy()
    times = np.sort(source["time_ps"].unique())
    if len(times) < 2:
        raise ValueError(f"BX6 inset input requires at least two time points: {per_site_path}")
    time_step_ps = float(np.median(np.diff(times)))
    persistence_samples = int(round(persistence_ps / time_step_ps)) + 1
    rows: list[dict[str, Any]] = []
    for (material, seed, k_row), group in source.groupby(
        ["material", "seed", "k_row"], sort=True
    ):
        group = group.sort_values("time_ps")
        failed = ~group["geometry_complete"].astype(bool).to_numpy()
        onset: float | None = None
        for index in range(len(failed) - persistence_samples + 1):
            if failed[index:index + persistence_samples].all():
                onset = float(group["time_ps"].iloc[index])
                break
        for record in group.itertuples(index=False):
            persistent_complete = onset is None or float(record.time_ps) < onset
            rows.append({
                "material": material,
                "seed": int(seed),
                "k_row": int(k_row),
                "time_ps": float(record.time_ps),
                "persistent_complete": persistent_complete,
                "excess_cshm": float(record.excess_cshm) if persistent_complete else np.nan,
            })
    site = pd.DataFrame(rows)
    by_seed = site.groupby(["material", "seed", "time_ps"], as_index=False).agg(
        bx6_count=("persistent_complete", "sum"),
        bx6_cshm_median=("excess_cshm", "median"),
    )
    summary = by_seed.groupby(["material", "time_ps"], as_index=False).agg(
        bx6_count_mean=("bx6_count", "mean"),
        bx6_cshm_median_mean=("bx6_cshm_median", "mean"),
        bx6_cshm_median_sem=(
            "bx6_cshm_median",
            lambda values: values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0,
        ),
    )
    fixed_denominator = int(source.groupby(["material", "seed"])["k_row"].nunique().max())
    summary["plot_supported"] = summary["bx6_count_mean"] >= (
        fixed_denominator * minimum_supported_fraction
    )
    summary.loc[
        ~summary["plot_supported"], ["bx6_cshm_median_mean", "bx6_cshm_median_sem"]
    ] = np.nan
    write_frame(output / "plots" / "bx6_geometry_main_evo_1666K.csv", summary)
    return summary


def write_main_evo_analysis_manifest(
    output: Path,
    input_manifest: Path,
    config_path: Path,
    structures_path: Path,
    event_structure_path: Path,
    bx6_geometry_path: Path,
) -> None:
    """Record stable provenance for the three plot-ready main-evo inputs."""
    plot_files = (
        output / "plots" / "species_time_main_evo_1666K.csv",
        output / "plots" / "chemistry_support_lag_ecdf_500fs.csv",
        output / "plots" / "bx6_geometry_main_evo_1666K.csv",
    )
    missing = [str(path) for path in plot_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"main-evo plot-ready tables are missing: {missing}")
    payload = {
        "schema_version": 1,
        "analysis_entrypoint": file_record(Path(__file__), root=repository_root()),
        "input_manifest": file_record(input_manifest),
        "config": file_record(config_path),
        "structures_manifest": file_record(structures_path),
        "event_structure_input": file_record(event_structure_path),
        "bx6_geometry_input": file_record(bx6_geometry_path),
        "outputs": [file_record(path, root=output) for path in plot_files],
        "scientific_contract": {
            "temperature_K": 1666,
            "chemical_persistence_fs": 500,
            "support_persistence_fs": 500,
            "support_endpoint": (
                "median persistent-loss onset across the eight fixed neighboring "
                "K(ClO4)6 units"
            ),
            "aggregation": "A sites to seed ECDF; equal-weight mean across three seeds",
            "bx6_inset": (
                "geometry-only BX6 excess CShM sampled every 0.5 ps; a unit leaves the "
                "retained set at its first incomplete sample; values are plot-ready "
                "only while at least 10% of the fixed 192-shell denominator remains"
            ),
            "claim_limit": "local K-Cl6 coordination support, not bulk framework collapse",
        },
    }
    atomic_write_json(output / "main_evo_analysis_manifest.json", payload)


def analyse_persistent(
    trajectories: list[Trajectory],
    science: dict[str, Any],
    variant: dict[str, Any],
    metadata: dict[str, Any],
    output: Path,
) -> dict[str, pd.DataFrame]:
    args = namespace_for(variant, metadata, output, science)
    thresholds = args.thresholds
    raw_rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for trajectory in trajectories:
        payload = {
            "material": trajectory.material,
            "temperature": trajectory.temperature,
            "seed": trajectory.seed,
            "dump": str(trajectory.dump),
            "formula": science["materials"][trajectory.material]["parent_formula"],
            "cutoff_mult": args.cutoff_mult,
            "thresholds": thresholds,
            "frame_count": args.frame_count,
            "frame_fs": args.frame_fs,
        }
        rows, check = legacy.analyze_trajectory(payload)
        raw_rows.extend(rows)
        checks.append(check)
    raw = pd.DataFrame(raw_rows).sort_values(
        ["material", "temperature_K", "seed", "site", "persistence_frames"]
    )
    selected = legacy.classify_selected(
        raw[raw["persistence_frames"] == int(variant["persistent"]["persistence_frames"])].copy(),
        science,
    )
    rates, survival = legacy.survival_rates(
        selected,
        args.frame_count,
        args.frame_fs,
        args.lower_fraction,
        args.upper_fraction,
        args.minimum_points,
    )
    arrhenius = legacy.arrhenius_table(
        rates, args.bootstrap_samples, args.random_seed, args.minimum_temperatures
    )
    operations, entropy, branching = legacy.operation_tables(selected)
    propensity = legacy.site_propensity(selected)
    sensitivity, comparison = legacy.sensitivity_tables(raw, args)
    outputs = {
        "persistent_exits_all_windows": raw,
        "persistent_exits": selected,
        "persistent_checks": pd.DataFrame(checks),
        "rates": rates,
        "survival": survival,
        "arrhenius": arrhenius,
        "operations": operations,
        "operation_entropy": entropy,
        "branching": branching,
        "site_propensity": propensity,
        "sensitivity": sensitivity,
        "window_comparison": comparison,
    }
    for name, frame in outputs.items():
        write_named(output, name, frame)
    make_arrhenius_plot_table(rates, output)
    make_initial_product_plot_table(
        selected,
        int(variant["persistent"]["frame_count"]),
        float(variant["persistent"]["frame_fs"]),
        output,
    )
    return outputs



def analyse_asite_perchlorate(
    trajectories: list[Trajectory],
    science: dict[str, Any],
    args: SimpleNamespace,
    output: Path,
) -> pd.DataFrame:
    """Fit direct A-site plus perchlorate ReacNet rates across temperature.

    The reaction definition is intentionally narrower than generic pathway
    analysis: the reactant side must contain exactly one intact material
    parent A-site species and one perchlorate species.  Product identity is
    retained in the reaction string but is not used to select the channel.
    """
    from _lib.legacy_species import role_for
    from pathway_classifier import classify_pathway_details

    perchlorate = "[O][Cl]([O])([O])[O]"
    rows: list[dict[str, Any]] = []
    for trajectory in trajectories:
        species_path = trajectory.dump.with_suffix(trajectory.dump.suffix + ".species")
        reaction_path = trajectory.dump.with_suffix(trajectory.dump.suffix + ".reactionabcd")
        if not species_path.is_file() or not reaction_path.is_file():
            continue
        _, species = legacy.read_species(species_path)
        formula = science["materials"][trajectory.material]["parent_formula"]
        parents = [
            (float(np.sum(series)), smiles)
            for smiles, series in species.items()
            if role_for(smiles, formula) == "parent_A"
        ]
        if not parents:
            continue
        parent = max(parents)[1]
        rates = legacy.calculate_rate(
            species_path,
            reaction_path,
            legacy.get_cell(trajectory.dump),
            args.timestep_fs,
            max_stat=args.minimum_occurrence - 1,
        )
        for reaction, (rate, occurrence) in rates.items():
            left, _ = reaction.split("->", 1)
            reactants = legacy.split_reaction_side(left)
            if (
                reactants.count(parent) != 1
                or reactants.count(perchlorate) != 1
            ):
                continue
            material_config = science["materials"][trajectory.material]
            details = classify_pathway_details(
                reaction,
                material_config["parent_formula"],
                material_config["topology"],
                material_config["b_site"],
                parent_smiles={parent},
            )
            rows.append(
                {
                    "material": trajectory.material,
                    "temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "parent_smiles": parent,
                    "perchlorate_smiles": perchlorate,
                    "reaction": reaction,
                    "rate_constant": float(rate),
                    "rate_unit": legacy.rate_unit(len(reactants)),
                    "molecularity": len(reactants),
                    "occurrence": int(occurrence),
                    "operation": str(details.get("operation", "")),
                    "pathway": str(details.get("pathway", "")),
                    "definition": "parent A + ClO4 on reactant side; additional co-reactants retained",
                }
            )
    raw = pd.DataFrame(rows, columns=["material", "temperature_K", "seed", "parent_smiles",
        "perchlorate_smiles", "reaction", "rate_constant", "rate_unit", "molecularity",
        "occurrence", "operation", "pathway", "definition"])
    audit_path = output / "audit" / "asite_perchlorate_rates.csv"
    write_frame(audit_path, raw)
    columns = [
        "material", "reaction", "temperature_K", "seed", "rate_constant",
        "rate_unit", "occurrence", "x_1000_over_T_K", "log_rate",
        "log_rate_sem", "rate_n", "fit_log_rate", "fit_slope", "fit_intercept",
        "fit_ln_A", "fit_A", "fit_ea_kJ_mol", "fit_ea_se_kJ_mol",
        "fit_r2", "reaction_occurrence_total",
        "rank_by_occurrence", "valid_temperature_count", "definition",
        "channel_family", "channel_rank", "channel_id", "operation_label",
        "operation", "pathway",
    ]
    if raw.empty:
        result = pd.DataFrame(columns=columns)
        write_frame(output / "plots" / "asite_arrhenius.csv", result)
        return result

    fits: list[dict[str, Any]] = []
    for (material, reaction), group in raw.groupby(["material", "reaction"], sort=False):
        valid = group[
            (pd.to_numeric(group["rate_constant"], errors="coerce") > 0)
            & np.isfinite(pd.to_numeric(group["rate_constant"], errors="coerce"))
        ].copy()
        temperatures = sorted(valid["temperature_K"].unique())
        if len(temperatures) < 3:
            continue
        x = 1000.0 / valid["temperature_K"].to_numpy(float)
        y = np.log(valid["rate_constant"].to_numpy(float))
        fit = linregress(x, y)
        fits.append(
            {
                "material": material,
                "reaction": reaction,
                "fit_slope": float(fit.slope),
                "fit_intercept": float(fit.intercept),
                "fit_ln_A": float(fit.intercept),
                "fit_A": float(np.exp(fit.intercept)),
                # x = 1000/T, so the slope is -Ea/(R*1000).  R in
                # J mol^-1 K^-1 therefore gives Ea in kJ mol^-1 directly
                # after multiplying by R; dividing by 1000 here would
                # introduce an extra factor of 10^-3.
                "fit_ea_kJ_mol": float(-fit.slope * 8.31446261815324),
                "fit_ea_se_kJ_mol": float(
                    fit.stderr * 8.31446261815324
                ) if fit.stderr is not None else np.nan,
                "fit_r2": float(fit.rvalue ** 2),
                "reaction_occurrence_total": int(valid["occurrence"].sum()),
                "valid_temperature_count": len(temperatures),
            }
        )
    fit_table = pd.DataFrame(fits)
    if fit_table.empty:
        result = pd.DataFrame(columns=columns)
        write_frame(output / "plots" / "asite_arrhenius.csv", result)
        return result
    fit_table["rank_by_occurrence"] = fit_table.groupby("material")[
        "reaction_occurrence_total"
    ].rank(method="first", ascending=False).astype(int)
    result = raw.merge(fit_table, on=["material", "reaction"], how="inner")
    result["x_1000_over_T_K"] = 1000.0 / result["temperature_K"].astype(float)
    result["log_rate"] = np.log(result["rate_constant"].astype(float))
    sem_table = result.groupby(
        ["material", "reaction", "temperature_K"], as_index=False
    )["log_rate"].agg(
        log_rate_sem=lambda values: (
            float(values.std(ddof=1) / np.sqrt(values.notna().sum()))
            if values.notna().sum() > 1 else 0.0
        ),
        rate_n="count",
    )
    result = result.merge(
        sem_table, on=["material", "reaction", "temperature_K"], how="left"
    )
    result["fit_log_rate"] = (
        result["fit_intercept"] + result["fit_slope"] * result["x_1000_over_T_K"]
    )

    def channel_family(operation: str, pathway: str) -> str:
        if pathway == "n_h_to_perchlorate":
            return "PT-NH-ClO4"
        if pathway == "c_h_short_alpha_to_perchlorate":
            return "PT-C2-ClO4"
        if pathway == "c_h_long_alpha_to_perchlorate":
            return "PT-C3a-ClO4"
        if pathway == "c_h_long_beta_to_perchlorate":
            return "PT-C3b-ClO4"
        if "H-:N" in operation and "H-:C" in operation:
            return "NH+CH"
        if "H-:N" in operation or operation.startswith("H-:N"):
            return "NH"
        if "H-:C" in operation or operation.startswith("H-:C"):
            return "CH"
        if "C-N" in operation:
            return "CN-open"
        if "C-C" in operation:
            return "CC-open"
        if "external" in operation:
            return "ClO4-adduct"
        return "A-ClO4"

    label_map = {
        "PT-NH-ClO4": "NH -> ClO4",
        "PT-C2-ClO4": "CH(C2-alpha) -> ClO4",
        "PT-C3a-ClO4": "CH(C3-alpha) -> ClO4",
        "PT-C3b-ClO4": "CH(C3-beta) -> ClO4",
        "NH": "NH",
        "CH": "CH",
        "NH+CH": "NH+CH",
        "CN-open": "C-N open",
        "CC-open": "C-C open",
        "ClO4-adduct": "ClO4 adduct",
        "A-ClO4": "A-ClO4",
    }
    unique = result.drop_duplicates(["material", "reaction"]).sort_values(
        ["material", "channel_family", "reaction_occurrence_total"],
        ascending=[True, True, False],
    ) if "channel_family" in result else None
    result["channel_family"] = [
        channel_family(operation, pathway)
        for operation, pathway in zip(result["operation"], result["pathway"])
    ]
    unique = result.drop_duplicates(["material", "reaction"]).sort_values(
        ["material", "channel_family", "reaction_occurrence_total"],
        ascending=[True, True, False],
    )
    unique["channel_rank"] = unique.groupby(
        ["material", "channel_family"]
    ).cumcount() + 1
    rank_map = {
        (material, reaction): int(rank)
        for material, reaction, rank in zip(
            unique["material"], unique["reaction"], unique["channel_rank"]
        )
    }
    result["channel_rank"] = [
        rank_map[(material, reaction)]
        for material, reaction in zip(result["material"], result["reaction"])
    ]
    result["channel_id"] = [
        family if family.startswith("PT-") else f"{family}-{rank:02d}"
        for family, rank in zip(result["channel_family"], result["channel_rank"])
    ]
    result["operation_label"] = [
        label_map.get(family, family) for family in result["channel_family"]
    ]
    result = result[columns].sort_values(
        ["material", "rank_by_occurrence", "temperature_K", "seed", "reaction"]
    )
    write_frame(output / "plots" / "asite_arrhenius.csv", result)
    return result


def analyse_pathways(
    trajectories: list[Trajectory],
    science: dict[str, Any],
    selected: pd.DataFrame,
    output: Path,
    args: SimpleNamespace,
) -> dict[str, pd.DataFrame]:
    exact = legacy.exact_parent_reactions(trajectories, science, selected, args)
    canonical = exact[
        exact.apply(
            lambda row: (
                row["operation"] in legacy.CANONICAL_CN_OPERATIONS.get(row["material"], ())
                or row["operation"] in legacy.CANONICAL_H_OPERATIONS.get(row["material"], ())
            ),
            axis=1,
        )
    ].copy()
    if not canonical.empty:
        products = canonical["reaction"].str.split("->", n=1).str[1]
        canonical["hydrogen_mechanism"] = [
            "homolysis" if "[H]" in legacy.split_reaction_side(product)
            else "proton_transfer" if pathway.endswith("_to_perchlorate")
            else "unresolved_transfer_or_loss"
            for product, pathway in zip(products, canonical["pathway"])
        ]
        canonical.loc[
            canonical["operation"].isin(
                operation
                for values in legacy.CANONICAL_CN_OPERATIONS.values()
                for operation in values
            ),
            "hydrogen_mechanism",
        ] = "not_applicable"
    outputs: dict[str, pd.DataFrame] = {
        "exact_parent_reactions": exact,
        "canonical_a_site_channels": canonical,
    }
    if not exact.empty:
        rates, arrhenius, branching, primary = legacy.standard_h2hpz_tables(exact, args)
        direct, direct_summary = legacy.direct_perchlorate_transfers(
            trajectories, science, selected, args
        )
        observed = legacy.observed_h2hpz_species(
            trajectories, science, selected, primary, args
        )
        outputs.update(
            {
                "h2hpz_primary_pathway_rates": rates,
                "h2hpz_primary_pathway_arrhenius": arrhenius,
                "h2hpz_primary_pathway_branching": branching,
                "h2hpz_primary_species": primary,
                "h2hpz_direct_perchlorate_transfers": direct,
                "h2hpz_direct_perchlorate_summary": direct_summary,
                "h2hpz_observed_species": observed,
            }
        )
    for name, frame in outputs.items():
        write_named(output, name, frame)
    if "h2hpz_primary_pathway_arrhenius" in outputs:
        write_frame(
            output / "plots" / "pathway_arrhenius.csv",
            outputs["h2hpz_primary_pathway_arrhenius"],
        )
    if "h2hpz_primary_pathway_branching" in outputs:
        write_frame(
            output / "plots" / "pathway_branching.csv",
            outputs["h2hpz_primary_pathway_branching"],
        )
    if "h2hpz_direct_perchlorate_summary" in outputs:
        write_frame(
            output / "plots" / "transfer_summary.csv",
            outputs["h2hpz_direct_perchlorate_summary"],
        )
    if not exact.empty and (output / "plots" / "asite_arrhenius.csv").is_file():
        make_canonical_asite_arrhenius_table(
            pd.read_csv(output / "plots" / "asite_arrhenius.csv"), output, exact
        )
    return outputs


def analyse_polyhedra(
    records: list[dict[str, Any]],
    trajectories: list[Trajectory],
    manifest_path: Path,
    structures_path: Path,
    science: dict[str, Any],
    output: Path,
    run_parameters: dict[str, Any],
) -> pd.DataFrame:
    """Compute conservative high-T shell descriptors on ReacNet-eligible frames."""
    from _lib import legacy_npt300 as nptlib

    if not structures_path.is_file() or structures_path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty structures manifest: {structures_path}")
    if structures_path.suffix.lower() == ".json":
        structures = json.loads(structures_path.read_text(encoding="utf-8"))
    else:
        structures = yaml.safe_load(structures_path.read_text(encoding="utf-8"))
    interval_fs = float(run_parameters.get("polyhedra_interval_fs", 1000.0))
    trajectory_timestep_fs = float(run_parameters.get("trajectory_timestep_fs", 0.1))
    route_stride = int(run_parameters.get("stepinterval", 1))
    rows = []
    sampling_records = []
    sampled_paths = []
    material_contexts = {}
    for record, trajectory in zip(records, trajectories):
        material = trajectory.material
        if material not in material_contexts:
            item = structures["materials"][material]
            elements = list(item["elements_by_lammps_type"])
            a_fragments, x_fragments, _, _ = nptlib.build_fragments(
                material,
                Path(item["supercell_cif"]),
                Path(item["lammps_data"]),
                elements,
            )
            a_indices = set(
                np.concatenate([fragment.indices for fragment in a_fragments]).tolist()
            )
            b_symbol = science["materials"][material]["b_site"]
            b_type = elements.index("K" if b_symbol == "K" else "N") + 1
            a_batch = nptlib.fragment_batch(a_fragments)
            x_batch = nptlib.fragment_batch(x_fragments)
            sites, symbols = legacy.initial_a_sites(
                trajectory.dump,
                science["materials"][material]["parent_formula"],
                float(run_parameters.get("ase_cutoff_mult", 1.2)),
            )
            heavy_sites = [
                [atom for atom in site if symbols[atom] in {"C", "N"}]
                for site in sites
            ]
            material_contexts[material] = {
                "item": item,
                "elements": elements,
                "a_fragments": a_fragments,
                "x_fragments": x_fragments,
                "a_indices": a_indices,
                "b_symbol": b_symbol,
                "b_type": b_type,
                "a_batch": a_batch,
                "x_batch": x_batch,
                "heavy_sites": heavy_sites,
            }
        context = material_contexts[material]
        item = context["item"]
        elements = context["elements"]
        a_fragments = context["a_fragments"]
        x_fragments = context["x_fragments"]
        a_indices = context["a_indices"]
        b_symbol = context["b_symbol"]
        b_type = context["b_type"]
        a_batch = context["a_batch"]
        x_batch = context["x_batch"]
        heavy_sites = context["heavy_sites"]
        route_file = trajectory.dump.with_suffix(trajectory.dump.suffix + ".route")
        species_file = trajectory.dump.with_suffix(trajectory.dump.suffix + ".species")
        frame_count = len(legacy.read_species(species_file)[0])
        routes = legacy.read_routes(route_file, {atom for site in heavy_sites for atom in site})
        parents = [
            max(
                Counter(routes[atom][0][1] for atom in heavy).items(),
                key=lambda item: (item[1], len(item[0]), item[0]),
            )[0]
            for heavy in heavy_sites
        ]
        frame_fs = float(run_parameters.get("frame_fs", trajectory_timestep_fs * 100.0))
        sample_stride = max(1, int(round(interval_fs / frame_fs)))
        sample_route_indices = [
            min(frame_count - 1, raw_index // route_stride)
            for raw_index in range(0, frame_count, sample_stride)
        ]
        sampled_routes = {}
        for atom in sorted(routes):
            changes = routes[atom]
            starts = [int(start) for start, _ in changes]
            sampled_routes[atom] = [
                changes[max(0, bisect_right(starts, route_index) - 1)][1]
                for route_index in sample_route_indices
            ]
        sampled_dump = trajectory.dump
        if sample_stride > 1:
            import os
            fd, sampled_name = tempfile.mkstemp(
                prefix="polyhedra-sample-", suffix=".lammpstrj"
            )
            os.close(fd)
            sampled_dump = Path(sampled_name)
            sample_lammps_dump(trajectory.dump, sampled_dump, sample_stride)
            sampled_paths.append(sampled_dump)
        sampling_records.append({
            "material": trajectory.material,
            "temperature_K": trajectory.temperature,
            "seed": trajectory.seed,
            "stride": sample_stride,
            "source": str(trajectory.dump),
            "sampled": str(sampled_dump),
        })
        first_frame = next(nptlib.iter_lammps_dump(sampled_dump))
        x_first, _ = nptlib.batch_centers(first_frame, x_batch)
        b_candidates = np.flatnonzero(first_frame.atom_types == b_type)
        if b_symbol != "K":
            b_candidates = np.asarray(
                [index for index in b_candidates if index not in a_indices],
                dtype=int,
            )
        b_first = first_frame.positions[b_candidates]
        b_distances = ((b_first[:, None, :] - x_first[None, :, :]) @ np.linalg.inv(first_frame.cell))
        b_distances -= np.rint(b_distances)
        b_distances = np.linalg.norm(b_distances @ first_frame.cell, axis=2)
        b_sorted = np.sort(b_distances, axis=1)
        b_cutoff = float(np.mean((b_sorted[:, 5] + b_sorted[:, 6]) / 2.0))
        for sampled_index, frame in enumerate(nptlib.iter_lammps_dump(sampled_dump)):
            raw_index = sampled_index * sample_stride
            time_fs = frame.timestep * trajectory_timestep_fs
            route_position = min(sampled_index, len(sample_route_indices) - 1)
            eligible_a = []
            for heavy, parent in zip(heavy_sites, parents):
                eligible_a.append(
                    all(sampled_routes[atom][route_position] == parent for atom in heavy)
                )
            x_centers, _ = nptlib.batch_centers(frame, x_batch)
            b_centers = frame.positions[b_candidates]
            def metric(centers: np.ndarray, count: int, cutoff: float) -> tuple[float, float]:
                delta = (x_centers[None, :, :] - centers[:, None, :]) @ np.linalg.inv(frame.cell)
                delta -= np.rint(delta)
                distance = np.linalg.norm(delta @ frame.cell, axis=2)
                nearest = np.sort(distance, axis=1)[:, :count]
                return float(np.mean(nearest.std(axis=1) / nearest.mean(axis=1))), float(
                    np.mean(np.sum(distance <= cutoff, axis=1) == count)
                )
            eligible_fraction = float(np.mean(eligible_a))
            if not any(eligible_a):
                rows.append(
                    {
                        "material": material,
                        "temperature_K": trajectory.temperature,
                        "seed": trajectory.seed,
                        "time_ps": time_fs / 1000.0,
                        "eligible_sites": 0,
                        "eligible_fraction": 0.0,
                        "ax12_distortion": 0.0,
                        "ax12_population_distortion": 0.0,
                        "ax12_cn12_fraction": 0.0,
                        "bx6_distortion": 0.0,
                        "bx6_population_distortion": 0.0,
                        "bx6_cn6_fraction": 0.0,
                        "bx_cutoff_A": b_cutoff,
                        "eligibility_rule": "A heavy-atom parent route intact; fixed ClO4 molecular topology; zero after eligible-site exhaustion",
                    }
                )
                continue
            a_delta = (x_centers[None, :, :] - nptlib.batch_centers(frame, a_batch)[0][:, None, :]) @ np.linalg.inv(frame.cell)
            a_delta -= np.rint(a_delta)
            a_distance = np.linalg.norm(a_delta @ frame.cell, axis=2)
            a_nearest = np.sort(a_distance, axis=1)[:, :12]
            eligible_distance = a_nearest[np.asarray(eligible_a, dtype=bool)]
            ax12_distortion = float(
                np.mean(eligible_distance.std(axis=1) / eligible_distance.mean(axis=1))
            )
            ax12_complete = float(
                np.mean(np.sum(eligible_distance <= 8.0, axis=1) == 12)
            )
            bx6_distortion, bx6_complete = metric(b_centers, 6, b_cutoff)
            rows.append(
                {
                    "material": material,
                    "temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "time_ps": time_fs / 1000.0,
                    "eligible_sites": int(sum(eligible_a)),
                    "eligible_fraction": eligible_fraction,
                    "ax12_distortion": ax12_distortion,
                    "ax12_population_distortion": eligible_fraction * ax12_complete * ax12_distortion,
                    "ax12_cn12_fraction": ax12_complete,
                    "bx6_distortion": bx6_distortion,
                    "bx6_population_distortion": eligible_fraction * bx6_complete * bx6_distortion,
                    "bx6_cn6_fraction": bx6_complete,
                    "bx_cutoff_A": b_cutoff,
                    "eligibility_rule": "A heavy-atom parent route intact; fixed ClO4 molecular topology",
                }
            )
    for sampled_path in sampled_paths:
        sampled_path.unlink(missing_ok=True)
    frame = pd.DataFrame(rows)
    write_named(output, "polyhedra", frame)
    atomic_write_json(output / "audit" / "polyhedra_sampling.json", {
        "interval_fs": interval_fs,
        "frame_fs": float(run_parameters.get("frame_fs", trajectory_timestep_fs * 100.0)),
        "records": sampling_records,
        "reader": "awk state machine; selected frames retain original LAMMPS headers and coordinates",
    })
    value_columns = [
        "eligible_sites", "eligible_fraction", "ax12_distortion",
        "ax12_population_distortion", "ax12_cn12_fraction", "bx6_distortion",
        "bx6_population_distortion", "bx6_cn6_fraction",
        "bx_cutoff_A",
    ]
    plot_rows = []
    for keys, group in frame.groupby(["material", "temperature_K", "time_ps"], sort=True):
        row = {
            "material": keys[0],
            "temperature_K": keys[1],
            "time_ps": keys[2],
            "observations": len(group),
            "eligibility_rule": str(group["eligibility_rule"].iloc[0]),
        }
        for column in value_columns:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{column}_sem"] = (
                float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
            )
        plot_rows.append(row)
    write_frame(output / "plots" / "polyhedra.csv", pd.DataFrame(plot_rows))
    return frame


def analyse_qa(
    records: list[dict[str, Any]], manifest_path: Path, output: Path
) -> pd.DataFrame:
    """Write compact per-record input/sidecar QA without scientific transforms."""
    rows = []
    for record in records:
        sidecars = record.get("sidecars") or {}
        rows.append({
            "campaign": record["campaign"],
            "model": record["model"],
            "variant": record["variant"],
            "material": record["material"],
            "temperature_K": int(record["temperature_K"]),
            "seed": int(record["seed"]),
            "trajectory": str(record["trajectory"]),
            "trajectory_bytes": int((record.get("trajectory") or {}).get("bytes", 0))
                if isinstance(record.get("trajectory"), dict) else None,
            "sidecar_roles": ",".join(sorted(sidecars)),
            "sidecar_count": len(sidecars),
            "returncode": int(record.get("returncode", 0)),
            "status": str(record.get("status", "unknown")),
            "input_manifest": str(manifest_path),
        })
    frame = pd.DataFrame(rows).sort_values(
        ["material", "temperature_K", "seed"]
    )
    write_named(output, "qa", frame)
    write_frame(output / "plots" / "qa.csv", frame)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--items", default="all")
    parser.add_argument("--top-species", type=int, default=3)
    parser.add_argument("--product-species-config")
    parser.add_argument("--channel-fit-input")
    parser.add_argument("--channel-fit-source-manifest")
    parser.add_argument("--revision-threshold-input")
    parser.add_argument("--revision-rates-input")
    parser.add_argument("--revision-fit-range")
    parser.add_argument("--polyhedra-interval-fs", type=float, default=1000.0)
    parser.add_argument("--trajectory-timestep-fs", type=float, default=0.1)
    parser.add_argument("--event-structure-input")
    parser.add_argument("--bx6-geometry-input")
    parser.add_argument("--isotope-comparison-config")
    parser.add_argument("--isotope-control-rates")
    parser.add_argument("--isotope-test-rates")
    parser.add_argument("--isotope-mixed-rates")
    parser.add_argument("--isotope-control-rate-manifest")
    parser.add_argument("--isotope-test-rate-manifest")
    parser.add_argument("--isotope-mixed-rate-manifest")
    parser.add_argument("--isotope-control-direct-rates")
    parser.add_argument("--isotope-test-direct-rates")
    parser.add_argument("--isotope-control-direct-manifest")
    parser.add_argument("--isotope-test-direct-manifest")
    parser.add_argument("--isotope-control-direct-coverage")
    parser.add_argument("--isotope-test-direct-coverage")
    parser.add_argument("--isotope-exit-ledger")
    parser.add_argument("--isotope-destination-ledger")
    parser.add_argument("--isotope-event-analysis-manifest")
    parser.add_argument("--isotope-deviation-input")
    parser.add_argument("--isotope-deviation-config")
    parser.add_argument("--isotope-coverage-rates")
    parser.add_argument("--isotope-coverage-manifest")
    return parser.parse_args()


def verify_isotope_direct_source(rate_path: Path, analysis_path: Path) -> None:
    """Require provenance showing all observed exact direct-transfer rows were retained."""
    source = json.loads(analysis_path.read_text(encoding="utf-8"))
    root = Path(source["output_dir"]).resolve()
    if rate_path.resolve() != root / "audit/asite_perchlorate_rates.csv" or "asite_perchlorate" not in source["items"]:
        raise ValueError("direct-transfer rates do not match their analysis manifest")
    matches = [item for item in source["tables"] if item["path"] == "audit/asite_perchlorate_rates.csv"]
    if len(matches) != 1 or sha256_file(rate_path) != matches[0]["sha256"]:
        raise ValueError("direct-transfer rate hash does not match its analysis manifest")
    config_record = source["config"]
    config_path = Path(config_record["path"])
    if sha256_file(config_path) != config_record["sha256"]:
        raise ValueError("direct-transfer analysis configuration changed")
    if int(read_config(config_path)["rates"]["minimum_path_occurrence"]) != 1:
        raise ValueError("direct-transfer comparison requires all observed occurrences")


def verify_isotope_rate_source(rate_path: Path, analysis_path: Path) -> None:
    source = json.loads(analysis_path.read_text(encoding="utf-8"))
    root = Path(source["output_dir"]).resolve()
    if (rate_path.resolve() != root / "audit/channel_rates_by_seed.csv" or
            "channel_rates" not in source["items"] or
            float(source["scientific_contract"]["persistent_window_fs"]) != 500.0):
        raise ValueError("isotope rate source does not use the required persistent first-exit analysis")
    matches = [item for item in source["tables"] if item["path"] == "audit/channel_rates_by_seed.csv"]
    if len(matches) != 1 or sha256_file(rate_path) != matches[0]["sha256"]:
        raise ValueError("isotope rate table hash does not match its analysis manifest")


def verify_isotope_direct_coverage(rate_path: Path, analysis_path: Path, coverage_path: Path) -> None:
    source = json.loads(analysis_path.read_text(encoding="utf-8"))
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    if "isotope_direct_coverage" not in coverage.get("items", []):
        raise ValueError("direct transfer has no occurrence-coverage audit")
    evidence = coverage["isotope_direct_coverage_sources"]
    if (evidence["rates"]["sha256"] != sha256_file(rate_path) or
            evidence["analysis_manifest"]["sha256"] != sha256_file(analysis_path) or
            sorted(coverage["input_identity"]) != sorted(source["input_identity"])):
        raise ValueError("direct occurrence-coverage inputs do not match the rate analysis")
    relative = "tables/isotope_direct_coverage_by_seed.csv"
    table = Path(coverage["output_dir"]) / relative
    matches = [item for item in coverage["tables"] if item["path"] == relative]
    if len(matches) != 1 or sha256_file(table) != matches[0]["sha256"]:
        raise ValueError("direct occurrence-coverage summary changed")
    summary = pd.read_csv(table)
    if len(summary) != len(source["input_identity"]) or (summary["status"] != "passed").any():
        raise ValueError("direct transfer has unmatched raw occurrences; do not report an all-occurrence rate")


def verify_isotope_event_source(exit_path: Path, destination_path: Path, analysis_path: Path) -> None:
    source = json.loads(analysis_path.read_text(encoding="utf-8"))
    root = Path(source["output_dir"]).resolve()
    if "channel_rates" not in source["items"]:
        raise ValueError("isotope event source did not run channel_rates")
    for path, relative in ((exit_path, "audit/channel_first_exits.csv"),
                           (destination_path, "audit/h_destination_events.csv")):
        matches = [item for item in source["tables"] if item["path"] == relative]
        if path.resolve() != root / relative or len(matches) != 1 or sha256_file(path) != matches[0]["sha256"]:
            raise ValueError(f"isotope event ledger does not match its analysis manifest: {relative}")


def main() -> None:
    args = parse_args()
    items = set(parse_items(args.items, ITEMS))
    if "revision_controls" in items:
        if items != {"revision_controls"} or not all((args.revision_threshold_input, args.revision_rates_input, args.revision_fit_range)):
            raise ValueError("revision_controls requires explicit threshold, rate and fit-range tables and must run alone")
        from _lib import revision_controls
        revision_controls.run(
            threshold_input=resolve_path(repository_root(), args.revision_threshold_input),
            rates_input=resolve_path(repository_root(), args.revision_rates_input),
            fit_range=resolve_path(repository_root(), args.revision_fit_range),
            input_manifest=resolve_path(repository_root(), args.input_manifest),
            analysis_config=resolve_path(repository_root(), args.config),
            structures_manifest=resolve_path(repository_root(), args.structures_manifest),
            output_dir=resolve_path(repository_root(), args.output_dir), entry_script=Path(__file__),
        )
        return
    if "channel_fit_range" in items:
        if items != {"channel_fit_range"} or not args.channel_fit_input or not args.channel_fit_source_manifest:
            raise ValueError("channel_fit_range requires its own fit input and source manifest and must run alone")
        from _lib import channel_fit_range

        channel_fit_range.run(
            fit_input=resolve_path(repository_root(), args.channel_fit_input),
            source_manifest=resolve_path(repository_root(), args.channel_fit_source_manifest),
            input_manifest=resolve_path(repository_root(), args.input_manifest),
            analysis_config=resolve_path(repository_root(), args.config),
            structures_manifest=resolve_path(repository_root(), args.structures_manifest),
            output_dir=resolve_path(repository_root(), args.output_dir),
            entry_script=Path(__file__), repo_root=repository_root(),
        )
        return
    if "product_species_evolution" in items:
        if items != {"product_species_evolution"} or not args.product_species_config:
            raise ValueError("product_species_evolution requires its own explicit selection config and must run alone")
        from _lib import product_species_evolution

        product_species_evolution.run(
            input_manifest=resolve_path(repository_root(), args.input_manifest),
            selection_config=resolve_path(repository_root(), args.product_species_config),
            analysis_config=resolve_path(repository_root(), args.config),
            structures_manifest=resolve_path(repository_root(), args.structures_manifest),
            output_dir=resolve_path(repository_root(), args.output_dir),
            entry_script=Path(__file__),
            repo_root=repository_root(),
        )
        return
    if "all" in items:
        # Isotope comparisons need explicit additional inputs and are opt-in.
        items = ITEMS - {"all", "isotope_compare", "isotope_scenario", "isotope_labels", "isotope_mixture", "isotope_deviation", "isotope_single_temperature", "isotope_direct_coverage", "product_species_evolution", "channel_fit_range", "revision_controls", "censored_ordering"}
    if "censored_ordering" in items and items != {"censored_ordering"}:
        raise ValueError("censored_ordering must run alone in its own output directory")
    direct_values = (args.isotope_control_direct_rates, args.isotope_test_direct_rates,
                     args.isotope_control_direct_manifest, args.isotope_test_direct_manifest,
                     args.isotope_control_direct_coverage, args.isotope_test_direct_coverage)
    if any(direct_values) and (not ({"isotope_compare", "isotope_single_temperature"} & items) or not all(direct_values)):
        raise ValueError("direct-transfer inputs require an isotope comparison and all six explicit paths")
    event_values = (args.isotope_exit_ledger, args.isotope_destination_ledger, args.isotope_event_analysis_manifest)
    if ("isotope_labels" in items and not all(event_values)) or (any(event_values) and "isotope_labels" not in items):
        raise ValueError("isotope_labels requires both event ledgers and their analysis manifest")
    manifest_path = resolve_path(repository_root(), args.input_manifest)
    config_path = resolve_path(repository_root(), args.config)
    structures_path = resolve_path(repository_root(), args.structures_manifest)
    output = resolve_path(repository_root(), args.output_dir)
    metadata, records = normalise_run_records(manifest_path)
    science = science_config(config_path)
    variant_ids = {str(row["variant"]) for row in records}
    if len(variant_ids) != 1:
        raise ValueError("One heating analysis must contain one variant")
    variant_id = next(iter(variant_ids))
    variants = read_config(config_path).get("variants", {})
    if variant_id not in variants:
        raise ValueError(f"Variant {variant_id!r} is not registered in {config_path}")
    variant = variants[variant_id]
    identities = {(str(row["campaign"]), str(row["model"]), str(row["variant"])) for row in records}
    if len(identities) != 1 or next(iter(identities))[0] != "heating":
        raise ValueError("Heating input manifest must contain one campaign/model/variant with campaign=heating")
    model_id = next(iter(identities))[1]
    if str(variant.get("model")) != model_id:
        raise ValueError(f"Variant {variant_id!r} belongs to model {variant.get('model')!r}, got {model_id!r}")
    keys = {(str(row["material"]), int(row["temperature_K"]), int(row["seed"])) for row in records}
    if len(keys) != len(records):
        raise ValueError("Heating input manifest contains duplicate material/temperature/seed records")
    if any(not str(row["trajectory"]).strip() for row in records):
        raise ValueError("Heating trajectory is required for every record")
    if not structures_path.is_file() or structures_path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty structures manifest: {structures_path}")
    with tempfile.TemporaryDirectory(prefix=".heating-stage-") as stage:
        stage_root = Path(stage)
        trajectory_items = items - TABLE_ONLY_ITEMS
        trajectories = (
            [stage_record(row, manifest_path, stage_root) for row in records]
            if trajectory_items else []
        )
        outputs: dict[str, Any] = {}
        if "species" in items:
            species, selection = analyse_species(trajectories, science, output)
            outputs["species_selection"] = make_species_plot_table(
                species, output, args.top_species
            )
            outputs["reaction_map"] = make_reaction_map_tables(selection, output)
        persistent = None
        if "persistent" in items or "pathways" in items or "h2hpz" in items:
            persistent = analyse_persistent(
                trajectories, science, variant, metadata, output
            )
            outputs["persistent"] = list(persistent)
        if ("pathways" in items or "h2hpz" in items) and persistent is not None:
            ns = namespace_for(variant, metadata, output, science)
            selected = persistent["persistent_exits"]
            outputs["pathways"] = list(
                analyse_pathways(trajectories, science, selected, output, ns)
            )
        if "qa" in items:
            outputs["qa_rows"] = len(analyse_qa(records, manifest_path, output))
        if "asite_perchlorate" in items:
            asite = analyse_asite_perchlorate(trajectories, science, namespace_for(
                variant, metadata, output, science
            ), output)
            outputs["asite_perchlorate_rows"] = len(asite)
            # The unified writer stores pathway audits directly under audit/.
            # Retain the historical nested path as a read-compatible fallback.
            exact_candidates = (
                output / "audit" / "exact_parent_reactions.csv",
                output / "audit" / "persistent" / "exact_parent_reactions.csv",
            )
            exact_path = next((path for path in exact_candidates if path.is_file()), None)
            exact = pd.read_csv(exact_path) if exact_path is not None else pd.DataFrame()
            make_canonical_asite_arrhenius_table(asite, output, exact)
        if "channel_rates" in items:
            from _lib.channel_rates import analyse_channel_rates

            channel_tables = analyse_channel_rates(trajectories, science, variant)
            for relative, frame in channel_tables.items():
                write_frame(output / relative, frame)
            outputs["channel_rates"] = sorted(channel_tables)
        if "polyhedra" in items:
            params = dict(metadata.get("parameters", {}))
            params.update(
                {
                    "polyhedra_interval_fs": args.polyhedra_interval_fs,
                    "trajectory_timestep_fs": args.trajectory_timestep_fs,
                    "stepinterval": int(params.get("stepinterval", variant.get("reacnet", {}).get("stepinterval", 1))),
                    "frame_fs": float(variant.get("persistent", {}).get("frame_fs", args.trajectory_timestep_fs * 100.0)),
                    "ase_cutoff_mult": float(variant.get("reacnet", {}).get("ase_cutoff_mult", 1.2)),
                }
            )
            poly = analyse_polyhedra(
                records, trajectories, manifest_path, structures_path, science, output, params
            )
            outputs["polyhedra_rows"] = len(poly)
        if "event_support" in items:
            if not args.event_structure_input:
                raise ValueError("--event-structure-input is required for --items event_support")
            if not args.bx6_geometry_input:
                raise ValueError("--bx6-geometry-input is required for --items event_support")
            event_structure_path = resolve_path(repository_root(), args.event_structure_input)
            if not event_structure_path.is_file() or event_structure_path.stat().st_size == 0:
                raise FileNotFoundError(event_structure_path)
            event_support = analyse_event_support(event_structure_path, output)
            outputs["event_support_rows"] = len(event_support)
            bx6_geometry_path = resolve_path(repository_root(), args.bx6_geometry_input)
            if not bx6_geometry_path.is_file() or bx6_geometry_path.stat().st_size == 0:
                raise FileNotFoundError(bx6_geometry_path)
            bx6_inset = analyse_bx6_inset(bx6_geometry_path, output)
            outputs["bx6_inset_rows"] = len(bx6_inset)
        event_ordering_settings = variant.get("event_ordering") if {"event_ordering", "censored_ordering"} & items else None
        if "event_ordering" in items:
            if not event_ordering_settings:
                raise ValueError(f"variant {variant_id!r} has no event_ordering config block")
            ordering = analyse_event_ordering(
                output,
                event_ordering_settings,
                float(variant.get("persistent", {}).get("frame_fs", 10.0)),
            )
            outputs["event_ordering_rows"] = {name: len(frame) for name, frame in ordering.items()}
        if "censored_ordering" in items:
            if not event_ordering_settings:
                raise ValueError(f"variant {variant_id!r} has no event_ordering config block")
            ordering = analyse_censored_ordering(trajectories, science, variant, output)
            outputs["censored_ordering_rows"] = {name: len(frame) for name, frame in ordering.items()}
        isotope_settings = None
        if {"isotope_compare", "isotope_scenario", "isotope_mixture", "isotope_single_temperature", "isotope_direct_coverage"} & items:
            if not args.isotope_comparison_config:
                raise ValueError("--isotope-comparison-config is required for isotope items")
            isotope_settings_path = resolve_path(repository_root(), args.isotope_comparison_config)
            isotope_settings = json.loads(isotope_settings_path.read_text(encoding="utf-8"))
            if (isotope_settings.get("schema") != "pap-h2.isotope-comparison-config/v1" or
                    isotope_settings.get("model") != model_id or
                    isotope_settings.get("material") not in {str(r["material"]) for r in records}):
                raise ValueError("isotope comparison configuration does not match the analysis input")
            if float(isotope_settings["window_frames"]) * float(isotope_settings["frame_fs"]) != 500.0:
                raise ValueError("isotope comparison must use the 500 fs persistent window")
            from _lib import isotope_kinetics

            if "isotope_compare" in items:
                if not all((args.isotope_control_rates, args.isotope_test_rates,
                            args.isotope_control_rate_manifest, args.isotope_test_rate_manifest)):
                    raise ValueError("isotope comparison requires both rate tables and their analysis manifests")
                control_path = resolve_path(repository_root(), args.isotope_control_rates)
                test_path = resolve_path(repository_root(), args.isotope_test_rates)
                verify_isotope_rate_source(control_path, resolve_path(repository_root(), args.isotope_control_rate_manifest))
                verify_isotope_rate_source(test_path, resolve_path(repository_root(), args.isotope_test_rate_manifest))
                isotope_tables = isotope_kinetics.compare_persistent_rates(
                    pd.read_csv(control_path), pd.read_csv(test_path), isotope_settings
                )
                destinations = {"observed": "tables/isotope_kie_by_temperature.csv",
                    "fits": "tables/isotope_arrhenius_fits.csv",
                    "plot_rates": "plots/isotope_arrhenius_rates.csv",
                    "extrapolation": "tables/isotope_formal_extrapolation.csv",
                    "bootstrap": "audit/isotope_bootstrap_fits.csv",
                    "vibrational_scenarios": "tables/reactant_vibrational_scenarios.csv"}
                for name, frame in isotope_tables.items():
                    write_frame(output / destinations[name], frame)
                write_frame(output / "plots/isotope_kie_by_temperature.csv", isotope_tables["observed"])
                write_frame(output / "plots/isotope_formal_extrapolation.csv", isotope_tables["extrapolation"])
                outputs["isotope_comparison"] = sorted([*destinations.values(),
                    "plots/isotope_kie_by_temperature.csv", "plots/isotope_formal_extrapolation.csv"])
                direct_args = direct_values
                if any(direct_args):
                    if not all(direct_args):
                        raise ValueError("direct-transfer comparison requires both rate tables, analysis manifests, and coverage manifests")
                    h_direct, d_direct, h_manifest, d_manifest, h_coverage, d_coverage = (
                        resolve_path(repository_root(), value) for value in direct_args
                    )
                    try:
                        verify_isotope_direct_source(h_direct, h_manifest)
                        verify_isotope_direct_source(d_direct, d_manifest)
                        verify_isotope_direct_coverage(h_direct, h_manifest, h_coverage)
                        verify_isotope_direct_coverage(d_direct, d_manifest, d_coverage)
                    except ValueError as error:
                        write_frame(output / "tables/isotope_direct_transfer_unavailable.csv",
                                    pd.DataFrame([{"status": "unavailable", "reason": str(error)}]))
                        outputs["isotope_direct_transfer"] = {"status": "unavailable", "reason": str(error)}
                    else:
                        direct = isotope_kinetics.compare_direct_transfer(
                            pd.read_csv(h_direct), pd.read_csv(d_direct), isotope_settings
                        )
                        direct_destinations = {"observed": "tables/isotope_direct_transfer_by_temperature.csv",
                            "fits": "tables/isotope_direct_transfer_fits.csv",
                            "h_seed_rates": "audit/isotope_direct_transfer_h_by_seed.csv",
                            "d_seed_rates": "audit/isotope_direct_transfer_d_by_seed.csv"}
                        for name, frame in direct.items():
                            write_frame(output / direct_destinations[name], frame)
                        outputs["isotope_direct_transfer"] = sorted(direct_destinations.values())
            elif "isotope_scenario" in items:
                scenario = isotope_kinetics.vibrational_scenarios(isotope_settings)
                write_frame(output / "tables/reactant_vibrational_scenarios.csv", scenario)
                outputs["isotope_scenario_rows"] = len(scenario)
            if "isotope_mixture" in items:
                mixture_args = (args.isotope_control_rates, args.isotope_test_rates, args.isotope_mixed_rates,
                                args.isotope_control_rate_manifest, args.isotope_test_rate_manifest,
                                args.isotope_mixed_rate_manifest)
                if not all(mixture_args):
                    raise ValueError("isotope mixture needs three rate tables and three analysis manifests")
                h_rate, d_rate, mixed_rate, h_manifest, d_manifest, mixed_manifest = (
                    resolve_path(repository_root(), value) for value in mixture_args
                )
                for rate, source in ((h_rate, h_manifest), (d_rate, d_manifest), (mixed_rate, mixed_manifest)):
                    verify_isotope_rate_source(rate, source)
                counts = {}
                for row in records:
                    if int(row["temperature_K"]) != int(isotope_settings["mixed_isotope_model"]["temperature_K"]):
                        continue
                    item = row.get("isotope_map")
                    if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                        raise ValueError("mixed isotope trajectory needs an explicit hashed atom map")
                    map_path = resolve_manifest_file(item["path"], manifest_path)
                    if sha256_file(map_path) != item["sha256"]:
                        raise ValueError("mixed isotope map changed after trajectory processing")
                    counts[int(row["seed"])] = json.loads(map_path.read_text(encoding="utf-8"))["initial_isotopologue_counts"]
                mixture = isotope_kinetics.compare_mixed_isotope_rates(
                    pd.read_csv(h_rate), pd.read_csv(d_rate), pd.read_csv(mixed_rate), counts, isotope_settings
                )
                write_frame(output / "tables/isotope_mixture_null.csv", mixture["summary"])
                write_frame(output / "audit/isotope_mixture_initial_composition.csv", mixture["initial_composition"])
                outputs["isotope_mixture"] = ["tables/isotope_mixture_null.csv", "audit/isotope_mixture_initial_composition.csv"]
            if "isotope_single_temperature" in items:
                single_args = (args.isotope_control_rates, args.isotope_test_rates,
                               args.isotope_control_rate_manifest, args.isotope_test_rate_manifest)
                if not all(single_args):
                    raise ValueError("single-temperature comparison requires both rate tables and both analysis manifests")
                h_rate, d_rate, h_manifest, d_manifest = (resolve_path(repository_root(), value) for value in single_args)
                verify_isotope_rate_source(h_rate, h_manifest)
                verify_isotope_rate_source(d_rate, d_manifest)
                single = isotope_kinetics.compare_single_temperature(pd.read_csv(h_rate), pd.read_csv(d_rate), isotope_settings)
                write_frame(output / "tables/isotope_single_temperature.csv", single)
                outputs["isotope_single_temperature_rows"] = len(single)
                if all(direct_values):
                    h_direct, d_direct, h_direct_manifest, d_direct_manifest, h_coverage, d_coverage = (
                        resolve_path(repository_root(), value) for value in direct_values
                    )
                    try:
                        verify_isotope_direct_source(h_direct, h_direct_manifest)
                        verify_isotope_direct_source(d_direct, d_direct_manifest)
                        verify_isotope_direct_coverage(h_direct, h_direct_manifest, h_coverage)
                        verify_isotope_direct_coverage(d_direct, d_direct_manifest, d_coverage)
                    except ValueError as error:
                        write_frame(output / "tables/isotope_direct_transfer_unavailable.csv",
                                    pd.DataFrame([{"status": "unavailable", "reason": str(error)}]))
                        outputs["isotope_direct_transfer"] = {"status": "unavailable", "reason": str(error)}
                    else:
                        direct = isotope_kinetics.compare_direct_transfer(
                            pd.read_csv(h_direct), pd.read_csv(d_direct), isotope_settings
                        )["observed"]
                        temperature = int(isotope_settings["mixed_isotope_model"]["temperature_K"])
                        direct = direct[direct["temperature_K"] == temperature]
                        write_frame(output / "tables/isotope_direct_single_temperature.csv", direct)
                        outputs["isotope_direct_single_temperature_rows"] = len(direct)
            if "isotope_direct_coverage" in items:
                from _lib import isotope_direct_coverage

                if not args.isotope_coverage_rates or not args.isotope_coverage_manifest:
                    raise ValueError("direct coverage requires an explicit rate table and analysis manifest")
                coverage_rates = resolve_path(repository_root(), args.isotope_coverage_rates)
                coverage_manifest = resolve_path(repository_root(), args.isotope_coverage_manifest)
                verify_isotope_direct_source(coverage_rates, coverage_manifest)
                coverage_records = []
                for record in records:
                    row = dict(record)
                    row["sidecars"] = {role: str(resolve_manifest_file(value, manifest_path))
                                       for role, value in (record.get("sidecars") or {}).items()}
                    coverage_records.append(row)
                summary, detail = isotope_direct_coverage.coverage_tables(
                    coverage_records, pd.read_csv(coverage_rates), science, isotope_settings["direct_transfer"]
                )
                write_frame(output / "tables/isotope_direct_coverage_by_seed.csv", summary)
                write_frame(output / "audit/isotope_direct_coverage_reactions.csv", detail)
                outputs["isotope_direct_coverage"] = {"records": len(summary),
                    "incomplete_records": int((summary["status"] != "passed").sum())}
        if "isotope_labels" in items:
            from _lib import isotope_kinetics

            exit_path, destination_path, event_manifest = (
                resolve_path(repository_root(), value) for value in event_values
            )
            verify_isotope_event_source(exit_path, destination_path, event_manifest)
            isotope_maps = {}
            for row in records:
                item = row.get("isotope_map")
                if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                    raise ValueError("each isotope trajectory needs an explicit hashed atom map")
                map_path = resolve_manifest_file(item["path"], manifest_path)
                if sha256_file(map_path) != item["sha256"]:
                    raise ValueError("isotope atom map changed after trajectory processing")
                isotope_maps[(int(row["temperature_K"]), int(row["seed"]))] = set(
                    json.loads(map_path.read_text(encoding="utf-8"))["selected_atom_ids_one_based"]
                )
            try:
                exit_table = pd.read_csv(exit_path)
            except pd.errors.EmptyDataError:
                exit_table = pd.DataFrame(columns=["material", "temperature_K", "seed", "site", "exit_frame", "pathway"])
            try:
                destination_table = pd.read_csv(destination_path)
            except pd.errors.EmptyDataError:
                destination_table = pd.DataFrame(columns=["material", "temperature_K", "seed", "site", "exit_frame", "h_atom", "channels"])
            labeled = isotope_kinetics.annotate_first_exit_isotopes(exit_table, destination_table, isotope_maps)
            write_frame(output / "audit/isotope_initial_first_exits.csv", labeled)
            summary = labeled.groupby(["temperature_K", "seed", "initial_isotope_label"], as_index=False).size()
            summary = summary.rename(columns={"size": "first_exit_events"})
            write_frame(output / "tables/isotope_initial_label_summary.csv", summary)
            outputs["isotope_initial_label_rows"] = len(labeled)
        if "isotope_deviation" in items:
            from _lib import isotope_deviation

            if not args.isotope_deviation_input or not args.isotope_deviation_config:
                raise ValueError("isotope_deviation requires explicit input and configuration manifests")
            deviation_input = resolve_path(repository_root(), args.isotope_deviation_input)
            deviation_config = resolve_path(repository_root(), args.isotope_deviation_config)
            deviation_data = json.loads(deviation_input.read_text(encoding="utf-8"))
            deviation_settings = json.loads(deviation_config.read_text(encoding="utf-8"))
            if (deviation_data.get("schema") != "pap-h2.isotope-model-deviation-input/v1" or
                    deviation_settings.get("schema") != "pap-h2.isotope-model-deviation-config/v1" or
                    deviation_settings.get("model") != model_id or deviation_data.get("model") != model_id):
                raise ValueError("invalid isotope model-deviation manifests")
            deviation_records = deviation_data["records"]
            if not deviation_records or len({(r["sample_id"], r["temperature_K"], r["seed"]) for r in deviation_records}) != len(deviation_records):
                raise ValueError("model-deviation records are empty or duplicated")
            for row in deviation_records:
                if sha256_file(row["path"]) != row["sha256"]:
                    raise ValueError("model-deviation input changed after manifest creation")
                verification = row["verification"]
                if sha256_file(verification["path"]) != verification["sha256"]:
                    raise ValueError("model-deviation verification receipt changed")
                result = json.loads(Path(verification["path"]).read_text(encoding="utf-8"))
                if result.get("passed") is not True and result.get("status") != "complete":
                    raise ValueError("model-deviation trajectory did not complete validation")
            deviation = isotope_deviation.summarize_model_deviation(deviation_records, deviation_settings)
            write_frame(output / "tables/isotope_model_disagreement_by_seed.csv", deviation)
            outputs["isotope_model_disagreement_rows"] = len(deviation)
    manifest = {
        "schema_version": 1,
        "campaign": str(records[0]["campaign"]),
        "model": str(records[0]["model"]),
        "variant": variant_id,
        "items": sorted(items),
        "input_manifest": file_record(manifest_path),
        "config": file_record(config_path),
        "structures_manifest": file_record(structures_path),
        "event_structure_input": (
            file_record(resolve_path(repository_root(), args.event_structure_input))
            if args.event_structure_input else None
        ),
        "bx6_geometry_input": (
            file_record(resolve_path(repository_root(), args.bx6_geometry_input))
            if args.bx6_geometry_input else None
        ),
        "isotope_comparison_config": (
            file_record(resolve_path(repository_root(), args.isotope_comparison_config))
            if args.isotope_comparison_config else None
        ),
        "isotope_control_rates": (
            file_record(resolve_path(repository_root(), args.isotope_control_rates))
            if args.isotope_control_rates else None
        ),
        "isotope_test_rates": (
            file_record(resolve_path(repository_root(), args.isotope_test_rates))
            if args.isotope_test_rates else None
        ),
        "isotope_rate_manifests": (
            {name: file_record(resolve_path(repository_root(), value)) for name, value in {
                "control": args.isotope_control_rate_manifest,
                "test": args.isotope_test_rate_manifest}.items()}
            if args.isotope_control_rate_manifest and args.isotope_test_rate_manifest else None
        ),
        "isotope_mixed_sources": (
            {"rates": file_record(resolve_path(repository_root(), args.isotope_mixed_rates)),
             "manifest": file_record(resolve_path(repository_root(), args.isotope_mixed_rate_manifest))}
            if args.isotope_mixed_rates and args.isotope_mixed_rate_manifest else None
        ),
        "isotope_direct_sources": (
            {name: file_record(resolve_path(repository_root(), value)) for name, value in {
                "control_rates": args.isotope_control_direct_rates,
                "test_rates": args.isotope_test_direct_rates,
                "control_manifest": args.isotope_control_direct_manifest,
                "test_manifest": args.isotope_test_direct_manifest,
                "control_coverage": args.isotope_control_direct_coverage,
                "test_coverage": args.isotope_test_direct_coverage}.items()}
            if args.isotope_control_direct_rates else None
        ),
        "isotope_event_sources": (
            {name: file_record(resolve_path(repository_root(), value)) for name, value in {
                "exit_ledger": args.isotope_exit_ledger,
                "destination_ledger": args.isotope_destination_ledger,
                "analysis_manifest": args.isotope_event_analysis_manifest}.items()}
            if args.isotope_exit_ledger else None
        ),
        "isotope_direct_coverage_sources": (
            {"rates": file_record(resolve_path(repository_root(), args.isotope_coverage_rates)),
             "analysis_manifest": file_record(resolve_path(repository_root(), args.isotope_coverage_manifest)),
             "sidecars": [file_record(resolve_manifest_file(row["sidecars"][role], manifest_path))
                          for row in records for role in ("species", "reactions")]}
            if "isotope_direct_coverage" in items else None
        ),
        "isotope_deviation_input": (
            file_record(resolve_path(repository_root(), args.isotope_deviation_input))
            if args.isotope_deviation_input else None
        ),
        "isotope_deviation_config": (
            file_record(resolve_path(repository_root(), args.isotope_deviation_config))
            if args.isotope_deviation_config else None
        ),
        "isotope_software": (
            {"analysis_entry": file_record(Path(__file__)),
             **({"kinetics_helper": file_record(SCRIPTS / "_lib" / "isotope_kinetics.py")}
                if isotope_settings or "isotope_labels" in items else {}),
             **({"deviation_helper": file_record(SCRIPTS / "_lib" / "isotope_deviation.py")}
                if "isotope_deviation" in items else {}),
             **({"direct_coverage_helper": file_record(SCRIPTS / "_lib" / "isotope_direct_coverage.py")}
                if "isotope_direct_coverage" in items else {})}
            if isotope_settings or "isotope_labels" in items or "isotope_deviation" in items else None
        ),
        "analysis_software": (
            {"entry": file_record(Path(__file__)), "dependencies": [
                file_record(SCRIPTS / relative) for relative in (
                    "_lib/channel_rates.py", "_lib/legacy_heating.py", "_lib/legacy_species.py",
                    "pathway_classifier.py", "postprocess_common.py") + (
                    ("_lib/event_ordering.py", "_lib/kcl6_geometry.py") if "censored_ordering" in items else ())
            ]}
            if {"channel_rates", "persistent", "asite_perchlorate", "censored_ordering"} & items else None
        ),
        "event_ordering_inputs": (
            [
                file_record(
                    resolve_path(repository_root(), event_ordering_settings["geometry_root"])
                    / f"T{temperature}" / "manifest.json",
                    root=repository_root(),
                )
                for temperature in event_ordering_settings["temperatures_K"]
            ] + [file_record(output / "audit" / "persistent_exits_all_windows.csv", root=output)]
        ) if event_ordering_settings else None,
        "output_dir": str(output),
        "records": len(records),
        "materials": sorted({str(row["material"]) for row in records}),
        "input_identity": sorted(
            {f"{row['material']}|{row['temperature_K']}|{row['seed']}" for row in records}
        ),
        "scientific_contract": {
            "persistent_window_fs": variant.get("persistent", {}).get("persistence_fs"),
            "persistent_frame_count": variant.get("persistent", {}).get("frame_count"),
            "ase_pair_cutoffs": variant.get("reacnet", {}).get("ase_pair_cutoffs"),
            "claim_limit": "apparent first-passage slopes are not elementary barriers or DSC activation energies",
            "isotope_claim_limit": isotope_settings.get("claim_boundary") if isotope_settings else None,
            "isotope_label_scope": (
                "Initial-site atom labels only; multiple or missing candidates remain unresolved. "
                "These annotations are not a bond-resolved primary KIE."
            ) if "isotope_labels" in items else None,
            "isotope_deviation_scope": (
                deviation_settings["claim_boundary"] if "isotope_deviation" in items else None
            ),
            "direct_asite_perchlorate": (
                "ReacNet rate constants for reactions with exactly one intact parent "
                "A-site and one ClO4 reactant; Arrhenius slope is apparent and is "
                "not a DSC activation energy or elementary barrier"
            ),
            "event_support": (
                "t_support is the median 500 fs persistent-loss onset across the "
                "eight fixed neighboring K(ClO4)6 units; K-Cl6 support is local "
                "coordination, not bulk framework collapse"
            ) if "event_support" in items else None,
            "event_ordering": (
                "t_chem is the persistent first exit of each A site (chemistry window "
                f"{event_ordering_settings['chemistry_persistence_fs']} fs); t_support is the "
                "median persistent-loss onset over the fixed neighboring K-Cl6 units, where loss "
                f"must span {event_ordering_settings['framework_loss_fs']} fs on the "
                f"{event_ordering_settings['sample_interval_fs']} fs grid with both endpoints "
                "observed; chemistry-first means t_support > t_chem; random-pairing nulls "
                "are supplementary; K-Cl6 support is local coordination, not bulk framework collapse"
            ) if event_ordering_settings else None,
            "censored_ordering": (
                "Both chemical and framework clocks retain right-censoring; lower bounds on each "
                "K-shell onset are propagated through the neighborhood median. A site is assigned "
                "an order only when the observation bounds establish it. No median lag is inferred "
                "for a right-censored support time."
            ) if "censored_ordering" in items else None,
        },
        "outputs": outputs,
        "tables": [
            file_record(path, root=output)
            for path in sorted(output.rglob("*.csv"))
            if path.is_file() and path.stat().st_size > 0
        ],
    }
    atomic_write_json(output / "analysis_manifest.json", manifest)
    if "event_support" in items and (output / "plots" / "species_time_main_evo_1666K.csv").is_file():
        write_main_evo_analysis_manifest(
            output,
            manifest_path,
            config_path,
            structures_path,
            resolve_path(repository_root(), args.event_structure_input),
            resolve_path(repository_root(), args.bx6_geometry_input),
        )
    print(json.dumps({"status": "complete", "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
