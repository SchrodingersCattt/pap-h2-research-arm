"""Count selected ReacNet connectivity states frame by frame for Heating plots."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import yaml

from .contracts import atomic_write_json, file_record, sha256_file


def read_species(path: Path, graphs: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Read graph/count pairs; an omitted graph has count zero in that frame."""
    graph_index = {graph: index for index, graph in enumerate(graphs.values())}
    if len(graph_index) != len(graphs):
        raise ValueError("Each selected connectivity graph must be unique")
    steps: list[int] = []
    rows: list[list[int]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.split()
            if len(fields) < 2 or fields[0] != "Timestep" or not fields[1].endswith(":"):
                raise ValueError(f"Malformed species header at {path}:{line_number}")
            if (len(fields) - 2) % 2:
                raise ValueError(f"Unpaired graph/count at {path}:{line_number}")
            step = int(fields[1][:-1])
            if steps and step <= steps[-1]:
                raise ValueError(f"Non-increasing timestep at {path}:{line_number}")
            values = [0] * len(graphs)
            seen = set()
            for graph, count in zip(fields[2::2], fields[3::2]):
                if graph not in graph_index:
                    continue
                if graph in seen:
                    raise ValueError(f"Duplicate graph at {path}:{line_number}: {graph}")
                seen.add(graph)
                number = int(count)
                if number < 0:
                    raise ValueError(f"Negative species population at {path}:{line_number}")
                values[graph_index[graph]] = number
            steps.append(step)
            rows.append(values)
    if not rows:
        raise ValueError(f"Empty species file: {path}")
    return np.asarray(steps, dtype=np.int64), np.asarray(rows, dtype=np.int32)


def run(*, input_manifest: Path, selection_config: Path, analysis_config: Path,
        structures_manifest: Path, output_dir: Path, entry_script: Path, repo_root: Path) -> None:
    selection = json.loads(selection_config.read_text(encoding="utf-8"))
    source = json.loads(input_manifest.read_text(encoding="utf-8"))
    analysis = yaml.safe_load(analysis_config.read_text(encoding="utf-8"))
    if selection.get("schema") != "pap-h2.product-species-selection/v2":
        raise ValueError("Invalid product-species selection schema")
    if source.get("campaign") != "heating":
        raise ValueError("Expected a Heating ReacNet manifest")
    variant = source.get("variant")
    model = source.get("model")
    if variant not in analysis.get("variants", {}) or analysis["variants"][variant].get("model") != model:
        raise ValueError("ReacNet manifest and analysis configuration disagree on model/variant")
    seeds = [int(value) for value in selection["seeds"]]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two unique seeds are required for the sample SD")
    materials = selection["materials"]
    if not materials or len(set(materials)) != len(materials):
        raise ValueError("The material selection must contain unique materials")
    graphs = selection["species"]
    runtime_path = repo_root / selection["reacnet_runtime_manifest"]
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    records = [r for r in source["records"] if r["material"] in materials
               and int(r["temperature_K"]) == int(selection["temperature_K"])
               and int(r["seed"]) in seeds]
    expected_keys = {(material, seed) for material in materials for seed in seeds}
    keys = [(row["material"], int(row["seed"])) for row in records]
    if len(keys) != len(expected_keys) or set(keys) != expected_keys:
        raise ValueError("Selected material/seed pairs are missing or duplicated in the run manifest")
    records.sort(key=lambda row: (materials.index(row["material"]), seeds.index(int(row["seed"]))))
    source_root = Path(source["output_root"])
    reference_steps = None
    populations: dict[str, list[np.ndarray]] = {material: [] for material in materials}
    inputs = []
    for record in records:
        if record.get("returncode") != 0 or record.get("model") != model or record.get("variant") != variant:
            raise ValueError("A selected trajectory is invalid or from a different model/variant")
        entry = record["sidecars"]["species"]
        path = Path(entry["path"])
        if not path.is_absolute():
            path = source_root / path
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Species sidecar does not match the run manifest: {path}")
        steps, values = read_species(path, graphs)
        if (len(steps) != int(selection["expected_frame_count"]) or steps[0] != 0 or
                not np.all(np.diff(steps) == int(selection["expected_step_interval"]))):
            raise ValueError(f"Unexpected species time grid: {path}")
        if reference_steps is not None and not np.array_equal(steps, reference_steps):
            raise ValueError("Selected seeds do not share a common timestep grid")
        reference_steps = steps
        populations[record["material"]].append(values)
        inputs.append({**file_record(path, root=repo_root), "material": record["material"], "seed": int(record["seed"])})
    assert reference_steps is not None
    time_ps = reference_steps * float(selection["timestep_fs"]) / 1000.0
    output_dir.mkdir(parents=True, exist_ok=True)
    table = output_dir / "product_species_evolution.csv"
    columns = ["material", "frame", "step", "time_ps"]
    for name in graphs:
        columns.extend([f"{name}_seed_{seed}" for seed in seeds] + [f"{name}_mean", f"{name}_sd"])
    numbers = {}
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for material in materials:
            values = np.stack(populations[material], axis=0)  # seed, frame, species
            mean = values.mean(axis=0)
            sd = values.std(axis=0, ddof=1)
            for frame, step in enumerate(reference_steps):
                row = [material, frame, int(step), f"{time_ps[frame]:.6f}"]
                for index in range(len(graphs)):
                    row.extend(int(values[seed, frame, index]) for seed in range(len(seeds)))
                    row.extend((f"{mean[frame, index]:.6f}", f"{sd[frame, index]:.6f}"))
                writer.writerow(row)
            numbers[material] = {}
            for index in range(len(graphs)):
                name = list(graphs)[index]
                peak_index = int(np.argmax(mean[:, index]))
                numbers[material][name] = {
                    "final_mean_count": round(float(mean[-1, index]), 6),
                    "peak_mean_count": round(float(mean[peak_index, index]), 6),
                    "peak_mean_time_ps": (round(float(time_ps[peak_index]), 6)
                                          if mean[peak_index, index] > 0 else None),
                    "peak_counts_by_seed": {str(seed): int(values[i, :, index].max()) for i, seed in enumerate(seeds)},
                }
    manifest = {
        "schema": "pap-h2.product-species-evolution-analysis/v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "campaign": "heating", "model": model, "variant": variant,
        "materials": materials, "temperature_K": selection["temperature_K"], "seeds": seeds,
        "inputs": {
            "reacnet_manifest": file_record(input_manifest, root=repo_root),
            "selection_config": file_record(selection_config, root=repo_root),
            "analysis_config": file_record(analysis_config, root=repo_root),
            "structures_manifest": file_record(structures_manifest, root=repo_root),
            "species_sidecars": inputs,
            "analysis_entry": file_record(entry_script, root=repo_root),
            "analysis_helper": file_record(Path(__file__), root=repo_root),
            "reacnet_runtime_manifest": file_record(runtime_path, root=repo_root),
        },
        "parameters": {
            "species_graphs": graphs,
            "timestep_fs": selection["timestep_fs"],
            "expected_step_interval": selection["expected_step_interval"],
            "frame_count_per_material_and_seed": len(reference_steps),
            "statistic": "equal seed mean; sample standard deviation with ddof=1; no smoothing or persistence filter",
            "reacnet_parameters": source.get("parameters", {}),
            "reacnet_runtime_provenance": {
                "runtime_path": runtime["runtime_path"],
                "source_repository": runtime["source_repository"],
                "source_commit": runtime["source_commit"],
                "scope": "Project-level runtime declaration; these reused sidecars have no per-record executable-commit receipt.",
            },
        },
        "claim_boundary": selection["claim_boundary"],
        "numbers": numbers,
        "output": file_record(table, root=repo_root),
    }
    path = output_dir / "product_species_evolution.analysis_manifest.json"
    atomic_write_json(path, manifest)
    print(json.dumps({"output": str(table), "analysis_manifest": str(path), "numbers": numbers}, indent=2))
