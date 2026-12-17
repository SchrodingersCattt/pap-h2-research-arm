"""Produce frame-resolved ReacNet molecule rows from a canonical trajectory."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import yaml


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runtime/reacnet/ft_iter7/reacnet-si01-10fs"
BIN = Path("/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/reacnetgenerator")
from lineage_paths import ANALYSIS_DIR

OUT = ANALYSIS_DIR


def validate_output(material, seed):
    work = OUT / "timeline" / material / str(seed)
    output = work / "dump_nvt_freq-100.lammpstrj.molecules.csv"
    with output.open(newline="") as handle:
        rows = csv.DictReader(handle)
        first = next(rows)
        frames = {int(first["Timestep"])}
        perchlorate = "[O][Cl]" in first["Species"]
        for row in rows:
            frames.add(int(row["Timestep"]))
            if not perchlorate and row["Timestep"] == "0" and "[O][Cl]" in row["Species"]:
                perchlorate = True
    if not perchlorate:
        raise ValueError(f"wrong atom-type mapping: {output}")
    if frames != set(range(0, 1000100, 100)):
        raise ValueError(f"incomplete timeline ({len(frames)} / 10001 frames): {output}")
    (work / "complete.json").write_text(json.dumps({"material": material, "seed": seed,
                                                     "frames": len(frames), "molecule_bytes": output.stat().st_size}) + "\n")
    return output


def run(material, seed):
    records = json.loads((BASE / "run_manifest.json").read_text())["records"]
    row = next(r for r in records if r["material"] == material and r["seed"] == seed and r["temperature_K"] == 1666)
    source = Path(row["trajectory"]["path"])
    if not source.is_file():
        raise FileNotFoundError(source)
    work = OUT / "timeline" / material / str(seed)
    work.mkdir(parents=True, exist_ok=True)
    link = work / source.name
    if not link.exists():
        link.symlink_to(source)
    output = work / (link.name + ".molecules.csv")
    if (work / "complete.json").exists():
        return output
    if output.exists():
        for stale in work.glob(link.name + ".*"):
            stale.unlink()
    elements = yaml.safe_load((ROOT / "manifests/structures_manifest.yaml").read_text())["materials"][material]["elements_by_lammps_type"]
    cmd = [str(BIN), "-i", link.name, "--type", "dump", "-a", *elements,
           "-n", "8", "--nohmm", "--stepinterval", "1", "--maxspecies", "50",
           "--items", "species", "--use-ase", "--ase-cutoff-mult", "1.2",
           "--ase-pair-cutoffs", "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0", "--show-molecule-time",
           "--molecule-frame", *map(str, range(10001))]
    with (work / "reacnet.log").open("w") as log:
        result = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"ReacNet failed ({result.returncode}): {work / 'reacnet.log'}")
    return validate_output(material, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=("DAP-2", "PAP-2", "PAP-H2"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    print(run(args.material, args.seed), flush=True)


if __name__ == "__main__":
    main()