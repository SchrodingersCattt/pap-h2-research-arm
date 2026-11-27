"""Export compact PAP-H2 1200 K inputs from hashed first-exit and K-shell ledgers.

Requires NumPy only for reading the three archived NPZ ledgers. Reproduction
from the exported CSVs uses the Python standard library. Source paths are
explicit; the public inputs contain no machine paths or prejoined ordering.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

SEEDS = (26083101, 26083102, 26083103)
ARRHENIUS_SHA256 = "5ff0fd866bbfaaae5c6355e48aa3fc277fa9ef97498770f12c127c303a9cfe01"
SOURCE_HASHES = {
    "persistent_exits.csv": "e6f201383533af5e7c765c0aeb89cce0aab976e724fb79ead1c477b103ee48c9",
    "PAP_H2_26083101.npz": "7f08198598f36a968000ae803d2f531742cc2436f09836c255b17c67bc93e4d9",
    "PAP_H2_26083102.npz": "ed46e23f3c792aa3f82c26a3ef928257c64f368d702213926573453dc21d0969",
    "PAP_H2_26083103.npz": "8d18a37a286b49619d20c1981a9442e8875e262c2a800ae292a99ff7a1b4d647",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(source, destination, arrhenius):
    if file_hash(arrhenius) != ARRHENIUS_SHA256:
        raise ValueError("five-temperature source hash mismatch")
    for name, expected in SOURCE_HASHES.items():
        if file_hash(source / name) != expected:
            raise ValueError(f"source hash mismatch: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    with (source / "persistent_exits.csv").open(newline="", encoding="utf-8") as handle:
        exits = list(csv.DictReader(handle))
    if len(exits) != 576 or {(row["material"], row["temperature_K"], row["seed"], row["site"])
                                 for row in exits} != {("PAP-H2", "1200", str(seed), str(site))
                                                     for seed in SEEDS for site in range(192)}:
        raise ValueError("1200 K first-exit coverage is incomplete")
    exit_fields = ("material", "temperature_K", "seed", "site", "parent_heavy_ids_zero_based",
                   "exit_frame", "censored", "operation")
    write_csv(destination / "exits.csv", exit_fields,
              ({field: row[field] for field in exit_fields} for row in exits))

    neighborhoods, sites = [], []
    for seed in SEEDS:
        with np.load(source / f"PAP_H2_{seed}.npz") as ledger:
            frames = ledger["sample_frames"]
            complete = ledger["complete"]
            neighbor = ledger["neighborhood_k_rows"]
            anchor = ledger["a_anchor_cl_atom_ids_zero_based"]
            cl_ids = ledger["tracked_cl_atom_ids_zero_based"]
            if (complete.shape != (2001, 192) or neighbor.shape != (192, 8)
                    or cl_ids.shape != (192, 6) or anchor.shape != (192, 12)
                    or not np.array_equal(frames, np.arange(0, 20001, 10))):
                raise ValueError(f"unexpected ledger dimensions or sample grid: {seed}")
            for a_site in range(192):
                anchors = set(map(int, anchor[a_site]))
                expected_neighbors = {i for i, tracked in enumerate(cl_ids)
                                      if anchors.intersection(map(int, tracked))}
                if expected_neighbors != set(map(int, neighbor[a_site])) or len(expected_neighbors) != 8:
                    raise ValueError(f"A-K neighborhood mismatch: {seed}/{a_site}")
                neighborhoods.append({"material": "PAP-H2", "temperature_K": 1200, "seed": seed,
                                      "a_site": a_site, "anchor_cl_ids": ";".join(map(str, anchor[a_site])),
                                      "k_rows": ";".join(map(str, neighbor[a_site]))})
            for k_row in range(192):
                failed = ~complete[:, k_row]
                starts = np.flatnonzero(np.convolve(failed.astype(int), np.ones(6, dtype=int), "valid") == 6)
                onset = int(frames[int(starts[0])]) if len(starts) else ""
                sites.append({"material": "PAP-H2", "temperature_K": 1200, "seed": seed,
                              "k_row": k_row, "tracked_cl_ids": ";".join(map(str, cl_ids[k_row])),
                              "loss_500fs_start_frame": onset})
    write_csv(destination / "neighborhoods.csv",
              ("material", "temperature_K", "seed", "a_site", "anchor_cl_ids", "k_rows"), neighborhoods)
    write_csv(destination / "k_sites.csv",
              ("material", "temperature_K", "seed", "k_row", "tracked_cl_ids", "loss_500fs_start_frame"), sites)

    with arrhenius.open(newline="", encoding="utf-8") as handle:
        fits = [row for row in csv.DictReader(handle)
                if row["material"] == "PAP-H2" and row["channel_id"] == "PX-NH"]
    if [int(row["temperature_K"]) for row in fits] != [1666, 1818, 2000, 2222, 2500]:
        raise ValueError("expected five ascending PAP-H2 N-H fit rates")
    write_csv(destination / "nh_fit.csv", ("temperature_K", "mean_rate_s_inverse"),
              ({"temperature_K": row["temperature_K"], "mean_rate_s_inverse": row["mean_rate"]}
               for row in fits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing hashed 1200 K audit and NPZ ledgers")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--arrhenius", type=Path, required=True, help="five-temperature persistent-channel table")
    args = parser.parse_args()
    export(args.source, args.destination, args.arrhenius)
