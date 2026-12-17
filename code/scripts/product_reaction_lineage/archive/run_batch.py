"""Resume nine 1666 K molecule timelines; progress is completed trajectories."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from time import perf_counter

from tqdm import tqdm

from make_timeline import BASE, OUT, run


def task(record):
    start = perf_counter()
    path = run(record["material"], record["seed"])
    return path, perf_counter() - start


def main():
    records = [r for r in json.loads((BASE / "run_manifest.json").read_text())["records"]
               if r["temperature_K"] == 1666 and r["material"] in ("DAP-2", "PAP-2", "PAP-H2")]
    ready = [r for r in records if (OUT / "timeline" / r["material"] / str(r["seed"]) / "complete.json").is_file()]
    pending = [r for r in records if r not in ready]
    print(f"{len(ready)} validated, {len(pending)} pending; 3 parallel ReacNet jobs, 8 workers per job", flush=True)
    failed = []
    with tqdm(total=len(records), initial=len(ready), desc="timelines", unit="run", file=sys.stdout,
              dynamic_ncols=False, mininterval=30) as progress:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(task, record): record for record in pending}
            for future in as_completed(futures):
                record = futures[future]
                try:
                    path, seconds = future.result()
                    progress.write(f"OK {record['material']} {record['seed']}: {seconds:.0f}s {path}")
                except Exception as error:
                    failed.append(record)
                    progress.write(f"FAILED {record['material']} {record['seed']}: {error}")
                progress.update()
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed; inspect their timeline/*/reacnet.log files")
    print("Nine validated timelines complete.", flush=True)


if __name__ == "__main__":
    main()