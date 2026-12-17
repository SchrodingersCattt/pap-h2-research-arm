"""Run from the project root under tmux on A800."""
import csv, hashlib, json, subprocess, os
from pathlib import Path
from tqdm import tqdm

out = Path("runtime/jpcl_md")
rows = list({r["id"]: r for r in csv.DictReader((out/"MD.csv").open(encoding="utf-8-sig"))}.values())
assert len(rows)==66
def digest(f):
    h=hashlib.sha256()
    while b:=f.read(4194304):
        h.update(b)
    return h.hexdigest()

with tqdm(total=sum(int(r["bytes"]) for r in rows),unit="B",unit_scale=True,ascii=True) as bar:
    for r in sorted(rows,key=lambda a:int(a["bytes"])):
        key=r["id"]
        bar.set_description(key)
        dst=out/(key+".lammpstrj.zst")
        meta=out/(key+".json")
        if not (dst.exists() and meta.exists() and json.loads(meta.read_text())["sha256"]==r["sha256"]):
            tmp=dst.with_suffix(".part")
            subprocess.run(["zstd","-q","-12","-T4","-f",r["A800_relative_path"],"-o",str(tmp)],check=True)
            with subprocess.Popen(["zstd","-dc",str(tmp)],stdout=subprocess.PIPE) as proc:
                got=digest(proc.stdout)
                assert proc.wait()==0 and got==r["sha256"]
            with tmp.open("rb") as f:
                info=dict(r,zst_bytes=tmp.stat().st_size,zst_sha256=digest(f))
            tmp.replace(dst)
            stage=meta.with_suffix(".tmp")
            stage.write_text(json.dumps(info))
            stage.replace(meta)
        bar.update(int(r["bytes"]))
print("COMPLETE")
