"""Resume JPCL compressed trajectory downloads from the project root."""
from pathlib import Path
import csv,json,subprocess,time,hashlib,shutil,msvcrt
import zstandard
from tqdm import tqdm

base=Path("RAW_DATA_JPCL")
out=base/"shared/MD"
out.mkdir(parents=True,exist_ok=True)
lock=(out/"transfer.lock").open("a+b")
lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
ssh=["ssh","-p","22","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3","root@compute.example.invalid"]
root="cd /aisi-nas/researcher/personal/pap-h2/runtime/jpcl_md && "
rows={r["id"]:r for r in csv.DictReader((base/"MD.csv").open(encoding="utf-8-sig"))}
def target(r):
    return out/r["material"]/(r["run_K"]+"K")/(r["id"]+"_"+r["stage"]+"_seed-"+r["seed"]+".lammpstrj.zst")
def verify(p,r):
    with p.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==r["zst_sha256"]
        f.seek(0)
        with zstandard.ZstdDecompressor().stream_reader(f) as stream:
            h=hashlib.sha256()
            while b:=stream.read(4194304):h.update(b)
            assert h.hexdigest()==r["sha256"]
def transfer(r):
    key=r["id"]
    assert key in rows and rows[key]["sha256"]==r["sha256"]
    dst=target(r)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(".part")
    n=r["zst_bytes"]
    start=tmp.stat().st_size if tmp.exists() else 0
    if start<n:
        if shutil.disk_usage(out).free<n+5_000_000_000:raise SystemExit("Low disk")
        with tmp.open("ab") as f, tqdm(total=n,initial=start,desc=key,unit="B",unit_scale=True,mininterval=10,ascii=True) as bar:
            with subprocess.Popen(ssh+[root+f"tail -c +{start+1} {key}.lammpstrj.zst"],stdout=subprocess.PIPE) as p:
                while b:=p.stdout.read(524288):
                    f.write(b)
                    bar.update(len(b))
                if p.wait()!=0:raise OSError("SSH disconnected")
    if tmp.stat().st_size!=n:raise OSError("incomplete")
    try:verify(tmp,r)
    except AssertionError:
        tmp.rename(tmp.with_suffix(".bad."+str(time.time_ns())))
        raise
    tmp.replace(dst)
    r["local_path"]=dst.relative_to(base).as_posix()
    meta=out/(key+".json")
    stage=meta.with_suffix(".tmp")
    stage.write_text(json.dumps(r))
    stage.replace(meta)
    print(time.ctime(),key,"verified",n,flush=True)
while True:
    done={k for k,r in rows.items() if (out/(k+".json")).exists() and target(r).exists()}
    if len(done)==66:break
    try:
        data=subprocess.check_output(ssh+[root+"cat MD*.json"],timeout=60).decode()
        queue=json.loads("["+data.strip().replace("}{","},{")+"]")
        for r in sorted(queue,key=lambda a:a["zst_bytes"]):
            if r["id"] not in done:transfer(r)
        time.sleep(30)
    except Exception as e:
        print(time.ctime(),repr(e),flush=True)
        time.sleep(45)
print("COMPLETE",flush=True)
