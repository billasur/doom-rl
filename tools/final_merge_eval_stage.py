"""Trusted sandbox transport. The policy worker runs without storage credentials."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

ROOT=Path("/tmp/final-merge-eval")
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def acquire(obj,path,expected):
    if not path.is_file() or (expected and digest(path)!=expected):
        import modal
        volume=modal.Volume.from_name("doom-rl-vol-v2",version=2)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".incoming")
        with tmp.open("wb") as out:
            for chunk in volume.read_file(obj):out.write(chunk)
        current=digest(tmp)
        if expected and expected!=current:raise ValueError("Volume file differs from its frozen digest")
        tmp.replace(path)
    return digest(path)
def main(spec):
    ROOT.mkdir(exist_ok=True);os.chmod("/home/user",os.stat("/home/user").st_mode|1)
    marker=ROOT/"runtime.digest"
    if not marker.is_file() or marker.read_text()!=spec["source_sha256"]:
        bundle=ROOT/"runtime.tgz"
        acquire(spec["source_path"],bundle,spec["source_sha256"])
        with tarfile.open(bundle) as arc:arc.extractall(ROOT,filter="data")
        marker.write_text(spec["source_sha256"])
    row=spec["choice"]
    weights=ROOT/"weights"/(row["run_id"]+".pt")
    row["weights_sha256"]=acquire(row["weights_path"],weights,row.get("weights_sha256"))
    if row["abi"]=="sanskar":
        native=ROOT/"code/sanskar/native/weights/policy.pt";native.parent.mkdir(exist_ok=True)
        if not native.is_file():os.link(weights,native)
    name=spec["job"]
    job=ROOT/(name+".json");job.write_text(json.dumps(dict(row,tasks=spec["tasks"])))
    work=ROOT/name;work.mkdir(exist_ok=True);os.chown(work,65534,65534)
    target=work/"episodes.jsonl"
    env={"PATH":os.environ["PATH"],"HOME":str(work),"PYTHONUSERBASE":"/home/user/.local",
         "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
         "MPLCONFIGDIR":str(work)}
    process=subprocess.Popen([sys.executable,str(ROOT/"referee.py"),str(ROOT),str(job),str(target)],
                             cwd=work,env=env,user=65534,group=65534,extra_groups=[],start_new_session=True)
    partial=False
    try:
        if process.wait(timeout=max(1,spec["stop_at"]-time.time())):raise RuntimeError("Policy evaluation failed")
    except subprocess.TimeoutExpired:
        partial=True
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
    data=target.read_bytes() if target.is_file() else b""
    if partial:data=data[:data.rfind(b"\n")+1]
    if not partial and len(data.splitlines())!=len(spec["tasks"]):raise ValueError("Worker omitted episodes")
    (ROOT/(name+".gz")).write_bytes(gzip.compress(data,compresslevel=1))
    print(json.dumps(dict(rows=len(data.splitlines()),partial=partial,weights_sha256=row["weights_sha256"],sha256=hashlib.sha256(data).hexdigest())),flush=True)
if __name__=="__main__":main(json.loads(Path(sys.argv[1]).read_text()))
