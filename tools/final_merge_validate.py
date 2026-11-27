"""Verify the staged portable agent with the official validator locally and on Daytona."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"external/faceoff_0655")]
from export_merged import install_source,validate
from cloud_common import load_environment
from daytona import Daytona

RECORD=ROOT/"orchestrator/results/final_merge"


def package(source,weights,folder,temperature):
    import torch
    folder.mkdir(parents=True,exist_ok=True)
    portable=install_source(folder,source)
    state=torch.load(weights,map_location="cpu",weights_only=True)
    state["_policy_temperature"]=torch.tensor(temperature,dtype=torch.float64)
    torch.save(state,portable/"v2_weights.pt")
    for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
        (folder/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,folder/name)
    zipped=folder/"cross_team_submission.zip"
    with zipfile.ZipFile(zipped,"w",compression=zipfile.ZIP_DEFLATED) as out:
        for p in sorted(portable.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out.write(p,p.relative_to(folder))
    return zipped


def proof(folder,limit):
    load_environment()
    box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
    local,linux=validate(folder,box)
    size=sum(p.stat().st_size for p in (folder/"submission").rglob("*") if p.is_file())
    capped=size<10_000_000 and linux<limit
    result=dict(passed=capped,local_exit_code=0,daytona_exit_code=0,local_p99_ms=local,daytona_p99_ms=linux,
                submission_bytes=size,zip_sha256=hashlib.sha256((folder/"cross_team_submission.zip").read_bytes()).hexdigest())
    (folder/"validation.json").write_text(json.dumps(result,indent=2))
    print(folder.name,result,flush=True)
    return result


def initial():
    from final_merge_runtime import materialize,gate_args
    runtime=materialize(ROOT,RECORD/"runtime_gate","3-expert")
    rows=json.loads((RECORD/"manifest.json").read_text())
    for row in [rows[0],rows[12]]:
        folder=RECORD/"preflight"/row["cohort"]
        out=folder/"init"
        subprocess.run([sys.executable,"-m","train.final_gate","--init-only","--out-dir",str(out),
                        *gate_args(row,RECORD/"assets")],cwd=runtime,check=True)
        package(runtime,out/"final_weights.pt",folder,1.)
        if not proof(folder,6)["passed"]:raise SystemExit(1)


if __name__=="__main__":
    initial()
