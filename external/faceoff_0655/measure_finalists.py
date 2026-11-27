"""Measure finalist operating temperatures lacking a referee one-CPU certificate."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import uuid
import torch
from daytona import Daytona

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/"tools"))
from cloud_common import load_environment
load_environment()
box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
folder=root/"orchestrator/results/arena/round_3"
choices={r["run_id"]:r for r in json.loads((folder/"scored_candidates.json").read_text())}
file=here/"finalist_latencies.json"
results=json.loads(file.read_text()) if file.exists() else {}
for row in json.loads((here/"final_comparison.json").read_text())["comparisons"]:
    name=row["run_id"]
    if row.get("daytona_p99_ms") is not None or name in results:
        continue
    c=choices[name]
    weights=folder/"inputs"/c["cached_weights"]
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=c["weights_sha256"]:
        raise ValueError("Weights mismatch")
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)
        with tarfile.open(folder/"inputs"/(c["policy_digest"]+".tar.gz")) as bundle:
            bundle.extractall(work,filter="data")
        state=torch.load(weights,map_location="cpu",weights_only=True)
        state["_policy_temperature"]=torch.tensor(row["temperature"],dtype=torch.float64)
        torch.save(state,work/"submission/v2_weights.pt")
        local=work/"input.tgz"
        with tarfile.open(local,"w:gz") as bundle:
            for part in ("submission","models"):
                bundle.add(work/part,arcname=part)
            for part in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
                bundle.add(root/part,arcname=part)
        remote="/tmp/doom-control3-ref-"+uuid.uuid4().hex
        box.fs.upload_file(str(local),remote+".tgz")
        run=box.process.exec(f'mkdir {remote} && tar xzf {remote}.tgz -C {remote} && cd {remote} && env -i PATH="$PATH" HOME="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python validate.py --device cpu',timeout=120)
        (here/f"daytona_{name}.log").write_text(run.result)
        if run.exit_code or "agent pinned to 1 CPU" not in run.result:
            raise ValueError(f"CPU validation failed for {name}")
        results[name]=dict(temperature=row["temperature"],weights_sha256=c["weights_sha256"],daytona_p99_ms=max(map(float,re.findall(r"p99 ([\d.]+) ms",run.result))))
        tmp=file.with_suffix(".tmp")
        tmp.write_text(json.dumps(results,indent=2))
        tmp.replace(file)
        print(name,results[name]["daytona_p99_ms"],flush=True)
