from pathlib import Path
import hashlib
import json
import re
import sys
import tarfile
import tempfile
import uuid

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/"tools"))
from cloud_common import load_environment
from daytona import Daytona
r=int(sys.argv[1])
work=here/f"gate-r{r}"
decision=root/f"orchestrator/results/arena/round_{r}/decision.json"
if not decision.exists():
    decision=decision.with_name("decision.pending.json")
fusion=json.loads(decision.read_text())["fusion"]
load_environment()
box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
remote="/tmp/doom-cross3-"+uuid.uuid4().hex
with tempfile.TemporaryDirectory() as td:
    archive=Path(td)/"validation.tgz"
    with tarfile.open(archive,"w:gz") as out:
        for file in [*work.glob("models/*.py"),*work.glob("submission/*.py"),work/"submission/v2_weights.pt",
                     work/"submission/requirements.txt",work/"validate.py",work/"maps/two_rooms.wad",work/"docker/requirements.lock"]:
            out.add(file,arcname=file.relative_to(work))
    box.fs.upload_file(str(archive),remote+".tgz")
result=box.process.exec(f'mkdir {remote} && tar xzf {remote}.tgz -C {remote} && cd {remote} && env -i PATH="$PATH" HOME="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python validate.py --device cpu',timeout=120)
(here/f"validate_gate_r{r}_daytona.log").write_text(result.result)
latencies=re.findall(r"p99 ([\d.]+) ms",result.result)
p99=max(map(float,latencies)) if latencies else None
control=json.loads((root/"orchestrator/results/arena/round_3/control3_registration.json").read_text())
receipt=dict(round=r,daytona_exit_code=result.exit_code,pinned="agent pinned to 1 CPU" in result.result,daytona_p99_ms=p99,
             experts=[{k:c[k] for k in ("run_id","temperature","weights_sha256")} for c in (fusion["real_combat"],fusion["keycard"],control)],
             archive_weights_sha256=hashlib.sha256((work/"submission/v2_weights.pt").read_bytes()).hexdigest(),
             ppo=json.loads((work/"out/train_summary.json").read_text()))
receipt["passed"]=bool(receipt["pinned"] and result.exit_code==0 and p99 is not None and p99<10 and receipt["ppo"]["frozen_experts_equal"] and receipt["ppo"]["route_delta_l2"]>0)
(here/f"gate-r{r}-certificate.json").write_text(json.dumps(receipt,indent=2))
print("round",r,"kernel p99",p99,"passed",receipt["passed"])
if not receipt["passed"]:
    raise SystemExit(1)
