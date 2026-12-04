from pathlib import Path
import io
import json
import sys
import tarfile
import tempfile
import time

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/"tools"),str(root)]
from cloud_common import load_environment
from v2_night import marker
from daytona import Daytona
load_environment()
rnd=root/"orchestrator/results/arena/round_3"
while not json.loads((rnd/"control3_fork.json").read_text()).get("authorized") and time.time()<marker("07:18"):
    time.sleep(2)
d=json.loads((rnd/"decision.json").read_text())
f=json.loads((rnd/"control3_fork.json").read_text())
if not f.get("authorized"):
    raise ValueError("Cross-team fork has not passed")
rows=[d["fusion"]["real_combat"],d["fusion"]["keycard"],f["control"]]
cfg=dict(parents=[{k:r[k] for k in ("run_id","weights_path","weights_sha256","temperature")} for r in rows],
         earliest=marker("07:57"),expires=marker("08:16"))
box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
target="/tmp/cross-team-release-"+f["control"]["commit"][:12]
with tempfile.TemporaryDirectory() as td:
    td=Path(td)
    (td/"config.json").write_text(json.dumps(cfg))
    bundle=td/"release.tgz"
    with tarfile.open(bundle,"w:gz") as z:
        z.add(here/"detached_release.py",arcname="detached_release.py")
        z.add(td/"config.json",arcname="config.json")
        for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
            z.add(root/name,arcname=name)
    box.fs.upload_file(str(bundle),target+".tgz")
cmd=f"mkdir -p {target} && tar xzf {target}.tgz -C {target} && cd {target} && (nohup python -u detached_release.py > run.log 2>&1 < /dev/null & echo $! > pid)"
res=box.process.exec(cmd,timeout=30)
if res.exit_code:
    raise RuntimeError(res.result)
for _ in range(20):
    result=box.process.exec(f"cd {target} && cat run.log && kill -0 $(cat pid)",timeout=10)
    if result.exit_code:
        raise RuntimeError(result.result)
    if "Ready" in result.result:
        print(result.result,flush=True)
        (here/"remote_release.json").write_text(json.dumps(dict(path=target,ready=True),indent=2))
        break
    time.sleep(1)
else:
    raise RuntimeError("Remote finalizer readiness not confirmed")
