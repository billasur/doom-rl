import json
import os
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/"tools"))
from commute_runtime import gate_runtime
r=3 if len(sys.argv)>1 else 2
fusion=json.loads((root/f"orchestrator/results/arena/round_{r}/decision.json").read_text())["fusion"]
dest=gate_runtime(root,here/f"gate-r{r}",cross_team=True)
for f in ("models","submission"):
    for p in (Path(fusion["real_combat"]["artifacts_path"])/f).glob("*.py"):
        if p.name not in {"agent.py","cross_gate.py","commute_moe.py","sanskar_policy.py"}:
            (dest/f/p.name).write_bytes(p.read_bytes())
args=[sys.executable,"-m","train.commute_moe"]
for name,role in [("a","real_combat"),("b","keycard")]:
    row=fusion[role]
    args += [f"--expert-{name}",str(Path(row["artifacts_path"])/"submission/v2_weights.pt"),f"--expert-{name}-temperature",str(row["temperature"])]
args += ["--expert-c",str(here.parent/"sanskar_run/submission/weights/policy.pt"),"--expert-c-temperature","0.8","--maps",str(root/"maps/train"),
         "--obsidian-train","/private/tmp/doom-champ-obs","--obsidian-count","100","--run-id",f"control3_r{r}_smoke","--out-dir",str(dest/"out"),
         "--seconds","90","--workers","2","--max-steps","32","--rollout-steps","8","--device","cpu"]
env=dict(os.environ,PYTHONPATH=str(dest))
with (here/f"ppo_r{r}.log").open("w") as log:
    subprocess.run(args,cwd=dest,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
(dest/"submission/v2_weights.pt").write_bytes((dest/"out/final_weights.pt").read_bytes())
with (here/f"validate_gate_r{r}_local.log").open("w") as log:
    subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=dest,check=True,stdout=log,stderr=subprocess.STDOUT)
