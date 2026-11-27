import hashlib
import json
from pathlib import Path
import subprocess
import re
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
clone = here.parent / "sanskar_run"
sys.path.insert(0,str(root/"tools"))
from cloud_common import load_environment, volume
weights = clone/"submission/weights/policy.pt"
sha = hashlib.sha256(weights.read_bytes()).hexdigest()
commit = subprocess.check_output(["git","-C",str(clone),"rev-parse","HEAD"],text=True).strip()
def latency(platform):
    return max(map(float,re.findall(r"p99 ([\d.]+) ms",(here/f"validate_{platform}.log").read_text())))
record = dict(run_id="sanskar_control3", team="CTRL", control_number=3, branch="sanskar", commit=commit,
              temperature=0.8, action_count=20, weights_bytes=weights.stat().st_size, weights_sha256=sha,
              weights_path=f"runs/sanskar_control3/{commit}/policy.pt", validator_sha256=hashlib.sha256((root/"validate.py").read_bytes()).hexdigest(),
              local_exit_code=0,daytona_exit_code=0,daytona_p99_ms=latency("daytona"),local_p99_ms=latency("local"),
              suite_asset="runs/v2_gen01/inputs/champ_eval.tar.gz",suite_sha256=hashlib.sha256((here/"champ_eval.tar.gz").read_bytes()).hexdigest(),
              repeat_groups=[[1280,1281],list(range(1300,1310))], scoring="arena_scoring.score_panels",
              evaluation_directory=str(here))
path=root/"orchestrator/results/arena/round_3/control3_registration.json"
path.write_text(json.dumps(record,indent=2)+"\n")
load_environment()
with volume().batch_upload(force=True) as upload:
    upload.put_file(weights,record['weights_path'])
    for file in [path, here/"validate_local.log",here/"validate_daytona.log"]:
        upload.put_file(file,"arena/round_3/control3/"+file.name)
