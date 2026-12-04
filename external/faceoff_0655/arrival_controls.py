"""Score the frozen single-policy references on the arrival panel, outside Wave 4."""
import json
import os
import shlex
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from e2b import Sandbox

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT)]
from cloud_common import load_environment
from e2b_template import THREAD_ENVS
from run_control import SRC
from championship_metrics import check_common_panels
from arena_scoring import score_panels

def score(spec):
    side,part,reg,cache=spec
    name=f"{side}-{part}"
    temp=reg["temperature"]
    jobs=[("0",temp,r,m) for r in range(1510,1520) for m in range(37)][part::2]
    with tempfile.TemporaryDirectory() as td:
        bundle=Path(td)/"src.tgz"
        with tarfile.open(bundle,"w:gz") as arc:
            for path in (*SRC,"tools/arena_eval_shard.py","maps/two_rooms.wad"):
                arc.add(ROOT/path,arcname=path)
            if side=="sanskar":
                for file in ("agent.py","weights/policy.pt"):
                    arc.add(HERE.parent/"sanskar_run/submission"/file,arcname="control/"+file)
                arc.add(HERE/"champ_eval.tar.gz",arcname="champ_eval.tar.gz")
                arc.add(HERE/"control_panel.py",arcname="control_panel.py")
                script=(HERE/"control_panel.py").read_text().replace('(1280,1281,*range(1300,1310))','range(1510,1520)')
                runner=Path(td)/"holdout.py"
                runner.write_text(script)
                arc.add(runner,arcname="holdout.py")
                command=f"python holdout.py {part} 2"
                result=f"panel-{part}/episodes.jsonl"
            else:
                policy="runtime/"+reg["policy_digest"]+".tar.gz"
                arc.add(HERE/"champ_eval.tar.gz",arcname="runtime/eval.tar.gz")
                arc.add(cache/(reg["policy_digest"]+".tar.gz"),arcname=policy)
                arc.add(cache/reg["cached_weights"],arcname="runtime/0.pt")
                specs={"0":dict(policy=policy,weight="runtime/0.pt",sha256=reg["weights_sha256"])}
                command="mkdir result && DOOM_OUTPUT=/tmp/arrival/result PYTHONPATH=/tmp/arrival python tools/arena_eval_shard.py "+shlex.quote(json.dumps(jobs))+" "+shlex.quote(json.dumps(specs))
                result="result/episodes.jsonl"
        suffix=("_2" if part else "") if side=="sanskar" else "_3"
        env_key=os.environ["E2B_API_KEY"+suffix]
        box=Sandbox.create("doom-rl-cpu",api_key=env_key,envs=THREAD_ENVS,timeout=620,metadata={"generation":"arrival-frozen-controls","run_id":name})
        try:
            box.files.write("/tmp/src.tgz",bundle.read_bytes())
            box.commands.run("mkdir /tmp/arrival && cd /tmp/arrival && tar xzf /tmp/src.tgz && "+command,timeout=540)
            rows=list(map(json.loads,box.files.read("/tmp/arrival/"+result,format="bytes").splitlines()))
            assert len(rows)==185
            print(name,len(rows),flush=True)
            return rows
        finally:
            box.kill()

if __name__=="__main__":
    import time
    load_environment()
    rnd=ROOT/"orchestrator/results/arena/round_3"
    while not (rnd/"decision.json").is_file():
        time.sleep(2)
    d=json.loads((rnd/"decision.json").read_text())
    rows=json.loads((rnd/"scored_candidates.json").read_text())
    winner=d["winner"]
    home=next(x for x in rows if x["run_id"]==winner["run_id"])
    home=dict(home,temperature=winner["temperature"])
    control=d["external_control"]
    choices={"sanskar":control,"home":home}
    specs=[(name,i,row,rnd/"inputs") for name,row in choices.items() for i in range(2)]
    with ThreadPoolExecutor(4) as pool:
        result=list(pool.map(score,specs))
    summary={}
    for offset,(name,row) in enumerate(choices.items()):
        records=result[2*offset]+result[2*offset+1]
        check_common_panels([row],records,10,[row["temperature"]],1510)
        output=HERE/f"arrival_{name}_episodes.jsonl"
        with output.open("w") as stream:
            for r in records:
                print(json.dumps(r),file=stream)
        summary[name]=score_panels([row],records,10,[row["temperature"]])[0]
    (HERE/"arrival_controls.json").write_text(json.dumps(summary,indent=2))
