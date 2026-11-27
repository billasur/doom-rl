from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import fcntl
import json
import os
import tarfile
import tempfile
import sys
import time
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT)]
from cloud_common import load_environment
from arena_referee import ARENA,OUT,START,TEMPS,marker,preliminary,score_frozen,write_json
from championship_eval import suite
from championship_metrics import check_common_panels
from e2b import Sandbox
from e2b_template import THREAD_ENVS
from run_control import SRC

def repair(n, group, choices, tasks, keys):
    from collections import defaultdict
    from arena_referee import sha
    labels={t[0] for t in tasks}
    policies={}
    with tempfile.TemporaryDirectory() as folder:
        bundle=Path(folder)/"job.tgz"
        with tarfile.open(bundle,"w:gz") as arc:
            for name in (*SRC,"tools/arena_eval_shard.py","maps/two_rooms.wad"):
                arc.add(ROOT/name,arcname=name)
            arc.add(HERE/"champ_eval.tar.gz",arcname="runtime/eval.tar.gz")
            digests=set()
            for label in labels:
                c=choices[int(label)]
                filename=c["policy_digest"]+".tar.gz"
                policy="runtime/"+filename
                weight=f"runtime/{label}.pt"
                cache=ARENA/"round_3/inputs"
                if filename not in digests:
                    arc.add(cache/filename,arcname=policy)
                    digests.add(filename)
                arc.add(cache/c["cached_weights"],arcname=weight)
                policies[label]=dict(policy=policy,weight=weight,sha256=c["weights_sha256"])
        box=Sandbox.create("doom-rl-cpu",api_key=keys[n%3],envs=THREAD_ENVS,timeout=330,metadata={"generation":"control3-panel-repair","run_id":f"missing-{n}"})
        try:
            box.files.write("/tmp/job.tgz",bundle.read_bytes())
            import shlex
            cmd="mkdir /tmp/repair && cd /tmp/repair && tar xzf /tmp/job.tgz && mkdir result && DOOM_OUTPUT=/tmp/repair/result PYTHONPATH=/tmp/repair python tools/arena_eval_shard.py "+shlex.quote(json.dumps(tasks))+" "+shlex.quote(json.dumps(policies))
            box.commands.run(cmd,timeout=280)
            raw=box.files.read("/tmp/repair/result/episodes.jsonl",format="bytes")
            rows=list(map(json.loads,raw.splitlines()))
            if len(rows)!=len(tasks):
                raise ValueError("Partial repair")
            print("recovered",n,len(rows),flush=True)
            return rows
        finally:
            box.kill()

if __name__=="__main__":
    load_environment()
    lock=(ARENA/".coordinator.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rnd=ARENA/"round_3"
    registration=json.loads((rnd/"registration.json").read_text())
    group=registration["score_group"]
    profile=json.loads((rnd/"preliminary/profile.json").read_text())
    prelim_group=group+("_prelim_lean" if profile["lean"] else "_prelim")
    path=OUT/(prelim_group+"_episodes.jsonl")
    choices=json.loads((rnd/"preliminary/scored_candidates.json").read_text())
    rows=list(map(json.loads,path.read_text().splitlines()))
    games=suite(HERE/"panel-0")
    indices={(s,t,p.name,m):i for i,(s,p,m,t) in enumerate(games)}
    seen={(r["checkpoint"],r["temperature"],r["repeat"],indices[r["suite"],r["tier"],r["wad"],r["map"]]) for r in rows}
    missing=[(str(i),t,r,m) for i in range(len(choices)) for t in profile["temperatures"] for r in (1280,1281) for m in range(37) if (str(i),t,r,m) not in seen]
    keys=[os.environ["E2B_API_KEY"+x] for x in ("","_2","_3")]
    print("missing",len(missing),flush=True)
    if missing:
        with ThreadPoolExecutor(9) as pool:
            jobs=[pool.submit(repair,i,group,choices,missing[i::9],keys) for i in range(9) if missing[i::9]]
            for f in as_completed(jobs):
                rows.extend(f.result())
        check_common_panels(choices,rows,2,profile["temperatures"],1280)
        tmp=path.with_suffix(".repair")
        with tmp.open("w") as stream:
            for r in rows:
                print(json.dumps(r),file=stream)
        tmp.replace(path)
    check_common_panels(choices,rows,2,profile["temperatures"],1280)
    from unittest.mock import patch
    with patch("arena_referee.score_frozen",return_value=None):
        finalists,stage=preliminary(choices,group,rnd)
    registration["preliminary"]=stage
    write_json(rnd/"registration.json",registration)
    print("starting ten-seed final",len(finalists),flush=True)
    score_frozen(group,finalists,10,1300,marker("07:08"))
    registration["scored_at"]=time.time()
    write_json(rnd/"registration.json",registration)
    subprocess.run([sys.executable,str(ROOT/"tools/arena_referee.py"),"--round","3","--candidates",str(rnd/"candidates.json"),
                   "--telemetry",str(rnd/"telemetry.json"),"--resume-score"],cwd=ROOT,check=True)
    from arena_commute import finish
    finish(json.loads((rnd/"decision.json").read_text()))
