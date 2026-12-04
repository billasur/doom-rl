"""Deploy the validated overlay and use the user-approved Modal-native connectivity owner."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/"tools"),str(root)]
from cloud_common import load_environment
from arena_schedule import RECORD,dump
from championship_handoff import verify_certified_role
from arena_modal import launch_slot2
from v2_night import marker

if __name__=="__main__":
    load_environment()
    report=json.loads((RECORD/"round_3/decision.json").read_text())
    parent=report["fusion"]["real_combat"]
    code=Path(parent["artifacts_path"])
    verify_certified_role(parent,code)
    with tempfile.TemporaryDirectory(prefix="doom-cross-deploy-") as td:
        stage=Path(td)/"repo"
        ignore=shutil.ignore_patterns(".git",".venv",".env",".env.*",".codex","__pycache__","*.pyc","arena","external",
                                     "venue_handoff","results","*.wad","*.mp4","*.log")
        shutil.copytree(root,stage,ignore=ignore)
        (stage/"maps").mkdir(exist_ok=True)
        shutil.copy2(root/"maps/two_rooms.wad",stage/"maps/two_rooms.wad")
        for part in ("models","submission"):
            shutil.rmtree(stage/part)
            shutil.copytree(code/part,stage/part,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=stage,check=True)
        subprocess.run([sys.executable,"-m","modal","deploy","commute_fleet.py"],cwd=stage,check=True)
    if time.time()>=marker("07:20"):
        raise TimeoutError("Idle reservation handoff missed the prelaunch window")
    # Release only the idle helper this task started. The scheduler and all provider jobs stay active.
    processes=subprocess.check_output(["ps","-axo","pid=,command="],text=True)
    waiting=[]
    for line in processes.splitlines():
        parts=line.strip().split(maxsplit=1)
        if len(parts)==2 and parts[1].split()[-2:]==["-u","external/faceoff_0655/refresh_fork.py"] and "python" in parts[1].split()[0]:
            waiting.append(int(parts[0]))
    if len(waiting)!=1:
        raise RuntimeError(f"Expected one idle reservation helper, found {waiting}")
    os.kill(waiting[0],signal.SIGTERM)
    with (RECORD/".slot2.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fork=json.loads((RECORD/"finale_fork.json").read_text())
        if not fork.get("cross_team") or fork["certificate"]["daytona_p99_ms"]>=10:
            raise ValueError("Missing validated three-expert fork")
        fork["connectivity_owner"]="modal_coordinator"
        dump(RECORD/"finale_fork.json",fork)
        print("Modal-native prelaunch check staged; waiting for 07:20",flush=True)
        while (delay:=marker("07:20")-time.time())>0:
            time.sleep(min(15,delay))
        call=launch_slot2(report,report["qualified_ranking"],fork,reservation=lock)
        print("Detached coordinator",call,flush=True)
