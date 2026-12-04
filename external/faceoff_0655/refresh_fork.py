"""Refresh a corrected launch certificate under the original Slot 2 idempotency lock."""
import fcntl
from pathlib import Path
import sys
import json
import time

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/"tools"),str(root)]
from cloud_common import load_environment
from arena_schedule import RECORD,dump
from arena_modal import launch_slot2
from commute_cross_team import review
from commute_gate import select_fork
from v2_night import marker

if __name__=="__main__":
    load_environment()
    with (RECORD/".slot2.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        decision=json.loads((RECORD/"round_3/decision.json").read_text())
        while not (here/"gate-r3-certificate.json").exists() and time.time()<marker("07:16"):
            time.sleep(1)
        checked=review(decision)
        if not checked["authorized"]:
            raise ValueError(checked)
        decision["cross_team_gate"]=checked
        fork=select_fork(decision)
        dump(RECORD/"finale_fork.json",fork)
        print("Corrected launch fork",fork["cross_team"],"p99",checked["certificate"]["daytona_p99_ms"],flush=True)
        while (delay:=marker("07:20")-time.time())>0:
            time.sleep(min(15,delay))
        call=launch_slot2(decision,decision["qualified_ranking"],fork,reservation=lock)
        print("Verified coordinator allocation",call,flush=True)
