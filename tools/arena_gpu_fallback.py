"""Replace only the queued student calls with an ordered, budgeted fallback."""
import fcntl
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import modal

from arena_fusion import GPU_IDS
from arena_fusion_modal import DIRECTORY
from arena_modal import reserve
from arena_schedule import dump
from championship import read
from cloud_common import load_environment,publish
from v2_night import marker

L4_RATE=.000222+4*.0000131+10*.00000222
A10_RATE=.000306+4*.0000131+10*.00000222


def redirect():
    target=marker("06:17")
    while (wait:=target-time.time())>0:time.sleep(min(30,wait))
    path=DIRECTORY/"dispatch.json"
    with (DIRECTORY/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        d=json.loads(path.read_text())
        assert set(d["calls"])==set(GPU_IDS)
        if d.get("gpu_redirect_complete"):return
        originals=d.setdefault("original_calls",dict(d["calls"]))
        budget=reserve()
        fn=modal.Function.from_name("doom-rl-arena-fusion-fallback","student")
        gate=modal.Dict.from_name("doom-rl-arena-fusion-reservations")
        def queued(item):
            name,cid=item
            call=modal.FunctionCall.from_id(cid)
            nodes=call.get_call_graph()
            if not nodes or any(n.status.name!="PENDING" or n.task_id for n in nodes):return False
            if read(f"runs/{name}/job_meta.json") or gate.get(name) is not None:return False
            return True
        with ThreadPoolExecutor(2) as pool:
            pending=[name for name,yes in zip(originals,pool.map(queued,originals.items())) if yes]
        now=time.time()
        # Applied credits can lag. Reserve elapsed maximum even when both calls were queued.
        past=max(0,now-d["source_verified_at"])*2*L4_RATE
        remaining=max(0,d["deadline"]-now)
        existing=(2-len(pending))*(remaining+15)*L4_RATE
        funds=budget["estimated_credits_usd"]-5.25-.10-past-existing
        window=min(remaining,funds/(max(1,len(pending))*A10_RATE)-15)
        if pending and window<110:raise RuntimeError("Insufficient credit for the GPU alternatives")
        end=now+window
        d["redirect_deadline"]=end
        d["redirect_funding"]=dict(budget,worst_case_gpu="A10",order=["L4","T4","A10"],floor_usd=5.25,
            prior_max_usd=past,retained_max_usd=existing,replacement_max_usd=len(pending)*(window+15)*A10_RATE)
        actions=d.setdefault("original_dispositions",{})
        for name in GPU_IDS:
            old=originals[name]
            if name not in pending:
                actions[name]={"call":old,"disposition":"retained; provider task assigned, terminal, or training reservation acquired"}
                continue
            if not queued((name,old)):
                actions[name]={"call":old,"disposition":"retained; left the queue during preflight"}
                continue
            call=modal.FunctionCall.from_id(old)
            call.cancel(terminate_containers=True)
            actions[name]={"call":old,"disposition":"queued original cancelled","cancel_acknowledged_at":time.time()}
            dump(path,d)
            job=next(j for j in d["jobs"] if j["run_id"]==name)
            replacement=fn.spawn(job,end)
            d["calls"][name]=replacement.object_id
            actions[name]["replacement"]=replacement.object_id
            dump(path,d)
        d["gpu_redirect_complete"]=True
        dump(path,d)
        publish(path,"arena/round_2/distillation/dispatch.json")
        print(json.dumps(dict(calls=d["calls"],originals=actions,funding=d["redirect_funding"])),flush=True)


if __name__=="__main__":
    load_environment()
    redirect()
