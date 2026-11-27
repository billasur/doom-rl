"""Dispatch the two Round 2 students once and register their trained weights for the championship."""
import fcntl
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from arena_fusion import GPU_IDS, distillation_jobs
from arena_modal import reserve
from arena_schedule import RECORD, dump
from championship import candidate, read
from cloud_common import load_environment, publish, volume
from v2_night import marker

DIRECTORY = RECORD/"round_2"/"distillation"
PAIR_RATE = 2*(.000222+4*.0000131+10*.00000222)


def training_window(balance, now, cutoff):
    # Include startup and scale-down headroom. Preserve at least $5.25 of reported credit.
    funding = min(3.50, balance-5.25)
    seconds = min(3000, int(cutoff-now), int((funding-.10)/PAIR_RATE)-15)
    if seconds < 110:
        raise RuntimeError("Insufficient unreserved balance or training time for both L4s")
    return seconds


def verify_sources(fusion):
    deployment=json.loads((DIRECTORY/"deployment.json").read_text())
    by_path={}
    for role in ("real","combat","keycard","real_combat"):
        row=fusion[role]
        if row["local_exit_code"]!=0 or row["daytona_exit_code"]!=0 or row["daytona_p99_ms"]>=4:
            raise ValueError(f"Missing standalone certificate for {role}")
        if row["policy_digest"]!=deployment["policy_digest"]:
            raise ValueError(f"{role} inference source differs from deployed fusion source")
        prior=by_path.setdefault(row["weights_path"],row["weights_sha256"])
        if prior!=row["weights_sha256"]:
            raise ValueError("Conflicting frozen weight digests")
    def verify(pair):
        path,expected=pair
        digest=hashlib.sha256()
        for block in volume().read_file(path):
            digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError(f"Frozen trainer source changed at {path}")
    with ThreadPoolExecutor(4) as checks:
        list(checks.map(verify,by_path.items()))
    return deployment["policy_digest"]


def launch():
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    with (DIRECTORY/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record = DIRECTORY/"dispatch.json"
        calls = json.loads(record.read_text()) if record.exists() else {}
        if set(calls.get("calls",{})) == set(GPU_IDS):
            return calls
        report = json.loads((RECORD/"round_2"/"decision.json").read_text())
        fusion = report["fusion"]
        if not fusion["keycard"].get("wildcard_evidence"):
            raise ValueError("Missing keycard teacher pickup-to-unlock proof")
        if not marker("06:02")<=time.time()<marker("06:55"):
            raise TimeoutError("Round 2 distillation dispatch window closed")
        if not calls:
            policy_digest=verify_sources(fusion)
            budget = reserve()
            now = time.time()
            seconds = training_window(budget["estimated_credits_usd"],now,marker("06:54:50"))
            calls = dict(calls={}, jobs=distillation_jobs(fusion,seconds), deadline=now+seconds,
                         funding=dict(budget,reserve_floor_usd=5.25), modeled_pair_usd=round((seconds+15)*PAIR_RATE,3),
                         source_verified_at=time.time(),policy_digest=policy_digest,
                         teachers={k:{f:fusion[k][f] for f in ("run_id","weights_path","weights_sha256","temperature")}
                                   for k in ("real","combat","keycard")})
            dump(record,calls)
        fn=modal.Function.from_name("doom-rl-arena-fusion","fusion_l4")
        for job in calls["jobs"]:
            name = job["run_id"]
            if name not in calls["calls"]:
                seconds = int(calls["deadline"]-time.time())
                if seconds<60: raise TimeoutError("L4 call deadline elapsed")
                call = fn.with_options(timeout=seconds).spawn(job,calls["deadline"])
                calls["calls"][name]=call.object_id
                dump(record,calls)
        return calls


def close_students():
    dispatch=DIRECTORY/"dispatch.json"
    record=json.loads(dispatch.read_text())
    ids=record["calls"]
    if set(ids)!=set(GPU_IDS) or len(set(ids.values()))!=2:
        raise ValueError("Expected the two distinct student calls in the dispatch receipt")
    deadline=record["deadline"]
    def close(name):
        while True:
            latest=json.loads(dispatch.read_text())
            call_id=latest["calls"][name]
            original=latest.get("original_dispositions",{}).get(name,{})
            stop=latest.get("redirect_deadline",deadline) if original.get("replacement")==call_id else deadline
            remaining=stop-time.time()
            if remaining<=0:break
            time.sleep(min(30,remaining))
        call=modal.FunctionCall.from_id(call_id)
        result=dict(call_id=call_id,deadline=stop,checked_at=time.time(),original=original)
        try:
            returned=call.get(timeout=0)
            result.update(disposition="completed",returned_step=returned.get("global_step") if isinstance(returned,dict) else None)
        except Exception as err:
            result["get_error"]=type(err).__name__
            for attempt in range(3):
                try:
                    call.cancel(terminate_containers=True)
                    result.update(disposition="cancelled at absolute cutoff",cancel_acknowledged_at=time.time())
                    break
                except Exception as cancel_error:
                    result.update(disposition="cancellation unconfirmed",cancel_error=type(cancel_error).__name__)
                    if attempt<2:time.sleep(1)
        try:
            result["provider_status"]=[node.status.name for node in call.get_call_graph()]
            summary=read(f"runs/{name}/artifacts/train_summary.json") or {}
            result["export_step"]=summary.get("global_step")
        except Exception as err:
            result["receipt_error"]=type(err).__name__
        return name,result

    with ThreadPoolExecutor(2) as pool:
        outcomes=dict(pool.map(close,ids))
    receipt=dict(deadline=deadline,checked_at=time.time(),calls=outcomes)
    path=DIRECTORY/"closeout.json"
    dump(path,receipt)
    publish(path,"arena/round_2/distillation/closeout.json")
    print(json.dumps(receipt),flush=True)
    if any(r["disposition"]=="cancellation unconfirmed" for r in outcomes.values()):
        raise RuntimeError("Unconfirmed L4 cancellation at the absolute deadline")


def comparison_entries():
    """Register the three completed GPU exports and the two certified incoming parents."""
    from run_championship import SLOT1, modal_outputs
    fusion=json.loads((RECORD/"round_2"/"decision.json").read_text())["fusion"]
    entries=modal_outputs()
    if {r["run_id"] for r in entries} != set(SLOT1):
        raise RuntimeError("Missing a completed Slot 1 export")
    policy_root=fusion["real"]["code_root"]
    return ([dict(row,team="S1",code_root=policy_root,source_kind="slot1") for row in entries]
            + [dict(fusion[role],team="CTRL",source_kind="control") for role in ("keycard","real_combat")])


def championship_candidates():
    comparisons=comparison_entries()
    dispatch=DIRECTORY/"dispatch.json"
    if not dispatch.is_file():
        dump(DIRECTORY/"student_exports.json",dict(candidates=[],errors={"dispatch":"No dispatch receipt found"}))
        return comparisons
    record=json.loads(dispatch.read_text())
    fusion=json.loads((RECORD/"round_2"/"decision.json").read_text())["fusion"]
    def collect(j):
        name=j["run_id"]
        parent=fusion[j["fusion_role"]]
        prefix=f"runs/{name}/artifacts"
        while True:
            summary=read(prefix+"/train_summary.json") or {}
            if summary.get("global_step",0)>parent["step"]:
                row=candidate(name,prefix,summary)
                break
            if time.time()>=record["deadline"]+3:
                dirs=volume().listdir(prefix+"/snapshots")
                row=None
                for entry in sorted(dirs,key=lambda e:e.path,reverse=True):
                    location=prefix+"/snapshots/"+Path(entry.path).name
                    snap=read(location+"/snapshot.json") or {}
                    if snap.get("step",0)>parent["step"] and (not row or row["step"]<snap["step"]):
                        row=dict(run_id=name,step=snap["step"],state_path=location+"/state.pt",
                                 best=False,weights_path=location+"/weights.pt")
                if row is None: raise RuntimeError(f"No trained L4 export for {name}")
                break
            time.sleep(4)
        return dict(row,team="L4",family="distilled",code_root=parent["code_root"],
                    train_config=j["config"],parent=parent["run_id"],teacher_roles=record["teachers"])
    exported, errors = [], {}
    with ThreadPoolExecutor(2) as pool:
        results = {j["run_id"]:pool.submit(collect,j) for j in record["jobs"]}
        for name,result in results.items():
            try:
                exported.append(result.result())
            except Exception as exc:
                errors[name]=f"{type(exc).__name__}: {exc}"
    dump(DIRECTORY/"student_exports.json",dict(candidates=exported,errors=errors))
    return exported+comparisons


if __name__=="__main__":
    load_environment()
    if sys.argv[1:]==["--close"]:
        close_students()
        sys.exit(0)
    if sys.argv[1:]==["--wait"]:
        target=RECORD/"round_2"/"decision.json"
        while time.time()<marker("06:02") or not target.is_file():
            if time.time()>marker("06:53"):
                raise TimeoutError("No certified Round 2 decision within the fusion launch window")
            time.sleep(min(30,max(1,marker("06:02")-time.time())) if time.time()<marker("06:02") else 1)
    elif sys.argv[1:]:
        raise SystemExit("usage: tools/arena_fusion_modal.py [--wait|--close]")
    print(json.dumps(launch()["calls"]),flush=True)
