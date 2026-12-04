"""Referee-owned GPU cutoff and guarded commute dispatch."""
import fcntl
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import modal
from arena_referee import ARENA,write_json
from championship import OUT,read
from championship_handoff import certified_roles, sha, verify_certified_role
from cloud_common import ROOT,load_environment,publish
from commute_funnel import temperatures
from commute_verify import baseline_ok
from remote_coord import execute,provision
from run_championship import SLOT1,slot2
from v2_night import marker


def stats(name):
    stat=modal.Function.from_name("doom-rl-commute",name).get_current_stats()
    return dict(backlog=stat.backlog,runners=stat.num_total_runners,active=stat.num_running_inputs)


def close_slot1():
    ARENA.mkdir(parents=True,exist_ok=True)
    path=ARENA/"slot1_closeout.json"
    calls=json.loads((OUT/"slot1_calls.json").read_text())
    if set(calls)!=set(SLOT1) or len(set(calls.values()))!=3:
        raise ValueError("Slot 1 call inventory differs from the three recorded experiments")
    while (remaining:=marker("05:45")-time.time())>0:
        time.sleep(min(45,remaining))

    def close(name):
        call=modal.FunctionCall.from_id(calls[name])
        try:
            result=call.get(timeout=0)
            disposition="completed" if isinstance(result,dict) else "returned"
        except TimeoutError:
            call.cancel(terminate_containers=True)
            disposition="cancelled at 05:45 cutoff"
        except Exception as err:
            disposition=type(err).__name__
        summary=read(f"runs/{name}/artifacts/train_summary.json") or {}
        return name, dict(call=calls[name],disposition=disposition,export_step=summary.get("global_step"))

    with ThreadPoolExecutor(3) as pool:
        records=dict(pool.map(close,SLOT1))
    for _ in range(12):
        inventory={name:stats(name) for name in ("l4","t4")}
        idle=all(not (s["backlog"] or s["active"] or s["runners"]) for s in inventory.values())
        result=dict(calls=records,functions=inventory,checked_at=time.time(),idle=idle)
        write_json(path,result)
        if idle:break
        time.sleep(5)
    publish(path,"arena/slot1_closeout.json")
    print(json.dumps(result),flush=True)
    return result


def reserve():
    billing=json.loads(subprocess.check_output([sys.executable,"-m","modal","billing","summary","--json"],
                                               text=True,timeout=20))
    # Use the same allowance assumption as the interval scoreboards.
    used=abs(float(billing["adjustments"]["credits"]))
    available=round(max(0,30-used),2)
    return dict(estimated_credits_usd=available,applied_credits_usd=used,cap_usd=5.25,
                source="assumed $30 monthly allowance less Modal's reported applied credits; usage may lag")


def commute_budget(balance,now,gpu_deadline,deadline,screen_temperatures):
    if not now<gpu_deadline<deadline or len(screen_temperatures) not in (1,2):
        raise ValueError("Invalid commute budget window or screen")
    gpu_seconds=min(2700,gpu_deadline-now)+5
    shards=3*len(screen_temperatures)*2+8*10
    gpu=3*gpu_seconds*(.000306+4*.0000131+10*.00000222)
    evaluation=shards*332*(4*.0000131+4*.00000222)
    coordinator=(deadline-now+5)*(.25*.0000131+.00000222)
    maximum=gpu+evaluation+coordinator
    return dict(balance,required_usd=maximum,max_compute_usd=maximum,cpu_shards=shards,
                gpu_max_usd=gpu,eval_max_usd=evaluation,coordinator_max_usd=coordinator,
                screen_temperatures=list(screen_temperatures),
                funded=maximum<=min(balance["estimated_credits_usd"],balance["cap_usd"]))


def verify_backup(report):
    backup=ROOT/"venue_handoff/baseline_0720"
    if not baseline_ok():
        raise ValueError("Offline baseline checksum inventory failed")
    packed=json.loads((backup/"final_10seed.json").read_text())
    if (packed["repeats"] != 10 or not packed["complete"]
            or any(packed["winner"][field] != report["winner"][field]
                   for field in ("run_id", "temperature", "export_sha256"))):
        raise ValueError("Offline backup differs from the certified ten-seed winner")
    roles = certified_roles(report)
    manifest = json.loads((backup/"roles.json").read_text())
    if set(manifest) != set(roles):
        raise ValueError("Offline backup is missing a certified role")
    for i, (name, row) in enumerate(roles.items(), 1):
        source = f"roles/{name}"
        checkpoint = f"checkpoints/{i}_{row['run_id']}.pt"
        expected = dict(run_id=row['run_id'], temperature=row['temperature'],
                        export_sha256=row['export_sha256'], policy_digest=row['policy_digest'],
                        source=source, checkpoint=checkpoint)
        if manifest[name] != expected or sha(backup/checkpoint) != row['export_sha256']:
            raise ValueError(f"Offline backup differs from the certified {name} role")
        verify_certified_role(row, backup/source)
    verify_certified_role(roles["overall"], backup)


def launch_slot2(report,ranking,fork,*,reservation=None):
    ARENA.mkdir(parents=True,exist_ok=True)
    guard=(ARENA/".slot2.lock").open("a") if reservation is None else nullcontext(reservation)
    with guard as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        existing=read("runs/championship/slot2_call.json")
        if existing and existing.get("id"):
            return existing["id"]
        heartbeat=read("runs/commute_finale/heartbeat.json")
        if heartbeat and heartbeat.get("coordinator"):
            return heartbeat["coordinator"]
        if not marker("07:20")<=time.time()<marker("07:28"):
            raise TimeoutError("Commute launch window is closed")
        verify_backup(report)
        inventory={name:stats(name) for name in ("coordinator","l4","t4","eval_shard")}
        if any(s["active"] or s["backlog"] for s in inventory.values()):
            raise RuntimeError("Commute function already has active or queued input")
        balance=reserve()
        budget=commute_budget(balance,time.time(),marker("08:00"),marker("08:10"),temperatures(report))
        authorization=dict(checked_at=time.time(),winner=report["winner"]["run_id"],budget=budget,
                           baseline_verified=True,prelaunch_inventory=inventory,authorized=False)
        record=ARENA/"slot2_authorization.json"
        if not budget["funded"]:
            write_json(record,authorization)
            raise ValueError("Commute worst-case compute exceeds available credit or the $5.25 cap")
        if fork.get("cross_team") and fork.get("connectivity_owner")=="modal_coordinator":
            authorization.update(authorized=True,daytona_modal_connected=False,connectivity_owner="modal_coordinator",
                                 before_gpu="read volume and SHA-256 verify all three expert exports",
                                 daytona_gate_p99_ms=fork["certificate"]["daytona_p99_ms"])
        else:
            sandbox=provision()
            execute(sandbox,"modal volume ls doom-rl-vol-v2 >/dev/null",timeout=45)
            authorization.update(authorized=True,daytona_modal_connected=True)
        write_json(record,authorization)
        publish(record,"arena/slot2_authorization.json")
        return slot2(ranking, fusion=report['fusion'], fork=fork)


if __name__=="__main__":
    if sys.argv[1:]!=["close-slot1"]:
        raise SystemExit("usage: tools/arena_modal.py close-slot1")
    load_environment()
    close_slot1()
