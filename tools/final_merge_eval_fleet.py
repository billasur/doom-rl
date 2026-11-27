"""Thirty E2B sandboxes reused for the freeze screen and both official panels."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uuid import uuid5,NAMESPACE_URL

from e2b import Sandbox,SandboxQuery,SandboxState
from build_e2b_template import modal_credentials
from cloud_common import ROOT,load_environment,publish
from e2b_template import THREAD_ENVS
from final_merge_eval_inputs import BASE,OUT,CACHE,PANEL1,SCREEN,ASSET_SHA,load,sha,seed_plan,manifest,references,build_code,fetch_candidate
from final_merge_eval_metrics import panel,screen_panel,choose,summarize,promote,write
from commute_funnel import SCREEN_MAPS
from v2_night import marker

GEN="final_merge_eval"
STAGE=Path(__file__).with_name("final_merge_eval_stage.py")
BOX_ROOT="/tmp/final-merge-eval"
RUN_STOP="09:07:36"
KILL="09:07:45"
END="09:08"
def keys():return [os.environ["E2B_API_KEY"+s] for s in ("","_2","_3")]
def active(api_key):
    pager=Sandbox.list(api_key=api_key,query=SandboxQuery(state=[SandboxState.RUNNING]),limit=100,request_timeout=5)
    rows=[]
    while pager.has_next:rows.extend(pager.next_items())
    return rows
def inventory():
    with ThreadPoolExecutor(3) as pool:return list(pool.map(active,keys()))
def safe_row(c):
    return {k:c[k] for k in ("run_id","abi","temperature","weights_path","weights_sha256") if k in c}
def merge_record(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)

class Slot:
    def __init__(self,i,source):
        self.i=i;self.project=i//10;self.key=keys()[self.project];self.box=None;self.source=source;self.generation=0
    def open(self):
        if time.time()>marker(KILL)-25:raise TimeoutError("No time for a new eval sandbox")
        ttl=max(5,int(marker(KILL)-time.time()))
        token=uuid5(NAMESPACE_URL,f"doom/{GEN}/{self.i}/{self.generation}")
        self.box=Sandbox.create("doom-rl-cpu",api_key=self.key,timeout=ttl,envs=THREAD_ENVS,
            metadata={"generation":GEN,"run_id":f"slot_{self.i:02d}"},idempotency_key=str(token),request_timeout=35)
        write(OUT/"slots"/f"{self.i:02d}_{self.generation}.json",dict(id=self.box.sandbox_id,project=self.project+1,ttl=ttl))
        self.box.files.write("/tmp/final-merge-stage.py",STAGE.read_bytes(),request_timeout=25)
    def close(self):
        if self.box is None:return
        box=self.box
        for _ in range(3):
            try:
                box.kill(request_timeout=8);self.box=None;return
            except Exception as exc:
                if "not found" in str(exc).lower() or "already" in str(exc).lower():
                    self.box=None;return
                time.sleep(.2)
        raise RuntimeError("Unable to verify sandbox termination for "+box.sandbox_id)
    def run(self,job,c,tasks):
        local=OUT/"shards"/(job+".jsonl")
        spec=dict(source_path=self.source["volume_path"],source_sha256=self.source["sha256"],job=job,
                  choice=safe_row(c),tasks=tasks,stop_at=marker("09:01:57" if job.startswith("screen_") else RUN_STOP))
        if local.exists():
            receipt=load(local.with_suffix(".json"))
            if not receipt.get("partial") and receipt["run_id"]==c["run_id"] and receipt["tasks"]==tasks and receipt["source_sha256"]==self.source["sha256"]:
                return list(map(json.loads,local.open())),receipt["weights_sha256"]
        for attempt in range(3):
            try:
                if self.box is None:self.open()
                config="/tmp/"+job+".json"
                self.box.files.write(config,json.dumps(spec),request_timeout=18)
                remain=max(1,int(spec["stop_at"]-time.time())+5)
                opts={"user":"root","envs":{**modal_credentials(),"PYTHONUSERBASE":"/home/user/.local"}}
                res=self.box.commands.run("python /tmp/final-merge-stage.py "+config,timeout=remain,request_timeout=remain+5,**opts)
                meta=json.loads(res.stdout.strip().splitlines()[-1])
                data=gzip.decompress(bytes(self.box.files.read(BOX_ROOT+"/"+job+".gz",format="bytes",request_timeout=30)))
                if hashlib.sha256(data).hexdigest()!=meta["sha256"]:raise ValueError("Result checksum mismatch")
                rows=list(map(json.loads,data.splitlines()))
                if (len(rows)!=len(tasks) and not meta.get("partial")) or any(r["checkpoint"]!=c["run_id"] or r["temperature"]!=c["temperature"] for r in rows):
                    raise ValueError("Unexpected policy labels or row count")
                if c.get("weights_sha256",meta["weights_sha256"])!=meta["weights_sha256"]:raise ValueError("Checkpoint mutated")
                merge_record(local,rows)
                write(local.with_suffix(".json"),dict(run_id=c["run_id"],tasks=tasks,source_sha256=self.source["sha256"],
                                                    weights_sha256=meta["weights_sha256"],rows=len(rows),partial=meta.get("partial",False),ended_at=time.time()))
                print(job,len(rows),time.strftime("%H:%M:%S"),flush=True)
                return rows,meta["weights_sha256"]
            except Exception as exc:
                detail=getattr(exc,"stderr","") or str(exc)
                print("shard failure",job,type(exc).__name__,detail[-650:],flush=True)
                if attempt==2 or spec["stop_at"]-time.time()<25:raise
                self.close();self.generation+=1
        raise AssertionError("Unreachable")


def allocation(choices):
    weights=[{"home":1.0,"sanskar":1.1,"gate":(2.6 if c["cohort"]=="2-expert" else 3.6)}[c["abi"]] for c in choices]
    counts=[1]*len(choices)
    while sum(counts)<30:
        i=max(range(len(counts)),key=lambda n:weights[n]/counts[n]);counts[i]+=1
    return counts


def remote_source():
    dest=build_code();bundle=OUT/"runtime.tar.gz";d=sha(bundle);key=f"runs/final_merge_eval_assets/{d}.tar.gz"
    publish(bundle,key);record=dict(sha256=d,volume_path=key,bytes=bundle.stat().st_size)
    write(OUT/"source.json",record);return record


def launch():
    if not marker("09:00")<=time.time()<marker("09:02:15"):raise ValueError("Outside authorized evaluation start window")
    if not (OUT/"training_clearance.json").is_file():raise ValueError("Root training clearance is missing")
    if any(inventory()):raise RuntimeError("Training sandboxes have not all cleared")
    choices=manifest();refs=references();fresh=seed_plan();source=load(OUT/"source.json")
    if sha(OUT/"runtime.tar.gz")!=source["sha256"]:raise ValueError("Local and registered evaluator bundles differ")
    write(OUT/"seed_reveal.json",dict(**load(OUT/"seed_draw.private.json"),repeats=fresh,at=time.time()))
    slots=[Slot(i,source) for i in range(30)]
    clear=load(OUT/"training_clearance.json")
    if clear.get("frozen_weights"):
        for c in choices:c["weights_sha256"]=clear["frozen_weights"][c["run_id"]]
    try:
        tasks=[[r,i] for r in SCREEN for i in SCREEN_MAPS]
        rows=[];missing_screen={}
        with ThreadPoolExecutor(30) as pool:
            jobs={pool.submit(s.run,f"screen_{i:02d}",c,tasks):c for i,(s,c) in enumerate(zip(slots,choices))}
            for f in as_completed(jobs):
                c=jobs[f]
                try:rr,d=f.result()
                except Exception as exc:missing_screen[c["run_id"]]=type(exc).__name__;continue
                if len(rr)!=len(tasks):
                    missing_screen[c["run_id"]]=f"{len(rr)}/{len(tasks)}";continue
                c["weights_sha256"]=d;rows.extend(rr)
        from championship_eval import suite
        games=suite(OUT/"runtime/asset")
        expected={(aux,tier,path.name,game) for i in SCREEN_MAPS for aux,path,game,tier in [games[i]]}
        completed=[c for c in choices if c["run_id"] not in missing_screen]
        screened,digest=screen_panel(completed,rows,SCREEN,expected)
        selected,values=choose(completed,screened)
        now=time.time()
        write(OUT/"screen.json",dict(scored_at=now,epochs=list(SCREEN),selected=selected,all_candidates=choices,
                                     screen_score_formula="real_sum + 2 * T3_sum",missing=missing_screen,complete=not missing_screen,completed_screen_episodes=len(rows),metrics=values,map_seed_sha256=digest))
        print("selected",[(c["run_id"],c["cohort"]) for c in selected],flush=True)
        field=selected+refs
        counts=allocation(field);write(OUT/"finalists.json",dict(choices=field,sandbox_counts=counts,selected_at=now))
        threading.Thread(target=cache_finalists,args=(selected,),daemon=True).start()
        stage2=[[rep,m] for rep in (*PANEL1,*fresh) for m in range(37)]
        rows=[];index=0
        with ThreadPoolExecutor(30) as pool:
            jobs=[]
            for c,n in zip(field,counts):
                for part in range(n):
                    jobs.append(pool.submit(slots[index].run,f"final_{index:02d}",c,stage2[part::n]));index+=1
            failures=[]
            for f in as_completed(jobs):
                try:rows.extend(f.result()[0])
                except Exception as exc:failures.append(type(exc).__name__)
        merge_record(OUT/"final_episodes.jsonl",rows)
        measured=time.time()
        close_slots(slots)
        score_final(field,rows,fresh,measured,failures)
    except Exception as exc:
        if not (OUT/"decision.json").exists():
            write(OUT/"decision.json",dict(winner="B04",candidate=refs[0],complete=False,reason=str(exc),
                                           status="Evaluation incomplete; retain incumbent.",measured_at=time.time()))
        raise
    finally:
        close_slots(slots)
        verify_idle()


def cache_finalists(choices):
    with ThreadPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(fetch_candidate,c) for c in choices]):
            try:print("cached",f.result()["run_id"],flush=True)
            except Exception as e:print("local cache failure",type(e).__name__,str(e)[:160],flush=True)


def close_slots(slots):
    with ThreadPoolExecutor(30) as pool:
        for f in as_completed([pool.submit(s.close) for s in slots]):
            try:f.result()
            except Exception as exc:print("cleanup",type(exc).__name__,flush=True)


def score_final(field,rows,fresh,measured,failures=()):
    selected=[c for c in field if c["cohort"]!="reference"]
    panelsets=[];insufficient={}
    for label,reps in (("panel1",PANEL1),("panel2",fresh)):
        subset=[r for r in rows if r["repeat"] in reps]
        good=[];clean=[]
        for c in field:
            each=[r for r in subset if r["checkpoint"]==c["run_id"]]
            try:panel([c],each,reps)
            except ValueError as exc:insufficient[f"{label}/{c['run_id']}"]=str(exc);continue
            good.append(c);clean.extend(each)
        if good:
            scores,d=panel(good,clean,reps);present_refs=[c["run_id"] for c in good if c["cohort"]=="reference"]
            scores_summary=summarize(scores,refs=present_refs)
        else:scores={};scores_summary={};d=None
        panelsets.append(scores_summary)
        write(OUT/(label+".json"),dict(repeats=reps,map_seed_sha256=d,per_seed=scores,metrics=scores_summary))
    expected=load(OUT/"matched_control_audit.json")["metrics"]
    drift={}
    for name,metric in expected.items():
        if name in panelsets[0]:
            observed=panelsets[0][name]["absolute"]["composite"]["estimate"]
            if abs(observed-metric["composite"])>1e-6:drift[name]=dict(observed=observed,historical=metric["composite"])
    write(OUT/"metrics.json",dict(panels=dict(panel1=panelsets[0],panel2=panelsets[1]),incomplete=insufficient,
                                  control_replay_mismatches=drift,
                                  CI_unit="Paired whole-repeat bootstrap; counts scaled to panel-specific sample sizes",
                                  seeds=load(OUT/"protocol.json")))
    if insufficient:
        winner="B04"
        if all(k in panelsets[1] for k in ("B04","Commute_B08")) and panelsets[1]["Commute_B08"]["paired"]["B04"]["composite"]["estimate"]>0:
            winner="Commute_B08"
        decision=dict(winner=winner,reason="Incomplete championship field; use complete fresh-panel control comparison when available.")
    elif drift:decision=dict(winner="B04",reason="Primary reference replay drifted from its registered historical score; retain the incumbent pending review.")
    else:decision=promote(selected,panelsets)
    decision["candidate"]=next(c for c in field if c["run_id"]==decision["winner"])
    decision.update(measured_at=measured,complete=not (insufficient or drift),control_replay_mismatches=drift,episodes=len(rows),expected_episodes=3885,
                    screen_episodes=load(OUT/"screen.json")["completed_screen_episodes"],expected_screen_episodes=960,
                    screen_complete=load(OUT/"screen.json")["complete"],missing=insufficient,shard_failures=failures,original_b04_panel1=1852.03,
                    metric_file=str(OUT/"metrics.json"))
    write(OUT/"decision.json",decision);print("decision",decision["winner"],flush=True)


def verify_idle():
    groups=inventory()
    app_rows=json.loads(subprocess.check_output([sys.executable,"-m","modal","app","list","--json"],text=True,timeout=30))
    nonidle=[dict(app=r.get("description"),tasks=int(r.get("tasks",0))) for r in app_rows if int(r.get("tasks",0))>0]
    result=dict(checked_at=time.time(),e2b_active={str(i+1):len(g) for i,g in enumerate(groups)},
                modal_active_apps=nonidle,modal_tasks=sum(r["tasks"] for r in nonidle))
    write(OUT/"cloud_zero.json",result);return result


def watchdog():
    while (remaining:=marker(KILL)-time.time())>0:time.sleep(min(50,remaining))
    def stop_project(project,key):
        for attempt in range(5):
            try:
                boxes=active(key)
                if not boxes:return
                with ThreadPoolExecutor(10) as pool:
                    calls=[pool.submit(Sandbox.kill,box.sandbox_id,api_key=key,request_timeout=4) for box in boxes]
                    for call in calls:
                        try:call.result()
                        except Exception:pass
            except Exception as exc:print("inventory retry",project,type(exc).__name__,flush=True)
            time.sleep(.2)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(stop_project,range(1,4),keys()))
    for attempt in range(4):
        try:
            result=verify_idle()
            if not any(result["e2b_active"].values()) and not result["modal_tasks"]:
                print("cutoff",result,flush=True);return
        except Exception as exc:print("verification retry",type(exc).__name__,flush=True)
        time.sleep(.2)
    raise RuntimeError("Could not confirm zero cloud activity at cutoff")


def wait_and_launch():
    while time.time()<marker("09:02:15"):
        if time.time()>=marker("09:00") and (OUT/"training_clearance.json").is_file():
            try:pending=any(inventory())
            except Exception as exc:
                print("handover inventory retry",type(exc).__name__,flush=True);pending=True
            if not pending:return launch()
        time.sleep(.5)
    raise TimeoutError("Training clearance or provider zero was unavailable within the authorized window")


if __name__=="__main__":
    load_environment()
    modes={"arm":wait_and_launch,"prepare":remote_source,"launch":launch,"watchdog":watchdog,"verify":verify_idle}
    if len(sys.argv)!=2 or sys.argv[1] not in modes:raise SystemExit("prepare|launch|watchdog|verify")
    modes[sys.argv[1]]()
