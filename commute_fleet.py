"""Deployed, deadline-bounded Modal experiments and autonomous commute coordinator."""
import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import modal
if Path("/root/repo/modal_fleet.py").is_file():
    sys.path.insert(0, "/root/repo")
from modal_fleet import DATA, REPO, checkpoint, image, run_burst, vol

app=modal.App("doom-rl-commute")
mounts={"/data":vol}


def train_before(job,deadline):
    remain=int(deadline-time.time())-20
    if remain<60:raise TimeoutError("GPU training window closed")
    vol.reload()
    metadata=DATA/'runs'/job['run_id']/'job_meta.json'
    if metadata.is_file():
        stored=json.loads(metadata.read_text())['job']
        if {k:v for k,v in stored.items() if k!='wall_budget_sec'} != {k:v for k,v in job.items() if k!='wall_budget_sec'}:
            raise ValueError('Conflicting run specification')
        return run_burst(stored)
    return run_burst(dict(job,wall_budget_sec=min(job['wall_budget_sec'],remain)))


@app.function(image=image,volumes=mounts,gpu="T4",cpu=3,memory=8192,timeout=6450,scaledown_window=2,retries=0)
def t4(job,deadline):
    return train_before(job,deadline)


@app.function(image=image,volumes=mounts,gpu=["L4","T4","A10"],cpu=(4,4),memory=(10240,10240),timeout=6450,scaledown_window=2,retries=0)
def l4(job,deadline):
    if job.get("kind")=="moe":
        sys.path.insert(0,str(REPO/"tools"))
        from commute_gate_job import train_gate
        return train_gate(job,deadline,REPO,DATA,vol,checkpoint)
    return train_before(job,deadline)


@app.function(image=image,volumes=mounts,cpu=(4,4),memory=(4096,4096),timeout=330,scaledown_window=2,retries=0,max_containers=40)
def eval_shard(label,path,temp,repeat,deadline,moe=False,screen_only=False,cross_team=False):
    seconds = int(deadline - time.time())
    if seconds <= 10:
        raise TimeoutError("Evaluation window closed")
    vol.reload()
    sys.path[:0]=[str(REPO),str(REPO/'tools')]
    from arena_skill_evidence import ordered_unlock
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        from commute_funnel import SCREEN_MAPS
        tasks = [(label,temp,repeat,m) for m in (SCREEN_MAPS if screen_only else range(37))]
        from commute_runtime import gate_runtime
        policy_repo=gate_runtime(REPO,work/"gate_runtime",cross_team=cross_team) if moe else REPO
        env = {**os.environ, "PYTHONPATH":f"{policy_repo}:{policy_repo}/tools", "OMP_NUM_THREADS":"1",
               "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "DOOM_ARENA_COMPACT":"1"}
        command = [sys.executable,str(policy_repo/"tools/modal_eval_shard.py"),str(work),path,json.dumps(tasks)]
        process = subprocess.Popen(command,env=env,cwd=work,start_new_session=True)
        try:
            if process.wait(timeout=max(.1,deadline-time.time()-3)):
                raise RuntimeError("Evaluation worker failed")
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
        # The coordinator only aggregates statistics. Full trajectories stay off its memory budget.
        keep = ("checkpoint","temperature","repeat","suite","tier","wad","map","seed","competition_proxy",
                "dead","exit","kills","keys_picked","locked_opened")
        rows = []
        with (work/"rows.jsonl").open() as stream:
            for line in stream:
                entry=json.loads(line)
                row={k:entry[k] for k in keep}
                row["combat"]={k:entry["combat"][k] for k in ("attacks_with_enemy_visible","enemy_visible_decisions")}
                row["ordered_t3_proof"]=ordered_unlock(entry) if entry["tier"]=="tier3_keycard" else None
                rows.append(row)
        return modal.current_function_call_id(),rows


async def cancel_evaluations(map_ids):
    # A queued mapped input might not have returned its map ID. Read it from our own call graph.
    own_call = modal.FunctionCall.from_id(modal.current_function_call_id())
    try:
        async with asyncio.timeout(4):
            roots = await own_call.get_call_graph.aio()
            map_ids.update(c.function_call_id for node in roots for c in node.children if c.function_name == "eval_shard")
    except Exception:
        pass
    if map_ids:
        async with asyncio.timeout(5):
            await asyncio.gather(*(modal.FunctionCall.from_id(i).cancel.aio(terminate_containers=True) for i in map_ids),
                                 return_exceptions=True)


@app.function(image=image,volumes=mounts,cpu=(.25,.25),memory=(1024,1024),timeout=4200,scaledown_window=2,retries=0)
async def coordinator(jobs,gpu_deadline,deadline,screen_temps):
    import shutil
    sys.path[:0]=[str(REPO),str(REPO/'tools')]
    from commute_funnel import SCREEN_REPEATS,FINAL_REPEATS,best_screen,screen,e2b_screens,score_finalists
    from arena_scoring import specialist_order,SELECTION_BASIS,specialist_text,top_three_text
    from arena_policy_source import snapshot
    now=time.time()
    if not now < gpu_deadline < deadline or deadline-now > 3000 or gpu_deadline-now > 2700:
        raise ValueError("Invalid commute training or evaluation window")
    modes={j.get("fork_mode") for j in jobs}
    expected={"polish":{"commute_l4_1","commute_l4_2","commute_l4_3"},
              "fusion_moe":{"commute_l4_1","commute_l4_2","commute_moe_3"}}
    mode=next(iter(modes)) if len(modes)==1 else None
    if (mode not in expected or len(jobs)!=3 or {j["run_id"] for j in jobs}!=expected[mode]
            or any(j["gpu"]!="L4" for j in jobs)
            or {j["run_id"] for j in jobs if j.get("kind")=="moe"}!=({"commute_moe_3"} if mode=="fusion_moe" else set())):
        raise ValueError("Offline branch and GPU jobs disagree")
    if not 1<=len(set(screen_temps))==len(screen_temps)<=2 or not set(screen_temps)<={.50,.70,.85}:
        raise ValueError("Select one or two measured screen temperatures")
    # Three GPU screens and eight final panels; the other screens run inside their E2B learners.
    # Fixed upper CPU/RAM reservations keep the compute bound independent of host choice.
    max_gpu_seconds=min(2700,gpu_deadline-now)+5
    bounded_usd=3*max_gpu_seconds*(.000306+4*.0000131+10*.00000222)
    bounded_usd+=(3*len(screen_temps)*2+8*10)*332*(4*.0000131+4*.00000222)+(deadline-now+5)*(.25*.0000131+.00000222)
    if bounded_usd>5.25:raise ValueError("Commute compute budget exceeds $5.25")
    gate=modal.Dict.from_name("doom-rl-commute-reservations",create_if_missing=True)
    call_id=modal.current_function_call_id()
    async with asyncio.timeout(min(15,deadline-time.time())):
        if not await gate.put.aio(str(int(deadline)),call_id,skip_if_exists=True):
            return dict(duplicate=True,coordinator=await gate.get.aio(str(int(deadline))))
    target=DATA/'runs/commute_finale'
    target.mkdir(parents=True,exist_ok=True)
    calls={}; running={}; map_ids=set(); rows=[]; choices=[]; failures=[]
    finals=[]; screened_gpu=[]; screened_e2b=[]; missing=[]; screen_rows=[]

    async def record(filename,data):
        path=target/filename
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,allow_nan=False))
        tmp.replace(path)
        async with asyncio.timeout(max(.1,min(20,deadline-time.time()-2))):
            await vol.commit.aio()

    async def gpu(job):
        name=job["run_id"]
        fn=l4 if job["gpu"]=="L4" else t4
        try:
            async with asyncio.timeout(max(.1,gpu_deadline-time.time()-30)):
                call=await fn.with_options(timeout=min(2700,max(1,int(gpu_deadline-time.time())))).spawn.aio(job,gpu_deadline)
                calls[name]=call.object_id
                running[name]=call
            async with asyncio.timeout(max(.1,gpu_deadline-time.time()+2)):
                result=await call.get.aio(timeout=max(.1,gpu_deadline-time.time()))
            running.pop(name,None)
            return result
        except Exception as error:
            return {"error":type(error).__name__}

    async def stop_gpus():
        if running:
            async with asyncio.timeout(7):
                names=list(running)
                outcomes=await asyncio.gather(*(running[name].cancel.aio(terminate_containers=True) for name in names),
                                              return_exceptions=True)
                for name,outcome in zip(names,outcomes):
                    if isinstance(outcome,BaseException):
                        failures.append(dict(job=name,cancel_error=type(outcome).__name__))
                    else:
                        running.pop(name,None)

    approved=[j for j in jobs if j.get("cross_team")]
    if approved:
        if len(approved)!=1 or len(approved[0].get("experts",[]))!=3:
            raise ValueError("Expected exactly one three-expert GPU allocation")
        await vol.reload.aio()
        certificate=json.loads((DATA/"arena/round_3/control3/fork.json").read_text())
        authorized=certificate.get("certificate",{})
        expected=authorized.get("experts",[])
        if not (certificate.get("authorized") and authorized.get("passed") and authorized["daytona_p99_ms"]<10 and len(expected)==3):
            raise ValueError("Missing single-CPU cross-team certificate")
        verified=[]
        for row,proof in zip(approved[0]["experts"],expected,strict=True):
            if any(row[k]!=proof[k] for k in ("run_id","temperature","weights_sha256")):
                raise ValueError("Approved expert identity mismatch")
            with checkpoint(row["weights_path"]).open("rb") as stream:
                digest=hashlib.file_digest(stream,"sha256").hexdigest()
            if digest!=row["weights_sha256"]:
                raise ValueError("Expert bytes changed on the Modal volume")
            verified.append(dict(run_id=row["run_id"],sha256=digest))
        await record("prelaunch_connectivity.json",dict(coordinator=call_id,volume="doom-rl-vol-v2",
                     expert_hashes=verified,checked_at=time.time(),gpu_count=0))
    tasks=[asyncio.create_task(gpu(job)) for job in jobs]
    try:
        async with asyncio.timeout(max(.1,min(40,gpu_deadline-time.time()-30))):
            while len(calls)<len(jobs) and not any(t.done() for t in tasks):
                await asyncio.sleep(.2)
        await record("heartbeat.json",dict(coordinator=call_id,calls=list(calls.values()),jobs=calls,
                                         gpu_deadline=gpu_deadline,deadline=deadline,max_compute_usd=round(bounded_usd,3),fork_mode=mode))
        results=await asyncio.gather(*tasks)
        await stop_gpus()
        async with asyncio.timeout(max(.1,min(20,deadline-time.time()-24))):
            await vol.reload.aio()
        source_dir=target/"inference_source"
        source_dir.mkdir(exist_ok=True)
        policy_digest=snapshot(REPO,source_dir)
        policy_archive=str((source_dir/(policy_digest+".tar.gz")).relative_to(DATA))
        gate_digest,gate_archive=None,None
        cross_team=any(j.get("cross_team") for j in jobs)
        if mode=="fusion_moe":
            from commute_runtime import gate_runtime
            with tempfile.TemporaryDirectory() as directory:
                gate_digest=snapshot(gate_runtime(REPO,Path(directory),cross_team=cross_team),source_dir)
            gate_archive=str((source_dir/(gate_digest+".tar.gz")).relative_to(DATA))
        for job,result in zip(jobs,results):
            if "error" in result:
                failures.append(dict(job=job["run_id"],**result))
                continue
            source=DATA/result["final_weights_path"]
            export=target/(job["run_id"]+".pt")
            shutil.copyfile(source,export)
            with export.open("rb") as stream:
                digest=hashlib.file_digest(stream,"sha256").hexdigest()
            choices.append(dict(run_id=job["run_id"],step=result["global_step"],weights_path=str(export.relative_to(DATA)),
                                state_path=str((source.parent/"state.pt").relative_to(DATA)),weights_sha256=digest,
                                best=False,team=job["gpu"],family="moe" if job.get("kind")=="moe" else "distilled" if job.get("teachers") else "polish",
                                policy_digest=gate_digest if job.get("kind")=="moe" else policy_digest,
                                policy_volume_path=gate_archive if job.get("kind")=="moe" else policy_archive,code_root=str(REPO),
                                train_config=job.get("config",{}),standalone_certified=False))
        async with asyncio.timeout(max(.1,min(20,deadline-time.time()-24))):
            await vol.commit.aio()
        async def evaluate(specs,output,screen_only,until):
            tasks_eval=[(str(i),c["weights_path"],t,r,until,c["family"]=="moe",screen_only,cross_team and c["family"]=="moe")
                        for i,c,temps,repeats in specs for t in temps for r in repeats]
            async with asyncio.timeout(max(.1,until-time.time())):
                async for result in eval_shard.starmap.aio(tasks_eval,order_outputs=False,return_exceptions=True):
                    if isinstance(result,BaseException):
                        failures.append(dict(eval_error=type(result).__name__))
                    else:
                        map_id,part=result
                        map_ids.add(map_id);output.extend(part)

        if len(choices)!=3:raise ValueError("Missing GPU output at screen")
        await evaluate([(i,c,screen_temps,SCREEN_REPEATS) for i,c in enumerate(choices)],
                       screen_rows,True,deadline-345)
        screened_gpu=[best_screen(screen(c,[r for r in screen_rows if r["checkpoint"]==str(i)],screen_temps))
                      for i,c in enumerate(choices)]
        reference=screened_gpu[0]["panel_digest"]
        if any(r["panel_digest"]!=reference for r in screened_gpu):raise ValueError("Inconsistent GPU screening panel")
        while True:
            await vol.reload.aio()
            screened_e2b,missing=e2b_screens(DATA,reference,screen_temps)
            if not missing or time.time()>=deadline-320:break
            await asyncio.sleep(min(4,max(.01,deadline-320-time.time())))
        for row in screened_e2b:
            gate_entry=cross_team and row["run_id"] in {f"arena_a_r4_{i:02d}" for i in range(1,9)}
            row.update(policy_digest=gate_digest if gate_entry else policy_digest,
                       policy_volume_path=gate_archive if gate_entry else policy_archive)
            if gate_entry:
                row["family"]="moe"
        if len(screened_e2b)<5:raise ValueError("Fewer than five complete E2B screens")
        if missing:failures.append(dict(missing_screen=missing))
        finals=screened_gpu+screened_e2b[:5]
        best_cpu_gate=next((row for row in screened_e2b if row.get("family")=="moe"),None)
        for row in finals:
            with (DATA/row["weights_path"]).open("rb") as frozen:
                if hashlib.file_digest(frozen,"sha256").hexdigest()!=row["weights_sha256"]:
                    raise ValueError("Finalist weights differ from the screened checkpoint")
        await record("commute_screen.json",dict(complete=not missing,missing=missing,temperatures=screen_temps,
                    repeats=SCREEN_REPEATS,gpu=screened_gpu,e2b=screened_e2b,finalists=finals,best_cpu_gate=best_cpu_gate,
                    metric="real 13-map sum + 2 x Tier 3 3-map sum, per-map means over two screen seeds"))
        await evaluate([(i,c,[c["temperature"]],FINAL_REPEATS) for i,c in enumerate(finals)],rows,False,deadline-30)
    except Exception as error:
        failures.append(dict(coordinator_error=type(error).__name__))
        try:await cancel_evaluations(map_ids)
        except TimeoutError:failures.append(dict(cancel_error="evaluation cancellation timed out"))
    finally:
        for task in tasks:
            if not task.done():task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        try:await stop_gpus()
        except TimeoutError:failures.append(dict(cancel_error="GPU cancellation timed out"))
    ranking=[]
    try:
        ranking=score_finalists(finals,rows)
    except ValueError as error:
        failures.append(dict(panel_error=str(error)))
    complete=len(ranking)==8 and len(screened_e2b)==30 and not failures
    fusion={}
    for role in ("real","combat","real_combat","keycard","distilled"):
        order=specialist_order(ranking,role)
        if order:
            fusion[role]=order[0]
    episode_path=target/"commute_finale_episodes.jsonl"
    with episode_path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    screening_episodes=len(screen_rows)+len(screened_e2b)*len(screen_temps)*32
    total_episodes=len(rows)+screening_episodes
    report=dict(expected=8,screen_expected=33,screen_completed=len(screened_gpu)+len(screened_e2b),
                screen_temperatures=screen_temps,screen_repeats=list(SCREEN_REPEATS),screen_episodes=screening_episodes,
                e2b_missing=missing,fork_mode=mode,complete=complete,episodes=len(rows),total_episodes=total_episodes,
                failures=failures,repeats=list(FINAL_REPEATS),final_temperatures={c["run_id"]:c["temperature"] for c in finals},
                selection_basis=SELECTION_BASIS,ranking=ranking,winner=ranking[0] if complete else None,
                fusion=fusion,episode_volume_path=str(episode_path.relative_to(DATA)),choices=finals)
    if complete:
        role_lines=specialist_text(fusion)
        mixed=fusion["real_combat"]
        final_line=f"Real+Combat {mixed['run_id']}@{mixed['temperature']:.2f}"
        if fusion.get("distilled"):
            d=fusion["distilled"]
            final_line+=f" | Best distilled {d['run_id']}@{d['temperature']:.2f} proxy {d['composite_score']:.2f}"
        report["scoreboard"]=["Commute | "+top_three_text(ranking),*role_lines.values(),final_line]
    else:
        report["scoreboard"]=[f"Commute incomplete | {len(screened_gpu)+len(screened_e2b)}/33 screens | {len(rows)}/2960 final episodes | winner pending"]
    await record("commute_finale_10seed.json",report)
    print("\n".join(report["scoreboard"]),flush=True)
    return dict(complete=report["complete"],episodes=total_episodes)
