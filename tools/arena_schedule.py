"""One clock and one dispatcher for the three isolated DOOM arena teams."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import modal
from e2b import Sandbox, SandboxQuery, SandboxState

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from championship import ASSET, BASE, OUT, candidate, keys, read
from cloud_common import ROOT, load_environment, publish, fetch, source_bundle
from e2b_fanout import dispatch, modal_credentials
from run_championship import file, wait_until, slot2
from v2_night import IST,marker

TEAMS='abc'
AREA=ROOT/'arena'
RECORD=ROOT/'orchestrator/results/arena'
SLOTS={1:('04:15','05:05'),2:('05:12','06:02'),3:('06:10','06:55'),4:('07:20','08:00')}
EDITABLE=('models','submission','train','configs')
GROUPS={k:f'team_{k}' for k in TEAMS}


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    return obj


def frozen(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in EDITABLE for p in sorted((root/directory).rglob('*'))
            if p.is_file() and p.suffix in ('.py','.yaml','.txt','.json') and not p.is_symlink()}


def snapshot(n,team,parent):
    work=AREA/GROUPS[team];snap=AREA/'referee'/f'round_{n}'/GROUPS[team]
    snap.mkdir(parents=True,exist_ok=True)
    if n>1:
        # Keep the previous round's source snapshot before rebasing the editable copy.
        base=Path(parent['code_root'])
        for part in EDITABLE:
            if not (base/part).exists():continue
            incoming=work/(part+'.arena-next');backup=work/(part+f'.before_{n}')
            if backup.exists():continue
            shutil.copytree(base/part,incoming,ignore=shutil.ignore_patterns('__pycache__','*.pt'))
            if (work/part).exists():(work/part).rename(backup)
            incoming.rename(work/part)
        fetch(parent['weights_path'],work/'submission/v2_weights.pt')
        if n >= 3:
            # Promote the certified policy code and apply the common training runtime.
            for name in ("train_burst.py", "train_v1.py", "fusion.py"):
                shutil.copy2(ROOT/"train"/name, work/"train"/name)
        patch=work/f'mutation_r{n}.patch' 
        if patch.is_file():
            patchdata=patch.read_text()
            names=[line[6:] for line in patchdata.splitlines() if line.startswith(('+++ b/','--- a/'))]
            allowed=names and all(not Path(name).is_absolute() and '..' not in Path(name).parts
                            and Path(name).parts[0] in EDITABLE for name in names)
            if allowed:
                checked=subprocess.run(['git','apply','--check',str(patch)],cwd=work,capture_output=True)
                if checked.returncode==0:
                    subprocess.run(['git','apply',str(patch)],cwd=work,check=True)
                else:print('Mutation conflicts with promoted base; using clean base',team,n,flush=True)
    for part in EDITABLE:
        if not (snap/part).exists():
            shutil.copytree(work/part,snap/part,ignore=shutil.ignore_patterns('__pycache__','*.pt'))
    recipe=work/f'recipe_r{n}.json'
    if n == 3:
        dump(recipe,dict(team=team.upper(),round=3,strategy="five learners per fusion path",overrides={}))
    if not recipe.is_file():
        # A team's registered training experiment is available immediately after promotion.
        module=__import__(f'team_strategy_{TEAMS.index(team)+1}')
        overrides=module.strategy_delta(dict(parent.get('next_train_config',parent.get('train_config',{})))) if n in (2,3) else {}
        dump(recipe,dict(team=team.upper(),round=n,strategy=module.STRATEGY_NAME,overrides=overrides))
    spec=json.loads(recipe.read_text())
    if spec['team'].lower()!=team or spec['round']!=n:raise ValueError(f'Wrong recipe owner {recipe}')
    hashes=frozen(snap)
    dump(snap/'manifest.json',dict(team=team,round=n,recipe=spec,files=hashes))
    publish(snap/'manifest.json',f'arena/{GROUPS[team]}/round_{n}/source_manifest.json')
    return snap,spec


def train_team(n,team,parents):
    k=TEAMS.index(team);project_key=keys()[k];group=f'arena_{team}_r{n}'
    start,end=SLOTS[n];rundir=RECORD/f'round_{n}'
    fusion = json.loads((RECORD/'round_2/decision.json').read_text())['fusion'] if n == 3 else None
    finale_report = json.loads((RECORD/"round_3/decision.json").read_text()) if n==4 else None
    if finale_report:
        from commute_gate import select_fork,polish_settings
        from commute_funnel import temperatures
        fork_file=RECORD/"finale_fork.json"
        fork=json.loads(fork_file.read_text()) if fork_file.exists() else select_fork(finale_report)
        branch=fork["mode"]
    if fusion:
        if fusion['keycard']['policy_digest'] != fusion['real_combat']['policy_digest']:
            raise ValueError('Fusion parents have different inference sources')
        parents = [fusion['real_combat']]
    snap,recipe=snapshot(n,team,parents[0])
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(10) as pool:
        bundle=Path(tmp)/'source.tar.gz';source_bundle(bundle,team_root=snap)
        publish(bundle,f'arena/{GROUPS[team]}/round_{n}/source.tar.gz')
        creds=modal_credentials();jobs=[]
        for i in range(10):
            if n in (1, 4):
                p = parents[i % len(parents)]
            elif n == 2 and len(parents) > 1 and i == 9:
                p = parents[1]
            else:
                p = parents[0]
            name=f'arena_{team}_r{n}_{i+1:02d}'
            lr=((1e-4,7e-5,5e-5) if n<3 else (7e-5,5e-5,3e-5) if n==3 else (3e-5,2e-5))[i%(3 if n!=4 else 2)]
            cfg=dict(p.get('next_train_config',p.get('train_config',{}))) if n>1 else {}
            for key in ('commute_self_eval','parent_temperature','teacher_domain_weights','teacher_temperatures',
                        'teacher_postkey_evidence','kl_start','kl_decay_fraction','route_any_held_key'):
                cfg.pop(key,None)
            path_name = None
            if fusion:
                from arena_fusion import path_config
                path_name,p,cfg = path_config(i,k,fusion)
                lr = cfg['learning_rate']
            delta=recipe['overrides'] if n not in (3,4) else {}
            cfg.update(seed=110000+n*100+k*10+i,learning_rate=lr,final_learning_rate=lr,
                       entropy_weight=.002 if n<=2 else .001,final_entropy_weight=.001,
                       workers=27,collector_groups=3,learner_threads=8,obsidian_compact_count=100,
                       checkpoint_every_seconds=120,snapshot_every_steps=500000,train_until=marker(end)-18)
            for key,value in delta.items():
                if key in ('reward','tier4_reward'):cfg[key]={**cfg.get(key,{}),**value}
                elif key not in ('workers','seed','train_until','wall_budget_sec','commute_self_eval','teachers'):cfg[key]=value
            if n==1 and team=='b':cfg.update(reset_visit_on_key=True,branch_drills_only=True)
            inputs={BASE+'/inputs/procedural.tar.gz':'runtime/procedural.tar.gz',
                    BASE+'/inputs/obs100.tar.gz':'runtime/obs100.tar.gz',p['state_path']:'runtime/state.pt'}
            if n==4:
                if branch=="polish":
                    cfg.update(polish_settings())
                else:
                    from arena_fusion import path_config
                    _,source_parent,tuned=path_config(0 if i%2 else 5,k,finale_report["fusion"])
                    if source_parent["state_path"]!=p["state_path"]:
                        raise ValueError("Commute CPU warm-start disagrees with its assigned specialist")
                    for setting in ("fusion_episode_mix","keycard_drill_prob","branch_drills_only","freedoom_random_start",
                                    "reset_visit_on_key","reward_mode","reward","tier4_reward"):
                        if setting in tuned:cfg[setting]=tuned[setting]
                cfg.update(commute_screen_temperatures=temperatures(finale_report), parent_temperature=p["temperature"],train_until=marker("07:58"))
                inputs[ASSET]='runtime/eval.tar.gz'
            argv=['python','tools/v2_night_cpu.py',name,str(2400 if n==4 else 2700 if n==3 else 3000),
                  json.dumps(cfg),'--resume']
            if p.get('best'):argv.append('--resume-best')
            prefix=f'arena/{GROUPS[team]}/round_{n}/{name}'
            job=dict(id=name,arena_team=team,arena_round=n,argv=argv,inputs=inputs,detach=n==4,
                     expires_at=marker('08:08') if n==4 else marker(end)+120)
            metadata=dict(team=team.upper(),project=k+1,run_id=name,code_root=str(snap),
                          family=('combat','keycard','obsidian')[k],train_config=cfg,parent=p['run_id'],prefix=prefix)
            if fusion:
                metadata.update(fusion_path=path_name,parent_step=p['step'],parent_state=p['state_path'],
                                parent_temperature=p['temperature'])
            if finale_report and fork.get("cross_team"):
                if team=="a" and i<8:
                    control=fork["control"]
                    rows=[finale_report["fusion"]["real_combat"],finale_report["fusion"]["keycard"],control]
                    source={k:v for k,v in inputs.items() if v!="runtime/state.pt"}
                    expert_specs=[]
                    for letter,row in zip("abc",rows):
                        relative=f"runtime/expert_{letter}.pt"
                        local=source.setdefault(row["weights_path"],relative)
                        expert_specs.append(dict(path=local,sha=row["weights_sha256"],temp=row["temperature"]))
                    job.update(inputs=source,argv=["python","tools/cross_cpu_job.py",name,json.dumps(expert_specs),
                         json.dumps(temperatures(finale_report)),str(marker("07:57:30")),str(110400+i),str((1e-4,2e-4,3e-4,5e-4)[i%4])])
                    metadata.update(family="cross_team_moe",expert_ids=[r["run_id"] for r in rows],
                                    train_config=dict(seed=110400+i,learning_rate=(1e-4,2e-4,3e-4,5e-4)[i%4],
                                                      workers=8,episode_ticks=1120,train_until=marker("07:57:30"),
                                                      commute_screen_temperatures=temperatures(finale_report)))
                else:
                    cfg.update(episode_ticks=4200,movement_penalty=True,monster_density=1.0)
                    job["argv"][4]=json.dumps(cfg)
                    metadata.update(commute_objective="1050-decision endurance, movement penalty, full-density survival")
            jobs.append((job,metadata))
        dump(rundir/(team+'_manifest.json'),[m for j,m in jobs])
        def launch(pair):
            job,meta=pair
            first_attempt=int(os.environ.get("ARENA_R1_ATTEMPT", "1")) if n==1 else 1
            for attempt in range(2):
                job["attempt"]=first_attempt+attempt
                if time.time()>marker(start)+600:raise TimeoutError('Arena launch window closed')
                try:return dispatch(group,job,bundle,creds,project_key)
                except Exception as exc:
                    if not attempt and time.time()<marker(start)+570 and '402' not in str(exc) and 'credit' not in str(exc).lower():
                        print('Retry',job['id'],type(exc).__name__,flush=True);time.sleep(2)
                    else:raise
        active={pool.submit(launch,pair):pair[1] for pair in jobs}
        done=[];receipts={}
        for f in as_completed(active):
            meta=active[f];name=meta['run_id']
            try:receipts[name]=f.result()
            except Exception as exc:receipts[name]=dict(state='failed',error=type(exc).__name__,detail=str(exc)[-1200:])
            dump(rundir/(team+'_receipts.json'),receipts)
            if n!=4:
                prefix=meta['prefix']+'/training';s=read(prefix+'/train_summary.json') or {}
                if 'global_step' in s:done.append(dict(candidate(name,prefix,s),**meta))
        return done


def telemetry():
    def count(key):
        return len(Sandbox.list(api_key=key,query=SandboxQuery(state=[SandboxState.RUNNING])).next_items())
    with ThreadPoolExecutor(3) as pool:counts=dict(zip('ABC',pool.map(count,keys())))
    balance=None;source='Billing report unavailable'
    try:
        billing=json.loads(subprocess.check_output([sys.executable,"-m","modal","billing","summary","--json"],text=True,timeout=15))
        used=abs(float(billing["adjustments"]["credits"]))
        balance=round(max(0,30-used),2);source="estimated $30 monthly allowance less Modal-reported applied credits"
    except Exception:pass
    return dict(active_boxes=counts,modal_credits_usd=balance,credit_source=source,observed_at=datetime.now(IST).isoformat())


def run():
    parents=[dict(r,code_root=str(ROOT)) for r in file('lock_parent_check')['ranking'][:2]]
    for n in (1,2,3):
        path=RECORD/f'round_{n}';decision=path/'decision.json'
        if not decision.exists():
            wait_until(SLOTS[n][0])
            if not (path/'candidates.json').is_file():
                if time.time()>marker(SLOTS[n][0])+600:raise TimeoutError('Round launch deadline passed')
                with ThreadPoolExecutor(3) as teams:
                    produced=[teams.submit(train_team,n,t,parents) for t in TEAMS]
                    candidates=[]
                    for f in as_completed(produced):
                        try:candidates.extend(f.result())
                        except Exception as exc:print('Project failed',type(exc).__name__,str(exc)[:180],flush=True)
                if not candidates:
                    raise RuntimeError('No team produced a training checkpoint; holding the face-off')
                for team in TEAMS:
                    if not any(c['team']==team.upper() for c in candidates):
                        anchor=parents[0]
                        candidates.append(dict(anchor,team=team.upper(),project=TEAMS.index(team)+1,
                            family=('combat','keycard','obsidian')[TEAMS.index(team)],run_id=f'arena_{team}_r{n}_carryover',
                            carryover=True,train_config=anchor.get('train_config',{}),code_root=anchor['code_root']))
                if n == 3:
                    from arena_fusion_modal import championship_candidates
                    dump(path/"e2b_candidates.json",candidates)
                    candidates.extend(championship_candidates())
                dump(path/'candidates.json',candidates)
            dump(path/'telemetry.json',telemetry())
            subprocess.run([sys.executable,'tools/arena_referee.py','--round',str(n),'--candidates',str(path/'candidates.json'),
                            '--telemetry',str(path/'telemetry.json')],check=True,cwd=ROOT)
        report=json.loads(decision.read_text())
        parents=[report['winner']]
        if n == 1 and report.get('wildcard') and report['wildcard']['weights_path'] != parents[0]['weights_path']:
            parents.append(report['wildcard'])
        print((path/'scoreboard.txt').read_text(),flush=True)
    from arena_commute import finish
    finish(report)


if __name__=='__main__':
    load_environment();RECORD.mkdir(parents=True,exist_ok=True)
    with (RECORD/'.coordinator.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
