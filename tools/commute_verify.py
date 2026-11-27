"""Verify the baseline and remotely observable commute deadlines before disconnection."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from modal.types import InputStatus
from e2b import Sandbox, SandboxQuery, SandboxState
from championship import keys, read, save
from cloud_common import ROOT
from v2_night import marker


def baseline_ok():
    root=ROOT/'venue_handoff/baseline_0720'
    try:
        sums=root/'SHA256SUMS'
        if not sums.is_file():return False
        files={}
        for line in sums.read_text().splitlines():
            expected,name=line.split('  ',1)
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or name in files:return False
            files[name]=expected
            with (root/path).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected:return False
        required={'roles.json','final_10seed.json','tools/harvest_commute.py','tools/cloud_common.py','tools/harvest_requirements.txt','tools/HARVEST.md',
                  'replays/episodes.json','replays/overall.mp4','replays/keycard.mp4','replays/real_combat.mp4'}
        if not required.issubset(files):return False
        roles=json.loads((root/'roles.json').read_text())
        if not {'overall','real_combat','keycard'}.issubset(roles) or set(roles)-{'overall','real_combat','keycard','distilled'}:
            return False
        for name,row in roles.items():
            checkpoint=row['checkpoint']
            if checkpoint not in files or files[checkpoint] != row['export_sha256'] or row['source'] != f'roles/{name}':
                return False
            for suffix in ('submission/v2_weights.pt','validate_local.log','validate_daytona.log'):
                if f'roles/{name}/{suffix}' not in files:return False
        evidence=json.loads((root/'replays/episodes.json').read_text())
        return set(evidence)=={'overall','keycard','real_combat'} and all(
            evidence[name]['run_id']==roles[name]['run_id'] and
            evidence[name]['temperature']==roles[name]['temperature'] for name in evidence)
    except (OSError,ValueError,KeyError,TypeError):
        return False


def coordinator_owns_jobs(call_id, heartbeat, graph, jobs, child_graphs=None):
    names = {job['run_id']: job['gpu'].lower() for job in jobs}
    expected = heartbeat.get('jobs', {})
    if (heartbeat.get('coordinator') != call_id or set(expected) != set(names)
            or len(names) != 3 or len(set(expected.values())) != 3
            or set(heartbeat.get('calls', [])) != set(expected.values())
            or heartbeat.get('gpu_deadline') != marker('08:00') or heartbeat.get('deadline') != marker('08:10')):
        return False
    owners = [node for node in graph if node.function_call_id == call_id]
    if len(owners) > 1 or any(node.function_name != 'coordinator' or node.status != InputStatus.PENDING for node in owners):
        return False
    children = {node.function_call_id:node for owner in owners for node in getattr(owner,'children',[])}
    child_graphs = child_graphs or {}
    for name,child_id in expected.items():
        observed = []
        if child_id in children: observed.append(children[child_id])
        observed.extend(node for node in child_graphs.get(child_id,[]) if node.function_call_id == child_id)
        if not observed or any(node.function_name != names[name] or node.status != InputStatus.PENDING for node in observed):
            return False
    return True


def status(stored):
    def boxes(pair):
        team,key=pair
        return Sandbox.list(api_key=key,query=SandboxQuery(state=[SandboxState.RUNNING],
                            metadata={'generation':f'arena_{team}_r4'})).next_items()
    with ThreadPoolExecutor(3) as pool:inventory=list(pool.map(boxes,zip("abc",keys())))
    def details(i):
        team=i.metadata['generation'].split('_')[1]
        progress=read(f"arena/team_{team}/round_4/{i.metadata['run_id']}/recovery/heartbeat.json") or {}
        return dict(id=i.sandbox_id,name=i.metadata['run_id'],expires_at=i.end_at.timestamp(),
                    step=progress.get('step'),sps=progress.get('steps_per_sec'),
                    age_seconds=int(time.time()-progress.get('updated_at',0)))
    with ThreadPoolExecutor(30) as pool:e2b=list(pool.map(details,[i for project in inventory for i in project]))
    coord=read('runs/commute_finale/heartbeat.json') or {}
    call=modal.FunctionCall.from_id(stored['call'])
    graph=call.get_call_graph()
    inputs=[(str(n.status),n.task_id) for n in graph]
    jobs=stored['jobs']
    with ThreadPoolExecutor(3) as pool:
        live=list(pool.map(lambda j:read(f"runs/{j['run_id']}/artifacts/live.json") or {},jobs))
    gpu={j['run_id']:r for j,r in zip(jobs,live)}
    def child_graph(child_id):
        try:return modal.FunctionCall.from_id(child_id).get_call_graph()
        except Exception:return []
    child_ids=list(coord.get('jobs',{}).values())
    with ThreadPoolExecutor(3) as pool:
        child_graphs=dict(zip(child_ids,pool.map(child_graph,child_ids)))
    owner_verified = coordinator_owns_jobs(stored['call'], coord, graph, jobs, child_graphs)
    prior_gpu=stored.get('previous_gpu',{})
    prior_e2b=stored.get('previous_e2b',{})
    advancing_gpu=all(j['run_id'] in prior_gpu and isinstance(r.get('step'),(int,float))
                      and r['step']>prior_gpu[j['run_id']] for j,r in zip(jobs,live))
    advancing_e2b=all(b['name'] in prior_e2b and isinstance(b.get('step'),(int,float))
                      and b['step']>prior_e2b[b['name']] for b in e2b)
    for j,r in zip(jobs,live):
        if isinstance(r.get('step'),(int,float)):prior_gpu.setdefault(j['run_id'],r['step'])
    for b in e2b:
        if isinstance(b.get('step'),(int,float)):prior_e2b.setdefault(b['name'],b['step'])
    stored['previous_gpu']=prior_gpu
    stored['previous_e2b']=prior_e2b
    baseline_verified = baseline_ok()
    expected_e2b={f'arena_{team}_r4_{i:02}' for team in 'abc' for i in range(1,11)}
    ok=(len(e2b)==30 and {b['name'] for b in e2b}==expected_e2b and all(b['sps'] and b['age_seconds']<=270 and b['expires_at']<=marker('08:08')+2 for b in e2b)
        and owner_verified and advancing_gpu and advancing_e2b
        and all(r.get('steps_per_sec',0)>0 and time.time()-r.get('updated_at',0)<=150 for r in live)
        and baseline_verified)
    return dict(verified=ok,checked_at=time.time(),baseline_verified=baseline_verified,coordinator=stored['call'],
                remote_owner_verified=owner_verified, advancing_gpu=advancing_gpu, advancing_e2b=advancing_e2b,
                remote_calls=coord.get('calls',[]),coordinator_inputs=inputs,gpus=gpu,e2b=e2b)


def report(call,jobs):
    stored=dict(call=call,jobs=jobs)
    # Capture baseline steps immediately after launch, before recovery heartbeat cadence.
    while True:
        try:
            record=status(stored)
        except Exception as exc:
            record=dict(verified=False,checked_at=time.time(),error=f'{type(exc).__name__}: {exc}')
        save('departure_check',record)
        print('Departure',record['verified'],'E2B',len(record.get('e2b',[])),'GPU heartbeats',
              sum(bool(r.get('steps_per_sec')) for r in record.get('gpus',{}).values()),flush=True)
        if ((record['verified'] and time.time() >= marker('07:28'))
                or time.time() >= marker('07:29:35')):
            return record
        time.sleep(15)
