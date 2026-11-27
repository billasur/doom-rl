"""Manage paired evaluations and training waves for the locked overnight schedule."""
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import numpy as np

from cloud_common import load_environment, publish, source_bundle, volume
from e2b_fanout import dispatch, modal_credentials
from v2_night import BASE, RESULTS, read, marker
from maps.gen_wads import TIERS

ASSET=BASE+'/inputs/champ_eval.tar.gz'
PREVIOUS=[('v2_gen01_cpu_ablate_1795730335',6),('v2_gen01_cpu_key2_ablate_1795730334',10),
          ('v2_gen01_cpu_key3_ablate_1795730336',10),('v2_gen01_fill_1795730702',4),
          ('v2_gen01_cpu_ablate_1795728028',6),('v2_gen01_cpu_key2_ablate_1795727430',10),
          ('v2_gen01_cpu_key3_ablate_1795728402',10)]
OUT=RESULTS/'championship'
def save(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/(name+'.json')
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)
    publish(path,f'runs/championship/{name}.json')
    return data

def keys():
    return [os.environ['E2B_API_KEY'+suffix] for suffix in ('','_2','_3')]

def fleet(group,jobs):
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(30) as pool:
        bundle=Path(folder)/'src.tar.gz';source_bundle(bundle)
        credentials=modal_credentials()
        def submit(i, job):
            key=keys()[job.get('arena_project',i//10)]
            for retry in range(24):
                try:return dispatch(group,job,bundle,credentials,key)
                except Exception as error:
                    detail=str(error).lower()
                    if retry==23 or not any(msg in detail for msg in ("concurrent","concurrency","429","rate limit")):raise
                    time.sleep(2+min(retry,3))
        futures={j['id']:pool.submit(submit,i,j) for i,j in enumerate(jobs)}
        statuses={}
        for name,f in futures.items():
            try: statuses[name]=f.result()
            except Exception as e:
                blocked = any(word in str(e).lower() for word in ('402','credit','unauthorized','invalid api key'))
                statuses[name]={'state':'error','error':type(e).__name__,'retryable':not blocked}
                print(group,name,type(e).__name__,flush=True)
        if group.startswith("lock_") or group=="final_10seed":
            healthy=[i for i in range(3) if any(statuses[j["id"]]["state"]=="complete" for j in jobs[i*10:(i+1)*10])]
            missing=[j for j in jobs if statuses[j["id"]]["state"]!="complete"]
            latest={"lock_cull1":"04:55","lock_cull2":"05:50","final_10seed":"07:04"}.get(group,"04:00")
            while healthy and missing and marker(latest)-time.time()>75:
                batch=missing[:10*len(healthy)]
                missing=missing[len(batch):]
                retry_futures={}
                for i,j in enumerate(batch):
                    job=dict(j,attempt=2,expires_at=marker(latest)+100)
                    retry_futures[j["id"]]=pool.submit(submit,10*healthy[i//10],job)
                for name,f in retry_futures.items():
                    try:statuses[name]=f.result()
                    except Exception as e:statuses[name]={"state":"error","error":type(e).__name__}
        save(group+'_status',statuses)
        return statuses

def candidate(label,source,summary,best=False):
    return dict(run_id=label,step=summary['best_eval_step' if best else 'global_step'],state_path=source+'/state.pt',
                best=best,weights_path=source+('/best_weights.pt' if best else '/final_weights.pt'),
                mini=summary.get('best_eval_score'))

def initial():
    board=json.loads((RESULTS/'latest.json').read_text())
    choices=[dict(x,best=False) for x in board['latest_ranking']]
    def lookup(pair):
        group,idx=pair
        slot=('fill' if 'fill_' in group else 'cpu')+f'_{idx:02d}'
        source=f'runs/{group}/{slot}/training'
        s=read(source+'/train_summary.json')
        if s and s.get('best_eval_score') is not None:return candidate(group+'_'+slot,source,s,True)
    with ThreadPoolExecutor(24) as pool:
        old=sorted((c for c in pool.map(lookup,[(g,i) for g,n in PREVIOUS for i in range(1,n+1)]) if c),
                   key=lambda c:-c['mini'])
    # Resumed segments can inherit the same best export.
    seen=set()
    for c in old:
        signature=(c['step'],c['mini'])
        if signature in seen:continue
        seen.add(signature);choices.append(c)
        if len(choices)==8:break
    if len(choices)!=8:raise RuntimeError('Missing eligible E2B parents')
    return choices

def score(group,choices,repeats,temps,start,*,policy_artifacts=None,expires_at=None):
    tasks=[(str(i),t,r,m) for i in range(len(choices)) for t in temps for r in range(start,start+repeats) for m in range(37)]
    # Contiguous blocks minimize checkpoint loads, rotate maps within each block.
    shards=np.array_split(np.arange(len(tasks)),30)
    jobs=[]
    for i,indices in enumerate(shards):
        shard=[tasks[k] for k in indices];inputs={ASSET:'runtime/eval.tar.gz'}
        argv=['python','tools/championship_eval.py',json.dumps(shard)]
        policies={}
        for label in dict.fromkeys(task[0] for task in shard):
            source=choices[int(label)]['weights_path']
            local=inputs.setdefault(source,f'runtime/{label}.pt')
            if policy_artifacts is not None:
                artifact=policy_artifacts[int(label)]
                policy=inputs.setdefault(artifact['path'],f'runtime/{artifact["digest"]}.tar.gz')
                policies[label]=dict(policy=policy,weight=local,sha256=artifact['weight_sha256'])
        if policy_artifacts is not None:
            argv=['python','tools/arena_eval_shard.py',json.dumps(shard),json.dumps(policies)]
        job=dict(id=f'shard_{i:02d}',inputs=inputs,argv=argv)
        if policy_artifacts is not None:job['isolated_policy']=True
        if expires_at is not None:job.update(expires_at=expires_at,arena_project=i//10)
        jobs.append(job)
    save(group+'_candidates',choices)
    print('Starting',group,len(tasks),'episodes',flush=True)
    status=fleet(group,jobs)
    def collect(j):
        for attempt in range(3):
            try:
                data=b''.join(volume().read_file(f"runs/{group}/{j['id']}/episodes.jsonl"))
                return [json.loads(line) for line in data.splitlines()]
            except (FileNotFoundError,json.JSONDecodeError):
                return []
            except Exception:
                if policy_artifacts is None:raise
                if attempt<2:time.sleep(1)
        return []
    with ThreadPoolExecutor(30) as pool:
        panels=dict(zip((j['id'] for j in jobs),pool.map(collect,jobs)))
        if policy_artifacts is not None and expires_at is not None and expires_at-time.time()>145:
            def complete(job):
                rows=panels[job['id']]
                tasks=json.loads(job['argv'][2])
                if len(rows)!=len(tasks):return False
                return (Counter((r['checkpoint'],r['temperature'],r['repeat']) for r in rows)==Counter(tuple(t[:3]) for t in tasks)
                        and len({(r['checkpoint'],r['temperature'],r['repeat'],r['tier'],r['wad'],r['map']) for r in rows})==len(rows))
            retries=[dict(j,attempt=2) for j in jobs if not complete(j) and status[j['id']].get('retryable',True)]
            if retries:
                print('Retrying',len(retries),'incomplete arena shards on their original projects',flush=True)
                status.update(fleet(group,retries))
                save(group+'_status',status)
                panels.update(zip((j['id'] for j in retries),pool.map(collect,retries)))
    rows=[row for panel in panels.values() for row in panel]
    path=OUT/(group+'_episodes.jsonl')
    with path.open('w') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    return save(group,aggregate(choices,rows,repeats,temps))

from championship_metrics import aggregate

if __name__=='__main__':
    load_environment();score('lock_catchup',initial(),5,[.5,.7,.85],500)
