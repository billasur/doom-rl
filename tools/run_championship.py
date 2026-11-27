"""Execute the four locked E2B waves and the two Modal slots on the IST clock."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import modal

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from championship import ASSET, BASE, OUT, candidate, fleet, read, save, score
from v2_night import marker
from cloud_common import load_environment

COMBAT=dict(kill=2.5,damage_dealt=.03,damage=.02,death=5)
SLOT1=('modal_exp_obs64','modal_exp_key64','modal_exp_horizon')
FAMILIES=('combat','clean','keycard','obsidian')


def wait_until(clock):
    while (remaining:=marker(clock)-time.time())>0:time.sleep(min(45,remaining))


def file(name):
    return json.loads((OUT/(name+'.json')).read_text())


def base_config(family):
    config=dict(freedoom_random_start=family!='keycard')
    if family!='clean':config['reward']=dict(COMBAT)
    if family=='keycard':
        config.update(reset_visit_on_key=True,branch_drills_only=True,keycard_drill_prob=.2)
        config['reward'].update(key_pickup=8.,locked_open=12.)
    if family=='obsidian':config['movement_penalty']=True
    return config


def training_jobs(num,parents):
    group=f'e2b_wave{num}'
    end=marker(('04:50','05:45','06:40','08:00')[num-1])
    limits=([10,8,8,4],[8,8,7,7],[10,10,10],[15,15])[num-1]
    jobs=[];meta={}
    for arm,count in enumerate(limits):
        for within in range(count):
            index=len(jobs)
            parent=parents[within%2] if num==1 else parents[arm]
            family=FAMILIES[arm] if num==1 else parent['family']
            name=f'w{num}_{index+1:02d}_{family}'
            config=base_config(family) if num==1 else dict(parent.get('next_train_config',parent['train_config']))
            lr=([1e-4,7e-5,5e-5],[1e-4,7e-5,5e-5],[7e-5,5e-5,3e-5],[3e-5,2e-5])[num-1][within%([3,3,3,2][num-1])]
            if num==1 and family=='combat':lr=1e-4
            config.update(seed=85000+num*100+index,learning_rate=lr,
                          final_learning_rate=5e-5 if num==1 and family=='combat' else lr,
                          entropy_weight=.003 if num==1 and family=='combat' else .002 if num<=2 else .001,
                          final_entropy_weight=.001,checkpoint_every_seconds=120,snapshot_every_steps=500000,
                          train_until=end-12,obsidian_compact_count=100)
            inputs={BASE+'/inputs/procedural.tar.gz':'runtime/procedural.tar.gz',
                    BASE+'/inputs/obs100.tar.gz':'runtime/obs100.tar.gz',parent['state_path']:'runtime/state.pt'}
            if num==4:
                inputs[ASSET]='runtime/eval.tar.gz'
                config.update(commute_self_eval=True,parent_temperature=parent['temperature'])
            argv=['python','tools/v2_night_cpu.py',name,str(2400 if num==4 else 3000),json.dumps(config),'--resume']
            if parent.get('best'):argv.append('--resume-best')
            jobs.append(dict(id=name,inputs=inputs,argv=argv,detach=num==4,
                             expires_at=marker('08:08') if num==4 else end+120))
            meta[name]=dict(family=family,parent=parent['run_id'],train_config=config)
    if num in (2,3,4):
        # Deal each lineage around the three projects. Each project still owns exactly ten boxes.
        buckets = [jobs[offset:offset+n] for offset,n in zip(
            [sum(limits[:i]) for i in range(len(limits))], limits)]
        ordered = [bucket[k] for k in range(max(limits)) for bucket in buckets if k < len(bucket)]
        jobs = [ordered[k] for project in range(3) for k in range(project,30,3)]
    for i,job in enumerate(jobs):
        meta[job['id']]['project'] = i//10+1
    if num==2:
        from championship_tuning import apply_wave2_tuning
        from championship_teams import assign
        apply_wave2_tuning(jobs,meta)
        assign(jobs,meta)
    return group,jobs,meta


def train_wave(n,parents):
    group,jobs,meta=training_jobs(n,parents)
    save(group+'_lineages',meta)
    statuses=fleet(group,jobs)
    if n==4:return statuses
    def lookup(name):
        prefix=f'runs/{group}/{name}/training'
        summ=read(prefix+'/train_summary.json')
        if not summ or 'global_step' not in summ:return None
        return dict(candidate(name,prefix,summ),**meta[name])
    with ThreadPoolExecutor(30) as pool: done=[x for x in pool.map(lookup,meta) if x]
    save(group+'_outputs',done)
    return done


def input_parents(report,n,stage):
    rows=report['ranking']
    if len(rows)<n:raise RuntimeError(f'{stage} has only {len(rows)} completely scored checkpoints')
    if stage=='cull1':
        top=rows[:n];key=next((r for r in rows if r['family']=='keycard' and r['t3_unlocks']),None)
        if key and key not in top:top[-1]=key
        return top
    if stage=='cull2':
        overall=rows[0];remaining=rows[1:]
        combat=max(remaining,key=lambda x:(x['obsidian_mean'],x['real_kills']))
        key=max((x for x in remaining if x!=combat),key=lambda x:(x['t3_unlocks'],x['t3_keys'],x['real_mean']))
        return [overall,combat,key]
    return rows[:n]


def gpu_job(name,parent,family,seed,gpu,seconds,final=False):
    cfg=base_config(family)
    # Preserve any trained yaw/lock modules when forking an auxiliary policy.
    if parent.get('train_config',{}).get('pose_aux'):
        cfg.update(pose_aux=True,yaw_loss_weight=.03,lock_loss_weight=.03)
    cfg.update(seed=seed,workers=24,collector_groups=3,env_start_method='forkserver',batch_rollout_inference=True,
               sequence_steps=64,rollout_steps=512 if name=='modal_exp_horizon' else 256,
               minibatch_sequences=24,live_progress=True,snapshot_every_steps=500000,
               checkpoint_eval_every_seconds=300,learning_rate=4e-5 if final else 1e-4,
               final_learning_rate=2e-5 if final else 5e-5,entropy_weight=.001 if final else .003,final_entropy_weight=.001)
    if name=='modal_exp_horizon':cfg.update(gamma=.997,movement_penalty=True)
    if name=='modal_exp_key64':cfg.update(pose_aux=True,yaw_loss_weight=.03,lock_loss_weight=.03)
    return dict(run_id=name,gpu=gpu,config_file='configs/v2_generalist.yaml',config=cfg,
                obsidian_pool='obsidian_v20_compact',init_from=parent['state_path'],resume_best=parent.get('best',False),
                wall_budget_sec=seconds,early_stop_patience=0)


def slot1(parents):
    jobs=[gpu_job(name,parents[i%2],family,89000+i,gpu,6300)
          for i,(name,family,gpu) in enumerate(zip(SLOT1,('combat','keycard','obsidian'),('T4','T4','L4')))]
    save('slot1_jobs',jobs)
    calls={}
    for job in jobs:
        fn=modal.Function.from_name('doom-rl-commute',job['gpu'].lower())
        calls[job['run_id']]=fn.spawn(job,marker('05:45')).object_id
        save('slot1_calls',calls)
    return calls


def modal_outputs():
    jobs=file('slot1_jobs'); choices=[]
    for j,family in zip(jobs,('combat','keycard','obsidian')):
        p=f"runs/{j['run_id']}/artifacts";s=read(p+'/train_summary.json')
        if s and 'global_step' in s:
            # E2B descendants use their 8-core runtime shape.
            cfg={k:v for k,v in j['config'].items() if k in ('pose_aux','yaw_loss_weight','lock_loss_weight',
                'reset_visit_on_key','movement_penalty','reward','branch_drills_only','keycard_drill_prob','freedoom_random_start','gamma','sequence_steps')}
            choices.append(dict(candidate(j['run_id'],p,s),family=family,train_config=cfg))
    return choices


def slot2_jobs(rows, fusion=None, fork=None):
    if fork is not None:
        mode = fork['mode']
        if mode == 'polish':
            parent = fork.get('parent')
            if not parent:
                raise ValueError('Polish requires a certified unified parent')
            from commute_gate import polish_settings
            parent = with_role(parent)
            parent.setdefault("family", "clean")
            jobs = [gpu_job(f'commute_l4_{i+1}', parent, parent['family'], 90700+i,
                            'L4', 2580, final=True) for i in range(3)]
            for i, job in enumerate(jobs):
                lr = (4e-5, 3e-5, 2e-5)[i]
                job['config'].update(polish_settings())
                job['config']['obsidian_compact_count']=491
                for feature in ('categorical','pose_aux','action_history','visits','depth','reset_visit_on_key'):
                    if feature in parent.get('train_config',{}):job['config'][feature]=parent['train_config'][feature]
                job['config'].update(learning_rate=lr, final_learning_rate=lr/2)
                job.update(fork_mode=mode, certified_parent=parent['run_id'])
            return jobs, dict(mode=mode, parent=parent['run_id'])
        if mode != 'fusion_moe' or fusion is None:
            raise ValueError('Invalid finale fork or missing fusion parents')
        from arena_fusion import distillation_jobs
        jobs = distillation_jobs(fusion, seconds=2580, final=True)
        if len(jobs) != 2:
            raise ValueError('Fusion requires two routed distillation jobs')
        for i, job in enumerate(jobs):
            job['run_id'] = f'commute_l4_{i+1}'
            job['config']['seed'] = 90700+i
            job['fork_mode'] = mode
            job['config']['kl_start'] = .55
        experts = [{key: fusion[role][key] for key in ('weights_path','temperature','run_id','weights_sha256')}
                   for role in ('real_combat','keycard')]
        if fork.get("cross_team"):
            experts.append({key:fork["control"][key] for key in ("weights_path","temperature","run_id","weights_sha256")})
        jobs.append(dict(run_id='commute_moe_3',gpu='L4',kind='moe',experts=experts,
                         config=dict(seed=90702,learning_rate=3e-4),obsidian_pool='obsidian_v20_compact',
                         wall_budget_sec=2580,fork_mode=mode))
        if fork.get("cross_team"):
            jobs[-1]["cross_team"]=True
        return jobs, dict(mode=mode, experts=experts,
                          students={job['run_id']:job['fusion_parent'] for job in jobs[:2]})
    champ = rows[0]
    if fusion is None:
        from championship_teachers import select_teachers

        decision = select_teachers(rows, file('final_10seed_candidates'), OUT/'final_10seed_episodes.jsonl')
        jobs = [gpu_job(f'commute_l4_{i+1}', champ, champ['family'], 90700+i, 'L4', 2580, final=True)
                for i in range(2)]
        if len(decision['teachers']) > 1:
            for job in jobs:
                job['teachers'] = decision['teachers']
                job['config'].update(decision['config'])
    else:
        from arena_fusion import distillation_jobs

        jobs = distillation_jobs(fusion, seconds=2580, final=True)
        for i, job in enumerate(jobs):
            job['run_id'] = f'commute_l4_{i+1}'
            job['config']['seed'] = 90700+i
        decision = dict(roles={role: dict(run_id=fusion[role]['run_id'],
                                          temperature=fusion[role]['temperature'],
                                          weights_sha256=fusion[role]['weights_sha256'])
                               for role in ('real', 'combat', 'keycard')},
                        students={job['run_id']: job['fusion_parent'] for job in jobs},
                        teachers=jobs[0]['teachers'])
    for i in range(2, 5):
        job = gpu_job(f'commute_t4_{i+1}', champ, champ['family'], 90700+i, 'T4', 2580, final=True)
        if fusion is not None:
            job['config']['obsidian_compact_count'] = 491
        jobs.append(job)
    return jobs, decision


def slot2(rows, *, fusion=None, fork=None):
    jobs, decision = slot2_jobs(rows, fusion, fork)
    save('distillation_decision', decision)
    save('slot2_jobs',jobs)
    deadline=marker('08:10')
    coordinator=modal.Function.from_name('doom-rl-commute','coordinator')
    from commute_funnel import temperatures
    screen_temps=temperatures(dict(winner=rows[0],fusion=fusion)) if fusion else (.50,.85)
    call=coordinator.with_options(timeout=4200).spawn(jobs,marker('08:00'),deadline,screen_temps)
    save('slot2_call',dict(id=call.object_id))
    return call.object_id


def unique(candidates):
    seen=set();result=[]
    for c in candidates:
        if c['weights_path'] not in seen:
            seen.add(c['weights_path']);result.append(c)
    return result


def with_role(parent):
    if 'train_config' in parent:return parent
    return dict(parent,family='clean',train_config=base_config('clean'))


def tournament(group,children,anchors,repeats,temps,start,stage):
    from championship_promotion import promote, attach_weight_digests
    from cloud_common import volume
    from championship_teams import medals
    choices=attach_weight_digests(unique([*children,*anchors]),volume().read_file)
    score(group,choices,repeats,temps,start)
    result=promote(choices,OUT/(group+'_episodes.jsonl'),incumbents=anchors,stage=stage,
                   repeats=repeats,temperatures=temps)
    save(group+'_promotion',result)
    prior={'cull2':'lock_cull1','final':'lock_cull2'}.get(stage)
    league=medals(result,file(prior+'_teams') if prior else None)
    save(group+'_teams',league)
    selected=result['selected']
    print('Team points',league['total'],flush=True)
    print(group,[(r['run_id'],round(r['real_mean'],2),round(r['real_sum'],2),r['t3_unlocks'])
                 for r in selected],flush=True)
    return result["lineages"]


def collect_wave1():
    meta=file('e2b_wave1_lineages')
    def result(item):
        name,settings=item
        src=f'runs/e2b_wave1/{name}/training'
        s=read(src+'/train_summary.json')
        if s and 'global_step' in s:
            return dict(candidate(name,src,s),project=(int(name.split('_')[1])-1)//10+1,**{k:v for k,v in settings.items() if k!='project'})
    while True:
        with ThreadPoolExecutor(30) as pool:
            done=[r for r in pool.map(result,meta.items()) if r]
        if len(done)==30 or time.time()>marker('04:49'):break
        time.sleep(20)
    save('e2b_wave1_outputs',done)
    return done


def run(attach=False):
    start=file('lock_catchup')
    parents=[with_role(r) for r in input_parents(start,2,'catchup')]
    if attach:
        children=collect_wave1()
    else:
        with ThreadPoolExecutor(2) as pool:
            modal_launch=pool.submit(slot1,parents)
            children=train_wave(1,parents)
            modal_launch.result()
    # Include the newer final export which won the independent five-seed follow-up.
    extras=[with_role(r) for r in file('lock_parent_check')['ranking'][:2]] if (OUT/'lock_parent_check.json').exists() else []
    anchors=unique(parents+extras)
    parents=tournament('lock_cull1',children,anchors,5,[.7],600,'cull1')
    save('cull1_selected',parents)
    children=train_wave(2,parents)
    for call_id in file('slot1_calls').values():
        try: modal.FunctionCall.from_id(call_id).get(timeout=max(1,marker('05:45')+30-time.time()))
        except Exception as exc:
            print('Slot 1 result',type(exc).__name__,flush=True)
            if isinstance(exc,TimeoutError):modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    modals=modal_outputs()
    parents=tournament('lock_cull2',children+modals,parents,5,[.65],700,'cull2')
    save('cull2_selected',parents)
    children=train_wave(3,parents)
    modals=modal_outputs()
    children.sort(key=lambda x:-(x.get('mini') or 0))
    pool=[]
    for parent in parents:
        subset=[c for c in children if c['parent']==parent['run_id']]
        if subset:pool.append(subset[0])
    pool += [c for c in children if c not in pool][:8-len(modals)-len(pool)]
    selected=tournament('final_10seed',pool+modals,parents,10,[.50,.65,.80],1000,'final')
    report=file('final_10seed')
    if not report['complete']:raise RuntimeError('Incomplete championship panel')
    winner=selected[0]
    ranked=[winner]+[r for r in report['ranking'] if r['weights_path']!=winner['weights_path']]
    report['ranking']=ranked
    save('final_10seed',report)
    import championship_handoff
    with ThreadPoolExecutor(2) as prep:
        deployment=prep.submit(subprocess.run,[sys.executable,'-m','modal','deploy','commute_fleet.py'],check=True)
        championship_handoff.package(report)
        deployment.result()
    commute_parents=[r for r in ranked if r['run_id'].startswith('w3_')][:2]
    if len(commute_parents)!=2:raise RuntimeError('Missing two fully scored Wave 3 parents')
    wait_until('07:20')
    if time.time()>marker('07:28'):raise TimeoutError('The autonomous launch window has closed')
    with ThreadPoolExecutor(2) as launch:
        modal_call=launch.submit(slot2,ranked)
        detached=train_wave(4,commute_parents)
        call=modal_call.result()
        print('commute',call,sum(d['state']=='detached' for d in detached.values()),flush=True)
    from commute_verify import report as verify_departure
    verify_departure(call,file('slot2_jobs'))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attach-wave1',action='store_true')
    args=parser.parse_args()
    load_environment();run(args.attach_wave1)
