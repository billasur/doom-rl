"""Assign two controlled challenges per E2B team and score round wins independently of PPO."""
import importlib
import json
from collections import defaultdict
from pathlib import Path

EXECUTION={'seed','workers','collector_groups','learner_threads','env_start_method','train_until'}


def assign(jobs, lineages):
    by_team=defaultdict(lambda:defaultdict(list))
    for job in jobs:
        item=lineages[job['id']]
        cfg=item['train_config']
        signature=(item['parent'],json.dumps({k:v for k,v in cfg.items() if k not in EXECUTION}, sort_keys=True))
        by_team[item['project']][signature].append(job)
    for team,groups in by_team.items():
        experiment=importlib.import_module(f'team_strategy_{team}')
        count=0
        for _,members in sorted(groups.items()):
            if count>=2:break
            if len(members)<2:continue
            control,challenger=members[:2]
            a,b=lineages[control['id']],lineages[challenger['id']]
            cfg=b['train_config'].copy()
            cfg['seed']=a['train_config']['seed']
            # Keep the strategy comparison on identical runtime settings.
            for field in EXECUTION-{'seed','train_until'}:
                if field in a['train_config']:cfg[field]=a['train_config'][field]
            delta=experiment.strategy_delta(cfg.copy())
            if not delta:continue
            if set(delta)-{'reward','keycard_drill_prob','branch_drills_only','movement_penalty','freedoom_random_start',
                          'monster_density','reset_visit_on_key','sequence_steps','gamma','gae_lambda','stages','tier4_reward',
                          'checkpoint_tier_weights','entropy_weight','final_entropy_weight'}:
                raise ValueError(f'Unsupported training change from team {team}: {tuple(delta)}')
            for k,v in delta.items():
                cfg[k]={**cfg.get(k,{}),**v} if k in ('reward','tier4_reward') else v
            b.update(train_config=cfg,strategy_name=getattr(experiment,'STRATEGY_NAME',f'team_{team}'),
                     control_run=control['id'],strategy_delta=delta)
            a.setdefault('controls_for',[]).append(challenger['id'])
            challenger['argv'][4]=json.dumps(cfg)
            count+=1
        if count!=2:print(f'Team {team} has {count} matched challenger slots',flush=True)


def medals(promotion,previous=None):
    """Reward new held-out improvements once per round. Incumbent carryovers earn no points."""
    previous=previous or {}
    points={str(i):previous.get('total',{}).get(str(i),0) for i in (1,2,3)}
    awards=[]
    by_id={r['run_id']:r for r in promotion['comparisons']}
    selected=promotion['selected']
    def award(row,name,value):
        team=str(row['project'])
        if team not in points:return
        points[team]+=value
        awards.append(dict(project=row['project'],points=value,award=name,checkpoint=row['run_id']))
    winner=selected[0]
    if not winner['frozen'] and by_id[winner['run_id']]['simultaneous_real_gain_lower95']>0:
        award(winner,'overall paired improvement',3)
    for metric,flag,title in [('t3_unlocks','t3_unlock_episodes','keycard unlock improvement'),
                              ('obsidian','obsidian_mean','OBSIDIAN improvement')]:
        eligible=[r for r in selected if not r['frozen'] and r[flag]>0 and
                  by_id[r['run_id']]['paired_parent'][metric]['ci95'][0]>0]
        if eligible:
            award(max(eligible,key=lambda r:by_id[r['run_id']]['paired_parent'][metric]['delta']),title,1)
    for trial in promotion.get('strategy_trials',[]):
        if trial['confirmed']:
            team=str(trial['project']);points[team]+=2
            awards.append(dict(project=trial['project'],points=2,award='replicated strategy improvement',
                               strategy=trial['strategy']))
    return dict(stage=promotion['stage'],awards=awards,total=points,
                allocations=promotion['allocation'],team_leaders=promotion['team_leaders'])
