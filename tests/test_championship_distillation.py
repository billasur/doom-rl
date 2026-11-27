import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.championship_teachers import DOMAINS, select_teachers
from train.train_burst import distill
from train.train_v1 import CurriculumEnv, adverse_transition


class Memory:
    def __init__(self, x):
        self.x = x

    def reset_where(self, starts):
        return Memory(self.x.masked_fill(starts, 0))


class TinyTeacher:
    categorical = True

    def __init__(self, favored):
        self.favored = favored

    def initial_state(self, obs):
        return Memory(torch.zeros(obs.size(0)))

    def __call__(self, obs, state, privileged):
        logits = torch.zeros((obs.size(0), 22))
        logits[:, self.favored] = 5
        logits[:, 1] = state.x
        return logits, torch.zeros(obs.size(0)), None, Memory(state.x + obs[:, 0])


def test_masked_teacher_routing_and_recurrent_reset():
    T,B=3,2
    config=dict(teacher_domain_weights=[[1.]*7,[1.]*7],teacher_temperatures=[.5,1.],
                teacher_postkey_evidence=[[False]*7,[False]*7])
    teachers=[TinyTeacher(11),TinyTeacher(6)]
    batch=dict(obs=torch.ones(T,B,1),privileged=torch.zeros(T,B,18),starts=torch.tensor([[1,1],[0,0],[1,0]]).bool(),
               prev_used=torch.tensor([[0,0],[1,1],[0,0]]).bool(),teacher_domain=torch.zeros(T,B,dtype=torch.long),
               teacher_key_held=torch.tensor([[0,0],[0,0],[1,1]]).bool(),actions=torch.tensor([[11,0],[6,6],[0,0]]),
               teacher_bad_transition=torch.tensor([[1,0],[0,0],[0,0]]).bool())
    states=[None,None]
    distill(teachers,states,torch.tensor(config['teacher_domain_weights']),batch,torch.device('cpu'),config)
    assert batch['teacher_valid'].tolist()==[[True,True],[True,True],[False,False]]
    # First slot declined the USE teacher's bad action, second slot kept the mixture.
    assert batch['teacher_probs'][0,0].argmax()==6 and batch['teacher_probs'][0,1].argmax()==11
    assert batch['teacher_probs'][1,:,11:13].sum()==0
    torch.testing.assert_close(batch['teacher_probs'].sum(-1),batch['teacher_valid'].float())
    assert states[0].x.tolist()==[1,3] and states[1].x.tolist()==[1,3]
    one={k:v[1:2].clone() for k,v in batch.items() if k not in ('teacher_valid','teacher_probs')}
    one['starts'][:]=False
    distill(teachers,states,torch.tensor(config['teacher_domain_weights']),one,torch.device('cpu'),config)
    assert states[0].x.tolist()==[2,4]


def test_terminal_and_nonterminal_quality_mask():
    done=np.array([True,True,False,False,False])
    before=dict(damage_taken=np.array([40]*5),stuck_steps=np.array([7]*5))
    after=dict(dead=np.array([False]*5),damage_taken=np.array([0,0,55,40,42]),stuck_steps=np.array([0,0,7,8,7]),
               final_info=dict(dead=np.array([True,False,False,False,False]),
                               damage_taken=np.array([40,42,0,0,0]),stuck_steps=np.array([7,7,0,0,0])))
    assert adverse_transition(before,after,done).tolist()==[True,False,True,True,False]


@pytest.mark.parametrize("tier,source,wad,held,expected",[
    (0,None,"t1.wad",0,0),(2,None,"branch.wad",0,2),(2,None,"branch.wad",1,4),
    (3,2,"freedoom2.wad",0,5),(3,1,"packed_train.wad",0,6),(3,0,"t4.wad",0,3)])
def test_domain_routing(tier,source,wad,held,expected):
    base=SimpleNamespace(label_teacher_domains=True,tier=tier,tier4_source=source,map_path=(wad,'MAP01'),
                         wad_loads=1,episodes_started=1,warmup_episodes=0,
                         tier4_source_episodes=np.zeros(3),drill_episodes=np.zeros(4))
    assert CurriculumEnv.annotate(base,dict(keys_picked=held))['teacher_domain']==expected


def write_panel(path, *, unlock):
    entries=[dict(run_id=f'p{i}',weights_path=f'runs/p{i}/final.pt',temperature=.65+i*.05,repeats=10) for i in range(3)]
    with path.open('w') as stream:
        for i,ckpt in enumerate(entries):
            for rep in range(10):
                for tier,n in [('tier1_combat',3),('tier2_explore',3),('tier3_keycard',3),('tier4_gauntlet',3),
                               ('freedoom2',8),('obsidian',12),('scenarios',5)]:
                    for m in range(n):
                        is_key = i==1 and tier=='tier3_keycard'
                        events=[dict(event='sector_transition',step=1)]
                        if is_key:
                            events.append(dict(event='key_pickup',step=2))
                            if unlock:events.append(dict(event='unlock',step=3))
                        row=dict(checkpoint=str(i),temperature=ckpt['temperature'],repeat=rep,tier=tier,
                                 wad=f'{tier}{m}.wad',map='MAP01',seed=135+rep,keys_picked=int(is_key),
                                 dead=False,kills=0,doors_opened=0,exit=False,events=events,
                                 competition_proxy=10*(i==2 and tier=='obsidian'),
                                 combat=dict(first_room_kills=0,first_room_clear_step=None))
                        stream.write(json.dumps(row)+'\n')
    return entries


@pytest.mark.parametrize('unlock',[False,True])
def test_championship_selection_requires_matched_events(tmp_path,unlock):
    path=tmp_path/'episodes.jsonl'
    rows=write_panel(path,unlock=unlock)
    result=select_teachers(rows,rows,path)
    assert result['teachers']==[r['weights_path'] for r in rows]
    cfg=result['config']
    assert cfg['teacher_temperatures']==[r['temperature'] for r in rows]
    assert cfg['teacher_domain_weights'][1][DOMAINS.index('tier3_keycard')]==1
    assert cfg['teacher_domain_weights'][2][DOMAINS.index('obsidian')]==1
    assert cfg['teacher_postkey_evidence'][1][DOMAINS.index('tier3_after_key')] == unlock
    assert cfg['teacher_domain_weights'][1][DOMAINS.index('tier3_after_key')] == float(unlock)
    lines=path.read_text().splitlines()
    path.write_text('\n'.join(lines[:-1]))
    with pytest.raises(ValueError,match='matching'):
        select_teachers(rows,rows,path)


def test_challenger_rewards_new_lock_distance_with_no_change_to_control():
    from train.universal_reward import UniversalReward
    from tools.team_strategy_2 import strategy_delta

    before = dict(reward={"key_pickup":8., "locked_open":12., "damage":.02}, learning_rate=7e-5)
    delta = strategy_delta(before)
    assert before["reward"] == {"key_pickup":8., "locked_open":12., "damage":.02}
    assert set(delta)=={"reward"} and delta["reward"]=={**before["reward"],"locked_progress":2.}
    state = SimpleNamespace(reward_settings=dict(delta["reward"], key_progress=0., backtrack_progress=0.),
                            branch_pending=False, backtrack_target=None, eligible_doors={1}, locked={1},
                            opened=set(), door_positions={1:(0.,0.)}, goal_progress=None)
    progress = lambda x, keys: UniversalReward._progress_reward(state, {"x":x,"y":0.},keys)
    state.exits=()
    assert progress(128.,[(1.,1.)])==0
    assert progress(128.,[])==0
    assert progress(88.,[])==pytest.approx(2.*40/512)
    assert progress(100.,[])==0 and progress(88.,[])==0
