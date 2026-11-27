from copy import deepcopy
from io import BytesIO

import pytest

from maps.gen_wads import TIERS
from tools.championship_promotion import attach_weight_digests, promote


def choice(name, parent=None):
    return {"run_id": name, "weights_path": f"runs/{name}/weights.pt", "state_path": f"runs/{name}/state.pt",
            "parent": parent, "temperature": .7, "train_config": {"sequence_steps":32}, "step": 123}


def panel(choices, temps=(.7,), rounds=5, ratings=None):
    rows = []
    ratings = ratings or {}
    for label, c in enumerate(choices):
        for temp in temps:
            for rep in range(rounds):
                for m in range(37):
                    tier = 'freedoom2' if m<13 else 'obsidian' if m<25 else TIERS[(m-25)//3]
                    r = dict(checkpoint=str(label), temperature=temp, repeat=rep, seed=1000*rep+m,
                             tier=tier, suite='real' if m<13 else 'generated', wad=f"{m}.wad", map="MAP01",
                             competition_proxy=10., kills=0, dead=False, exit=False, keys_picked=0, locked_opened=0,
                             combat=dict(first_room_clear_step=None, attacks_with_enemy_visible=0,
                                         enemy_visible_decisions=1))
                    if c['run_id'] in ratings:
                        ratings[c['run_id']](r,temp,rep,m)
                    rows.append(r)
    return rows


def score(choices, rows, stage="cull1", *, temps=(.7,), rounds=5, anchors=None):
    return promote(choices, rows, incumbents=anchors or choices[:1], stage=stage,
                   repeats=rounds, temperatures=temps)


def test_frozen_anchor_and_champion_swap_are_paired_and_auditable():
    choices = [choice("incumbent"), choice("w1_21_obsidian","incumbent"), choice("w1_11_clean","incumbent")]
    rows=panel(choices,ratings={
        choices[1]["run_id"]:lambda r,*_:r.update(competition_proxy=11),
        choices[2]["run_id"]:lambda r,*_:r.update(competition_proxy=8)})
    d=score(choices,rows)
    champ=d['ranking'][0]
    assert champ['project']==3 and champ['real_mean']==11 and champ['real_sum']==143
    assert champ['train_config']==choices[1]['train_config']
    assert d['comparisons'][0]['paired_champion']['real']=={'delta':1.,'ci95':[1.,1.]}
    assert d['comparisons'][-1]['confirmed_parent_regression']
    assert d['rank_basis'] and len(d['selected'])==2 and len(d['lineages'])==4
    assert sum(x['seeds'] for x in d['allocation'])==30
    assert set(x['run_id'] for x in d['lineages'])=={"incumbent","w1_21_obsidian"}


def test_inconclusive_average_stays_challenger_and_keeps_frozen_temperature():
    c=[choice("incumbent"),choice("w1_04_combat","incumbent")]
    # Every candidate looks best at the temperature favored by its exceptional
    # single repeat. It loses on that held-out repeat when temperature is cross-fitted.
    temps=(.5,.7,.85)
    rows=panel(c,temps,10,ratings={c[1]['run_id']:lambda r,t,k,_m:
                 r.update(competition_proxy=(52 if k==0 else 8) if t==.85 else 9)})
    d=score(c,rows,'final',temps=temps,rounds=10)
    assert d['ranking'][0]['run_id']=='incumbent' and d['ranking'][0]['temperature']==.7
    assert d['ranking'][1]['real_mean']>10 and d['ranking'][1]['promotion_real_mean']<10
    assert d['allocation'][0]['reason']=='frozen incumbent retained'


def test_unmatched_seed_or_missing_row_disqualifies_child_and_corrupt_anchor_fails():
    c=[choice("incumbent"),choice("w1_04_combat")]
    rows=panel(c);rows[-1]['seed']+=1
    d=score(c,rows)
    assert not d['complete'] and d['excluded'][0]['run_id']==c[1]['run_id']
    assert d['allocation']==[dict(run_id='incumbent',seeds=30,reason='frozen incumbent retained')]
    corrupted=[deepcopy(rows[0])]+rows
    with pytest.raises(ValueError,match='complete'):
        score(c,corrupted)
    with pytest.raises(ValueError,match='complete'):
        score(c,rows[1:])


def test_equal_weight_exports_dedupe_teams_without_using_scores_as_identity():
    c=[choice("incumbent"),choice("w1_04_combat"),choice("w1_25_keycard")]
    def reader(path):
        return BytesIO(b"incumbent" if "incumbent" in path else b"same export")
    c=attach_weight_digests(c,reader)
    d=score(c,panel(c))
    assert len(d['ranking'])==2 and d['ranking'][1]['source_aliases']==[x['run_id'] for x in c[1:]]


def test_cull_retains_proven_unlock_and_measures_first_room_survival():
    c=[choice('incumbent'),choice('w1_22_keycard'),choice('w1_25_obsidian'),choice('w1_03_combat')]
    def key(r,t,k,m):
        if r['tier']==TIERS[2]:r.update(keys_picked=1,locked_opened=1)
    def combat(r,t,k,m):
        if r['tier']=='obsidian':r.update(competition_proxy=20.)
        if r['tier']==TIERS[3]:r['combat']['first_room_clear_step']=12;r['kills']=1
    rows=panel(c,ratings={c[1]['run_id']:key,c[2]['run_id']:combat})
    d=score(c,rows,'cull2')
    assert [x['run_id'] for x in d['lineages']]==['incumbent','w1_25_obsidian','w1_22_keycard']
    assert [x['seeds'] for x in d['allocation']]==[10,10,10]
    assert d['selected'][1]['t4_first_room_clears']==15
    assert d['selected'][2]['t3_unlock_episodes']==15


def test_frozen_champion_must_be_scored_at_its_temperature_in_multi_temp_final():
    c=[choice('incumbent'),choice('w1_11_clean')]
    with pytest.raises(ValueError,match='temperature'):
        score(c,panel(c,(.5,.8),10),'final',temps=(.5,.8),rounds=10)


@pytest.mark.parametrize("both_improve", [False, True])
def test_strategy_requires_two_matched_improvements_before_config_is_inherited(both_improve):
    c = [choice("incumbent")] + [choice(f"w2_{i}_obsidian", "incumbent") for i in (21,22,23,24)]
    for i in (2,4):
        c[i-1]["train_config"]["seed"]=900+i
        c[i].update(strategy_name='longer_navigation_credit',strategy_delta={'gae_lambda':.97},
                    control_run=c[i-1]['run_id'],train_config={'sequence_steps':32,'gae_lambda':.97,'seed':900+i})
    def gain(r,t,k,m):
        if r['tier']=='obsidian':
            r['competition_proxy'] += 5
    ratings={c[2]['run_id']:gain}
    if both_improve:ratings[c[4]['run_id']]=gain
    d=score(c,panel(c,ratings=ratings),'cull2')
    trial=d['strategy_trials'][0]
    assert trial['confirmed'] is both_improve and len(trial['pairs'])==2
    winner=next(r for r in d['ranking'] if r['run_id']==c[2]['run_id'])
    cfg=winner.get('next_train_config',winner['train_config'])
    assert ('gae_lambda' in cfg) is both_improve
    assert winner['train_config']['gae_lambda']==.97
