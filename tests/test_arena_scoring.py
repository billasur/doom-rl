from maps.gen_wads import TIERS
from tools.arena_scoring import checkpoint_ranking, score_panels, select_finalists, specialist_order
from tools.arena_skill_evidence import ordered_unlock


def test_simultaneous_terminal_unlock_does_not_prove_a_later_exit():
    row = dict(steps=5, exit=True, keys_picked=1, locked_opened=1,
               events=[dict(event="key_pickup", step=3), dict(event="unlock", step=5)])
    assert ordered_unlock(row) == dict(pickup_step=3, unlock_step=5, exit_step=None)


def test_screen_keeps_overall_gpu_and_unified_specialists_with_team_representatives():
    teams=["A","B","C","L4","S1","CTRL","A","B","C","L4","S1"]
    choices=[dict(run_id=f"r{i}",team=team) for i,team in enumerate(teams)]
    rows=[dict(c,temperature=.7,composite_score=100-i,real_sum=500+i,
               postkey_unlock_rate=0,postkey_unlock_exit_rate=0,t3_keys=0,
               real_combat_kd=1,real_kills=1) for i,c in enumerate(choices)]
    rows[5]["composite_score"]=120
    rows[1].update(real_sum=600,postkey_unlock_rate=1/3)
    rows[7].update(real_sum=580,postkey_unlock_rate=.5)
    rows[6]["real_sum"]=620
    rows[2]["real_combat_kd"]=8
    rows.sort(key=lambda row:-row["composite_score"])
    final,reasons=select_finalists(choices,rows)
    assert len(final)==8
    assert {c["team"] for c in final}==set(teams)
    assert {f"r{i}" for i in (1,2,3,4,5,6,7)}<=set(reasons)
    assert any("unified" in item["reason"] for item in reasons["r1"])


def test_composite_uses_fixed_map_sums_and_seed_means():
    choices=[dict(run_id="test", team="A")]
    rows=[]
    for rep in range(2):
        for temp in (.50,.70):
            for tier,count,value in zip(("real",*TIERS,"obsidian"),(13,3,3,3,3,12),(1,2,3,4,5,6)):
                for m in range(count):
                    is_key=tier==TIERS[2]
                    raw=value+2*rep
                    if temp==.70:
                        raw+=1 if tier=="real" else -2 if tier==TIERS[3] else 0
                    rows.append(dict(checkpoint="0",repeat=rep,temperature=temp,tier=tier,
                        suite="real" if tier=="real" else "generated",map="MAP01",wad=f"{tier}{m}.wad",seed=rep,
                        competition_proxy=raw,exit=is_key,dead=False,kills=1,steps=12,
                        keys_picked=int(is_key),locked_opened=int(is_key),
                        events=[dict(event="key_pickup",step=3),dict(event="unlock",step=5)] if is_key else [],
                        combat=dict(attacks_with_enemy_visible=1,enemy_visible_decisions=2)))
    result=score_panels(choices,rows,2,(.50,.70))
    best=checkpoint_ranking(result)[0]
    expected_sums=dict(zip(("real",*TIERS,"obsidian"),(26,9,12,15,18,84)))
    assert best["component_sums"]==expected_sums
    assert best["composite_score"]==26+0.5*9+12+2*15+2.5*18+84
    assert best["temperature"]==.50
    assert specialist_order(result,"real")[0]["temperature"]==.70
    assert best["postkey_unlock_rate"]==best["postkey_unlock_exit_rate"]==1
    assert best["postkey_unlock_episodes"]==6
    assert best["real_combat_kd"]==26
