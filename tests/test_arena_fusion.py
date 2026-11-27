from collections import Counter
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))

from arena_fusion import GPU_IDS, distillation_jobs, path_config
from arena_fusion_modal import PAIR_RATE, training_window
from train.fusion import EpisodeMix, guided_kl_weight


def roles():
    result={}
    for k in ("real","combat","keycard","real_combat"):
        result[k]=dict(run_id=k,weights_sha256=k,weights_path=k+".pt",state_path=k+"-state.pt",
                       temperature=.7, postkey_unlock_episodes=int(k=="keycard"), train_config={"reward":{"exit":15},"reset_visit_on_key":k=="keycard"})
    return result


def test_projects_split_and_warmstart_each_slot():
    fusion=roles()
    for team in range(3):
        slots=[path_config(slot,team,fusion) for slot in range(10)]
        assert Counter(x[0] for x in slots)=={"uplift_keycard":5,"teach_unlocks":5}
        for slot,(_,parent,cfg) in enumerate(slots):
            uplift=slot<5
            assert parent is fusion["keycard" if uplift else "real_combat"]
            assert cfg["reward"]["damage_dealt"]==.03 and cfg["tier4_reward"]["kill"]==2.5
            assert cfg["learning_rate"] in ((1e-4,7e-5) if uplift else (7e-5,5e-5))
            assert cfg["fusion_episode_mix"]["keycard"]==(.15 if uplift else .20)
            if not uplift:
                assert cfg["reset_visit_on_key"] and cfg["reward"]["locked_open"]==15
            mix=EpisodeMix(cfg["fusion_episode_mix"],["procedural","obsidian","freedoom"])
            rng=np.random.default_rng(1)
            for _ in range(4000):mix.draw(rng)
            assert mix.external=={"freedoom":2,"obsidian":1}
            for name,v in cfg["fusion_episode_mix"].items():
                assert abs(mix.counts[name]/4000-v)<.025
    assert all(v["train_config"]["reward"]=={"exit":15} for v in fusion.values())


def test_two_routed_students_and_shared_teachers():
    f=roles()
    jobs=distillation_jobs(f)
    assert tuple(j["run_id"] for j in jobs)==GPU_IDS
    assert [j["init_from"] for j in jobs]==[f[k]["state_path"] for k in ("real_combat","keycard")]
    for job in jobs:
        cfg=job["config"]
        assert cfg["obsidian_compact_count"]==491 and cfg["route_any_held_key"]
        prior=np.array(cfg["teacher_domain_weights"])
        assert np.allclose(prior.sum(0),1)
        assert prior.argmax(0).tolist()==[1,0,2,1,2,0,0]
        assert cfg["teacher_postkey_evidence"][2][4]
        assert [guided_kl_weight(.4,v,.4) for v in (0,.6,.8,1)]==pytest.approx([.4,.4,.2,0])
    f["combat"]=f["real"]
    combined=distillation_jobs(f)[0]
    assert len(combined["teachers"])==2
    np.testing.assert_allclose(np.array(combined["config"]["teacher_domain_weights"]).sum(0),1)


def test_funding_and_clock_limit_both_runs():
    for balance in (5.8,6,7,8.45):
        sec=training_window(balance,0,2950)
        assert 110<=sec<=2950
        assert balance-PAIR_RATE*(sec+15)-.10>=5.25-1e-6
    with pytest.raises(RuntimeError):
        training_window(5.25,0,3000)
