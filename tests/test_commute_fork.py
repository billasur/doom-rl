from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))

from commute_gate import select_fork
from commute_funnel import SCREEN_REPEATS, FINAL_REPEATS, digest, e2b_screens, screen


def evidence(when):
    return {"complete":True,"repeats":10,"timing":{"scored_at":when},
            "fusion":{"unified":{"real_sum":580,"t3_episodes":30,"postkey_unlock_episodes":8,
                                 "local_exit_code":0,"daytona_exit_code":0}}}


def test_exact_fork_at_cutoff_and_ordered_threshold():
    instant=datetime(2026,11,27,7,5,tzinfo=ZoneInfo("Asia/Kolkata")).timestamp()
    report=evidence(instant)
    assert select_fork(report)["mode"]=="polish"
    assert select_fork(evidence(instant+1))["mode"]=="fusion_moe"
    for field,value in (("postkey_unlock_episodes",7),("real_sum",579.99),("daytona_exit_code",1)):
        report=evidence(instant);report["fusion"]["unified"][field]=value
        assert select_fork(report)["mode"]=="fusion_moe"


def test_two_seed_screen_and_finalist_admission(tmp_path):
    import hashlib
    import pytest
    assert not set(SCREEN_REPEATS).intersection(FINAL_REPEATS)
    names = ["arena_a_r4_01", "arena_a_r4_02"]
    rows = []
    for repeat in SCREEN_REPEATS:
        for index in range(16):
            suite, tier = ("real", "freedoom2") if index < 13 else ("procedural", "tier3_keycard")
            wad, map_name = f"{index}.wad", "MAP01"
            base = int.from_bytes(hashlib.sha256(f"{tier}/{wad}/{map_name}".encode()).digest()[:4], "big")
            for temp in (.5, .85):
                rows.append(dict(suite=suite, tier=tier, wad=wad, map=map_name, seed=(base+104729*repeat)%2**32,
                                 repeat=repeat, temperature=temp, competition_proxy=temp, ordered_t3_proof=None))
    for i, name in enumerate(names):
        folder = tmp_path/"runs/e2b_wave4"/name
        folder.mkdir(parents=True)
        choice = dict(run_id=name, weights_sha256="0"*64, weights_path=f"runs/e2b_wave4/{name}/training/final_weights.pt",
                      state_path=f"runs/e2b_wave4/{name}/training/state.pt")
        result = screen(choice, [dict(r, competition_proxy=r["competition_proxy"]+i) for r in rows], (.5,.85))
        assert result["episodes"] == 64
        (folder/"commute_screen.json").write_text(json.dumps(result))
    selected, missing = e2b_screens(tmp_path, digest(rows), (.5,.85))
    assert [s["run_id"] for s in selected] == list(reversed(names))
    assert all(s["temperature"] == .85 for s in selected) and len(missing) == 28
    assert not e2b_screens(tmp_path, "wrong", (.5,.85))[0]
    with pytest.raises(ValueError):
        screen({}, [*rows[1:],rows[1]], (.5,.85))
