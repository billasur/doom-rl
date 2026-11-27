"""The detached arrival tournament uses separate screening and finalist seeds."""
import hashlib
import json
from math import isfinite

SCREEN_MAPS=tuple(range(13))+tuple(range(19,22))
SCREEN_REPEATS=(1500,1501)
FINAL_REPEATS=tuple(range(1510,1520))
E2B_NAMES=tuple(f"arena_{t}_r4_{i:02d}" for t in "abc" for i in range(1,11))


def temperatures(report):
    # The incoming overall and keycard specialists supplied the two proven operating temperatures.
    return tuple(dict.fromkeys((report["winner"]["temperature"],report["fusion"]["keycard"]["temperature"])))


def digest(rows):
    panel=sorted({(r["repeat"],r["suite"],r["tier"],r["wad"],r["map"],r["seed"]) for r in rows})
    return hashlib.sha256(json.dumps(panel,separators=(",",":")).encode()).hexdigest()


def screen(choice, rows, temps):
    from arena_skill_evidence import ordered_unlock
    scores=[]
    if len(rows)!=len(temps)*32:raise ValueError("Incomplete two-seed screen")
    for temp in temps:
        records=[r for r in rows if r["temperature"]==temp]
        real=[r for r in records if r["suite"]=="real"]
        t3=[r for r in records if r["tier"]=="tier3_keycard" and r["suite"]!="real"]
        if len(real)!=26 or len(t3)!=6:raise ValueError("Screen needs 13 real and 3 Tier 3 maps twice")
        panels=[]
        for repeat in SCREEN_REPEATS:
            panel={(r["suite"],r["tier"],r["wad"],r["map"]) for r in records if r["repeat"]==repeat}
            if len(panel)!=16:raise ValueError("Screen has missing or duplicate maps")
            panels.append(panel)
        if panels[0]!=panels[1]:raise ValueError("Screen has different maps across repeats")
        for r in records:
            key="/".join((r["tier"],r["wad"],r["map"])).encode()
            if r["seed"]!=(int.from_bytes(hashlib.sha256(key).digest()[:4],"big")+r["repeat"]*104729)%2**32:
                raise ValueError("Screen RNG mismatch")
        real_sum=sum(r["competition_proxy"] for r in real)/2
        t3_sum=sum(r["competition_proxy"] for r in t3)/2
        value=real_sum+2*t3_sum
        if not isfinite(value):raise ValueError("Invalid screening score")
        proofs=[r["ordered_t3_proof"] if "ordered_t3_proof" in r else ordered_unlock(r) for r in t3]
        scores.append(dict(choice,temperature=temp,screen_score=value,real_sum=real_sum,t3_sum=t3_sum,
                           ordered_unlocks=sum(p is not None for p in proofs),panel_digest=digest(records)))
    if len({r["panel_digest"] for r in scores})!=1:raise ValueError("Screen temperatures used different games")
    return dict(complete=True,episodes=len(rows),scores=scores)


def best_screen(report):
    return min(report["scores"],key=lambda r:(-r["screen_score"],-r["ordered_unlocks"],-r["real_sum"],r["temperature"]))


def e2b_screens(data, reference, temps):
    valid=[];missing=[]
    for name in E2B_NAMES:
        path=data/"runs/e2b_wave4"/name/"commute_screen.json"
        if not path.is_file():
            missing.append(name);continue
        d=json.loads(path.read_text())
        scored=d.get("scores",[])
        if (not d.get("complete") or d["episodes"]!=len(temps)*32 or len(scored)!=len(temps)
                or {r["temperature"] for r in scored}!=set(temps)
                or any(r["run_id"]!=name or r["panel_digest"]!=reference or not isfinite(r["screen_score"])
                       or r["weights_path"]!=f"runs/e2b_wave4/{name}/training/final_weights.pt"
                       or r["state_path"]!=f"runs/e2b_wave4/{name}/training/state.pt"
                       or len(r["weights_sha256"])!=64 for r in scored)):
            missing.append(name);continue
        valid.append(best_screen(d))
    return sorted(valid,key=lambda r:(-r["screen_score"],-r["ordered_unlocks"],-r["real_sum"],r["run_id"])),missing


def score_finalists(choices,rows):
    from championship_metrics import check_common_panels
    from arena_scoring import score_panels
    from commute_results import rank_all
    scores=[];reference=None
    if len(choices)!=8 or len(rows)!=8*10*37:raise ValueError("The final requires exactly eight complete panels")
    for index,choice in enumerate(choices):
        records=[dict(r,checkpoint="0") for r in rows if r["checkpoint"]==str(index)]
        temps=[choice["temperature"]]
        check_common_panels([choice],records,10,temps,FINAL_REPEATS[0])
        signature=digest(records)
        if reference and signature!=reference:raise ValueError("Finalists used different games")
        reference=signature
        scores.extend(score_panels([choice],records,10,temps))
    return rank_all(scores)
