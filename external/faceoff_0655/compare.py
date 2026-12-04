"""Pair native control rows with the exact referee episodes for each comparison."""
from collections import defaultdict
from pathlib import Path
import json
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROUND = ROOT / "orchestrator/results/arena/round_3"
sys.path[:0] = [str(ROOT / "tools"),str(ROOT)]
from arena_scoring import score_panels, checkpoint_ranking
from championship_metrics import check_common_panels


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def identity(r):
    return (r["repeat"],r["suite"],r["tier"],r["wad"],r["map"],r["seed"])


def summarize(stage):
    preliminary = stage == "preliminary"
    registration = read(ROUND/"registration.json")
    meta = registration.get("preliminary",{}) if preliminary else registration
    start, n = (1280,2) if preliminary else (1300,10)
    contenders = read(Path(meta["candidate_order"]) if preliminary else ROUND/"scored_candidates.json")
    temperatures = meta["temperatures"] if preliminary else [.5,.7,.85]
    group = meta.get("group") if preliminary else registration["score_group"]
    path = ROOT/"orchestrator/results/v2_gen01/championship"/(group+"_episodes.jsonl")
    rows = lines(path)
    check_common_panels(contenders,rows,n,temperatures,start)
    reference = [r for r in rows if r["checkpoint"]=="0" and r["temperature"]==temperatures[0]]
    control = read(ROUND/"control3_registration.json")
    data = [r for i in range(2) for r in lines(HERE/f"shard-{i}.jsonl") if start<=r["repeat"]<start+n]
    check_common_panels([control],data,n,[.8],start)
    if {identity(r) for r in reference}!={identity(r) for r in data}:
        raise ValueError("Referee and control episode keys differ")
    scored = checkpoint_ranking(score_panels(contenders,rows,n,temperatures))
    entry = score_panels([control],data,n,[.8])[0]
    decision_file=ROUND/"decision.json"
    certified = read(decision_file) if decision_file.exists() else {}
    for row in [*certified.get("nominees",[]),*certified.get("qualified_ranking",[])]:
        for c in scored:
            if (row["run_id"], row["temperature"])==(c["run_id"],c["temperature"]):
                c["daytona_p99_ms"] = row.get("daytona_p99_ms")
    failure_file=ROUND/"validation_failures.json"
    for failed in read(failure_file) if failure_file.exists() else []:
        timing=re.match(r"Daytona p99 ([0-9.]+) ms exceeds gate",failed["error"])
        if timing:
            for c in scored:
                if (c["run_id"],c["temperature"])==(failed["run_id"],failed["temperature"]) and not c.get("daytona_p99_ms"):
                    c["daytona_p99_ms"]=float(timing.group(1))
    winner=certified.get("winner",scored[0]) if not preliminary else scored[0]
    idx=next(str(i) for i,c in enumerate(contenders) if c["run_id"]==winner["run_id"])
    opp={identity(r):r for r in rows if r["checkpoint"]==idx and r["temperature"]==winner["temperature"]}
    deltas=defaultdict(lambda:np.zeros(n))
    for r in data:
        other=opp[identity(r)]
        repeat=r["repeat"]-start
        if r["suite"]=="real":
            gain=r["competition_proxy"]-other["competition_proxy"]
            for key in ("real", "Freedoom2" if r["tier"]=="freedoom2" else "Scenarios", r["wad"]+"/"+r["map"]):
                deltas[key][repeat]+=gain
            deltas["Real survival (fewer deaths)"][repeat]+=int(other["dead"])-int(r["dead"])
        else:
            deltas[r["tier"]][repeat]+=r["competition_proxy"]-other["competition_proxy"]
    rng=np.random.default_rng(20261127)
    bootstrap=rng.integers(n,size=(12000,n))
    stats={k:dict(delta=float(d.mean()),wins=int((d>0).sum()),losses=int((d<0).sum()),
                  ci95=np.quantile(d[bootstrap].mean(axis=1),[.025,.975]).tolist()) for k,d in deltas.items()}
    supported=[k for k,v in stats.items() if v["ci95"][0]>0 and v["wins"]>v["losses"]]
    fields=("run_id","team","temperature","composite_score","real_sum","real_per_map","obsidian_mean","component_sums","tier_exits","t3_keys",
            "t3_unlocks","postkey_unlock_episodes","postkey_unlock_exit_episodes","t3_episodes","real_exits","real_kills","real_deaths","daytona_p99_ms")
    selected=[{k:r.get(k) for k in fields} for r in [entry,*scored]]
    extra_latencies=read(HERE/"finalist_latencies.json") if (HERE/"finalist_latencies.json").exists() else {}
    for c in selected:
        if c["run_id"]==control["run_id"]:
            source=data
        else:
            label=next(str(i) for i,r in enumerate(contenders) if r["run_id"]==c["run_id"])
            source=[r for r in rows if r["checkpoint"]==label and r["temperature"]==c["temperature"]]
            control_maps=selected[0]["real_per_map"]
            c["control_map_wins"]=[k for k,v in c["real_per_map"].items() if control_maps[k]>v+1e-8]
            c["control_map_ties"]=[k for k,v in c["real_per_map"].items() if abs(control_maps[k]-v)<=1e-8]
            verified=extra_latencies.get(c["run_id"])
            if verified and verified["temperature"]==c["temperature"] and not c["daytona_p99_ms"]:
                c["daytona_p99_ms"]=verified["daytona_p99_ms"]
        by_map=defaultdict(list)
        for episode in source:
            if episode["suite"]=="real":
                by_map[episode["wad"]+"/"+episode["map"]].append(episode)
        c["real_map_outcomes"]={}
        native={identity(r):r for r in data}
        for key,records in by_map.items():
            diffs=[native[identity(r)]["competition_proxy"]-r["competition_proxy"] for r in records]
            c["real_map_outcomes"][key]=dict(exits=sum(bool(r["exit"]) for r in records),
                kills=sum(r["kills"] for r in records),deaths=sum(bool(r["dead"]) for r in records),
                control_wins=sum(d>0 for d in diffs),ties=sum(d==0 for d in diffs),control_losses=sum(d<0 for d in diffs))
        c["all_kills"]=sum(r["kills"] for r in source)
        c["all_deaths"]=sum(r["dead"] for r in source)
    for r in selected:
        c=next((x for x in contenders if x["run_id"]==r["run_id"]),None)
        if c:
            cert=c.get("source_certificate",{})
            if cert.get("temperature")==r["temperature"] and cert.get("daytona_exit_code")==0:
                r["daytona_p99_ms"]=r["daytona_p99_ms"] or cert.get("daytona_p99_ms")
    result=dict(stage=stage,control=control["run_id"],repeats=n,rows_per_model=n*37,paired_seeds_verified=True,
                opponent=winner["run_id"],opponent_temperature=winner["temperature"],comparisons=selected,paired_differences=stats,
                meaningful_subsets=supported if not preliminary else [],decision_rule="Positive lower bound of the paired 95% bootstrap interval and more winning than losing seeds across the ten final repeats; ties abstain.")
    path=HERE/(stage+"_comparison.json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return result


if __name__=="__main__":
    for stage in sys.argv[1:]:
        r=summarize(stage)
        print(stage,r["opponent"],r["comparisons"][0]["composite_score"],r["meaningful_subsets"])
