"""Predeclared matched-seed scores, uncertainty, cohort selection and promotion."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

from arena_scoring import COMPOSITE_WEIGHTS
from arena_skill_evidence import ordered_unlock
from championship_metrics import check_common_panels
from maps.gen_wads import TIERS

METRICS=("composite","real_sum","freedoom2_sum","tier2_exits","tier3_ordered_unlocks","tier3_unlock_then_exits",
         "obsidian_sum","obsidian_mean","real_deaths","all_map_deaths","real_kills","tier3_raw_unlocks")
TOTALS={"tier2_exits","tier3_ordered_unlocks","tier3_unlock_then_exits","real_deaths","all_map_deaths","real_kills","tier3_raw_unlocks"}
QUOTAS={"2-expert":2,"3-expert":2}


def per_seed(rows):
    domain=defaultdict(float)
    m=dict.fromkeys(METRICS,0.)
    for row in rows:
        tier=row["tier"]; real=row["suite"]=="real"
        domain["real" if real else tier]+=row["competition_proxy"]
        if real:
            m["real_deaths"]+=row["dead"];m["real_kills"]+=row["kills"]
            if tier=="freedoom2":m["freedoom2_sum"]+=row["competition_proxy"]
        m["all_map_deaths"]+=row["dead"]
        if tier==TIERS[1]:m["tier2_exits"]+=row["exit"]
        if tier==TIERS[2]:
            proof=row["ordered_t3_proof"] if "ordered_t3_proof" in row else ordered_unlock(row)
            m["tier3_ordered_unlocks"]+=proof is not None
            m["tier3_unlock_then_exits"]+=bool(proof and proof["exit_step"] is not None)
            m["tier3_raw_unlocks"]+=row["locked_opened"]
    m.update(composite=sum(domain[t]*w for t,w in COMPOSITE_WEIGHTS.items()),real_sum=domain["real"],
             obsidian_sum=domain["obsidian"],obsidian_mean=domain["obsidian"]/12)
    return m


def panel(choices,rows,repeats):
    by=defaultdict(list)
    for row in rows:by[row["checkpoint"]].append(row)
    if set(by)!={c["run_id"] for c in choices}:raise ValueError("Panel policy inventory mismatch")
    results={};reference=None
    for c in choices:
        name=c["run_id"]; rr=by[name]; temp=c["temperature"]
        check_common_panels([c],[dict(r,checkpoint="0") for r in rr],len(repeats),[temp],repeats[0])
        signature=sorted((r["suite"],r["tier"],r["wad"],r["map"],r["repeat"],r["seed"]) for r in rr)
        if reference is None:reference=signature
        if signature!=reference:raise ValueError("Policies faced different maps or RNG seeds")
        results[name]=[per_seed([r for r in rr if r["repeat"]==i]) for i in repeats]
    fingerprint=hashlib.sha256(json.dumps(reference,separators=(",",":")).encode()).hexdigest()
    return results,fingerprint


def screen_panel(choices, rows, repeats, expected_maps):
    by=defaultdict(list)
    for r in rows:by[r["checkpoint"]].append(r)
    if set(by)!={c["run_id"] for c in choices}:raise ValueError("Screen policy inventory mismatch")
    if len(expected_maps)!=16 or sum(key[0]=="real" for key in expected_maps)!=13:
        raise ValueError("Expected all 13 real and three T3 maps")
    expected={(suite,tier,wad,game,rep,
               (int.from_bytes(hashlib.sha256(f"{tier}/{wad}/{game}".encode()).digest()[:4],"big")+rep*104729)%2**32)
              for suite,tier,wad,game in expected_maps for rep in repeats}
    fields=("suite","tier","wad","map","repeat","seed")
    result={}
    for c in choices:
        rr=by[c["run_id"]]
        if len(rr)!=len(expected) or {tuple(r[k] for k in fields) for r in rr}!=expected or any(r["temperature"]!=c["temperature"] for r in rr):
            raise ValueError("Incomplete, unmatched or duplicated screen for "+c["run_id"])
        result[c["run_id"]]=[per_seed([r for r in rr if r["repeat"]==rep]) for rep in repeats]
    return result,hashlib.sha256(json.dumps(sorted(expected),separators=(",",":")).encode()).hexdigest()


def averages(seed_scores):
    return {m:float(np.mean([r[m] for r in seed_scores]))*(len(seed_scores) if m in TOTALS else 1) for m in METRICS}


def choose(choices,per_policy):
    values={n:averages(v) for n,v in per_policy.items()}
    ordered=sorted(choices,key=lambda c:(-values[c["run_id"]]["composite"],-values[c["run_id"]]["tier3_ordered_unlocks"],c["run_id"]))
    chosen=[]
    for cohort,count in QUOTAS.items():
        group=[c for c in ordered if c["cohort"]==cohort]
        if len(group)<count:raise ValueError(f"Insufficient {cohort} candidates")
        chosen.extend(group[:count])
    return chosen,values


def intervals(values,draws):
    raw=np.array([[row[m] for m in METRICS] for row in values],dtype=np.float64)
    scale=np.array([len(values) if m in TOTALS else 1 for m in METRICS])
    boot=raw[draws].mean(axis=1)*scale
    low,high=np.quantile(boot,[.025,.975],axis=0)
    mean=raw.mean(axis=0)*scale
    return {m:{"estimate":float(mean[i]),"ci95":[float(low[i]),float(high[i])]} for i,m in enumerate(METRICS)}


def summarize(per_policy,refs=("B04","Commute_B08","Sanskar")):
    n=len(next(iter(per_policy.values())))
    draws=np.random.default_rng(20261127).integers(n,size=(12000,n))
    result={}
    for name,rows in per_policy.items():
        result[name]={"absolute":intervals(rows,draws),"paired":{}}
        for ref in refs:
            diffs=[{m:(r[m]-s[m]) for m in METRICS} for r,s in zip(rows,per_policy[ref],strict=True)]
            result[name]["paired"][ref]=intervals(diffs,draws)
    return result


def promote(finalists,panels):
    eligible=[];evidence={}
    for c in finalists:
        name=c["run_id"]
        pairs=[p[name] for p in panels]
        lower=[p["paired"]["B04"]["composite"]["ci95"][0] for p in pairs]
        deltas=[p["paired"]["B04"]["composite"]["estimate"] for p in pairs]
        unlocks=[p["absolute"]["tier3_ordered_unlocks"]["estimate"] for p in pairs]
        passed=min(deltas)>0 and round(unlocks[0],8)>=10
        evidence[name]=dict(paired_composite_deltas=deltas,lower_ci95=lower,ordered_unlocks=unlocks,
                            primary_unlocks_out_of=30,fresh_unlocks_out_of=15,fresh_unlocks_at_least_five=round(unlocks[1],8)>=5,
                            point_rule_pass=passed)
        if passed:eligible.append((sum(p["absolute"]["composite"]["estimate"] for p in pairs)/2,name))
    b08=panels[1]["Commute_B08"]["paired"]["B04"]["composite"]
    if eligible:
        winner=sorted(eligible,key=lambda x:(-x[0],x[1]))[0][1]
        reason="The gate beat B04's point composite on both panels and recorded at least 10/30 primary ordered unlocks."
    elif b08["estimate"]>0:
        winner="Commute_B08";reason="No gate qualified and Commute B08 had the higher fresh-panel point composite."
    else:
        winner="B04";reason="No gate qualified and B04 retained the fresh-panel comparison with Commute B08."
    return dict(winner=winner,reason=reason,candidates=evidence,b08_unseen_vs_b04=b08)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,prefix="."+path.name+".",delete=False) as tmp:
        tmp.write(json.dumps(value,indent=2,allow_nan=False)+"\n")
    Path(tmp.name).replace(path)
