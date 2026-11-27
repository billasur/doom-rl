"""Rank complete arena panels using the user's map-sum proxy and specialist measures."""
from collections import defaultdict
import numpy as np

from tools.arena_skill_evidence import ordered_unlock
from maps.gen_wads import TIERS

COMPOSITE_WEIGHTS = dict(real=1., **dict(zip(TIERS,(.5,1.,2.,2.5))), obsidian=1.)


def score_panels(choices, rows, repeats, temperatures):
    """Return one row per checkpoint/temperature, after the caller has verified paired seeds."""
    panels=defaultdict(list)
    for row in rows:
        panels[str(row["checkpoint"]),row["temperature"]].append(row)
    draws=np.random.default_rng(7240).integers(repeats,size=(4000,repeats))
    all_scores=[]
    for index,c in enumerate(choices):
        for temp in temperatures:
            rr=panels[str(index),temp]
            if len(rr)!=37*repeats:
                raise ValueError("Cannot score an incomplete composite panel")
            groups=defaultdict(list)
            real_map=defaultdict(list)
            repeat_sums=defaultdict(float)
            for row in rr:
                domain="real" if row["suite"]=="real" else row["tier"]
                groups[domain].append(row)
                if domain=="real":
                    value=row["competition_proxy"]
                    real_map[row["wad"]+"/"+row["map"]].append(value)
                    repeat_sums[row["repeat"]]+=value
            sums={domain:sum(r["competition_proxy"] for r in groups[domain])/repeats for domain in COMPOSITE_WEIGHTS}
            score=sum(sums[k]*weight for k,weight in COMPOSITE_WEIGHTS.items())
            if not np.isfinite(score):
                raise ValueError("Nonfinite composite score")
            real=groups["real"]
            real_sums=np.asarray([repeat_sums[k] for k in sorted(repeat_sums)])
            real_ci=np.quantile(real_sums[draws].mean(1),[.025,.975])
            t3=groups[TIERS[2]]
            proofs=[]
            for row in t3:
                event=row.get("ordered_t3_proof") if "ordered_t3_proof" in row else ordered_unlock(row)
                if event is not None:
                    proofs.append({**event,**{k:row[k] for k in ("wad","map","repeat","seed","keys_picked","locked_opened")}})
            exits=[p for p in proofs if p["exit_step"] is not None]
            kills=sum(r["kills"] for r in real)
            deaths=sum(int(r["dead"]) for r in real)
            attempts=sum(r["combat"]["attacks_with_enemy_visible"] for r in real)
            visible=sum(r["combat"]["enemy_visible_decisions"] for r in real)
            combat=groups[TIERS[0]]+groups[TIERS[3]]
            ck=sum(r["kills"] for r in combat)
            cd=sum(int(r["dead"]) for r in combat)
            all_scores.append(dict(c,temperature=temp,repeats=repeats,composite_score=score,
                component_sums=sums,real_mean=sums["real"]/13,real_sum=sums["real"],
                real_ci95=(real_ci/13).tolist(),real_sum_ci95=real_ci.tolist(),
                real_per_map={k:sum(v)/repeats for k,v in sorted(real_map.items())},
                real_kills=kills,real_deaths=deaths,real_exits=sum(int(r["exit"]) for r in real),
                real_combat_kd=kills/max(1,deaths),tier1_tier4_kills=ck,tier1_tier4_deaths=cd,
                tier1_tier4_kd=ck/max(1,cd),real_visible_attacks=attempts,real_visible_decisions=visible,
                attack_rate_when_enemy_visible=attempts/visible if visible else None,
                obsidian_mean=sums["obsidian"]/12,tier_exits=[sum(int(r["exit"]) for r in groups[t]) for t in TIERS],
                t3_keys=sum(r["keys_picked"] for r in t3),t3_unlocks=sum(r["locked_opened"] for r in t3),
                t3_episodes=len(t3),postkey_unlock_episodes=len(proofs),postkey_unlock_exit_episodes=len(exits),
                postkey_unlock_rate=len(proofs)/len(t3),postkey_unlock_exit_rate=len(exits)/len(t3),
                postkey_unlock_maps=sorted({p["wad"]+"/"+p["map"] for p in proofs}),wildcard_evidence=proofs))
    value_arrays={name:np.array([r[name] for r in all_scores]) for name in ("real_sum","real_combat_kd")}
    for r in all_scores:
        ranks=[]
        for name,values in value_arrays.items():
            # Midranks give ties the same percentile.
            percentile=float((np.sum(values<r[name])+.5*np.sum(values==r[name]))/len(values))
            r[name+"_percentile"]=percentile
            ranks.append(percentile)
        r["real_combat_percentile_mean"]=sum(ranks)/2
    return sorted(all_scores,key=lambda r:(-r["composite_score"],-r["real_sum"],-r["obsidian_mean"],
                                           r["run_id"],r["temperature"]))


def checkpoint_ranking(all_scores):
    best={}
    for r in all_scores:
        best.setdefault(r["run_id"],r)
    return list(best.values())


def specialist_order(all_scores,role):
    columns={"real":("real_sum","composite_score"),
             "combat":("real_combat_kd","real_kills","composite_score"),
             "real_combat":("real_combat_percentile_mean","composite_score","real_sum"),
             "keycard":("postkey_unlock_rate","postkey_unlock_exit_rate","t3_keys","composite_score")}
    if role=="distilled":
        return [r for r in all_scores if r.get("family")=="distilled"]
    return sorted(all_scores,key=lambda r:(*[-r[col] for col in columns[role]],r["run_id"],r["temperature"]))


def select_finalists(choices,scores,limit=8):
    ranking=checkpoint_ranking(scores)
    admitted={}
    represented=set()
    required={r["team"] for r in ranking if r["team"] in ("A","B","C","S1","L4")}
    def keep(row,reason):
        if row is None:return
        name=row["run_id"]
        missing=required-(represented|{row["team"]})
        if name in admitted or len(admitted)+1+len(missing)<=limit:
            admitted.setdefault(name,[]).append(dict(reason=reason,temperature=row["temperature"]))
            represented.add(row["team"])
    keep(ranking[0],"overall composite")
    for team in ("L4","S1"):
        keep(next((r for r in ranking if r["team"]==team),None),f"{team} composite")
    ordered=specialist_order(scores,"keycard")[0]
    controls=[c for c in choices if c["team"]=="CTRL" and c.get("postkey_unlock_rate",0)>0]
    if ordered["postkey_unlock_rate"]==0 and controls:
        proven=max(controls,key=lambda c:c["postkey_unlock_rate"])
        keep(next(r for r in scores if r["run_id"]==proven["run_id"]),"previously certified keycard control")
    else:
        keep(ordered,"ordered keycard")
    keep(next((r for r in scores if r["real_sum"]>=580 and r["postkey_unlock_rate"]>=.25),None),
         "best preliminary policy satisfying both unified thresholds")
    for role in ("real","combat"):
        keep(specialist_order(scores,role)[0],role)
    for team in ("A","B","C"):
        if team not in represented:
            keep(next(r for r in ranking if r["team"]==team),f"{team} composite")
    for row in ranking:
        if len(admitted)==limit:break
        keep(row,"composite fill")
    source={c["run_id"]:c for c in choices}
    return [source[name] for name in admitted],admitted


SELECTION_BASIS = {
    "composite":"User-defined proxy: sum of per-map seed means in each domain, multiplied by its domain weight",
    "domain_weights":COMPOSITE_WEIGHTS,
    "real":"13-map real sum; composite breaks ties",
    "combat":"Real-map kills divided by max(1, real deaths); real kills then composite break ties",
    "real_combat":"Equal mean of the midrank percentiles for real sum and real combat K/D across every policy-temperature pair; composite breaks ties",
    "keycard":"Held-out ordered pickup-before-unlock episode fraction, then ordered unlock-to-exit fraction, pickups and composite",
    "distilled":"Highest composite among eligible distilled policies",
}


def top_three_text(ranking):
    return "Top 3 scored composite " + ", ".join(
        f"{r['run_id']}@{r['temperature']:.2f} {r['composite_score']:.2f}" for r in ranking[:3])


def specialist_text(fusion):
    def tag(role):
        r=fusion[role]
        return f"{r['run_id']}@{r['temperature']:.2f}"
    real,combat,key=(fusion[k] for k in ("real","combat","keycard"))
    return {
        "real":f"Real/Explore {tag('real')} sum13 {real['real_sum']:.2f}",
        "combat":f"Combat {tag('combat')} kills/deaths {combat['real_kills']}/{combat['real_deaths']} K/D {combat['real_combat_kd']:.2f}",
        "keycard":(f"Keycard {tag('keycard')} ordered T3 unlocks {key['postkey_unlock_episodes']}/{key['t3_episodes']}"
                   f" then exits {key['postkey_unlock_exit_episodes']}/{key['t3_episodes']}"),
    }
