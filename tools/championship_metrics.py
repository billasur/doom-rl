"""Paired per-map competition metrics for complete seed panels."""
from collections import Counter, defaultdict
import hashlib
from statistics import mean
import numpy as np
from maps.gen_wads import TIERS


def check_common_panels(choices, rows, repeats, temps, start):
    """Verify every candidate-temperature panel uses the same complete maps and deterministic RNG seeds."""
    panels = defaultdict(set)
    expected_repeats = set(range(start, start + repeats))
    for row in rows:
        label, temp = int(row["checkpoint"]), row["temperature"]
        if not 0 <= label < len(choices) or temp not in temps or row["repeat"] not in expected_repeats:
            raise ValueError("Unexpected candidate, temperature, or repeat")
        name = row["tier"], row["wad"], row["map"]
        base = int.from_bytes(hashlib.sha256("/".join(name).encode()).digest()[:4], "big")
        if row["seed"] != (base + row["repeat"] * 104729) % 2**32:
            raise ValueError("Episode RNG seed does not match common evaluation panel")
        key = row["repeat"], row["suite"], *name
        panel = panels[label, temp]
        if key in panel:
            raise ValueError("Duplicate episode in evaluation")
        panel.add(key)
    reference = None
    for label, choice in enumerate(choices):
        for temp in temps:
            panel = panels[label, temp]
            if len(panel) != 37 * repeats:
                raise ValueError(f"Incomplete panel for {choice['run_id']} at {temp}: {len(panel)}/{37*repeats}")
            if reference is None:
                maps = [{k[1:] for k in panel if k[0] == r} for r in expected_repeats]
                counts = Counter("real" if suite == "real" else tier for suite, tier, _, _ in maps[0])
                if counts != {"real": 13, "obsidian": 12, **{tier: 3 for tier in TIERS}} or any(m != maps[0] for m in maps):
                    raise ValueError("Invalid fixed map panel")
                reference = panel
            elif panel != reference:
                raise ValueError("Candidates did not face identical maps and seeds")

def aggregate(choices,rows,repeats,temps):
    ranking=[]; full_panels=0; rng=np.random.default_rng(7240)
    draws=rng.integers(repeats,size=(4000,repeats))
    for i,c in enumerate(choices):
        best=None; finished=0
        for t in temps:
            rr=[r for r in rows if r['checkpoint']==str(i) and r['temperature']==t]
            if len({(r['tier'],r['wad'],r['map'],r['repeat']) for r in rr})!=37*repeats:continue
            finished+=1
            real=[r for r in rr if r['suite']=='real'];obs=[r for r in rr if r['tier']=='obsidian']
            sums=np.array([sum(r['competition_proxy'] for r in real if r['repeat']==k) for k in sorted({r['repeat'] for r in real})])
            def count(sub,key):return sum(r[key] for r in sub)
            attacks=sum(r['combat']['attacks_with_enemy_visible'] for r in real)
            visible=sum(r['combat']['enemy_visible_decisions'] for r in real)
            tiers=[[r for r in rr if r['tier']==tier] for tier in TIERS]
            item=dict(c,temperature=t,real_mean=float(sums.mean()/13),real_sum=float(sums.mean()),
                      real_ci95=(np.quantile(sums[draws].mean(1),[.025,.975])/13).tolist(),
                      real_deaths=count(real,'dead'),real_exits=count(real,'exit'),real_kills=count(real,'kills'),
                      attack_rate_when_enemy_visible=attacks/visible if visible else None,
                      tier_exits=[count(part,'exit') for part in tiers],t3_keys=count(tiers[2],'keys_picked'),
                      t3_unlocks=count(tiers[2],'locked_opened'),obsidian_mean=mean(r['competition_proxy'] for r in obs),
                      repeats=repeats)
            if best is None or (item['real_mean'],item['obsidian_mean'])>(best['real_mean'],best['obsidian_mean']):best=item
        if best:ranking.append(best)
        if finished==len(temps):full_panels+=1
    ranking.sort(key=lambda x:(-x['real_mean'],-x['obsidian_mean']))
    return dict(ranking=ranking,expected=len(choices),complete=full_panels==len(choices),episodes=len(rows))

