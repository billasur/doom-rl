"""Select checkpoint lineages on common map/seed panels and retain a frozen incumbent."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from maps.gen_wads import TIERS


ALLOCATIONS = {"cull1": (8, 8, 7, 7), "cull2": (10, 10, 10), "final": (1,)}
METRICS = ("real", "obsidian", "t4_room_clears", "combat_kills", "t3_unlocks", "t3_pickups")


def attach_weight_digests(choices, read_file):
    """Hash exact exported bytes once per remote path. Local or Volume iterators are supported."""
    paths = {c["weights_path"] for c in choices}

    def digest(path):
        h = hashlib.sha256()
        for block in read_file(path):
            h.update(block)
        return path, h.hexdigest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = dict(pool.map(digest, paths))
    return [dict(c, weights_sha256=hashes[c["weights_path"]]) for c in choices]


def identity(candidate):
    return candidate.get("weights_sha256") or candidate["weights_path"]


def project(candidate):
    if candidate.get("project") is not None:
        return candidate["project"]
    name = candidate["run_id"]
    slot = re.match(r"w[1-4]_(\d\d)_", name)
    if slot and 1 <= int(slot[1]) <= 30:
        return 1 + (int(slot[1]) - 1) // 10
    if "cpu_key2_" in name:
        return 2
    if "cpu_key3_" in name:
        return 3
    if "cpu_ablate_" in name:
        return 1
    return "Modal" if name.startswith(("modal_", "v2_")) else "unknown"


def _rows(rows):
    if isinstance(rows, (str, Path)):
        with Path(rows).open() as stream:
            for line in stream:
                yield json.loads(line)
    else:
        yield from rows


def _panels(rows, temps):
    panels = defaultdict(dict)
    duplicates = set()
    for r in _rows(rows):
        tag = str(r["checkpoint"]), r["temperature"]
        if tag[1] not in temps:
            continue
        # A different RNG seed for the same map/repeat is a different panel.
        key = r["repeat"], r["suite"], r["tier"], r["wad"], r["map"], r["seed"]
        if key in panels[tag]:
            duplicates.add(tag)
        combat = r["combat"]
        panels[tag][key] = (
            r["competition_proxy"], r["kills"], int(r["dead"]), int(r["exit"]),
            r["keys_picked"], r["locked_opened"], combat["attacks_with_enemy_visible"],
            combat["enemy_visible_decisions"], int(combat.get("first_room_clear_step") is not None),
        )
    for tag in duplicates:
        panels.pop(tag)
    return panels


def _reference(panel, repeats):
    if not panel or len(panel) != 37 * repeats:
        return False
    maps = defaultdict(set)
    for repeat, suite, tier, wad, name, _seed in panel:
        maps[repeat].add((suite, tier, wad, name))
    if len(maps) != repeats or len({frozenset(m) for m in maps.values()}) != 1:
        return False
    games = next(iter(maps.values()))
    counts = Counter("real" if suite == "real" else tier for suite, tier, _, _ in games)
    return counts == {"real": 13, "obsidian": 12, **{tier: 3 for tier in TIERS}}


def _summary(values, keys, draws):
    # Each row of each array represents one repeat across the entire fixed suite.
    n = len(set(k[0] for k in keys))
    a = np.asarray([values[k] for k in keys], dtype=float).reshape(n, 37, 9)
    if not np.isfinite(a).all():
        raise ValueError("Episode metrics must be finite")
    suites = [k[1] for k in keys[:37]]
    tiers = np.asarray([k[2] for k in keys[:37]])
    real = a[:, np.asarray(suites) == "real"]
    obs = a[:, tiers == "obsidian"]
    t3 = a[:, tiers == TIERS[2]]
    t4 = a[:, tiers == TIERS[3]]
    combat = a[:, np.isin(tiers, [TIERS[0], TIERS[3]])]
    vectors = np.stack((
        real[:, :, 0].mean(1), obs[:, :, 0].mean(1), t4[:, :, 8].mean(1),
        combat[:, :, 1].mean(1), (t3[:, :, 5] > 0).mean(1), (t3[:, :, 4] > 0).mean(1),
    ))
    visible = int(real[:, :, 7].sum())
    report = dict(
        repeats=n, real_mean=float(vectors[0].mean()), real_sum=float(real[:, :, 0].sum(1).mean()),
        real_ci95=np.quantile(vectors[0][draws].mean(1), [.025, .975]).tolist(),
        real_deaths=int(real[:, :, 2].sum()), real_exits=int(real[:, :, 3].sum()),
        real_kills=int(real[:, :, 1].sum()), obsidian_mean=float(vectors[1].mean()),
        attack_rate_when_enemy_visible=float(real[:, :, 6].sum()/visible) if visible else None,
        tier_exits=[int(a[:, tiers == t, 3].sum()) for t in TIERS],
        t3_keys=int(t3[:, :, 4].sum()), t3_unlocks=int(t3[:, :, 5].sum()),
        t3_unlock_episodes=int((t3[:, :, 5] > 0).sum()), t4_first_room_clears=int(t4[:, :, 8].sum()),
        combat_kills_per_episode=float(vectors[3].mean()),
    )
    return vectors, report


def _paired(vectors, baseline, draws):
    delta = vectors - baseline
    ci = np.quantile(delta[:, draws].mean(axis=2), [.025, .975], axis=1)
    return {key: {"delta": float(delta[i].mean()), "ci95": ci[:, i].tolist()}
            for i, key in enumerate(METRICS)}


def _overall_bounds(vectors, candidates, anchor, draws):
    """Simultaneous, one-sided bootstrap lower bounds over all tested challengers."""
    differences = np.asarray([vectors[i][0] - vectors[anchor][0] for i in candidates])
    gains = differences.mean(1)
    se = differences.std(1, ddof=1) / np.sqrt(differences.shape[1])
    centered = (differences[:, draws].mean(2) - gains[:, None]) / np.where(se > 0, se, 1)[:, None]
    critical = max(0., float(np.quantile(centered.max(0), .95)))
    return dict(zip(candidates, (gains-critical*se).tolist()))


def _strategy_effects(choices, vectors, reports, draws):
    """Compare each proposed training change with its independently trained controls."""
    by_name = {c["run_id"]: (identity(c), c) for c in choices}
    experiments = defaultdict(list)
    for c in choices:
        if c.get("strategy_name") and c.get("control_run"):
            experiments[(project(c), c["strategy_name"])].append(c)
    trials = []
    objectives = {1: "combat_kills", 2: "t3_unlocks", 3: "obsidian"}
    for (team, name), challengers in experiments.items():
        metric = objectives.get(team, "real")
        deltas, pairs, distinct_controls, training_seeds = [], [], set(), set()
        restored = {}
        for c in challengers:
            k = identity(c)
            control_entry = by_name.get(c["control_run"])
            pair = {"run_id": c["run_id"], "control": c["control_run"]}
            pairs.append(pair)
            if control_entry is None:
                pair["reason"] = "missing control metadata"
                continue
            control, control_meta = control_entry
            current = dict(c["train_config"])
            for field in c["strategy_delta"]:
                if field in control_meta["train_config"]:
                    current[field] = control_meta["train_config"][field]
                else:
                    current.pop(field, None)
            restored[k] = current
            seed = c["train_config"].get("seed")
            pair["training_seed"] = seed
            if (seed is None or seed != control_meta["train_config"].get("seed") or seed in training_seeds
                    or control in distinct_controls or c.get("parent") != control_meta.get("parent")
                    or control not in vectors or k not in vectors):
                pair["reason"] = "missing paired result or unmatched training parent/seed"
                continue
            pair["paired_delta"] = _paired(vectors[k], vectors[control], draws)
            distinct_controls.add(control)
            training_seeds.add(seed)
            deltas.append(vectors[k] - vectors[control])
        confirmed = False
        effect = {}
        if len(deltas) == 2:
            pooled = np.stack(deltas).mean(0)
            effect = _paired(pooled, np.zeros_like(pooled), draws)
            same_direction = all(d[METRICS.index(metric)].mean() > 0 for d in deltas)
            confirmed = bool(same_direction and effect[metric]["ci95"][0] > 0
                             and effect["real"]["ci95"][1] >= 0)
        for c in challengers:
            k = identity(c)
            if k not in reports or reports[k]["frozen"]:
                continue
            reports[k]["strategy_confirmed"] = confirmed
            if not confirmed and k in restored:
                reports[k]["next_train_config"] = restored[k]
        trials.append(dict(project=team,strategy=name,objective=metric,pairs=pairs,
                           confirmed=confirmed,paired_effect=effect,
                           ci_basis="paired evaluation repeats conditional on two paired training seeds"))
    return trials


def promote(choices, rows, *, incumbents, stage, repeats, temperatures):
    """Return distinct selected weights, per-slot parents, and a paired audit of every candidate.

    The first incumbent is the current champion. Use the same active temperature
    for each incumbent at culls, and include its frozen temperature at finals.
    Rows must use the stringified index of the submitted choice as checkpoint.
    """
    if stage not in ALLOCATIONS or not incumbents or repeats < 2:
        raise ValueError("Provide a supported round, frozen champion, and at least two repeats")
    temps = tuple(sorted(set(map(float, temperatures))))
    if not temps:
        raise ValueError("Empty temperature panel")
    by_path = {c["weights_path"]: identity(c) for c in choices}
    frozen = {by_path.get(c["weights_path"], identity(c)): c for c in reversed(incumbents)}
    anchor = by_path.get(incumbents[0]["weights_path"], identity(incumbents[0]))
    groups = defaultdict(list)
    for i, c in enumerate(choices):
        groups[identity(c)].append((str(i), c))
    if any(k not in groups for k in frozen):
        raise ValueError("Include every frozen incumbent in this round's scored choices")
    panels = _panels(rows, temps)
    anchor_temp = temps[0] if len(temps) == 1 else frozen[anchor].get("temperature")
    if anchor_temp not in temps:
        raise ValueError("Frozen champion temperature missing from evaluation")
    reference = next((panels[tag, anchor_temp] for tag, _ in groups[anchor]
                      if _reference(panels.get((tag, anchor_temp)),repeats)), None)
    if reference is None:
        raise ValueError("Frozen champion lacks a complete 13-real/12-procedural/12-OBSIDIAN panel")
    keys = sorted(reference)
    draws = np.random.default_rng(47320).integers(repeats, size=(4096, repeats))
    vectors, reports, excluded = {}, {}, []
    for identifier, members in groups.items():
        source = frozen.get(identifier, members[0][1])
        temp = temps[0] if len(temps) == 1 else source.get("temperature")
        required = (temp,) if identifier in frozen else temps
        panels_at_temp = {}
        for t in required:
            panel = next((panels[tag,t] for tag, _ in members if (tag,t) in panels
                          and panels[tag,t].keys() == reference.keys()), None)
            if panel is None:
                break
            panels_at_temp[t] = _summary(panel, keys, draws)
        if len(panels_at_temp) != len(required):
            if identifier in frozen:
                raise ValueError(f"Frozen incumbent lacks a paired panel: {source['run_id']}")
            excluded.append({"run_id": source["run_id"], "reason": "missing, duplicate, or non-paired episodes"})
            continue
        selected_temp = max(required, key=lambda t: (panels_at_temp[t][1]["real_mean"],
                             panels_at_temp[t][1]["obsidian_mean"], -t))
        vec, summary = panels_at_temp[selected_temp]
        if len(required) > 1:
            # Each repeat used for a promotion gain is scored at the temperature
            # chosen using *other* repeats. The export temperature uses all repeats.
            cube = np.stack([panels_at_temp[t][0] for t in required])
            other_real = cube[:,0].sum(1)[:,None] - cube[:,0]
            other_obs = cube[:,1].sum(1)[:,None] - cube[:,1]
            picked = [max(range(len(required)),key=lambda j:(other_real[j,k],other_obs[j,k],-required[j]))
                      for k in range(repeats)]
            vec = np.stack([cube[j,:,k] for k,j in enumerate(picked)], axis=1)
        vectors[identifier] = vec
        reports[identifier] = {**source, **summary}
        reports[identifier].update(temperature=selected_temp, project=project(source), source=source["weights_path"],
                   source_aliases=[c["run_id"] for _,c in members], frozen=identifier in frozen,
                   promotion_real_mean=float(vec[0].mean()))
    trials = _strategy_effects(choices, vectors, reports, draws)
    ordered = sorted(reports,key=lambda k:(-reports[k]["promotion_real_mean"],-reports[k]["obsidian_mean"],
                                          reports[k]["run_id"]))
    bounds = _overall_bounds(vectors, ordered, anchor, draws)
    ancestor = {c["run_id"]: k for k in frozen for c in [frozen[k], *(x for _,x in groups[k])]}
    audit = {}
    for k in ordered:
        parent = ancestor.get(reports[k].get("parent"), anchor)
        versus = _paired(vectors[k],vectors[parent],draws)
        audit[k] = {"run_id": reports[k]["run_id"], "project": reports[k]["project"],
                    "compared_parent": reports[parent]["run_id"], "paired_parent": versus,
                    "paired_champion": _paired(vectors[k], vectors[anchor], draws),
                    "simultaneous_real_gain_lower95": bounds[k],
                    "confirmed_parent_regression": k not in frozen and versus["real"]["ci95"][1] < 0}
    viable = [k for k in ordered if not audit[k]["confirmed_parent_regression"]]
    winning = next((k for k in viable if k != anchor and bounds[k] > 0),anchor)
    selected = [winning]
    reasons = ["paired real improvement" if winning != anchor else "frozen incumbent retained"]
    def add(k,reason):
        if k is not None and k not in selected:
            selected.append(k);reasons.append(reason)
    def prefer(universe,criteria):
        remaining = [k for k in universe if k not in selected]
        return max(remaining,key=criteria) if remaining else None
    if stage in ("cull1","cull2"):
        # A real unlock may survive as a specialist even when its overall score regressed.
        unlock = lambda k:(reports[k]["t3_unlock_episodes"], reports[k]["t3_keys"], reports[k]["promotion_real_mean"])
        key_winner = max(ordered,key=unlock)
        if stage == "cull2":
            remaining = [k for k in viable if k != winning and
                         not (k == key_winner and reports[k]["t3_unlock_episodes"])]
            if remaining:
                domains = ("obsidian_mean","t4_first_room_clears","combat_kills_per_episode")
                def combat_rank(k):
                    # Average rank across metrics avoids mixing dissimilar physical units.
                    return (sum(sum(reports[k][d] > reports[o][d] for o in remaining) for d in domains),
                            reports[k]["promotion_real_mean"])
                add(prefer(remaining,combat_rank),"combat/OBSIDIAN panel")
        if reports[key_winner]["t3_unlock_episodes"]:
            add(key_winner,"observed Tier 3 unlock")
        elif stage == "cull2":
            add(prefer(viable,unlock),"Tier 3 pickup challenger; zero measured unlocks")
    for k in viable:
        if len(selected) >= len(ALLOCATIONS[stage]):
            break
        add(k,"highest remaining eligible real score")
    slots = selected + [winning]*(len(ALLOCATIONS[stage])-len(selected))
    counts = Counter()
    for k,num in zip(slots,ALLOCATIONS[stage]):
        counts[k]+=num
    ranked = [winning] + [k for k in viable if k != winning] + [k for k in ordered if k not in viable]
    return dict(stage=stage, rank_basis="real-map mean with paired repeat bootstrap on fixed maps; "
                "temperature selection cross-fitted for promotion gains",
                complete=len(excluded)==0, expected=len(groups), episodes=sum(map(len, panels.values())),
                frozen_champion=reports[anchor]["run_id"], ranking=[reports[k] for k in ranked],
                selected=[reports[k] for k in selected], lineages=[reports[k] for k in slots],
                allocation=[dict(run_id=reports[k]["run_id"],seeds=counts[k],reason=why)
                            for k,why in zip(selected,reasons)],
                team_leaders={str(p): next((reports[k]["run_id"] for k in viable if reports[k]["project"]==p),None)
                              for p in (1,2,3)},
                comparisons=[audit[k] for k in ranked],strategy_trials=trials,excluded=excluded)
