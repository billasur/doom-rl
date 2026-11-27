"""Select training-only teachers from matched, complete championship episodes."""

import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

DOMAINS = ("tier1_combat", "tier2_explore", "tier3_keycard", "tier4_gauntlet",
           "tier3_after_key", "freedoom2", "obsidian")
PANEL = {**dict.fromkeys(DOMAINS[:4], 3), "freedoom2": 8, "obsidian": 12, "other_real": 5}


def _unlock_after_pickup(row):
    # A key and a lock in separate episodes cannot qualify the post-pickup phase.
    picked = None
    for event in row["events"]:
        if event["event"] == "key_pickup" and picked is None:
            picked = event["step"]
        if event["event"] == "unlock" and picked is not None and event["step"] > picked:
            return True
    return False


def _panel(ranked, choices, path):
    by_path = defaultdict(list)
    for i,c in enumerate(choices):
        by_path[c["weights_path"]].append((str(i),c.get("run_id")))
    def label_for(row):
        options = by_path[row["weights_path"]]
        if len(options)==1:
            return options[0][0]
        matches = [key for key,name in options if name==row.get("run_id")]
        if len(matches)!=1:
            raise ValueError("Candidate path and run ID do not identify an evaluated policy")
        return matches[0]
    labels = {label_for(r): r for r in ranked}
    panels = {label: {} for label in labels}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            label = row["checkpoint"]
            if label not in labels or row["temperature"] != labels[label]["temperature"]:
                continue
            key = (row["repeat"], row["tier"], row["wad"], row["map"], row["seed"])
            if key in panels[label]:
                raise ValueError("Duplicate teacher evaluation episode")
            panels[label][key] = row
    ordered_labels = list(labels)
    if len(ordered_labels)!=len(ranked):
        raise ValueError("Duplicate teacher candidate")
    baseline = panels[ordered_labels[0]]
    shared = baseline.keys()
    for label, panel in panels.items():
        if panel.keys() != shared:
            raise ValueError("Teacher comparisons require matching maps, repeats and episode seeds")
        repeats = defaultdict(Counter)
        for (repeat, tier, _, _, _) in panel:
            repeats[repeat][tier if tier in PANEL else "other_real"] += 1
        if (len(repeats) != labels[label]["repeats"] or len(repeats) < 5
                or any(counts != PANEL for counts in repeats.values())):
            raise ValueError("Incomplete teacher evaluation panel")
    return [panels[k] for k in ordered_labels]


def _domain_scores(panel):
    values = {name: defaultdict(list) for name in DOMAINS}
    unlocked = dict.fromkeys(DOMAINS, False)
    eligible = dict.fromkeys(DOMAINS, False)
    for (repeat, tier, _, _, _), row in panel.items():
        if tier not in DOMAINS:
            continue
        opened = _unlock_after_pickup(row)
        unlocked[tier] |= opened
        if tier == "tier3_keycard":
            values[tier][repeat].append(int(row["keys_picked"] > 0))
            eligible[tier] |= row["keys_picked"] > 0
            values["tier3_after_key"][repeat].append(int(opened))
            unlocked["tier3_after_key"] |= opened
            eligible["tier3_after_key"] |= opened
        elif tier == "tier4_gauntlet":
            combat = row["combat"]
            survived = bool(combat["first_room_kills"] and
                            (not row["dead"] or combat["first_room_clear_step"] is not None))
            values[tier][repeat].append(int(survived))
            eligible[tier] |= survived
        else:
            progressed = row["exit"] or row["kills"] or row["doors_opened"] or any(
                e["event"] == "sector_transition" for e in row["events"])
            eligible[tier] |= bool(progressed)
            values[tier][repeat].append(row["competition_proxy"])
    return ({name: [mean(scores[k]) for k in sorted(scores)] for name, scores in values.items()},
            eligible, unlocked)


def _paired_advantage(values, baseline):
    """An exact one-sided paired sign test with ties removed."""
    delta = np.asarray(values, dtype=float) - baseline
    wins = int(np.count_nonzero(delta > 1e-9))
    losses = int(np.count_nonzero(delta < -1e-9))
    n = wins + losses
    p = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    return dict(gain=float(delta.mean()), wins=wins, losses=losses, p=p)


def select_teachers(ranked, candidates, episodes_path):
    """Return Volume paths and train_burst settings plus the evidence for each teacher.

    Ranked rows supply the previously selected sampling temperatures. The input candidate
    list is the original shard order that defines the numeric checkpoint IDs in JSONL.
    """
    if not ranked:
        raise ValueError("A scored champion is required")
    scores = [_domain_scores(panel) for panel in _panel(ranked, candidates, episodes_path)]
    wins = {}
    for domain in DOMAINS:
        comparisons = [(i, _paired_advantage(item[0][domain], scores[0][0][domain]))
                       for i, item in enumerate(scores) if i and item[1][domain]]
        # Control false positives among the candidate policies tested for this domain.
        comparisons.sort(key=lambda x: x[1]["p"])
        for k, (i, result) in enumerate(comparisons):
            if result["p"] > 0.05 / (len(comparisons) - k):
                break
            if result["gain"] > 0:
                wins[i, domain] = result

    def specialist(domains):
        pairs = [(i, domain) for i, domain in wins if domain in domains]
        if not pairs:
            return None
        # Ordered role priorities: verified unlock beats acquisition, OBSIDIAN beats a combat tiebreak.
        return max(pairs, key=lambda x: (-domains.index(x[1]), wins[x]["gain"], -x[0]))[0]

    key = specialist(["tier3_after_key", "tier3_keycard"])
    combat = specialist(["obsidian", "tier4_gauntlet", "tier1_combat", "freedoom2"])
    selected = list(dict.fromkeys(i for i in (0, key, combat) if i is not None))
    routing = [[0.] * len(DOMAINS) for _ in selected]
    for j, domain in enumerate(DOMAINS):
        specialists = [i for i in selected if (i, domain) in wins]
        if scores[0][1][domain]:
            routing[0][j] = 0.25 if specialists else 1.
        if specialists:
            best = max(specialists, key=lambda i: wins[i, domain]["gain"])
            routing[selected.index(best)][j] = 1.
    return dict(
        teachers=[ranked[i]["weights_path"] for i in selected],
        config=dict(teacher_domain_weights=routing,
                    teacher_postkey_evidence=[[bool(scores[i][2][d]) for d in DOMAINS] for i in selected],
                    teacher_temperatures=[ranked[i]["temperature"] for i in selected], kl_start=.35),
        evidence=dict(domains=list(DOMAINS), selection="paired one-sided sign test with Holm correction per domain",
                      selected_runs=[ranked[i]["run_id"] for i in selected],
                      advantages={ranked[i]["run_id"]: {d: wins[i, d] for d in DOMAINS if (i, d) in wins}
                                  for i in selected}),
    )
