"""Resolve the two E2B curricula and the three frozen teacher roles."""
from copy import deepcopy

MODELS = ("real", "combat", "keycard")
# Columns are T1, T2, T3, T4, any held key, Freedoom2 and OBSIDIAN.
ROUTES = {"real":    [.10, .80, .10, .10, .05, .80, .80],
          "combat":  [.80, .10, .10, .80, .05, .10, .10],
          "keycard": [.10, .10, .80, .10, .90, .10, .10]}
COMBAT = {"damage_dealt": .03, "kill": 2.5}
GPU_IDS = ("arena_r2_l4_realcombat", "arena_r2_l4_keycard")


def path_config(position, team_index, fusion):
    uplift = position < 5
    parent = fusion["keycard" if uplift else "real_combat"]
    settings = deepcopy(parent.get("train_config", {}))
    # Round 3 uses its own clocks and two fully specified sampling policies.
    for name in ("teachers", "teacher_domain_weights", "teacher_postkey_evidence", "teacher_temperatures",
                 "kl_start", "kl_decay_fraction", "route_any_held_key", "burst_steps", "train_until", "fresh_actor"):
        settings.pop(name, None)
    rates = (1e-4,7e-5) if uplift else (7e-5,5e-5)
    lr = rates[(position + team_index) % 2]
    settings.update(learning_rate=lr, final_learning_rate=lr, branch_drills_only=True,
                    freedoom_random_start=True, reward_mode="v2_generalist")
    mix = ({"freedoom": .45, "obsidian": .15, "procedural": .15, "keycard": .15, "combat": .10}
           if uplift else {"freedoom": .28, "obsidian": .32, "procedural": .20, "keycard": .20})
    settings.update(fusion_episode_mix=mix, keycard_drill_prob=mix["keycard"])
    if not uplift:
        settings["reset_visit_on_key"] = True
    reward = {**COMBAT, **({} if uplift else {"key_pickup":10., "locked_open":15.})}
    for name in ("reward","tier4_reward"):
        settings[name] = {**settings.get(name, {}), **reward}
    return "uplift_keycard" if uplift else "teach_unlocks", parent, settings


def distillation_jobs(fusion, seconds=3000, *, final=False):
    from run_championship import gpu_job
    # Two roles may select identical frozen tensors and temperature. Sum their
    # priors instead of evaluating an identical recurrent teacher twice.
    teachers, temps, priors, flags, identities = [], [], [], [], []
    for role in MODELS:
        row = fusion[role]
        identity = (row['weights_sha256'], row['temperature'])
        if identity not in identities:
            identities.append(identity)
            teachers.append(row["weights_path"]); temps.append(row["temperature"])
            priors.append([0.] * 7); flags.append([False] * 7)
        i = identities.index(identity)
        priors[i] = [a+b for a,b in zip(priors[i],ROUTES[role])]
        # Any key transition is routed to the post-key domain. Only the
        # specialist with an observed pickup -> unlock supplies post-key KL.
        if role == "keycard":
            flags[i][4] = bool(row.get("postkey_unlock_episodes") or row.get("wildcard_evidence"))
    jobs = []
    for i, role in enumerate(("real_combat", "keycard")):
        p = fusion[role]
        j = gpu_job(GPU_IDS[i], p, "clean", 93100+i, "L4", seconds, final=final)
        j.update(teachers=teachers, fusion_parent=p["run_id"], fusion_role=role)
        j["config"].update(reset_visit_on_key=p.get('train_config',{}).get('reset_visit_on_key',False),
                           obsidian_compact_count=491, reward_mode="v2_generalist", reward=dict(COMBAT),
                           tier4_reward=dict(COMBAT), teacher_domain_weights=deepcopy(priors),
                           teacher_postkey_evidence=deepcopy(flags), teacher_temperatures=list(temps),
                           route_any_held_key=True, kl_start=.4, kl_decay_fraction=.4,
                           keycard_drill_prob=.15, branch_drills_only=True, freedoom_random_start=True)
        if not final:
            j["config"].update(checkpoint_every_seconds=60, snapshot_every_steps=100000)
        jobs.append(j)
    return jobs
