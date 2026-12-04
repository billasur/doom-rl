"""Run one bounded keycard training segment and score it in the E2B sandbox."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import math
import subprocess
import shutil
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "released/submission/v2_weights.pt"
EXPERT = "experts.1."


def seconds_remaining():
    return float(os.environ.get("DOOM_JOB_DEADLINE", "inf")) - time.monotonic()


def cpu_usage():
    for path in (Path("/sys/fs/cgroup/cpu.stat"), Path("/sys/fs/cgroup/cpuacct/cpuacct.usage")):
        try:
            raw = path.read_text()
            if path.suffix == ".usage":
                return int(raw) / 1e9
            for line in raw.splitlines():
                name, value = line.split()
                if name == "usage_usec":
                    return int(value) / 1e6
        except (OSError, ValueError):
            continue


def evaluate(checkpoint, release, output, seed, repeats, workers, *, temperature=None, open_only=True,
             privileged_coach=False, inferred_student=False, junction_start=False):
    with tempfile.TemporaryDirectory(prefix="keycard-maps-") as directory:
        path = Path(directory) / "audit.json"
        cmd = [sys.executable, str(ROOT / "tools/keycard_junction_audit.py"), "--release", str(release),
               "--checkpoint", str(checkpoint), "--output", str(path), "--first-seed", str(seed),
               "--fresh-layouts", "5", "--repeats", str(repeats), "--workers", str(workers)]
        if open_only:
            cmd.append("--open-only")
        if temperature is not None:
            cmd += ["--temperature", str(temperature)]
        if privileged_coach:
            cmd.append("--privileged-coach")
        if inferred_student:
            cmd.append("--inferred-student")
        if junction_start:
            cmd.append("--junction-start")
        budget = seconds_remaining() - 20
        if budget <= 0:
            raise subprocess.TimeoutExpired(cmd, 0)
        with (output.parent / "evaluation.log").open("ab") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=budget if math.isfinite(budget) else None)
        report = json.loads(path.read_text())
        output.write_text(json.dumps(report, indent=2) + "\n")
    rows = report["episodes"]
    trials = {(row["layout"], row["variant"], row["seed"]) for row in rows}
    expected = 5 * repeats * (2 if open_only else 4)
    if len(rows) != expected or len(trials) != expected or report["episode_ticks"] != (1120 if junction_start else 2100):
        raise ValueError("Evaluation did not return the full panel at the expected time limit")
    ordered_events = [row for row in rows
                      if 0 <= row.get("key_pickup", math.inf) < row.get("unlock", 0) <= row["steps"]]
    completions = [row["steps"] for row in ordered_events if row["exit"]]
    pickups = [row["key_pickup"] for row in rows if "key_pickup" in row]
    unlocks = [row["unlock"] for row in rows if "unlock" in row]
    pickup_to_unlock = [row["unlock"] - row["key_pickup"] for row in ordered_events]
    result = {"trials": len(rows), "clears": len(completions), "unlocks": len(unlocks), "pickups": len(pickups),
              "median_clear_step": median(completions) if completions else None,
              "median_pickup_to_unlock_steps": median(pickup_to_unlock) if pickup_to_unlock else None,
              "median_pickup_step": median(pickups) if pickups else None,
              "median_unlock_step": median(unlocks) if unlocks else None}
    if not privileged_coach:
        result.update(lock_approaches=sum("lock_with_key" in row for row in rows),
                      branch_returns=sum("branch_return" in row for row in rows),
                      dead_end=sum("dead_end_with_key" in row for row in rows),
                      pickups_without_lock_approach=sum("key_pickup" in row and "lock_with_key" not in row for row in rows))
    return result


def train(spec, output, original, coach=None):
    output.mkdir(parents=True, exist_ok=True)
    training = output / "training"
    profile = spec["profile"]
    route_trial = spec.get("return_route_trial")
    maps = ROOT / "training_maps"
    if spec.get("fresh_training_maps"):
        from keycard_junction_audit import mirror
        from maps.gen_wads import TIERS, textmap, write_wad

        rotated = output / ".training-maps"
        rotated.mkdir()
        for tier in TIERS:
            if tier != TIERS[2]:
                (rotated / tier).symlink_to(maps / tier, target_is_directory=True)
        keycard = rotated / TIERS[2]
        keycard.mkdir()
        first = 2_000_000 + 96 * spec["seed"]
        for seed in range(first, first + 96):
            original_map = textmap(2, seed)
            write_wad(keycard / f"map_{seed}_original.wad", original_map)
            write_wad(keycard / f"map_{seed}_mirror.wad", mirror(original_map))
        maps = rotated
    teachers = [str(original)]
    config = dict(
        seed=spec["seed"], workers=profile["workers"], rollout_steps=64, sequence_steps=16,
        minibatch_sequences=12, epochs=2, categorical=True, depth=True,
        reset_visit_on_key=not spec.get("retain_visit_memory", False),
        restore_rng=not spec.get("new_rollout_stream", False),
        reward_mode="v2_generalist", fusion_episode_mix={"tier3": 1-profile["drills"], "keycard": profile["drills"]},
        junction_drills=str(ROOT / "pickup_maps"), branch_drills_only=True, mix_freedoom=False,
        junction_scale=profile["shaping"], junction_heads_only=profile["heads"],
        burst_steps=spec["steps"], checkpoint_every_seconds=110, checkpoint_eval_every_seconds=180,
        checkpoint_role="keycard", checkpoint_eval_ticks=2100, snapshot_every_steps=100_000,
        gamma=.995, clip_range=.15, learning_rate=profile["lr"], final_learning_rate=profile["lr"] / 2,
        entropy_weight=.008, final_entropy_weight=.003, ray_loss_weight=0.0,
        kl_start=.45, kl_floor=.20, kl_decay_fraction=.4, teacher_domain_weights=[[1,1,1,1,0,1,1]],
        teacher_temperatures=[1.0], teacher_postkey_evidence=[[False] * 7],
        reward=dict(key_pickup=8, door_open=.25, locked_open=22, exit=22, exploration=.003,
                    backtrack_cross=2, backtrack_progress=0, locked_progress=0, exit_progress=0),
        stages=[dict(start=0., weights=[0,0,1,0])],
    )
    if spec.get("privileged_teacher"):
        rate = .00016 if spec.get("coach_warm_start") else .00028
        config.update(junction_privileged_teacher=True, junction_heads_only=False, learning_rate=rate,
                      final_learning_rate=rate * .55,
                      fusion_episode_mix={"tier3": .55, "keycard": .30, "keycard_lock": .15})
        config["reward"].update(lock_opening_progress=9, lock_reverse_penalty=4)
    elif spec.get("hint_auxiliary"):
        config["junction_hint_loss"] = .25
        if spec.get("observable_hint"):
            config["junction_observable_hint"] = True
    if spec.get("inferred_student"):
        config.update(junction_inferred_student=True, junction_hint_loss=.85)
    if spec.get("success_imitation"):
        config["junction_success_imitation"] = .30
    if spec.get("memory_sequence"):
        config["sequence_steps"] = spec["memory_sequence"]
        config["minibatch_sequences"] = 192 // spec["memory_sequence"]
    if spec.get("longer_credit"):
        config.update(rollout_steps=128, sequence_steps=128, minibatch_sequences=1, gae_lambda=.985)
    if spec.get("reverse_penalty"):
        config["junction_reverse_penalty"] = .35
    if spec.get("angle_shaping"):
        config["junction_alignment"] = 1.2
    if spec.get("wrong_branch_drills"):
        config.update(junction_wrong_branch_penalty=2.5, junction_open_pickup_only=True)
    if spec.get("timing_bonus"):
        config["junction_timing_bonus"] = 5.0
    if spec.get("speed_focus"):
        config.update(junction_timing_bonus=8.0, junction_exit_timing_bonus=12.0)
    if spec.get("post_pickup_speed"):
        config["junction_post_pickup_bonus"] = 10.0
    if spec.get("stop_post_key_exploration_reward"):
        config["reward"]["post_key_exploration_scale"] = 0.0
    if spec.get("cold_actions"):
        config.update(initial_policy_temperature=.85, final_policy_temperature=.60)
    if spec.get("key_room_drills"):
        config["key_room_drills"] = str(ROOT / "key_room_maps")
        config["fusion_episode_mix"]["tier3"] -= .15
        config["fusion_episode_mix"]["keycard_room"] = .15
    if spec.get("doorless_keyroom"):
        config["key_room_passage_maps"] = str(ROOT / "key_room_passage_maps")
    if spec.get("dead_end_recovery"):
        config["dead_end_drills"] = str(ROOT / "dead_end_maps")
        config["fusion_episode_mix"]["tier3"] -= .25
        config["fusion_episode_mix"]["keycard_dead_end"] = .25
    if spec.get("post_key_focus"):
        config["junction_start_drills"] = str(ROOT / "junction_maps")
        config["fusion_episode_mix"] = {"tier3": .20, "keycard": .25, "keycard_junction": .40, "keycard_lock": .15}
        config["reward"].update(lock_opening_progress=6, lock_reverse_penalty=2)
        if spec.get("junction_choice_penalty"):
            config["junction_wrong_branch_penalty"] = 2.5
    if route_trial:
        config.update(junction_start_drills=str(ROOT / "junction_maps"), dead_end_drills=str(ROOT / "dead_end_maps"),
                      junction_open_pickup_only=True,
                      fusion_episode_mix={"tier3": .50, "keycard": .20, "keycard_junction": .15, "keycard_dead_end": .15})
        config["reward"].update(lock_opening_progress=6, lock_reverse_penalty=2, post_key_exploration_scale=0.0)
        if route_trial == "signed_progress":
            config["junction_return_step_cost"] = .02
        elif route_trial == "visible_lock":
            config["junction_visible_lock_progress"] = 22.0
    if coach is not None and spec.get("use_coach"):
        prekey, postkey = spec["coach_targets"]
        visible_coaching = spec.get("coach_visible", False)
        coach_prekey_weight = (.40 if visible_coaching else .65) if prekey else 0.0
        config.update(teacher_domain_weights=[[1, 1, 1 - coach_prekey_weight, 1, 0, 1, 1],
                                              [0, 0, coach_prekey_weight, 0, float(postkey), 0, 0]],
                      teacher_temperatures=[1.0, .65], teacher_postkey_evidence=[[False] * 7, [True] * 7],
                      kl_start=.8, kl_floor=.35, junction_visible_coaching=visible_coaching)
        teachers.append(str(coach))
        if spec.get("coach_intensive") and prekey and postkey:
            teachers = [str(coach)]
            config.update(teacher_domain_weights=[[0, 0, 1, 0, 1, 0, 0]], teacher_temperatures=[.70],
                          teacher_postkey_evidence=[[True] * 7], kl_start=2.0, kl_floor=1.0)
    if profile.get("batch_info"):
        config["batch_cpu_info"] = True
    if profile.get("batch_inference"):
        config.update(batch_rollout_inference=True, rollout_batch_wait_ms=.25)
    if profile.get("forkserver"):
        config["env_start_method"] = "forkserver"
    settings = output / "config.json"
    settings.write_text(json.dumps(config, indent=2) + "\n")
    resume = spec.get("resume")
    parent = ROOT / "resume/state.pt" if resume else original
    focused_parent = None
    focused = ROOT / "resume/focused_state.json"
    if spec.get("post_key_focus") and focused.is_file():
        resume = json.loads(focused.read_text())
        parent = focused.with_suffix(".pt")
        focused_parent = resume["source"]
    if resume and resume.get("bytes") is not None and parent.stat().st_size != resume["bytes"]:
        raise ValueError("Resumed checkpoint length differs from its recovery manifest")
    if resume and resume.get("sha256"):
        with parent.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != resume["sha256"]:
                raise ValueError("Resumed checkpoint digest differs from its manifest")
    if route_trial in ("coach_control", "coach_takeover", "visible_control", "visible_lock"):
        teachers = [str(parent)]
        config.update(teacher_domain_weights=[[0, 0, 1, 0, 0, 0, 0]], kl_start=1.5, kl_floor=.65)
        settings.write_text(json.dumps(config, indent=2) + "\n")
    environment = dict(os.environ, DOOM_CPU_LEARNER_THREADS=str(profile["learner_threads"]))
    seconds = spec["seconds"]
    imitation = None
    if spec.get("coach_demos") or route_trial == "coach_takeover":
        summary = output / "imitation.json"
        warm_start = output / ".imitation.pt"
        demo_maps = maps if route_trial == "coach_takeover" else ROOT / "training_maps"
        demo = [sys.executable, "-u", "-m", "train.keycard_imitation", "--teacher", str(coach),
                "--parent", str(parent), "--maps", str(demo_maps / "tier3_keycard"),
                "--output", str(warm_start), "--summary", str(summary), "--seed", str(spec["seed"])]
        timeout = 140
        if route_trial == "coach_takeover":
            demo += ["--recovery-imitation", "--route-takeover", "--recovery-maps", str(ROOT / "dead_end_maps"),
                     "--reflect-demonstrations", "--collection-seconds", "65", "--fit-seconds", "85"]
            timeout = 158
        else:
            seconds -= 145
        with tempfile.TemporaryDirectory(prefix="doom-imitation-") as scratch, (output / "imitation.log").open("wb") as log:
            try:
                subprocess.run(demo, cwd=scratch, check=True, env=environment, timeout=timeout,
                               stdout=log, stderr=subprocess.STDOUT)
                imitation = json.loads(summary.read_text())
                parent = warm_start
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                print(f"Demonstration warm-start did not finish for {output.name}; continuing PPO", flush=True)
    command = [sys.executable, "-u", "-m", "train.train_burst", "--run-id", spec["id"],
               "--config", str(settings), "--init-from", str(parent), "--out-dir", str(training),
               "--wall-budget-sec", str(seconds), "--early-stop-patience", "0",
               "--maps", str(maps), "--device", "cpu"]
    if profile["anchor"]:
        command += ["--teachers", ",".join(teachers)]
    else:
        for name in ("teacher_domain_weights", "teacher_temperatures", "teacher_postkey_evidence"):
            del config[name]
        settings.write_text(json.dumps(config, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="doom-learner-") as scratch, (output / "learner.log").open("wb") as log:
        subprocess.run(command, cwd=scratch, check=True, env=environment, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads((training / "train_summary.json").read_text())
    if focused_parent is not None:
        report["focused_parent"] = focused_parent
    if imitation is not None:
        report["demonstration_imitation"] = imitation
    return report


def train_coach(spec, output, expert):
    from doom_env import action_space, observation_space
    from models.v1_spatial_net import checkpoint_features
    from train.keycard_junction import PrivilegedJunctionPolicy

    folder = output / "coach"
    folder.mkdir(exist_ok=True)
    torch.manual_seed(spec["seed"] + 5311)
    model = PrivilegedJunctionPolicy(observation_space(), action_space(), **checkpoint_features(expert))
    generation = int(spec["id"].split("_g")[1])
    prior = ROOT / "coach_initial.pt"
    warm_start = generation >= 6 and spec["id"].startswith("s00_") and prior.is_file()
    if warm_start:
        weights = torch.load(prior, map_location="cpu", weights_only=True)
        first = weights["waypoint_policy.0.weight"]
        if first.shape[1] < model.hint_size:
            weights["waypoint_policy.0.weight"] = torch.nn.functional.pad(first, (0, model.hint_size - first.shape[1]))
        model.load_state_dict(weights)
    else:
        missing, unexpected = model.load_state_dict(expert, strict=False)
        if unexpected or not missing or any(not name.startswith("waypoint_policy.") for name in missing):
            raise ValueError("Coach and released keycard expert have different shared layers")
    initial = output / ".coach_initial.pt"
    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, initial)
    recipe = dict(spec, resume=None, seed=spec["seed"] + 5311, steps=245_000, seconds=390, privileged_teacher=True,
                  angle_shaping=generation >= 6, coach_warm_start=warm_start,
                  profile=dict(spec["profile"], workers=12, learner_threads=3, anchor=False, heads=False, drills=.30))
    report = train(recipe, folder, initial)
    wins, trials = report["recent_episode_wins"], report["recent_episodes"]
    outcomes = report["junction_outcomes"]
    routed = [outcomes[name] for name in ("normal", "branch")]
    routed_trials = sum(row["trials"] for row in routed)
    routed_wins = sum(row["exits"] for row in routed)
    normal = outcomes["normal"]
    prekey = normal["trials"] >= 16 and normal["pickups"] / normal["trials"] >= .75
    postkey = routed_trials >= 10 and routed_wins / routed_trials >= .35
    ready = prekey or postkey
    print(f"Coach picked up {normal['pickups']}/{normal['trials']} from normal spawn and cleared "
          f"{routed_wins}/{routed_trials} on full-route and pickup-start trials. "
          f"Using for pickup={prekey}, post-pickup={postkey}", flush=True)
    return (folder / "training/final_weights.pt" if ready else None), {
        "wins": wins, "trials": trials, "selected": ready, "by_start": outcomes, "warm_start": warm_start,
        "prekey": prekey, "postkey": postkey}


def fused_priority(row):
    return tuple(row.get(key, 0) for key in ("clears", "unlocks", "lock_approaches", "pickups"))


def score(spec, output, base, expert, train_report, *, fused_floor=None, evaluation_workers=8):
    training = output / "training"
    trained = torch.load(training / "final_weights.pt", map_location="cpu", weights_only=True)
    if (set(trained).symmetric_difference(expert) - {"key_phase_reset"}
            or any(not torch.isfinite(value).all() for value in trained.values())):
        raise ValueError("Invalid specialist checkpoint")
    if train_report["steps"] <= 0 and not train_report.get("demonstration_imitation"):
        raise ValueError("No training steps completed in this segment")
    candidate = output / "candidate.pt"
    combined = {name: value for name, value in base.items() if not name.startswith(EXPERT)}
    combined.update({EXPERT + name: value.cpu() for name, value in trained.items()})
    calibrated = spec.get("initial_calibration")
    if calibrated:
        combined.update(_policy_temperature=torch.tensor(.4, dtype=torch.float64),
                        _route_temperature=torch.tensor(.55, dtype=torch.float64))
    torch.save({name: value.cpu() for name, value in combined.items()}, candidate)
    with (training / "state.pt").open("rb") as stream:
        state_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"job": spec["id"], "profile": spec["profile"], "resumed": bool(spec.get("resume")),
              "training_seed": spec["seed"],
              "steps": train_report["steps"], "global_step": train_report["global_step"], "fps": train_report["fps"],
              "state_sha256": state_hash,
              "retains_visit_memory": "key_phase_reset" not in trained,
              "training_options": [name for name in ("hint_auxiliary", "success_imitation", "reverse_penalty",
                                                       "angle_shaping", "key_room_drills", "wrong_branch_drills",
                                                       "timing_bonus", "use_coach", "coach_intensive", "coach_visible", "coach_demos",
                                                       "memory_sequence", "post_key_focus", "junction_choice_penalty",
                                                       "cold_actions", "normal_spawn_recipe", "retained_waypoint_recipe",
                                                       "doorless_keyroom", "speed_focus", "observable_hint",
                                                       "post_pickup_speed", "longer_credit", "fresh_training_maps",
                                                       "dead_end_recovery", "stop_post_key_exploration_reward")
                                   if spec.get(name)],
              "sandbox_vcpus": len(os.sched_getaffinity(0))}
    if calibrated:
        result["deployment_temperature"] = {"action": .4, "router": .55}
    if "demonstration_imitation" in train_report:
        result["demonstration_imitation"] = train_report["demonstration_imitation"]
    if "focused_parent" in train_report:
        result["focused_parent"] = train_report["focused_parent"]
    if spec.get("memory_sequence"):
        result["memory_sequence"] = spec["memory_sequence"]
    if spec.get("return_route_trial"):
        if spec["return_route_trial"] == "coach_takeover" and "demonstration_imitation" not in train_report:
            result["return_route_takeover_failed"] = True
        else:
            result["return_route_trial"] = spec["return_route_trial"]
    if not spec.get("smoke"):
        stages = (("fused", candidate, ROOT / "released", None if calibrated else 1.0),
                  ("specialist", training / "final_weights.pt", ROOT, .5))
        for name, checkpoint, release, temperature in stages:
            if (name == "specialist" and fused_floor is not None and not spec.get("post_key_focus")
                    and fused_priority(result["fused"]) < fused_floor):
                break
            score = evaluate(checkpoint, release, output / f"{name}_development.json", 982100, 5, evaluation_workers,
                             temperature=temperature)
            result[name] = score
            if score["clears"] == score["trials"] == 50 and seconds_remaining() > 95:
                result[f"{name}_fresh"] = evaluate(checkpoint, release, output / f"{name}_fresh.json", 996100, 5, evaluation_workers,
                                                   temperature=temperature)
                if result[f"{name}_fresh"]["clears"] == 50:
                    result[f"{name}_controls"] = evaluate(checkpoint, release, output / f"{name}_controls.json",
                                                          997100, 5, evaluation_workers, temperature=temperature, open_only=False)
        if spec.get("post_key_focus") and seconds_remaining() > 60:
            for name, checkpoint, release, temperature in stages:
                try:
                    dataset = f"{name}_junction_start"
                    result[dataset] = evaluate(checkpoint, release, output / f"{dataset}.json", 1003000, 3, evaluation_workers,
                                               temperature=temperature, junction_start=True)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    print(f"{name} junction-start diagnostic failed; retaining its normal-spawn scores", flush=True)
    return result


def temperature_screen(output, result, settings):
    candidate = output / "candidate.pt"
    base = torch.load(candidate, map_location="cpu", weights_only=True)
    best = result["fused"]
    current = result.get("deployment_temperature", {})
    selected = None
    for action_temp, route_temp in settings:
        if (action_temp, route_temp) == (current.get("action"), current.get("router")):
            continue
        if seconds_remaining() < 45:
            break
        checkpoint = output / ".temperature.pt"
        weights = dict(base, _policy_temperature=torch.tensor(action_temp, dtype=torch.float64),
                       _route_temperature=torch.tensor(route_temp, dtype=torch.float64))
        torch.save(weights, checkpoint)
        audit = output / f"temperature_{action_temp}_{route_temp}.json"
        try:
            measured = evaluate(checkpoint, ROOT / "released", audit, 982100, 5, 8)
        except subprocess.TimeoutExpired:
            break
        if (measured["clears"], measured["unlocks"]) > (best["clears"], best["unlocks"]):
            best = measured
            selected = (action_temp, route_temp)
            shutil.copy2(checkpoint, candidate)
            shutil.copy2(audit, output / "fused_development.json")
    if selected is None:
        return
    result["fused_before_temperature_screen"] = result["fused"]
    result["fused"] = best
    result["deployment_temperature"] = dict(action=selected[0], router=selected[1])
    if best["clears"] == best["trials"] == 50 and seconds_remaining() > 95:
        result["fused_fresh"] = evaluate(candidate, ROOT / "released", output / "fused_fresh.json", 996100, 5, 8)
        if result["fused_fresh"]["clears"] == 50:
            result["fused_controls"] = evaluate(candidate, ROOT / "released", output / "fused_controls.json",
                                                 997100, 5, 8, open_only=False)


def merge_replicas(output, scored, completed, base, expert, priority):
    from train.swa_merge import merge

    reference, leading = max(scored, key=priority)
    siblings = [(folder, row) for folder, row in scored
                if row["retains_visit_memory"] == leading["retains_visit_memory"]]
    if len(siblings) < 2:
        return None
    if len(siblings) > 4:
        siblings = sorted(siblings, key=priority, reverse=True)[:4]
    recipe, _, report = next(item for item in completed if item[1] == reference)
    pooled = output / ".averaged"
    training = pooled / "training"
    training.mkdir(parents=True)
    weights = merge([folder / "training/final_weights.pt" for folder, _ in siblings])
    state = torch.load(reference / "training/state.pt", map_location="cpu", weights_only=True)
    state.update(model=weights, optimizer=None, best_model=None, best_optimizer=None,
                 best_eval_step=None, best_eval_score=None, best_eval_protocol=None)
    torch.save(weights, training / "final_weights.pt")
    torch.save(state, training / "state.pt")
    result = score(recipe, pooled, base, expert, report)
    result["averaged_replicas"] = len(siblings)
    return pooled, result


def score_demonstration_weights(output, recipe, folder, report, base, expert):
    source = folder / ".imitation.pt"
    if "demonstration_imitation" not in report or not source.is_file():
        return None
    state = torch.load(source, map_location="cpu", weights_only=True)
    snapshot = output / ".demonstration-only"
    training = snapshot / "training"
    training.mkdir(parents=True)
    shutil.copy2(source, training / "state.pt")
    torch.save(state["model"], training / "final_weights.pt")
    results = dict(report, steps=0, global_step=state["global_step"], fps=0.0)
    result = score(recipe, snapshot, base, expert, results)
    result["demonstration_only"] = True
    return snapshot, result


def score_inferred_student(output, folder, report):
    results = output / "inferred_waypoint"
    results.mkdir()
    checkpoint = results / "weights.pt"
    shutil.copy2(folder / "training/final_weights.pt", checkpoint)
    result = evaluate(checkpoint, ROOT, results / "development.json", 982100, 5, 8,
                      temperature=.5, inferred_student=True)
    if result["clears"] >= 8:
        result["fresh_diagnostic"] = evaluate(checkpoint, ROOT, results / "diagnostic.json", 998100, 5, 8,
                                              temperature=.5, inferred_student=True)
    return {"steps": report["steps"], "score": result}


def polish_router(output, result, seed):
    candidate = output / "candidate.pt"
    revised = output / ".polished-router.pt"
    report = output / "router_training.json"
    command = [sys.executable, "-u", "-m", "train.keycard_gate", "--checkpoint", str(candidate),
               "--maps", str(ROOT / "training_maps"), "--pickup", str(ROOT / "pickup_maps"),
               "--output", str(revised), "--summary", str(report), "--seed", str(seed)]
    with tempfile.TemporaryDirectory(prefix="doom-router-") as scratch, (output / "router.log").open("wb") as log:
        try:
            subprocess.run(command, cwd=scratch, check=True, timeout=110, stdout=log, stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print("Router polish did not finish; keeping the evaluated specialist", flush=True)
            return 0
    steps = json.loads(report.read_text())["steps"]
    audit = output / "router_development.json"
    try:
        measured = evaluate(revised, ROOT / "released", audit, 982100, 5, 8)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print("Router evaluation failed; keeping the previously evaluated candidate", flush=True)
        return steps
    old = result["fused"]
    accepted = (measured["clears"], measured["unlocks"]) > (old["clears"], old["unlocks"])
    result["router_polish"] = {"score": measured, "before": old, "accepted": accepted, "steps": steps}
    if accepted:
        shutil.copy2(revised, candidate)
        shutil.copy2(audit, output / "fused_development.json")
        result["fused"] = measured
        if measured["clears"] == 50:
            result["fused_fresh"] = evaluate(candidate, ROOT / "released", output / "fused_fresh.json", 996100, 5, 8)
            if result["fused_fresh"]["clears"] == 50:
                result["fused_controls"] = evaluate(candidate, ROOT / "released", output / "fused_controls.json",
                                                     997100, 5, 8, open_only=False)
    return steps


def main(spec):
    job_start = time.monotonic()
    job_cpu_start = cpu_usage()
    output = Path(os.environ["DOOM_OUTPUT"])
    torch.set_num_threads(1)
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    expert = {key.removeprefix(EXPERT): tensor for key, tensor in base.items() if key.startswith(EXPERT)}
    original = output / ".parent.pt"
    torch.save(expert, original)
    # Each learner has its own rollout processes and ViZDoom runtime directory.
    slot = int(spec["id"][1:3])
    generation = int(spec["id"].split("_g")[1])
    coach, coach_summary = None, None
    extra_steps = 0
    refresh_coach = generation < 29 or (slot == 0 and generation % 4 == 0)
    if generation >= 3 and slot % 10 == 0 and refresh_coach and not spec.get("smoke"):
        try:
            coach, coach_summary = train_coach(spec, output, expert)
        except subprocess.CalledProcessError:
            print("Coach training failed; continuing with the existing teacher", flush=True)
            coach_summary = {"selected": False, "failed": True}
        if coach_summary and "trials" in coach_summary:
            extra_steps = json.loads((output / "coach/training/train_summary.json").read_text())["steps"]
    elif generation >= 9 and (slot % 5 in (1, 2) or slot % 10 == 0 or slot % 8 == 2):
        manifest = ROOT / "coach_manifest.json"
        staged = ROOT / "coach_initial.pt"
        if manifest.is_file() and staged.is_file():
            metrics = json.loads(manifest.read_text())
            with staged.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != metrics["sha256"]:
                    raise ValueError("Bundled coach checkpoint digest differs from its qualification report")
            coach = staged
            coach_summary = {"selected": True, "prekey": True, "postkey": True, "bundled": metrics["job"]}
    if generation >= 7 and slot % 4 in (2, 3) and coach_summary is None:
        spec = dict(spec, steps=285_000)
    density = (4, 4, 4) if generation >= 4 else (3, 4, 5) if generation == 3 else (1, 2, 3)
    replicas = density[slot // 5 % 3] if spec.get("resume") else 1
    cpu_density = ROOT / "cpu_density.json"
    if generation >= 8 and replicas == 4 and cpu_density.is_file() and not spec.get("smoke"):
        replicas = json.loads(cpu_density.read_text()).get(str(slot), 4)
        if type(replicas) is not int or not 4 <= replicas <= 6:
            raise ValueError("Keycard CPU density must be four, five, or six learners")
    route_arms = ()
    if generation >= 33 and replicas == 6:
        if slot % 5 == 1 and coach_summary and coach_summary.get("bundled"):
            route_arms = ("coach_control", "coach_takeover")
        elif slot % 5 in (2, 3):
            route_arms = ("visible_control", "visible_lock")
    jobs = []
    for index in range(replicas):
        profile = dict(spec["profile"])
        if replicas > 1:
            if generation >= 8:
                workers = 7 if index < 4 else 5
            else:
                workers = {2: 8, 3: 6, 4: 6, 5: 5}[replicas]
                if generation >= 6:
                    workers += slot % 3
                elif generation >= 4 and slot % 3 == 0:
                    workers += 1
            threads = 1 if replicas == 5 and generation < 8 else 2
            if generation in (8, 9) and slot % 4 == 0:
                threads = 3
            profile.update(workers=workers, learner_threads=threads)
        if coach is not None:
            profile["anchor"] = True
        if generation >= 4:
            profile.update(batch_info=index == 1, batch_inference=index == 2)
        if generation >= 7:
            profile["forkserver"] = slot % 2 == 0 or replicas >= 5
        if generation >= 5 and index in (0, 3):
            profile["drills"] = .20 if index == 0 else .45
        recipe = dict(spec, profile=profile, seed=spec["seed"] + 12101 * index,
                      hint_auxiliary=generation >= 4 and index % 2 == 0,
                      success_imitation=generation >= 5 and index % 2 == 1,
                      reverse_penalty=generation >= 5 and index in (0, 3),
                      angle_shaping=generation >= 6 and index >= 2,
                      key_room_drills=generation >= 6 and index == 1,
                      retain_visit_memory=generation >= 7 and index in (2, 3),
                      wrong_branch_drills=generation >= 8 and index in (0, 3),
                      timing_bonus=generation >= 9 and index in (1, 3),
                      memory_sequence=(32 if slot % 2 else 64) if generation >= 15 and index == 2 else None,
                      post_key_focus=generation >= 17 and slot % 2 == 0 and index == 2,
                      junction_choice_penalty=generation >= 20 and slot % 4 == 2 and index == 2,
                      cold_actions=bool(spec.get("cold_actions")) and index == 0,
                      initial_calibration=generation >= 29 and slot % 2 == 1 and index in (1, 3),
                      inferred_student=generation == 16 and slot % 4 == 2 and index == 2,
                      new_rollout_stream=generation >= 8 and index != 0)
        if generation >= 23 and index == 3 and slot % 2 == 1:
            rate = (.000075, .00011, .00015)[slot % 3]
            profile.update(drills=.20, lr=rate, anchor=slot % 4 == 1)
            recipe.update(normal_spawn_recipe=True, hint_auxiliary=True, success_imitation=False,
                          angle_shaping=False, retain_visit_memory=False, timing_bonus=False)
            if generation >= 25 and slot % 4 == 1:
                profile.update(drills=.50, lr=.000107, anchor=True)
                recipe.update(normal_spawn_recipe=False, retained_waypoint_recipe=True, reverse_penalty=False,
                              angle_shaping=True, retain_visit_memory=True, wrong_branch_drills=False,
                              memory_sequence=32)
        if coach_summary is not None and generation >= 4 and not coach_summary.get("bundled"):
            recipe.update(steps=160_000, seconds=570)
        if coach is not None:
            recipe["coach_targets"] = (coach_summary["prekey"], coach_summary["postkey"])
            recipe["use_coach"] = (not recipe["post_key_focus"]
                                   and (generation < 20 or not coach_summary.get("bundled") or index == 1))
            recipe["coach_intensive"] = generation == 9 and index % 2 == 0
            recipe["coach_visible"] = generation >= 10 and index != 3
            recipe["coach_demos"] = (12 <= generation < 19 and bool(coach_summary.get("bundled"))
                                     and slot % 2 == 1 and index == 0)
        if generation >= 24 and slot % 4 == 0 and index == 3:
            control, _ = jobs[0]
            recipe = dict(control, longer_credit=True)
        elif generation >= 25 and slot % 4 == 3 and index == 3:
            control, _ = jobs[0]
            treatment = "stop_post_key_exploration_reward" if slot % 8 == 3 else "observable_hint"
            recipe = dict(control, **{treatment: True})
        elif generation >= 23 and slot % 4 == 2 and index == 3:
            control, _ = jobs[0]
            treatment = "stop_post_key_exploration_reward" if slot % 8 == 2 else "post_pickup_speed"
            recipe = dict(control, **{treatment: True})
        elif generation >= 29 and slot % 4 == 1 and index == 3:
            control, _ = jobs[0]
            recipe = dict(control, fresh_training_maps=True)
        if route_arms:
            if index == 4:
                profile["anchor"] = True
                seconds = spec["seconds"] - 160 if route_arms[0] == "coach_control" else spec["seconds"]
                recipe.update(memory_sequence=64, retain_visit_memory=True, hint_auxiliary=True,
                              success_imitation=False, fresh_training_maps=True, use_coach=False,
                              seconds=seconds, return_route_trial=route_arms[0])
            elif index == 5:
                control, _ = jobs[-1]
                recipe = dict(control, return_route_trial=route_arms[1])
        folder = output if index == 0 else output / f".learner-{index}"
        jobs.append((recipe, folder))
    before = cpu_usage()
    start = time.monotonic()
    completed = []
    with ThreadPoolExecutor(replicas) as pool:
        futures = [pool.submit(train, recipe, folder, original,
                               coach if recipe.get("use_coach") or recipe.get("return_route_trial") == "coach_takeover" else None)
                   for recipe, folder in jobs]
        for (recipe, folder), future in zip(jobs, futures, strict=True):
            try:
                completed.append((recipe, folder, future.result()))
            except subprocess.CalledProcessError:
                print(f"Learner {folder.name} failed after launch", flush=True)
                shutil.copy2(folder / "learner.log", output / f"{folder.name.strip('.')}-failed.log")
    if not completed:
        raise RuntimeError("All learners failed")
    active = time.monotonic() - start
    after = cpu_usage()
    scored = []
    candidates = [(recipe, folder, report) for recipe, folder, report in completed if not recipe.get("inferred_student")]
    parallel_evaluations = 2 if replicas >= 5 else 1
    evaluation_workers = 5 if parallel_evaluations == 2 else 8
    with ThreadPoolExecutor(parallel_evaluations) as pool:
        for offset in range(0, len(candidates), parallel_evaluations):
            floor = max((fused_priority(row.get("fused", {})) for _, row in scored), default=None)
            pending = []
            for recipe, folder, report in candidates[offset:offset + parallel_evaluations]:
                task = pool.submit(score, recipe, folder, base, expert, report,
                                   fused_floor=floor, evaluation_workers=evaluation_workers)
                pending.append((folder, task))
            expired = False
            for folder, task in pending:
                try:
                    scored.append((folder, task.result()))
                except subprocess.TimeoutExpired:
                    expired = True
            if expired:
                print("Evaluation reached the sandbox deadline; retaining completed evaluations", flush=True)
                break
    if not scored:
        raise RuntimeError("No standard learner completed this segment")
    route_pair = {row["return_route_trial"]: (folder, row["fused"]) for folder, row in scored
                  if "return_route_trial" in row and "fused" in row}
    route_pair_fresh = {}
    if len(route_pair) == 2:
        destination = output / "return_route_pair"
        destination.mkdir()
        for name, (folder, _) in route_pair.items():
            shutil.copy2(folder / "fused_development.json", destination / f"{name}.json")
            if name in ("coach_takeover", "visible_lock"):
                shutil.copy2(folder / "candidate.pt", destination / f"{name}.pt")
        if seconds_remaining() > 130:
            seed = 1_080_000 + 4_000 * generation + 100 * slot
            with ThreadPoolExecutor(2) as pool:
                panels = {name: pool.submit(evaluate, folder / "candidate.pt", ROOT / "released",
                                            destination / f"{name}_fresh.json", seed, 5, evaluation_workers,
                                            temperature=1.0)
                          for name, (folder, _) in route_pair.items()}
                try:
                    route_pair_fresh = {name: panel.result() for name, panel in panels.items()}
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    print("Fresh return-route comparison did not finish; retaining the development scores", flush=True)
    control_replay = output / "fused_development.json"
    paired_recipes = {"speed_focus", "observable_hint", "post_pickup_speed", "longer_credit",
                      "fresh_training_maps", "dead_end_recovery", "stop_post_key_exploration_reward"}
    for folder, row in scored:
        treatments = paired_recipes.intersection(row["training_options"])
        treatment_replay = folder / "fused_development.json"
        if folder != output and treatments and control_replay.is_file() and treatment_replay.is_file():
            replays = output / "matched_replays"
            replays.mkdir(exist_ok=True)
            shutil.copy2(control_replay, replays / "control.json")
            for name in treatments:
                shutil.copy2(treatment_replay, replays / f"{name}.json")
    for folder, row in scored:
        if "post_key_focus" in row["training_options"]:
            destination = output / "focused"
            destination.mkdir()
            state = folder / "training/state.pt"
            os.link(state, destination / "state.pt")
            manifest = dict(bytes=state.stat().st_size, sha256=row["state_sha256"], source=row["job"])
            (destination / "manifest.json").write_text(json.dumps(manifest) + "\n")
    def priority(item):
        row = item[1]
        fused, specialist = row.get("fused", {}), row.get("specialist", {})
        return (row.get("fused_fresh", {}).get("clears", 0), *fused_priority(fused),
                specialist.get("clears", 0), specialist.get("unlocks", 0))

    trained_steps = sum(report["steps"] for _, _, report in completed)
    if generation >= 6 and slot % 3 == 1 and seconds_remaining() > 80:
        try:
            averaged = merge_replicas(output, scored, completed, base, expert, priority)
            if averaged is not None:
                scored.append(averaged)
        except subprocess.TimeoutExpired:
            print("Checkpoint averaging evaluation reached the deadline", flush=True)
    for recipe, folder, report in completed:
        if seconds_remaining() < 80:
            break
        try:
            warm = score_demonstration_weights(output, recipe, folder, report, base, expert)
            if warm is not None:
                scored.append(warm)
        except subprocess.TimeoutExpired:
            break
    chosen, result = max(scored, key=priority)
    if chosen != output:
        if (output / "training").exists():
            (output / "training").rename(output / ".primary-training")
        (chosen / "training").rename(output / "training")
        for path in chosen.iterdir():
            if path.is_file():
                shutil.copy2(path, output / path.name)
    gate_steps = 0
    clears = result.get("fused", {}).get("clears", 0)
    if spec.get("router_polish") and not spec.get("smoke") and clears < 50 and seconds_remaining() > 165:
        gate_steps = polish_router(output, result, spec["seed"])
        clears = result["fused"]["clears"]
    if not spec.get("smoke") and generation >= 5 and slot % 3 == 0 and clears < 50:
        temperature_screen(output, result, ((.4, .55), (.7, .7), (0.0, 1.0)))
    elif generation >= 20 and 4 <= clears < 50:
        temperature_screen(output, result, ((.4, .55),))
    try:
        if generation >= 4 and slot % 5 == 0 and "fused_controls" not in result and seconds_remaining() > 55:
            result["paired_controls"] = evaluate(output / "candidate.pt", ROOT / "released",
                                                  output / "paired_controls.json", 982100, 3, 8,
                                                  open_only=False)
        clears = result.get("fused", {}).get("clears", 0)
        if generation >= 6 and 8 <= clears < 50 and seconds_remaining() > 50:
            result["fused_diagnostic"] = evaluate(output / "candidate.pt", ROOT / "released",
                                                  output / "fused_diagnostic.json", 998100, 5, 8)
        if result.get("fused_diagnostic", {}).get("clears", 0) >= 11 and seconds_remaining() > 55:
            result["fused_second_diagnostic"] = evaluate(output / "candidate.pt", ROOT / "released",
                                                         output / "extra_unseen.json", 1007000, 5, 8)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print("Optional evaluation did not complete; retaining the completed scores", flush=True)
    if generation == 9 and slot == 1 and coach_summary and coach_summary.get("bundled") and seconds_remaining() > 50:
        try:
            result["coach_diagnostic"] = evaluate(coach, ROOT, output / "coach_diagnostic.json",
                                                   999100, 5, 8, privileged_coach=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print("Coach diagnostic failed; retaining completed student evaluation", flush=True)
    for recipe, folder, report in completed:
        if recipe.get("inferred_student") and seconds_remaining() > 50:
            try:
                result["inferred_waypoint"] = score_inferred_student(output, folder, report)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                print("Inferred-waypoint diagnostic failed; retaining completed standard student evaluation", flush=True)
    result.update(seconds=active, replicas=replicas, successful_learners=len(completed),
                  aggregate_steps=trained_steps + gate_steps, aggregate_fps=trained_steps / active,
                  cgroup_cpu_seconds=after - before if before is not None and after is not None else None,
                  coach_steps=extra_steps, coach=coach_summary,
                  scores=[dict(row) for _, row in scored])
    if len(route_pair) == 2:
        result["return_route_pair"] = {name: summary for name, (_, summary) in route_pair.items()}
    if route_pair_fresh:
        result["return_route_pair_fresh"] = route_pair_fresh
    job_cpu_end = cpu_usage()
    if job_cpu_start is not None and job_cpu_end is not None:
        result.update(job_seconds=time.monotonic() - job_start, job_cpu_seconds=job_cpu_end - job_cpu_start)
    (output / "segment.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
