"""Train one CPU keycard variant and score both exports on unseen micro-drills."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doom_env import action_space, make_env, observation_space
from eval.eval_suite import run_episode
from maps.gen_wads import textmap, write_wad
from maps.micro_drills import lock_drill
from submission.agent import DoomAgent
from train.universal_reward import UniversalReward


def gate(checkpoint, output, temperature=1.0):
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    agent.load_checkpoint(checkpoint)
    agent.temperature = temperature
    rows = []
    with tempfile.TemporaryDirectory(prefix="doom-lock-gate-") as directory:
        for stage, first in (("micro_lock", 39000), ("branch", 40000)):
            for seed in range(first, first + 20):
                wad = Path(directory) / f"seed_{seed}.wad"
                write_wad(wad, lock_drill(seed) if stage == "micro_lock" else textmap(2, seed, reverse_stage=stage))
                row, _, _ = run_episode(
                    agent, wad, "MAP01", "tier3_keycard", 150000 + seed,
                    80 if stage == "micro_lock" else 1120, reverse_stage=stage,
                )
                rows.append(dict(row, stage=stage, map_seed=seed, wad_sha256=hashlib.sha256(wad.read_bytes()).hexdigest()))
    lock = [row for row in rows if row["stage"] == "micro_lock"]
    branch = [row for row in rows if row["stage"] == "branch"]
    pickups = sum(row["keys_picked"] > 0 for row in branch)
    branch_unlocks = sum(row["keys_picked"] > 0 and row["locked_opened"] > 0 for row in branch)
    unlocks = sum(row["locked_opened"] > 0 for row in lock)
    result = dict(go=unlocks * 10 >= len(lock) * 9 and pickups > 0 and branch_unlocks * 2 >= pickups,
                  temperature=temperature,
                  stage_a_unlocks=unlocks, stage_a_episodes=len(lock), stage_b_pickups=pickups,
                  stage_b_unlocks_after_pickup=branch_unlocks, stage_b_episodes=len(branch))
    output.write_text(json.dumps(dict(result, episodes=rows), indent=2, allow_nan=False) + "\n")
    return result


def audit(checkpoint, output):
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    agent.load_checkpoint(checkpoint)
    cases = {}
    with tempfile.TemporaryDirectory(prefix="doom-use-audit-") as directory:
        wad = Path(directory) / "micro.wad"
        for mode in ("pulse", "repeat", "policy"):
            rows = []
            for seed in range(41000, 41020):
                write_wad(wad, lock_drill(seed))
                with UniversalReward(make_env(wad, episode_ticks=80, render_buffers=False), reverse_stage="micro_lock") as env:
                    torch.manual_seed(seed)
                    obs, info = env.reset(seed=seed)
                    agent.reset()
                    start = env.previous.copy()
                    held = int(obs["vitals"][8:14].sum())
                    lock_hit = int(obs["rays"]["hit_type"][0])
                    probabilities = []
                    for step in range(15):
                        if mode == "policy":
                            logits = agent.policy_logits(obs)
                            probabilities.append(float(logits[7].sigmoid()))
                            action = torch.bernoulli(logits.sigmoid()).to(torch.int8).numpy()
                            if agent.history is not None:
                                agent.history.action = action.copy()
                        else:
                            action = np.zeros(9, np.int8)
                            action[0], action[7] = 1, step == 2 if mode == "pulse" else step % 2 == 0
                        obs, _, terminated, truncated, info = env.step(action)
                        if terminated or truncated:
                            break
                    rows.append(dict(seed=seed, start_distance=round(-start["x"], 2),
                                     start_angle=round((start["angle"] + 180) % 360 - 180, 2), held=held,
                                     center_ray_type=lock_hit, use_probabilities=probabilities,
                                     unlocked=bool(info["locked_opened"]), exit=info["exit_reached"]))
            cases[mode] = rows
    output.write_text(json.dumps(cases, indent=2) + "\n")
    return {mode: sum(row["unlocked"] for row in rows) for mode, rows in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seconds", type=int, default=1900)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--evaluation-temperature", type=float)
    args = parser.parse_args()
    output = Path(os.environ.get("DOOM_OUTPUT", ROOT / "artifacts"))
    output.mkdir(exist_ok=True)
    if args.audit_only:
        print(audit(ROOT / "runtime/best_weights.pt", output / "use_audit.json"))
        return
    if args.evaluation_temperature is not None:
        results = {name: gate(ROOT / f"runtime/{name}_weights.pt", output / f"{name}_gate.json",
                              args.evaluation_temperature) for name in ("best", "final")}
        (output / "gate.json").write_text(json.dumps(results, indent=2) + "\n")
        print(results, flush=True)
        return
    with tarfile.open(ROOT / "runtime/train_maps.tar.gz") as archive:
        archive.extractall(ROOT, filter="data")
    folder = output / "training"
    subprocess.run([sys.executable, "train/train_burst.py", "--run-id", args.run_id, "--config", str(args.config),
                    "--init-from", "runtime/state.pt", "--resume-best", "--out-dir", str(folder),
                    "--wall-budget-sec", str(args.seconds), "--early-stop-patience", "0"], check=True)
    results = {name: gate(folder / f"{name}_weights.pt", output / f"{name}_gate.json") for name in ("best", "final")}
    (output / "gate.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    main()
