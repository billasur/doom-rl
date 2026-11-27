"""Fixed-seed temperature comparison with per-episode milestone logs."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doom_env import action_space, observation_space
from eval.eval_suite import run_episode, summarize
from maps.gen_wads import TIERS
from maps.pool import FREEDOOM_EVAL, freedoom_wad, obsidian_maps
from submission.agent import DoomAgent

TEMPERATURES = (0.0, 0.2, 0.35, 0.5)
_AGENT = None
_CHECKPOINTS = {}
_ACTIVE = None


def initialize(checkpoints):
    global _CHECKPOINTS
    _CHECKPOINTS = checkpoints
    # ViZDoom writes a relative configuration file.
    os.chdir(tempfile.mkdtemp(prefix=f"doom-wave1-{os.getpid()}-"))


def evaluate(job):
    global _AGENT, _ACTIVE
    label, temperature, repeat, suite, path, map_name, tier = job
    if _AGENT is None:
        _AGENT = DoomAgent(observation_space(), action_space(), "cpu")
    if _ACTIVE != label:
        _AGENT.load_checkpoint(_CHECKPOINTS[label])
        _ACTIVE = label
    _AGENT.temperature = temperature
    seed = (int.from_bytes(hashlib.sha256(f"{tier}/{path.name}/{map_name}".encode()).digest()[:4], "big")
            + repeat * 104729) % 2**32
    row, _, _ = run_episode(_AGENT, path, map_name, tier, seed, 2100)
    return dict(row, checkpoint=label, temperature=temperature, suite=suite, repeat=repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperatures", nargs="+", type=float, default=TEMPERATURES)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--full-frozen", action="store_true")
    args = parser.parse_args()
    output = Path(os.environ.get("DOOM_OUTPUT", ROOT / "artifacts"))
    output.mkdir(exist_ok=True)
    checkpoints = {"best": ROOT / "runtime/best_weights.pt", "final": output / "final_weights.pt"}
    payload = torch.load(ROOT / "runtime/state.pt", map_location="cpu", weights_only=True)
    torch.save({key: value.cpu() for key, value in payload["model"].items()}, checkpoints["final"])
    procedural = [(path, "MAP01", tier) for tier in TIERS for path in sorted((ROOT / "maps/eval" / tier).glob("*.wad"))]
    obsidian = [(path, name, "obsidian") for path, name in obsidian_maps(ROOT / "runtime/obsidian/eval", "eval")]
    if len(procedural) != 12:
        raise ValueError("Expected 12 procedural holdouts")
    suite_maps = [("regression", path, name, tier) for path, name, tier in procedural]
    suite_maps += [("regression", freedoom_wad(), name, "freedoom2") for name in FREEDOOM_EVAL[:2]]
    suite_maps += [("unseen", path, name, tier) for path, name, tier in obsidian]
    suite_maps += [("unseen", freedoom_wad(), name, "freedoom2")
                   for name in (FREEDOOM_EVAL if args.full_frozen else FREEDOOM_EVAL[2:])]
    jobs = [(label, temperature, repeat, *game) for label in checkpoints for temperature in args.temperatures
            for repeat in range(args.repeats) for game in suite_maps]
    groups = {}
    with (output / "episodes.jsonl").open("w", buffering=1) as stream, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn"), initializer=initialize, initargs=(checkpoints,),
    ) as pool:
        for row in pool.map(evaluate, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            groups.setdefault((row["checkpoint"], row["temperature"], row["suite"]), []).append(row)
    metrics = []
    for (label, temp, suite), rows in groups.items():
        steps = sum(row["steps"] for row in rows)
        metrics.append(dict(checkpoint=label, temperature=temp, suite=suite, **summarize(rows),
                            exits=sum(row["exit"] for row in rows), keys=sum(row["keys_picked"] for row in rows),
                            unlocks=sum(row["locked_opened"] for row in rows),
                            spawn_pct=round(100 * sum(row["spawn_decisions"] for row in rows) / steps, 3),
                            wall_follow_pct=round(100 * sum(row["wall_follow_decisions"] for row in rows) / steps, 3)))
    (output / "report.json").write_text(json.dumps(dict(run_id=args.run_id, final_global_step=payload["global_step"],
                                                       metrics=metrics), indent=2) + "\n")


if __name__ == "__main__":
    main()
