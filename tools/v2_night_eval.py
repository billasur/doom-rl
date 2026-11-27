"""Evaluate one v2 snapshot on the frozen overnight suites."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import vizdoom

from wave1_eval import ROOT, evaluate, initialize
from eval.eval_suite import summarize
from maps.gen_wads import TIERS
from maps.pool import V2_FREEDOOM_EVAL, freedoom_wad, obsidian_maps

TEMPERATURES = (0.35, 0.6, 0.8)
SCENARIOS = ("my_way_home", "defend_the_center", "deadly_corridor", "health_gathering")
TICKS = 2100


def proxy(row):
    sectors = {row["spawn_sector"]}
    sectors.update(event["sector"] for event in row["events"] if event["event"] == "sector_transition")
    # Early death means dying in the first quarter of the 2,100-tic episode.
    death = (20 if row["steps"] * 4 <= TICKS / 4 else 5) if row["dead"] else 0
    return round(100 * row["exit"] + 15 * row["keys_picked"] + 15 * row["locked_opened"]
                 + 5 * row["doors_opened"] + 2 * len(sectors - {None}) + 3 * row["kills"]
                 - 0.05 * row["damage_taken"] - death, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("step", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--first-repeat", type=int, default=0)
    parser.add_argument("--temperatures", type=float, nargs="+", default=TEMPERATURES)
    parser.add_argument("--extra-checkpoint", action="store_true")
    parser.add_argument("--parent-checkpoint", action="store_true")
    args = parser.parse_args()
    output = Path(os.environ["DOOM_OUTPUT"])
    workspace = Path(os.environ.get("DOOM_EVAL_ROOT", ROOT))
    checkpoints = {"snapshot": workspace / "runtime/weights.pt"}
    if args.extra_checkpoint:
        checkpoints["best"] = workspace / "runtime/best_weights.pt"
    if args.parent_checkpoint:
        checkpoints["parent"] = workspace / "runtime/parent_weights.pt"
    real = [(freedoom_wad(), name, "freedoom2") for name in V2_FREEDOOM_EVAL if name != "MAP06"]
    real += [(Path(vizdoom.scenarios_path) / f"{name}.wad", "MAP01", name) for name in SCENARIOS]
    real += [(workspace / "maps/two_rooms.wad", "MAP01", "two_rooms")]
    procedural = [(wad, "MAP01", tier) for tier in TIERS
                  for wad in sorted((workspace / "maps/eval" / tier).glob("*.wad"))]
    assert len(procedural) == 12
    generated = procedural + [(wad, name, "obsidian") for wad, name in
                              obsidian_maps(workspace / "runtime/obsidian/eval", "eval")]
    jobs = [(label, temperature, repeat, suite, *game)
            for label in checkpoints
            for temperature in args.temperatures
            for repeat in range(args.first_repeat, args.first_repeat + args.repeats)
            for suite, maps in (("real", real), ("generated", generated)) for game in maps]
    grouped = {}
    with (output / "episodes.jsonl").open("w", buffering=1) as stream, ProcessPoolExecutor(
        max_workers=8, mp_context=get_context("spawn"), initializer=initialize, initargs=(checkpoints,),
    ) as pool:
        for row in pool.map(evaluate, jobs):
            row["competition_proxy"] = proxy(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            grouped.setdefault((row["checkpoint"], row["temperature"], row["suite"]), []).append(row)
    scores = []
    for (checkpoint, temperature, suite), rows in grouped.items():
        metrics = summarize(rows)
        metrics.update(checkpoint=checkpoint, temperature=temperature, suite=suite,
                       proxy=round(mean(row["competition_proxy"] for row in rows), 4),
                       tiers={tier: summarize([row for row in rows if row["tier"] == tier])
                              for tier in sorted({row["tier"] for row in rows})})
        scores.append(metrics)
    report = dict(run_id=args.run_id, step=args.step, scores=scores,
                  episode_ticks=TICKS, early_death_through_tic=TICKS // 4)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
