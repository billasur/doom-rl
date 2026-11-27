"""Run one resumable v2 CPU segment inside the E2B worker."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("seconds", type=int)
    parser.add_argument("settings", type=json.loads)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-best", action="store_true")
    parser.add_argument("--obsidian-train", type=Path)
    args = parser.parse_args()
    output = Path(os.environ["DOOM_OUTPUT"])
    with tarfile.open(ROOT / "runtime/procedural.tar.gz") as archive:
        archive.extractall(ROOT, filter="data")
    cpus = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    learner_threads = min(8, cpus)
    config = yaml.safe_load((ROOT / "configs/v2_generalist.yaml").read_text())
    config.update(workers=27 if cpus >= 8 else 12, collector_groups=3 if cpus >= 8 else 2,
                  rollout_steps=128, checkpoint_eval_ticks=420,
                  checkpoint_eval_every_seconds=300, live_progress=True)
    config.update(args.settings)
    learner_threads = max(1, min(cpus, int(config.get("learner_threads", learner_threads))))
    if cpus >= 8:
        config["minibatch_sequences"] = 27 if config["sequence_steps"] == 32 else 14
    settings = output / "config.json"
    settings.write_text(json.dumps(config, indent=2) + "\n")
    command = [sys.executable, "train/train_burst.py", "--run-id", args.job, "--config", str(settings),
               "--out-dir", str(output / "training"), "--early-stop-patience", "0",
               "--wall-budget-sec", str(min(args.seconds, int(config.get("train_until", time.time()+args.seconds+1)-time.time())))]
    if args.resume:
        command.extend(("--init-from", "runtime/state.pt"))
    if args.resume_best:
        command.append("--resume-best")
    if (ROOT / "runtime/obs100.tar.gz").is_file():
        with tarfile.open(ROOT / "runtime/obs100.tar.gz") as archive:
            archive.extractall(ROOT, filter="data")
        args.obsidian_train = ROOT / "runtime/obs100"
    if args.obsidian_train:
        command.extend(("--obsidian-train", str(args.obsidian_train)))
    env = {**os.environ, "DOOM_CPU_LEARNER_THREADS": str(learner_threads),
           "DOOM_CPU_ROLLOUT_THREADS": "1",
           "OMP_NUM_THREADS": str(learner_threads), "MKL_NUM_THREADS": str(learner_threads)}
    subprocess.run(command, check=True, env=env)
    if config.get("commute_screen_temperatures"):
        from commute_self_eval import evaluate
        evaluate(args.job, ROOT, output,config["commute_screen_temperatures"])
    elif config.get("commute_self_eval"):
        from championship_eval import run_shard
        weights = output / "training/final_weights.pt"
        run_shard([("final", config["parent_temperature"], 1100, m) for m in range(37)],
                  {"final": weights}, ROOT/"runtime/eval.tar.gz", ROOT, output/"self_eval.jsonl")
        from championship_metrics import aggregate
        rows = [dict(json.loads(line), checkpoint="0") for line in (output/"self_eval.jsonl").read_text().splitlines()]
        metrics = aggregate([{"run_id": args.job}], rows, 1, [config["parent_temperature"]])
        (output/"quick_self_eval.json").write_text(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
