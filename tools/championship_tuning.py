"""Measure one E2B project's learners and compare execution settings within lineages."""

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from e2b import Sandbox, SandboxQuery, SandboxState

from cloud_common import ROOT, load_environment

RESULTS = ROOT / "orchestrator/results/v2_gen01/championship"
BASELINE = (27, 3, 8, "spawn")
# Busy ticks exclude idle, iowait and steal; guest ticks are already included in user/nice.
PROBE = """set -e
cd /tmp/doom-rl/artifacts
awk '/^cpu / {print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8+$9, $6; exit}' /proc/stat
awk '/^MemTotal:|^MemAvailable:/ {print $2}' /proc/meminfo
cat /proc/uptime
cat training/live.json
cat config.json
"""


def sample(box):
    try:
        output = box.commands.run(PROBE, timeout=8).stdout
        counters, capacity, available, uptime, data = output.split("\n", 4)
        busy, total, waiting = map(int, counters.split())
        decoder = json.JSONDecoder()
        data = data.lstrip()
        live, boundary = decoder.raw_decode(data)
        config = json.loads(data[boundary:])
        return {
            "busy": busy, "ticks": total, "waiting": waiting,
            "capacity_gib": int(capacity) / 1048576, "used_gib": (int(capacity) - int(available)) / 1048576,
            "uptime": float(uptime.split()[0]), "step": live["step"], "progress_time": live["updated_at"],
            "cumulative_sps": live["steps_per_sec"], "rollout_sec": live["rollout_sec"], "ppo_sec": live["ppo_sec"],
            "shape": (config["workers"], config["collector_groups"], config.get("learner_threads", 8),
                      config.get("env_start_method", "spawn")),
        }
    except Exception as exc:
        return {"read_error": type(exc).__name__}


def throughput(start, end):
    if "read_error" in start or "read_error" in end:
        return {"read_error": start.get("read_error", end.get("read_error"))}
    wall = end["uptime"] - start["uptime"]
    progress_window = end["progress_time"] - start["progress_time"]
    delta_ticks = end["ticks"] - start["ticks"]
    steps = end["step"] - start["step"]
    if min(wall, delta_ticks, progress_window) <= 0 or steps <= 0:
        return {"read_error": "No advancing progress or monotonic kernel counters"}
    return {
        "step": end["step"], "steps": steps, "wall_sec": round(wall, 2),
        "progress_sec": round(progress_window, 2), "steps_per_sec": round(steps / progress_window, 1),
        "cumulative_steps_per_sec": end["cumulative_sps"],
        "cpu_pct": round(100 * (end["busy"] - start["busy"]) / delta_ticks, 1),
        "iowait_pct": round(100 * (end["waiting"] - start["waiting"]) / delta_ticks, 1),
        "ram_gib": round(end["used_gib"], 2), "ram_pct": round(100 * end["used_gib"] / end["capacity_gib"], 1),
        "shape": end["shape"], "rollout_sec": end["rollout_sec"], "ppo_sec": end["ppo_sec"],
    }


def matched_comparisons(rows, lineages):
    # Each stratum shares the parent and all learning settings, apart from sampling seed.
    by_stratum = defaultdict(lambda: defaultdict(list))
    for name, row in rows.items():
        if "steps_per_sec" not in row or name not in lineages:
            continue
        entry = lineages[name]
        excluded = {"seed", "workers", "collector_groups", "learner_threads", "env_start_method", "train_until"}
        training = {k: v for k, v in entry["train_config"].items() if k not in excluded}
        stratum = (entry["family"], entry["parent"], json.dumps(training, sort_keys=True))
        by_stratum[stratum][tuple(row["shape"])].append(row)
    comparisons = []
    for (family, parent, _), groups in by_stratum.items():
        if BASELINE not in groups:
            continue
        control = groups[BASELINE]
        baseline = median(r["steps_per_sec"] for r in control)
        for shape, group in sorted(groups.items()):
            if shape == BASELINE:
                continue
            candidate = median(r["steps_per_sec"] for r in group)
            comparisons.append({
                "family": family, "parent": parent, "challenger_shape": list(shape),
                "challenger_n": len(group), "control_n": len(control),
                "challenger_median_sps": candidate, "control_median_sps": baseline,
                "change_pct": round(100 * (candidate / baseline - 1), 2),
            })
    return comparisons


def apply_wave2_tuning(jobs, lineages):
    """Pair a Linux forkserver challenger with a spawn control after project assignment.

    Mutates only execution settings in existing job arguments and lineage manifests.
    Both sides keep their assigned seeds, parent, reward, learning rate and PPO batch size.
    """
    strata = defaultdict(list)
    for position, job in enumerate(jobs):
        entry = lineages[job["id"]]
        config = entry["train_config"]
        training = {k: v for k, v in config.items()
                    if k not in ("seed", "workers", "collector_groups", "learner_threads", "env_start_method")}
        key = (entry["project"], entry["parent"], entry["family"], json.dumps(training, sort_keys=True))
        strata[key].append(position)
    fork_positions = set()
    for stratum, positions in sorted(strata.items()):
        if len(positions) >= 2:
            # Alternate seed order across projects, avoiding one universal first-seed treatment.
            fork_positions.add(positions[stratum[0] % 2])
    for i, job in enumerate(jobs):
        entry = lineages[job["id"]]
        config = dict(entry["train_config"], workers=27, collector_groups=3, learner_threads=8,
                      env_start_method="forkserver" if i in fork_positions else "spawn")
        entry["train_config"] = config
        job["argv"][4] = json.dumps(config)
    return len(fork_positions)


def status(generation, key_env, interval):
    key = os.environ[key_env]
    available = Sandbox.list(api_key=key, query=SandboxQuery(
        state=[SandboxState.RUNNING], metadata={"generation": generation},
    )).next_items()
    # Only running boxes in this generation; querying must not extend their existing lease.
    def connect(item):
        try:
            return item.metadata["run_id"], Sandbox.connect(item.sandbox_id, timeout=1, api_key=key)
        except Exception as exc:
            return item.metadata["run_id"], {"read_error": type(exc).__name__}

    with ThreadPoolExecutor(max_workers=10) as pool:
        boxes = dict(pool.map(connect, available))
        def samples():
            names = [n for n, b in boxes.items() if not isinstance(b, dict)]
            measured = dict(zip(names, pool.map(sample, (boxes[n] for n in names))))
            return {**measured, **{n: b for n, b in boxes.items() if isinstance(b, dict)}}
        first = samples()
        if boxes:
            time.sleep(interval)
        second = samples()
    rows = {name: throughput(first[name], second[name]) for name in boxes}
    measured = [r for r in rows.values() if "steps_per_sec" in r]
    lineages_file = RESULTS / f"{generation}_lineages.json"
    lineages = json.loads(lineages_file.read_text()) if lineages_file.exists() else {}
    pairs = matched_comparisons(rows, lineages)
    winners = defaultdict(list)
    for pair in pairs:
        winners[tuple(pair["challenger_shape"])].append(pair["change_pct"])
    faster = [(shape, mean(changes)) for shape, changes in winners.items() if min(changes) > 0]
    best = max(faster, key=lambda x: x[1])[0] if faster else BASELINE
    return {
        "generation": generation, "updated_ist": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        "running": len(boxes), "measured": len(measured),
        "total_steps_per_sec": round(sum(r["steps_per_sec"] for r in measured), 1),
        "mean_cpu_pct": round(mean(r["cpu_pct"] for r in measured), 1) if measured else None,
        "mean_ram_gib": round(mean(r["ram_gib"] for r in measured), 2) if measured else None,
        "mean_ram_pct": round(mean(r["ram_pct"] for r in measured), 1) if measured else None,
        "slots": rows, "matched_comparisons": pairs,
        "next_wave": {
            "control_shape": BASELINE, "recommended_shape_for_matched_retest": best if pairs else None,
            "policy_promotion": "Use the shared paired held-out evaluation.",
            "evidence": "Matched parents and learning settings, independent seeds. Compare complete segments before broad adoption.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation")
    parser.add_argument("--key-env", default="E2B_API_KEY")
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    load_environment()
    report = status(args.generation, args.key_env, args.seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "slots"}, indent=2))


if __name__ == "__main__":
    main()
