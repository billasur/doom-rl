"""Score fresh paired repeats and run E2B polish from the best two arms after a Modal handoff."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from v2_night import ARMS, BASE, EVAL_INPUTS, RESULTS, backfill, launch, marker, newest_snapshot, persist, rank, read
from cloud_common import load_environment, publish, volume

GROUP = "v2_gen01_fresh_selection"
POLISH_GROUP = "v2_gen01_e2b_polish"


def select():
    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(newest_snapshot, ARMS))
    if any(item is None for item in snapshots):
        raise RuntimeError("A Modal arm has no committed snapshot")
    previous = read(f"{BASE}/scoreboard/latest.json") or {}
    best_seen = {row["run_id"]: row for row in previous.get("ranking", [])}
    comparisons = {}
    jobs = []
    for snapshot in snapshots:
        name = snapshot["run_id"]
        inputs = {**EVAL_INPUTS, f"{snapshot['path']}/weights.pt": "runtime/weights.pt"}
        argv = ["python", "tools/v2_night_eval.py", name, str(snapshot["step"]),
                "--repeats", "3", "--first-repeat", "100"]
        candidates = {"snapshot": snapshot}
        old = best_seen.get(name)
        if old and old["step"] != snapshot["step"]:
            inputs[old["weights_path"]] = "runtime/best_weights.pt"
            argv.append("--extra-checkpoint")
            candidates["best"] = dict(old, path=str(Path(old["state_path"]).parent))
        comparisons[name] = candidates
        jobs.append(dict(id=name, argv=argv, inputs=inputs, timeout_seconds=1800))
    if not launch(GROUP, jobs, 4):
        raise RuntimeError("A fresh selection evaluation failed")
    scores = []
    for snapshot in snapshots:
        prefix = f"runs/{GROUP}/{snapshot['run_id']}"
        report = read(f"{prefix}/report.json")
        candidates = comparisons[snapshot["run_id"]]
        ranked = [(rank(report, point, label)[0], label) for label, point in candidates.items()]
        arm, label = max(ranked, key=lambda pair: (pair[0]["real"], pair[0]["generated"]))
        rows = map(json.loads, b"".join(volume().read_file(f"{prefix}/episodes.jsonl")).splitlines())
        paired = {(r["wad"], r["map"], r["repeat"], r["seed"]): r["competition_proxy"]
                  for r in rows if r["suite"] == "real" and r["checkpoint"] == label
                  and r["temperature"] == arm["temperature"]}
        scores.append((arm, paired))
    scores.sort(key=lambda pair: (-pair[0]["real"], -pair[0]["generated"], pair[0]["run_id"]))
    top = scores[0][1]
    rng = np.random.default_rng(64000)
    maps = sorted({key[:2] for key in top})
    draws = rng.integers(0, len(maps), size=(5000, len(maps)))
    for arm, paired in scores:
        if paired.keys() != top.keys():
            raise ValueError("Comparison requires identical maps, repeats and episode seeds")
        deltas = np.array([np.mean([paired[key] - top[key] for key in top if key[:2] == name]) for name in maps])
        arm["real_delta_vs_first"] = round(float(deltas.mean()), 4)
        arm["paired_95_ci"] = np.quantile(deltas[draws].mean(axis=1), [0.025, 0.975]).round(4).tolist()
    selection = {"wave": GROUP, "ranking": [arm for arm, _ in scores]}
    persist(selection, "fresh_selection")
    return selection


def manifest(report, *, e2b=False):
    original = json.loads((RESULTS.parents[1] / "v2_gen01.json").read_text())
    sources = {job["run_id"]: job for job in original["jobs"]}
    jobs = []
    for index, row in enumerate(report["ranking"][:2]):
        original = sources[row["run_id"]]
        for repeat in range(2):
            config = dict(original["config"], seed=65000 + index * 2 + repeat,
                          burst_steps=1_000_000, learning_rate=1e-4, final_learning_rate=5e-5,
                          entropy_weight=0.002, final_entropy_weight=0.001, epochs=3,
                          checkpoint_eval_every_seconds=240)
            name = f"{row['run_id']}_polish_{repeat + 1}"
            job = dict(original, run_id=name, init_from=row["state_path"], config=config)
            if e2b:
                config.update(workers=24, collector_groups=3)
                job.update(kind="e2b", wall_budget_sec=2700,
                           artifacts=f"runs/{POLISH_GROUP}/{name}/training")
            else:
                config.update(workers=48, collector_groups=6, env_start_method="forkserver",
                              minibatch_sequences=48 if row["run_id"] == "v2_bptt64" else 96)
                job.update(kind="cpu", wall_budget_sec=3150, cpu=12, memory=11264, learner_threads=16)
            jobs.append(job)
    path = RESULTS.parents[1] / "v2_gen01_polish.json"
    path.write_text(json.dumps(dict(gen_id="v2_gen01_polish", jobs=jobs), indent=2) + "\n")
    return path


def e2b_polish(path, *, polish_at="04:00"):
    spec = json.loads(path.read_text())
    start = marker(polish_at)
    if (previous := read(f"{BASE}/scoreboard/latest.json")) and start - time.time() >= 300:
        backfill(start, previous, polish_at=polish_at)
    while time.time() < start:
        time.sleep(min(45, max(0, start - time.time())))
    base = "map_pools/obsidian_v20_compact/train"
    obsidian = {f"{base}/manifest.json": "runtime/obsidian/train/manifest.json"}
    for item in volume().listdir(f"{base}/packs"):
        if Path(item.path).suffix.lower() == ".wad":
            obsidian[item.path] = f"runtime/obsidian/train/packs/{Path(item.path).name}"
    if len(obsidian) < 2:
        raise RuntimeError("No OBSIDIAN training packs are available")
    jobs = []
    for job in spec["jobs"]:
        name = job["run_id"]
        if read(f"{job['artifacts']}/train_summary.json"):
            continue
        argv = ["python", "tools/v2_night_cpu.py", name, str(job["wall_budget_sec"]), json.dumps(job["config"]),
                "--resume", "--obsidian-train", "runtime/obsidian/train"]
        inputs = {**obsidian, f"{BASE}/inputs/procedural.tar.gz": "runtime/procedural.tar.gz",
                  job["init_from"]: "runtime/state.pt"}
        jobs.append(dict(id=name, argv=argv, inputs=inputs))
    publish(path, f"{BASE}/manifests/v2_gen01_polish.json")
    if jobs:
        print(f"Starting {POLISH_GROUP} on {len(jobs)} E2B boxes", flush=True)
        success = launch(POLISH_GROUP, jobs, 4)
        if not success:
            print("One or more E2B polish jobs failed; successful exports and recovery checkpoints are preserved",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polish-at", default="04:00")
    args = parser.parse_args()
    load_environment()
    e2b = (RESULTS / "modal_handoff.json").is_file()
    outcome = select()
    print(json.dumps(outcome, indent=2), flush=True)
    path = manifest(outcome, e2b=e2b)
    print(path, flush=True)
    if e2b:
        e2b_polish(path, polish_at=args.polish_at)
