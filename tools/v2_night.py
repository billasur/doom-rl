"""Run the overnight E2B CPU chains and Modal snapshot evaluations."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as wallclock
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from modal.exception import NotFoundError

from cloud_common import ROOT, load_environment, publish, volume
from e2b_fanout import fanout

ARMS = ("v2_core", "v2_keycard", "v2_bptt64", "v2_kite_stuck")
IST = ZoneInfo("Asia/Kolkata")
BASE = "runs/v2_gen01"
RESULTS = ROOT / "orchestrator/results/v2_gen01"
EVAL_INPUTS = {remote: local for remote, local in json.loads(
    (ROOT / "orchestrator/e2b_wave1.json").read_text())["jobs"][0]["inputs"].items()
    if not remote.startswith("runs/")}


def read(remote):
    try:
        return json.loads(b"".join(volume().read_file(remote)).decode("utf-8"))
    except (FileNotFoundError, NotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def marker(clock):
    return datetime.combine(datetime.now(IST).date(), wallclock.fromisoformat(clock), tzinfo=IST).timestamp()


def launch(generation, jobs, cap, *, api_key=None):
    spec = dict(gen_id=generation, concurrency=cap, jobs=jobs)
    with tempfile.TemporaryDirectory(prefix="doom-v2-night-") as directory:
        manifest = Path(directory) / "manifest.json"
        manifest.write_text(json.dumps(spec, indent=2) + "\n")
        publish(manifest, f"{BASE}/manifests/{generation}.json")
        return fanout(manifest, api_key=api_key)


def saved_cpu_state(prefix):
    summary = read(f"{prefix}/training/train_summary.json")
    if summary and summary.get("global_step"):
        return f"{prefix}/training/state.pt"
    if read(f"{prefix}/recovery/checkpoint.json"):
        return f"{prefix}/recovery/state.pt"
    return None


def cpu_chain(resume=None, *, project=None, api_key=None, polish_at="03:30"):
    switch, finish = marker(polish_at), marker("05:15")
    varied = (
        {}, {"keycard_drill_prob": 0.15, "reward": {"key_pickup": 8, "locked_open": 8}},
        {"sequence_steps": 64}, {"movement_penalty": True, "reward": {"kill": 1.5}},
        {"monster_density": 0.50}, {"entropy_weight": 0.014},
    )
    if project is not None:
        varied += ({"keycard_drill_prob": 0.25, "reward": {"key_pickup": 8, "locked_open": 8}},
                   {"sequence_steps": 64, "learning_rate": 2e-4},
                   {"movement_penalty": True, "reward": {"kill": 1.25}},
                   {"monster_density": 0.25})
    slots = len(varied)
    parents = [None] * slots
    if project is not None and not resume:
        source_arms = ("v2_core", "v2_keycard", "v2_bptt64", "v2_kite_stuck", "v2_core", "v2_core",
                       "v2_keycard", "v2_bptt64", "v2_kite_stuck", "v2_core")
        with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
            snapshots = dict(zip(ARMS, pool.map(newest_snapshot, ARMS)))
        parents = [f"{snapshots[arm]['path']}/state.pt" if snapshots[arm] else None for arm in source_arms]
    if resume:
        def saved_parent(i):
            return saved_cpu_state(f"runs/{resume}/cpu_{i + 1:02d}")

        with ThreadPoolExecutor(max_workers=slots) as pool:
            parents = list(pool.map(saved_parent, range(slots)))
    phase = None
    while time.time() < finish:
        polishing = time.time() >= switch
        if polishing != phase:
            phase = polishing
            if polishing:
                report = read(f"{BASE}/scoreboard/fresh_selection.json") or read(f"{BASE}/scoreboard/latest.json")
                if not report or not report["ranking"]:
                    print("CPU polish is waiting for a scored Modal snapshot", flush=True)
                    time.sleep(45)
                    phase = None
                    continue
                winner = report["ranking"][0]
                parents = [winner["state_path"]] * slots
                print(f"CPU polish parent {winner['run_id']} step {winner['step']}", flush=True)
        seconds = min(3000, int((finish if polishing else switch) - time.time()) - 60)
        if seconds < 150:
            time.sleep(30)
            continue
        project_suffix = f"_key{project}" if project is not None else ""
        group = f"v2_gen01_cpu{project_suffix}_{'polish' if polishing else 'ablate'}_{int(time.time())}"
        jobs = []
        for i, parent in enumerate(parents):
            name = f"cpu_{i + 1:02d}"
            config = {"seed": (64000 if polishing else 63000) + ((project or 1) - 1) * 100 + i}
            if polishing:
                config.update(learning_rate=(1e-4, 7e-5, 5e-5)[i // 2 % 3], entropy_weight=0.002,
                              final_entropy_weight=0.001)
            else:
                config.update(varied[i])
            argv = ["python", "tools/v2_night_cpu.py", name, str(seconds), json.dumps(config)]
            inputs = {f"{BASE}/inputs/procedural.tar.gz": "runtime/procedural.tar.gz"}
            if parent:
                argv.append("--resume")
                inputs[parent] = "runtime/state.pt"
            jobs.append(dict(id=name, argv=argv, inputs=inputs))
        print(f"Starting {group} with {seconds}s CPU segments", flush=True)
        launch(group, jobs, slots, api_key=api_key)
        for i, job in enumerate(jobs):
            prefix = f"runs/{group}/{job['id']}"
            if parent := saved_cpu_state(prefix):
                parents[i] = parent
            else:
                print(f"{job['id']} has no new checkpoint; keeping its last saved parent", flush=True)
        print(f"Finished {group}", flush=True)


def newest_snapshot(arm):
    base = f"runs/{arm}/artifacts/snapshots"
    try:
        names = sorted((item.path for item in volume().listdir(base)), reverse=True)
    except (FileNotFoundError, NotFoundError):
        return None
    for name in names:
        path = f"{base}/{PurePosixPath(name).name}"
        report = read(f"{path}/snapshot.json")
        if report:
            return dict(report, run_id=arm, path=path)
    return None


def rank(report, snapshot, label="snapshot"):
    table = {(item["temperature"], item["suite"]): item for item in report["scores"] if item["checkpoint"] == label}
    candidates = []
    for temp, suite in table:
        if suite == "real":
            candidates.append(dict(run_id=snapshot["run_id"], step=snapshot["step"], temperature=temp,
                                   real=table[temp, "real"]["proxy"], generated=table[temp, "generated"]["proxy"],
                                   state_path=f"{snapshot['path']}/state.pt",
                                   weights_path=f"{snapshot['path']}/weights.pt"))
    return sorted(candidates, key=lambda row: (-row["real"], -row["generated"], row["temperature"]))


def persist(report, label):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{label}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    publish(path, f"{BASE}/scoreboard/{label}.json")


def backfill(until, scores, resume=None, *, polish_at="03:30"):
    seconds = min(2700, int(until - time.time()) - 90)
    if seconds < 150:
        return False
    polishing = time.time() >= marker(polish_at)
    group = f"v2_gen01_fill_{int(time.time())}"
    arms = {row["run_id"]: row for row in scores["latest_ranking"]}
    jobs = []
    for i, arm in enumerate(ARMS):
        row = scores["ranking"][0] if polishing else arms.get(arm)
        if row is None:
            continue
        name = f"fill_{i + 1:02d}"
        config = dict(seed=67000 + i + int(time.time() // 3600), learning_rate=1.5e-4, collector_groups=4)
        if polishing:
            config.update(learning_rate=(1e-4, 7e-5, 5e-5, 5e-5)[i], entropy_weight=0.002,
                          final_entropy_weight=0.001)
        elif arm == "v2_keycard":
            config.update(keycard_drill_prob=0.15, reward={"key_pickup": 8, "locked_open": 8})
        elif arm == "v2_bptt64":
            config["sequence_steps"] = 64
        elif arm == "v2_kite_stuck":
            config.update(movement_penalty=True, reward={"kill": 1.5})
        parent = row["state_path"]
        prefix = f"runs/{resume}/{name}" if resume else None
        if prefix and (saved := saved_cpu_state(prefix)):
            parent = saved
        inputs = {f"{BASE}/inputs/procedural.tar.gz": "runtime/procedural.tar.gz", parent: "runtime/state.pt"}
        argv = ["python", "tools/v2_night_cpu.py", name, str(seconds), json.dumps(config), "--resume"]
        jobs.append(dict(id=name, argv=argv, inputs=inputs, timeout_seconds=seconds))
    if jobs:
        print(f"Starting {group} with {len(jobs)} jobs for {seconds}s until the next evaluation", flush=True)
        launch(group, jobs, 4)
    return bool(jobs)


def evaluations(resume_fill=None, *, polish_at="03:30"):
    finish = marker("05:15")
    fresh_at = marker("03:47")
    fresh_done = (RESULTS / "fresh_selection.json").is_file()
    previous = read(f"{BASE}/scoreboard/latest.json") or {}
    if previous and "latest_ranking" not in previous:
        previous["latest_ranking"] = previous["ranking"]
    latest = previous.get("arms", {})
    overall = {row["run_id"]: row for row in previous.get("ranking", [])}
    next_run = max((int(row["job_group"].rsplit("_", 1)[1]) + 3000 for row in latest.values()), default=0)
    while time.time() < finish:
        if not fresh_done and time.time() >= fresh_at:
            child = subprocess.run([sys.executable, "-u", "tools/v2_night_polish.py", "--polish-at", polish_at], cwd=ROOT)
            fresh_done = child.returncode == 0
            if not fresh_done:
                time.sleep(45)
            continue
        if fresh_done and (RESULTS / "modal_handoff.json").is_file():
            if not (RESULTS / "final_selection.json").is_file():
                final = subprocess.run([sys.executable, "-u", "tools/v2_night_final.py"], cwd=ROOT)
                if final.returncode:
                    print("Final evaluation needs attention; existing exports are preserved", flush=True)
                    time.sleep(45)
                    continue
            if previous:
                if backfill(finish, previous, resume_fill, polish_at=polish_at):
                    resume_fill = None
            while time.time() < finish:
                time.sleep(min(45, max(0, finish - time.time())))
            continue
        if time.time() < next_run:
            wake = min(next_run, finish, fresh_at if not fresh_done else finish)
            if previous and len(previous["latest_ranking"]) == 4:
                if backfill(wake, previous, resume_fill, polish_at=polish_at):
                    resume_fill = None
            while time.time() < wake:
                time.sleep(min(45, max(0, wake - time.time())))
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            snapshots = list(pool.map(newest_snapshot, ARMS))
        if any(item is None for item in snapshots):
            time.sleep(30)
            continue
        jobs = []
        stamp = int(time.time())
        group = f"v2_gen01_eval_{stamp}"
        for snapshot in snapshots:
            name = snapshot["run_id"]
            inputs = {**EVAL_INPUTS, f"{snapshot['path']}/weights.pt": "runtime/weights.pt"}
            argv = ["python", "tools/v2_night_eval.py", name, str(snapshot["step"])]
            jobs.append(dict(id=name, argv=argv, inputs=inputs, timeout_seconds=1200))
        print(f"Starting {group}: {[(item['run_id'], item['step']) for item in snapshots]}", flush=True)
        launch(group, jobs, 4)
        for snapshot in snapshots:
            name = snapshot["run_id"]
            report = read(f"runs/{group}/{name}/report.json")
            if report:
                latest[name] = dict(report=report, temperatures=rank(report, snapshot), job_group=group)
        winners = sorted((entry["temperatures"][0] for entry in latest.values()),
                         key=lambda row: (-row["real"], -row["generated"], row["run_id"]))
        for row in winners:
            arm = row["run_id"]
            old = overall.get(arm)
            if old is None or (row["real"], row["generated"]) >= (old["real"], old["generated"]):
                overall[arm] = row
        best_seen = sorted(overall.values(), key=lambda row: (-row["real"], -row["generated"], row["run_id"]))
        scoreboard = dict(updated_at=datetime.now(IST).isoformat(), ranking=best_seen,
                          latest_ranking=winners, arms=latest)
        persist(scoreboard, group)
        if winners:
            persist(scoreboard, "latest")
            previous = scoreboard
        print(json.dumps(winners), flush=True)
        next_run = stamp + (3000 if len(winners) == 4 else 240)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cpu", "eval"))
    parser.add_argument("--resume-cpu-from")
    parser.add_argument("--resume-fill-from")
    parser.add_argument("--polish-at", default="03:30", help="switch to low-LR polish at HH:MM IST")
    parser.add_argument("--extra-cpu-project", nargs="?", const=2, type=int, choices=(2, 3),
                        help="run ten CPU slots using E2B_API_KEY_2 or E2B_API_KEY_3")
    args = parser.parse_args()
    try:
        wallclock.fromisoformat(args.polish_at)
    except ValueError:
        parser.error("--polish-at must be a valid IST clock time")
    load_environment()
    if args.task == "cpu":
        project = args.extra_cpu_project
        api_key = os.environ.get(f"E2B_API_KEY_{project}") if project is not None else None
        if project is not None:
            other_keys = {os.environ.get(name) for name in ("E2B_API_KEY", "E2B_API_KEY_2", "E2B_API_KEY_3")
                          if name != f"E2B_API_KEY_{project}"}
            if not api_key or api_key in other_keys:
                parser.error(f"E2B_API_KEY_{project} must be set to a distinct project key")
        cpu_chain(args.resume_cpu_from, project=project, api_key=api_key, polish_at=args.polish_at)
    else:
        evaluations(args.resume_fill_from, polish_at=args.polish_at)
