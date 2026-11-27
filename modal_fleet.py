"""Run manifest-defined GPU bursts and CPU evaluations on Modal Volume v2."""

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from queue import Queue

import modal

ROOT = Path(__file__).resolve().parent
DATA = Path("/data")
REPO = Path("/root/repo")
WRAPPER_COMMIT = "63b90c441ca92bcdf043de9ee3930ac6370a44bc"
app = modal.App("doom-rl-fleet")
vol = modal.Volume.from_name("doom-rl-vol-v2", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libsdl2-2.0-0", "libfluidsynth3", "git", "libgl1")
    .uv_pip_install("torch==2.9.1+cu128", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("vizdoom==1.3.3", "gymnasium==1.4.0", "numpy", "scipy",
                    "opencv-python-headless", "pyyaml", "matplotlib", "imageio", "pillow")
    .uv_pip_install(
        f"doom-env @ git+https://github.com/Reinforce-SST/devforge-doom-template.git@{WRAPPER_COMMIT}#subdirectory=env"
    )
    .add_local_dir(ROOT, remote_path=str(REPO), ignore=[
        ".env", ".env.*", "**/.env", "**/.env.*",
        ".venv", ".venv/**", ".git", ".git/**", "external", "external/**", "eval/plots", "eval/plots/**", "**/__pycache__/**",
        ".pytest_cache", ".pytest_cache/**", "maps/**/*.wad", "orchestrator/results/**", "venue_handoff/**", "arena/**", "eval/phase0/**", "*.mp4", "*.log",
    ])
)


def identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value) is None:
        raise ValueError(f"Invalid generation or run identifier: {value!r}")
    return value


def volume_path(value, prefix):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.is_relative_to(prefix):
        raise ValueError(f"Expected a volume path under {prefix}/: {value!r}")
    return DATA.joinpath(*path.parts)


def checkpoint(value):
    if value == "repo:v1":
        return REPO / "submission/v1_weights.pt"
    if re.fullmatch(r"arena/team_[abc]/round_[1-3]/[A-Za-z0-9_-]+/training/(state|final_weights|best_weights)\.pt", value):
        return volume_path(value, "arena")
    return volume_path(value, "runs")


def gpu_samples(log):
    log.seek(0)
    values = [int(line.strip()) for line in log if line.strip().isdigit()]
    if not values:
        return None
    return {"samples": len(values), "median_pct": statistics.median(values), "max_pct": max(values)}


def run_burst(job, device="cuda"):
    vol.reload()
    run_id = identifier(job["run_id"])
    path = DATA / "runs" / run_id
    out = path / "artifacts"
    metadata = path / "job_meta.json"
    continuing = metadata.is_file()
    if continuing:
        recorded = json.loads(metadata.read_text())
        if recorded["job"] != job:
            raise FileExistsError(f"Run {run_id} belongs to a different job")
        remaining = int(recorded["deadline"] - time.time())
        summary_path = out / "train_summary.json"
        if summary_path.is_file() and (out / "final_weights.pt").is_file():
            completed = json.loads(summary_path.read_text())
            if "global_step" in completed:
                completed["best_weights_path"] = (out / "best_weights.pt").relative_to(DATA).as_posix()
                completed["final_weights_path"] = (out / "final_weights.pt").relative_to(DATA).as_posix()
                if job.get("obsidian_pool"):
                    completed["obsidian_pool"] = job["obsidian_pool"]
                if job.get("gen4_gate"):
                    completed["gen4_gate"] = True
                if job.get("tier4_baseline"):
                    completed["tier4_baseline"] = job["tier4_baseline"]
                return completed
    else:
        path.mkdir(parents=True, exist_ok=False)
        remaining = job["wall_budget_sec"]
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps({"job": job, "deadline": time.time() + remaining}))
        temporary.replace(metadata)
        vol.commit()
    config = path / "job.yaml"
    # JSON is valid YAML and keeps the manifest and its resolved overrides reproducible.
    settings = {}
    if job.get("config_file"):
        import yaml

        config_path = (REPO / job["config_file"]).resolve()
        if not config_path.is_relative_to(REPO / "configs"):
            raise ValueError("config_file must be inside configs/")
        settings.update(yaml.safe_load(config_path.read_text()) or {})
    settings.update(job.get("config", {}))
    config.write_text(json.dumps(settings, indent=2))
    command = [sys.executable, str(REPO / "train/train_burst.py"), "--run-id", run_id,
               "--config", str(config), "--out-dir", str(out),
               "--wall-budget-sec", str(remaining), "--device", device,
               "--early-stop-patience", str(job.get("early_stop_patience", 3))]
    internal_state = continuing and (out / "state.pt").is_file()
    if continuing and out.exists():
        command.append("--resume-output")
    if internal_state:
        command.extend(("--init-from", str(out / "state.pt")))
    elif job.get("init_from"):
        command.extend(("--init-from", str(checkpoint(job["init_from"]))))
    if job.get("continuation_of"):
        original = DATA / "runs" / identifier(job["continuation_of"]) / "artifacts"
        command.extend(("--progress-dir", str(original)))
    if job.get("resume_best") and not internal_state:
        command.append("--resume-best")
    if job.get("teachers"):
        command.extend(("--teachers", ",".join(str(checkpoint(path)) for path in job["teachers"])))
    with tempfile.TemporaryDirectory(prefix="doom-fleet-", dir="/tmp") as scratch, tempfile.TemporaryFile(mode="w+t") as gpu_log:
        staged_maps = Path(scratch) / "train"
        start_copy = time.monotonic()
        shutil.copytree(DATA / "maps" / "train", staged_maps)
        if job.get("obsidian_pool") and job.get("train_obsidian", True):
            source = DATA / "map_pools" / identifier(job["obsidian_pool"])
            if not (source / "manifest.json").is_file():
                raise FileNotFoundError(f"Map pool is not published: {source}")
            obsidian_train = Path(scratch) / "obsidian_train"
            shutil.copytree(source / "train" / "packs", obsidian_train / "packs")
            shutil.copyfile(source / "train" / "manifest.json", obsidian_train / "manifest.json")
            command.extend(("--obsidian-train", str(obsidian_train)))
        copy_seconds = time.monotonic() - start_copy
        command.extend(("--maps", str(staged_maps)))
        training_env = {**os.environ, "PYTHONPATH": str(REPO)}
        if device == "cpu" and job.get("learner_threads"):
            training_env["DOOM_CPU_LEARNER_THREADS"] = str(job["learner_threads"])
        if device == "cpu" and job.get("rollout_threads"):
            training_env["DOOM_CPU_ROLLOUT_THREADS"] = str(job["rollout_threads"])
        process = subprocess.Popen(command, cwd=path, env=training_env)
        monitor = None
        try:
            if device == "cuda" and shutil.which("nvidia-smi"):
                try:
                    monitor = subprocess.Popen(
                        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"],
                        stdout=gpu_log, stderr=subprocess.DEVNULL,
                    )
                except OSError:
                    pass
            while True:
                try:
                    status = process.wait(timeout=30 if settings.get("snapshot_every_steps") else 180)
                    break
                except subprocess.TimeoutExpired:
                    vol.commit()
            if status:
                raise subprocess.CalledProcessError(status, command)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if monitor is not None and monitor.poll() is None:
                monitor.kill()
                monitor.wait()
            vol.commit()
        summary = json.loads((out / "train_summary.json").read_text())
        summary["best_weights_path"] = (out / "best_weights.pt").relative_to(DATA).as_posix()
        summary["final_weights_path"] = (out / "final_weights.pt").relative_to(DATA).as_posix()
        summary["gpu_utilization"] = gpu_samples(gpu_log)
        summary["map_stage_sec"] = copy_seconds
        if job.get("obsidian_pool"):
            summary["obsidian_pool"] = job["obsidian_pool"]
        if job.get("tier4_baseline"):
            summary["tier4_baseline"] = job["tier4_baseline"]
        if job.get("gen4_gate"):
            summary["gen4_gate"] = True
        return summary


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=8.0, memory=16384,
              timeout=900, scaledown_window=2)
def run_train_burst(job_spec: dict):
    return run_burst(job_spec)


@app.function(image=image, volumes={"/data": vol}, gpu="L4", cpu=16.0, memory=32768,
              timeout=960, scaledown_window=2)
def run_compile_burst(job_spec: dict):
    return run_burst(job_spec)


@app.function(image=image, volumes={"/data": vol}, cpu=4.0, memory=8192, timeout=420, scaledown_window=2)
def run_cpu_burst(job_spec: dict):
    return run_burst(job_spec, "cpu")


@app.function(image=image, volumes={"/data": vol}, cpu=2.0, memory=4096, timeout=600, scaledown_window=2)
def verify_obsidian_pool(pool_name: str):
    vol.reload()
    sys.path.insert(0, str(REPO))
    from doom_env import make_env
    from doom_env.wad import map_lumps, read_wad
    from maps.pool import FREEDOOM_EVAL, FREEDOOM_TRAIN, MAX_OBSIDIAN_SECTORS, freedoom_wad, obsidian_maps

    root = DATA / "map_pools" / identifier(pool_name)
    assert set(FREEDOOM_TRAIN).isdisjoint(FREEDOOM_EVAL)
    rows = {split: json.loads((root / split / "manifest.json").read_text()) for split in ("train", "eval")}
    fingerprints = {split: set(row["fingerprint"] for row in group) for split, group in rows.items()}
    assert all(len(fingerprints[split]) == len(rows[split]) for split in rows)
    assert fingerprints["train"].isdisjoint(fingerprints["eval"])
    assert {path.name for path in (root / "train/wads").glob("*.wad")} == {
        Path(row["wad"]).name for row in rows["train"]
    }
    freedoom = [(freedoom_wad(), name) for name in (*FREEDOOM_TRAIN, *FREEDOOM_EVAL)]
    with tempfile.TemporaryDirectory(prefix="doom-pool-check-") as tmp:
        scratch = Path(tmp)
        staged = scratch / "train"
        shutil.copytree(root / "train/packs", staged / "packs")
        shutil.copyfile(root / "train/manifest.json", staged / "manifest.json")
        shutil.copytree(root / "eval", scratch / "eval")
        training = obsidian_maps(staged, "train")
        holdout = obsidian_maps(scratch / "eval", "eval")
        pack_lumps = {}
        for (wad, map_name), row in zip(training, rows["train"], strict=True):
            if wad not in pack_lumps:
                pack_lumps[wad] = read_wad(wad)
                single = root / "train" / row["wad"]
                assert map_lumps(pack_lumps[wad], map_name) == map_lumps(read_wad(single), map_name), single
            sectors = len(map_lumps(pack_lumps[wad], map_name)["SECTORS"]) // 26
            assert sectors == row["sectors"] <= MAX_OBSIDIAN_SECTORS, (wad, map_name)
        for (wad, map_name), row in zip(holdout, rows["eval"], strict=True):
            assert len(map_lumps(read_wad(wad), map_name)["SECTORS"]) // 26 == row["sectors"]
        for index, (wad, name) in enumerate((*training, *holdout, *freedoom), 1):
            with make_env(wad, name, episode_ticks=40, render_buffers=False) as env:
                observation, _ = env.reset(seed=81501)
                assert env.observation_space.contains(observation), (wad, name)
                env.action_space.seed(81501)
                for _ in range(8):
                    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                    if terminated or truncated:
                        break
            if index % 64 == 0:
                print(f"Verified {index} map slots", flush=True)
        result = dict(training_wads=len(training), training_packs=len(pack_lumps), holdout_wads=len(holdout),
                      freedoom_train=list(FREEDOOM_TRAIN), freedoom_eval=list(FREEDOOM_EVAL),
                      engine_checked_slots=index)
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    vol.commit()
    return result


@app.function(image=image, volumes={"/data": vol}, cpu=2.0, memory=4096, timeout=600, scaledown_window=2)
def run_eval_slice(run_id: str, weights_path: str, wad_paths: list[str], obsidian_pool: str = "",
                   baseline: str = "", gen4_gate: bool = False):
    vol.reload()
    sys.path.insert(0, str(REPO))
    from doom_env import action_space, observation_space
    from eval.eval_suite import run_episode, summarize, trajectory
    from maps.pool import FREEDOOM_EVAL, freedoom_wad, obsidian_maps
    from submission.agent import DoomAgent

    path = DATA / "evals" / identifier(run_id)
    plots = path / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    agent.load_checkpoint(volume_path(weights_path, "runs"))
    if obsidian_pool:
        pool = DATA / "map_pools" / identifier(obsidian_pool)
        jobs = [(wad, name, "obsidian") for wad, name in obsidian_maps(pool / "eval", "eval")]
    else:
        jobs = [(volume_path(wad, "maps/eval"), "MAP01", PurePosixPath(wad).parent.name)
                for wad in sorted(set(wad_paths))]
    jobs.extend((freedoom_wad(), name, "freedoom2") for name in FREEDOOM_EVAL)
    results = []
    for wad, map_name, tier in jobs:
        seed = int.from_bytes(hashlib.sha256(f"{tier}/{wad.name}/{map_name}".encode()).digest()[:4], "big")
        results.append(run_episode(agent, wad, map_name, tier, seed, 2100))
    for index, (row, points, walls) in enumerate(sorted(results, key=lambda item: item[0]["score"])[:4], 1):
        plot = plots / f"worst_{index:02d}.png"
        trajectory(plot, row, points, walls)
        row["trajectory_plot"] = plot.relative_to(DATA).as_posix()
    rows = [item[0] for item in results]
    report = {"run_id": run_id, "metrics": summarize(rows), "episodes": rows,
              "tiers": {tier: summarize([row for row in rows if row["tier"] == tier])
                        for tier in sorted({row["tier"] for row in rows})}}
    if gen4_gate:
        from eval.gen4_gate import evaluate_gate

        report["gen4_gate"] = evaluate_gate(agent)
    if baseline:
        import torch

        tier4 = "tier4_gauntlet"
        legacy = [volume_path(wad, "maps/eval") for wad in sorted(wad_paths) if PurePosixPath(wad).parent.name == tier4]
        training_state = volume_path(weights_path, "runs").with_name("state.pt")
        final = torch.load(training_state, map_location="cpu", weights_only=True)["model"]
        initial = torch.load(checkpoint(baseline), map_location="cpu", weights_only=True)
        best = torch.load(volume_path(weights_path, "runs"), map_location="cpu", weights_only=True)
        comparison = {}
        for label, weights in (("initial", initial), ("selected", best), ("final_update", final)):
            agent.model.load_state_dict(weights)
            comparison[label] = [
                run_episode(agent, wad, "MAP01", tier4,
                            int.from_bytes(hashlib.sha256(f"{tier4}/{wad.name}/MAP01".encode()).digest()[:4], "big"),
                            2100, log_progression=False)[0]
                for wad in legacy
            ]
        report["legacy_tier4_comparison"] = comparison
    (path / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    vol.commit()
    return report


def sync_maps():
    paths = {path.relative_to(ROOT).as_posix(): path for path in sorted((ROOT / "maps").rglob("*"))
             if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    index = "maps/.fleet-sha256.json"
    try:
        previous = json.loads(b"".join(vol.read_file(index)))
    except FileNotFoundError:
        previous = {}
    changed = [key for key in hashes if previous.get(key) != hashes[key]]
    if changed:
        with vol.batch_upload(force=True) as upload:
            for key in changed:
                upload.put_file(paths[key], key)
            upload.put_file(io.BytesIO(json.dumps(hashes, sort_keys=True).encode()), index)
    print(f"Synced {len(changed)} changed map files", flush=True)
    return sorted(key for key in paths if key.startswith("maps/eval/") and key.endswith(".wad"))


def run_group(kind, budget, jobs, done):
    worker, extra = {"compile": (run_compile_burst, 240), "train": (run_train_burst, 180),
                     "cpu": (run_cpu_burst, 150)}[kind]
    completed = set()
    try:
        options = {"timeout": math.ceil(budget) + extra}
        if kind == "cpu":
            options.update({key: jobs[0][key] for key in ("cpu", "memory") if key in jobs[0]})
        results = list(worker.with_options(**options).map(
            jobs, order_outputs=False, return_exceptions=True
        ))
        for result in results:
            if isinstance(result, Exception):
                done.put(("error", str(result)))
            else:
                completed.add(result["run_id"])
                done.put(("ready", result))
    except Exception as error:
        done.put(("error", str(error)))
    finally:
        for job in jobs:
            if job["run_id"] not in completed:
                done.put(("failed", job["run_id"]))
        done.put(("group_done", None))


def evaluate(summary, wads):
    run_id = summary["run_id"]
    result = run_eval_slice.remote(run_id, summary["best_weights_path"], wads, summary.get("obsidian_pool", ""),
                                   summary.get("tier4_baseline", ""), summary.get("gen4_gate", False))
    if summary.get("final_weights_path"):
        result["final_checkpoint"] = run_eval_slice.remote(
            run_id + "_final", summary["final_weights_path"], wads, summary.get("obsidian_pool", ""),
            "", summary.get("gen4_gate", False)
        )
    return {"training": summary, "evaluation": result}


def download(remote, target):
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            for chunk in vol.read_file(remote):
                stream.write(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def orchestrate(manifest):
    generation = identifier(manifest["gen_id"])
    jobs = manifest["jobs"]
    if (not jobs or len({identifier(job["run_id"]) for job in jobs}) != len(jobs)
            or any(job["kind"] not in ("train", "compile", "cpu")
                   or not 45 < job["wall_budget_sec"] < float("inf") for job in jobs)):
        raise ValueError("Manifest requires unique run IDs, valid worker types and budgets above 45 seconds")
    result_path = ROOT / "orchestrator" / "results" / generation
    result_path.mkdir(parents=True, exist_ok=False)
    wads = sync_maps()
    if len(wads) != 12:
        raise ValueError(f"Expected 12 held-out WADs, got {len(wads)}")
    done = Queue()
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=len(jobs)) as training, ThreadPoolExecutor(max_workers=len(jobs)) as scoring:
        # Each map call is drained in full while the other jobs continue independently.
        for job in jobs:
            training.submit(run_group, job["kind"], job["wall_budget_sec"], [job], done)
        futures, finished = {}, 0
        while finished < len(jobs):
            event, result = done.get()
            if event == "group_done":
                finished += 1
            elif event == "ready":
                future = scoring.submit(evaluate, result, wads)
                futures[future] = result["run_id"]
            else:
                failures.append({event: result})
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"run_id": futures[future], "error": str(error)})
    results.sort(key=lambda item: (not item["evaluation"].get("gen4_gate", {}).get("go", False),
                                  -item["evaluation"]["metrics"]["avg_score"], item["training"]["run_id"]))
    worst = sorted(
        (dict(row, run_id=job["training"]["run_id"]) for job in results
         for row in job["evaluation"]["episodes"] if "trajectory_plot" in row),
        key=lambda row: (row["score"], row["run_id"], row["wad"], row["map"]),
    )[:4]
    for index, row in enumerate(worst, 1):
        row["local_plot"] = f"worst_{index:02d}.png"
    best = results[0]["training"] if results else None
    report = {"gen_id": generation, "winner": best["run_id"] if best else None,
              "runs": results, "failures": failures, "worst_episodes": worst}
    if any(job.get("gen4_gate") for job in jobs):
        passing = [row["training"]["run_id"] for row in results if row["evaluation"].get("gen4_gate", {}).get("go")]
        report["phase3_gate"] = {"go": bool(passing) and not failures, "passing_runs": passing,
                                 "complete": not failures and len(results) == len(jobs)}
    report_path = result_path / "generation_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ledger = ROOT / "orchestrator" / "ledger.tsv"
    fields = ("gen_id", "run_id", "status", "steps", "fps", "avg_score", "exit_rate", "weights_path")
    successful = {row["training"]["run_id"]: row for row in results}
    header = not ledger.exists()
    with ledger.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        if header:
            writer.writeheader()
        for job in jobs:
            run_id = job["run_id"]
            row = successful.get(run_id)
            entry = {"gen_id": generation, "run_id": run_id, "status": "ok" if row else "failed"}
            if row:
                evaluation, summary = row["evaluation"]["metrics"], row["training"]
                entry.update(steps=summary["steps"], fps=summary["fps"], avg_score=evaluation["avg_score"],
                             exit_rate=evaluation["exit_rate"], weights_path=summary["best_weights_path"])
            writer.writerow(entry)
    for row in worst:
        download(row["trajectory_plot"], result_path / row["local_plot"])
    if best:
        download(best["best_weights_path"], result_path / "best_weights.pt")
    if "phase3_gate" in report and results:
        specialists = result_path / "weights"
        specialists.mkdir()
        for row in results:
            summary = row["training"]
            download(summary["best_weights_path"], specialists / f"{summary['run_id']}.pt")
    print(report_path)
    if failures:
        raise RuntimeError(f"{generation} finished with failures. See {report_path}")


@app.local_entrypoint()
def main(manifest: str, retry_tag: str = ""):
    spec = json.loads(Path(manifest).read_text())
    if retry_tag:
        suffix = "_" + identifier(retry_tag)
        spec["gen_id"] = identifier(spec["gen_id"] + suffix)
        spec["jobs"] = [dict(job, run_id=identifier(job["run_id"] + suffix)) for job in spec["jobs"]]
    pool = spec.get("verify_obsidian_pool")
    verification = verify_obsidian_pool.spawn(pool) if pool else None
    try:
        orchestrate(spec)
    finally:
        if verification is not None:
            result = verification.get()
            output = ROOT / "orchestrator" / "results" / identifier(spec["gen_id"]) / "map_verification.json"
            output.write_text(json.dumps(result, indent=2) + "\n")


@app.local_entrypoint()
def verify_maps(pool: str = "obsidian_v20_compact"):
    print(json.dumps(verify_obsidian_pool.remote(pool), indent=2))
