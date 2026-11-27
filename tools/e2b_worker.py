"""Give a sandbox job a bounded work window and reserve time for artifact upload."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import monotonic

from cloud_common import ROOT, fetch, identifier, publish, relative, volume

UPLOAD_RESERVE = 120
CHECKPOINT_INTERVAL = 120


def checkpoint_backup(source, prefix, previous_stamp=None):
    if not source.is_file() or source.stat().st_mtime_ns == previous_stamp:
        return previous_stamp
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=source.parent) as directory:
        snapshot = Path(directory) / "state.pt"
        # The learner replaces state.pt atomically. Keep its current inode alive during upload.
        os.link(source, snapshot)
        stat = snapshot.stat()
        with snapshot.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        marker = Path(directory) / "checkpoint.json"
        marker.write_text(json.dumps(dict(bytes=stat.st_size, sha256=digest, stamp=stat.st_mtime_ns)) + "\n")
        with volume().batch_upload(force=True) as batch:
            batch.put_file(snapshot, f"{prefix}/recovery/state.pt")
            batch.put_file(marker, f"{prefix}/recovery/checkpoint.json")
            live = source.with_name("live.json")
            if live.is_file():
                heartbeat = Path(directory) / "heartbeat.json"
                heartbeat.write_bytes(live.read_bytes())
                batch.put_file(heartbeat, f"{prefix}/recovery/heartbeat.json")
        return stat.st_mtime_ns


def wait_for_job(process, deadline, checkpoint, prefix, log):
    stamp = None
    while True:
        try:
            timeout = max(0, deadline - monotonic())
            code = process.wait(timeout=min(timeout, CHECKPOINT_INTERVAL) if checkpoint else timeout)
            return {"state": "complete" if code == 0 else "failed", "exit_code": code}
        except subprocess.TimeoutExpired:
            if monotonic() >= deadline:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return {"state": "deadline", "exit_code": process.returncode}
            if deadline - monotonic() > UPLOAD_RESERVE:
                try:
                    stamp = checkpoint_backup(checkpoint, prefix, stamp)
                except Exception as error:
                    print(f"Checkpoint backup failed ({type(error).__name__}); will retry", file=log, flush=True)


def run(generation, job, seconds):
    deadline = monotonic() + seconds
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    prefix = f"runs/{identifier(generation)}/{identifier(job['id'])}"
    team=job.get("arena_team")
    if team:
        round_number=job["arena_round"]
        if team not in ("a","b","c") or round_number not in (1,2,3,4) or generation!=f"arena_{team}_r{round_number}":
            raise ValueError("Arena prefix mismatch")
        prefix=f"arena/team_{team}/round_{round_number}/{identifier(job['id'])}"
    result = {"state": "failed"}
    log = output / "worker.log"
    status = output / "status.json"
    try:
        status.write_text(json.dumps({"state": "running"}) + "\n")
        publish(status, f"{prefix}/status.json")
        for remote, local in job.get("inputs", {}).items():
            if monotonic() >= deadline - UPLOAD_RESERVE:
                raise TimeoutError("Input staging consumed the work window")
            fetch(remote, ROOT / relative(local))
        reserve = 35 if generation == "final_merge" else UPLOAD_RESERVE
        budget = min(job.get("timeout_seconds", seconds), deadline - monotonic() - reserve)
        if budget <= 0:
            raise TimeoutError("Insufficient time to start workload")
        env = {**os.environ, "DOOM_OUTPUT": str(output), "PYTHONPATH": str(ROOT)}
        with log.open("w") as stream:
            options={}
            if team or job.get("isolated_policy"):
                # Only the trusted transport process receives Volume credentials.
                env={k:v for k,v in env.items() if k in {"PATH","LANG","DOOM_OUTPUT","PYTHONPATH",
                     "OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","PYTHONUSERBASE"}}
                workhome=output/".home";workhome.mkdir(exist_ok=True)
                env.update(HOME=str(workhome),PYTHONDONTWRITEBYTECODE="1",MPLCONFIGDIR=str(workhome))
                # The in-process checkpoint evaluator also writes ViZDoom runtime files.
                engine_dir = ROOT / "_vizdoom"
                engine_dir.mkdir(exist_ok=True)
                engine_config = ROOT / "_vizdoom.ini"
                engine_config.touch(exist_ok=True)
                for path in (output, workhome, engine_dir, engine_config):
                    os.chown(path,65534,65534)
                # Trainer extraction writes maps/train and maps/eval beneath these directories.
                if team:
                    for folder in (ROOT/"maps",ROOT/"runtime"):
                        os.chown(folder,65534,65534)
                        for path in folder.rglob("*"):os.chown(path,65534,65534)
                options=dict(user=65534,group=65534,extra_groups=[])
            process = subprocess.Popen(job["argv"], cwd=ROOT, env=env, start_new_session=True, **options,
                                       stdout=stream, stderr=subprocess.STDOUT)
            checkpoint = output / "training/state.pt" if any(p in job["argv"] for p in ("tools/v2_night_cpu.py","tools/cross_cpu_job.py","tools/final_merge_runtime.py")) else None
            result = wait_for_job(process, monotonic() + budget, checkpoint, prefix, stream)
    except Exception as error:
        result["error"] = str(error)
    status.write_text(json.dumps(result) + "\n")
    with volume().batch_upload(force=True) as batch:
        for file in output.rglob("*"):
            if file.is_file() and not file.is_symlink() and not any(
                part.startswith(".") or part.endswith(".tmp") for part in file.relative_to(output).parts
            ):
                relative_name=file.relative_to(output).as_posix()
                batch.put_file(file, f"{prefix}/{relative_name}")
                if team and job["arena_round"]==4 and (
                    file.suffix==".pt" or file.name in ("quick_self_eval.json","commute_screen.json","self_eval.jsonl","train_summary.json","status.json")
                ):
                    batch.put_file(file, f"runs/e2b_wave4/{job['id']}/{relative_name}")
    print(json.dumps(result), flush=True)
    return 0 if result["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])))
