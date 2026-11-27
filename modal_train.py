"""Run v1 PPO on Modal and persist checkpoints in doom-rl-vol."""

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
WRAPPER_COMMIT = "63b90c441ca92bcdf043de9ee3930ac6370a44bc"
app = modal.App("doom-rl-v1")
volume = modal.Volume.from_name("doom-rl-vol", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("ca-certificates", "curl", "libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.9.1+cu128", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("vizdoom==1.3.3", "gymnasium==1.4.0", "numpy==2.5.5", "PyYAML>=6,<7")
    .run_commands(
        f"curl -fsSL https://codeload.github.com/Reinforce-SST/devforge-doom-template/tar.gz/{WRAPPER_COMMIT} "
        "-o /tmp/devforge-doom.tar.gz",
        f"tar -xzf /tmp/devforge-doom.tar.gz -C /tmp devforge-doom-template-{WRAPPER_COMMIT}/env",
        f"pip install /tmp/devforge-doom-template-{WRAPPER_COMMIT}/env",
    )
    .add_local_dir(ROOT / "models", "/app/models", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "train", "/app/train", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "configs", "/app/configs")
    .add_local_dir(ROOT / "maps" / "train", "/app/maps/train")
)


@app.function(image=image, gpu="T4", cpu=8, memory=16384, timeout=4 * 60 * 60, volumes={"/data": volume})
def train_cloud(seconds, workers, seed, resume):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-s{seed}"
    output = Path("/data/checkpoints") / run_id / "v1_weights.pt"
    command = [
        sys.executable, "/app/train/train_v1.py", "--device", "cuda",
        "--seconds", str(seconds), "--workers", str(workers),
        "--seed", str(seed), "--output", str(output),
    ]
    if resume:
        path = Path("/data/checkpoints") / resume
        command.extend(("--resume", str(path)))
    process = subprocess.Popen(command, cwd="/app")
    committed = set()
    try:
        while process.poll() is None:
            checkpoints = set(output.parent.glob("*.pt"))
            if checkpoints - committed:
                volume.commit()
                committed = checkpoints
            time.sleep(5)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        volume.commit()
    return str(output)


@app.local_entrypoint()
def main(seconds: int = 14_100, workers: int = 8, seed: int = 21, resume: str = ""):
    print(train_cloud.remote(seconds, workers, seed, resume))
