"""Run one budgeted post-pickup adapter experiment on Modal CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import modal

CAMPAIGN = "junction_fleet_20261201"
DATA = Path("/data")
VOL = modal.Volume.from_name("doom-rl-vol-v2", version=2)
APP = modal.App("doom-keycard-modal-pilot")
TIMEOUT = 480
IMAGE = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libsdl2-2.0-0", "libfluidsynth3", "git", "libgl1")
    .uv_pip_install("torch==2.9.1+cu128", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("vizdoom==1.3.3", "gymnasium==1.4.0", "numpy", "scipy",
                    "opencv-python-headless", "pyyaml", "matplotlib", "imageio", "pillow")
    .uv_pip_install("doom-env @ git+https://github.com/Reinforce-SST/devforge-doom-template.git"
                    "@63b90c441ca92bcdf043de9ee3930ac6370a44bc#subdirectory=env")
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run_pilot(root, inputs, output, seed, deadline):
    import torch

    sys.path[:0] = [str(root / "tools"), str(root)]
    os.environ.update(PYTHONPATH=str(root), DOOM_JOB_DEADLINE=str(deadline))
    from keycard_junction_job import EXPERT, evaluate

    torch.set_num_threads(1)
    release = root / "released"
    incumbent = torch.load(inputs / "incumbent.pt", map_location="cpu", weights_only=True)
    existing = torch.load(inputs / "student_route.pt", map_location="cpu", weights_only=True)
    student = root / "student.pt"
    initial = {name.removeprefix(EXPERT): value for name, value in incumbent.items() if name.startswith(EXPERT)}
    torch.save(initial, student)
    fitted = root / "fitted.pt"
    training = output / "training.json"
    command = [sys.executable, "-u", "-m", "train.keycard_imitation", "--teacher", str(root / "coach_initial.pt"),
               "--parent", str(student), "--maps", str(root / "training_maps/tier3_keycard"),
               "--recovery-maps", str(root / "dead_end_maps"), "--recovery-imitation", "--route-takeover",
               "--fit-lock-adapter", "--student-route-adapter", "--reflect-demonstrations",
               "--collection-seconds", "60", "--fit-seconds", "60", "--output", str(fitted),
               "--summary", str(training), "--seed", str(seed)]
    with (output / "training.log").open("w") as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=132)
    fit = torch.load(fitted, map_location="cpu", weights_only=True)
    if any(not torch.equal(fit[name], value) for name, value in initial.items()):
        raise ValueError("The adapter experiment modified the incumbent expert")
    corrections = {EXPERT + name: value for name, value in fit.items() if name.startswith("lock_adapter.")}
    if not corrections:
        raise ValueError("The trained model has no lock adapter")
    candidates = {"new_seed": {**incumbent, **corrections}, "existing_seed": existing}
    paths = {}
    for name, weights in candidates.items():
        paths[name] = root / f"{name}.pt"
        calibrated = {key: value * .45 if ".lock_adapter.2." in key else value for key, value in weights.items()}
        torch.save(calibrated, paths[name])

    def compare(checkpoints, panel_seed, suffix):
        with ThreadPoolExecutor(2) as pool:
            pending = {name: pool.submit(evaluate, file, release, output / f"{name}_{suffix}.json", panel_seed, 5, 2)
                       for name, file in checkpoints.items()}
            return {name: result.result() for name, result in pending.items()}

    reference = compare(paths, 1007000, "benchmark")
    best = max(reference, key=lambda name: (reference[name]["clears"], reference[name]["unlocks"]))
    result = dict(seed=seed, reference=reference, reference_incumbent_clears=21, best=best, qualified=False,
                  training=json.loads(training.read_text()))
    if reference[best]["clears"] > 21 and deadline - time.monotonic() > 95:
        fresh = compare({best: paths[best], "incumbent": inputs / "incumbent.pt"}, 1061000, "independent")
        result["independent"] = fresh
        result["qualified"] = fresh[best]["clears"] > fresh["incumbent"]["clears"]
    shutil.copy2(paths[best], output / "candidate.pt")
    return result


@APP.function(image=IMAGE, volumes={str(DATA): VOL}, cpu=(.5, 2), memory=(1536, 4096),
              timeout=TIMEOUT, retries=0, max_containers=1, scaledown_window=2, serialized=True,
              include_source=False, env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
def adapter_pilot(run, digests, seed, expires_at):
    started = time.monotonic()
    remaining = min(TIMEOUT - 12, expires_at - time.time())
    if remaining < 245:
        raise TimeoutError("Insufficient time before the experiment deadline")
    VOL.reload()
    prefix = DATA / "runs" / CAMPAIGN / "modal_post_pickup" / run
    inputs, output = prefix / "inputs", prefix / "artifacts"
    result_path = output / "result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text())
    for name, expected in digests.items():
        if sha256(inputs / name) != expected:
            raise ValueError(f"Input digest differs for {name}")
    output.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix="keycard-modal-") as scratch:
            root = Path(scratch)
            with tarfile.open(inputs / "source.tar.gz", "r:gz") as archive:
                archive.extractall(root, filter="data")
            result = run_pilot(root, inputs, output, seed, started + remaining)
        result["seconds"] = round(time.monotonic() - started, 2)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        VOL.commit()


def main():
    from cloud_common import identifier, load_environment
    from keycard_junction_fleet import OUT, make_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=identifier)
    args = parser.parse_args()
    load_environment()
    work = OUT / CAMPAIGN
    record = work / f"modal_{args.run}.json"
    if record.is_file():
        call_id = json.loads(record.read_text())["call_id"]
        print(json.dumps(modal.FunctionCall.from_id(call_id).get(timeout=TIMEOUT + 60)), flush=True)
        return
    source = work / "modal_pilot_source.tar.gz"
    make_bundle(source)
    files = {"source.tar.gz": source, "incumbent.pt": work / "s18_g025/candidate.pt",
             "student_route.pt": work / "lock_adapter_pilot/293249/candidate.pt"}
    digests = {name: sha256(path) for name, path in files.items()}
    with VOL.batch_upload(force=True) as batch:
        for name, path in files.items():
            batch.put_file(path, f"runs/{CAMPAIGN}/modal_post_pickup/{args.run}/inputs/{name}")
    with modal.enable_output(), APP.run(detach=True):
        call = adapter_pilot.spawn(args.run, digests, 293271, time.time() + 650)
        record.write_text(json.dumps({"call_id": call.object_id, "digests": digests}, indent=2) + "\n")
        print(json.dumps(call.get(timeout=TIMEOUT + 180)), flush=True)


if __name__ == "__main__":
    main()
