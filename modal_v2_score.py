"""Score extra v2 T4 experiments on the same maps and score used by E2B."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# Modal imports this entry point before it runs subprocesses from the image's source directory.
if (Path("/root/repo") / "modal_fleet.py").is_file():
    sys.path.insert(0, "/root/repo")

from modal_fleet import DATA, REPO, ROOT, identifier, image, vol, volume_path

app = modal.App("doom-rl-v2-score")


@app.function(image=image, volumes={"/data": vol}, cpu=4.0, memory=8192, timeout=1200,
              scaledown_window=2)
def score(job):
    vol.reload()
    name = identifier(job["run_id"])
    artifacts = DATA / "runs" / name / "artifacts"
    result = DATA / "runs" / name / "competition_eval"
    if source := job.get("score_snapshot"):
        weights = volume_path(source, "runs")
        marker = json.loads((weights / "snapshot.json").read_text())
        step = marker["step"]
        current_weights, best_weights = weights / "weights.pt", None
        result /= identifier(weights.name)
    else:
        summary = json.loads((artifacts / "train_summary.json").read_text())
        step = summary["global_step"]
        current_weights, best_weights = artifacts / "final_weights.pt", artifacts / "best_weights.pt"
    result.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((REPO / "orchestrator/e2b_wave1.json").read_text())["jobs"][0]["inputs"]
    inputs = {remote: local for remote, local in inputs.items() if not remote.startswith("runs/")}
    inputs["maps/two_rooms.wad"] = "maps/two_rooms.wad"
    with tempfile.TemporaryDirectory(prefix="doom-score-") as directory:
        folder = Path(directory)
        for remote, local in inputs.items():
            target = folder / local
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DATA / remote, target)
        shutil.copyfile(current_weights, folder / "runtime/weights.pt")
        command = [sys.executable, str(REPO / "tools/v2_night_eval.py"), name, str(step)]
        if best_weights is not None:
            shutil.copyfile(best_weights, folder / "runtime/best_weights.pt")
            command.append("--extra-checkpoint")
        subprocess.run(command,
                       cwd=REPO, env={**os.environ, "DOOM_OUTPUT": str(result),
                                     "DOOM_EVAL_ROOT": str(folder), "PYTHONPATH": str(REPO),
                                     "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                       check=True)
    vol.commit()
    return json.loads((result / "report.json").read_text())


@app.local_entrypoint()
def main(manifest: str):
    spec = json.loads(Path(manifest).read_text())
    reports = list(score.map(spec["jobs"]))
    output = ROOT / "orchestrator/results" / identifier(spec["gen_id"]) / "competition_eval.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2) + "\n")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(output, f"runs/{spec['gen_id']}/competition_eval.json")
    print(output, flush=True)
