"""Provision the Daytona coordinator and dispatch detached manifest stages."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from build_e2b_template import modal_credentials
from cloud_common import ROOT, fetch, identifier, load_environment, publish, relative, source_bundle, volume
from e2b_template import APT_PACKAGES, DOOM_ENV, PYTHON_PACKAGES, THREAD_ENVS

NAME = "doom-rl-coordinator"
REMOTE_ROOT = "/workspace/doom-rl"


def provision():
    from daytona import Daytona
    from daytona.v0 import CreateSandboxFromImageParams, Image, Resources

    credentials = {**THREAD_ENVS, **modal_credentials(), "E2B_API_KEY": os.environ["E2B_API_KEY"]}
    api = Daytona().v0
    sandbox = next((item for item in api.list() if item.name == NAME), None)
    if sandbox is None:
        image = Image.base("python:3.13").run_commands(
            f"apt-get update && apt-get install -y {' '.join(APT_PACKAGES)} && rm -rf /var/lib/apt/lists/*",
            "python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu",
            f"python -m pip install --no-cache-dir {' '.join(PYTHON_PACKAGES)} 'e2b>=2.49.0' python-dotenv",
            f"python -m pip install --no-cache-dir {shlex.quote(DOOM_ENV)}",
        )
        sandbox = api.create(CreateSandboxFromImageParams(
            name=NAME, image=image, resources=Resources(cpu=4, memory=8, disk=10),
            auto_stop_interval=0, auto_archive_interval=0, auto_delete_interval=-1,
            env_vars=credentials, public=False,
        ), timeout=600)
    elif str(sandbox.state).lower().split(".")[-1] != "started":
        sandbox.start(timeout=180)
    print(f"Daytona coordinator {sandbox.name} ({sandbox.id})", flush=True)
    return sandbox


def execute(sandbox, command, timeout=60):
    response = sandbox.process.exec(command, timeout=timeout)
    if response.exit_code:
        raise RuntimeError(response.result)
    return response.result


def sync(sandbox):
    execute(sandbox, f"mkdir -p {REMOTE_ROOT}")
    with tempfile.TemporaryDirectory(prefix="doom-sync-") as directory:
        bundle = Path(directory) / "source.tar.gz"
        source_bundle(bundle)
        sandbox.fs.upload_file(str(bundle), f"{REMOTE_ROOT}/source.tar.gz")
    execute(sandbox, f"cd {REMOTE_ROOT} && tar -xzf source.tar.gz && rm source.tar.gz")


def supervise(manifest):
    spec = json.loads(manifest.read_text())
    generation = identifier(spec["gen_id"])
    stages = spec["stages"]
    status = dict(gen_id=generation, state="running", stages=[])
    path = manifest.with_suffix(".status.json")

    def save():
        path.write_text(json.dumps(status, indent=2) + "\n")
        publish(path, f"runs/{generation}/status.json")

    def read(path):
        try:
            return json.loads(b"".join(volume().read_file(path)))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    save()
    for stage in stages:
        runner = {"e2b": [sys.executable, "tools/e2b_fanout.py"],
                  "modal": [sys.executable, "-m", "modal", "run", "modal_fleet.py::main", "--manifest"]}[stage["runner"]]
        stage_spec = json.loads((ROOT / relative(stage["manifest"])).read_text())
        job_names = [identifier(job.get("run_id", job.get("id"))) for job in stage_spec["jobs"]]
        record = dict(runner=stage["runner"], manifest=stage["manifest"], state="running",
                      jobs={name: {"state": "queued"} for name in job_names})
        status["stages"].append(record)
        save()
        if stage["runner"] == "modal":
            sweep = json.loads((ROOT / "orchestrator/e2b_wave1.json").read_text())
            for path, local in sweep["jobs"][0]["inputs"].items():
                if path.startswith("maps/eval/"):
                    fetch(path, ROOT / relative(local))
        process = subprocess.Popen([*runner, stage["manifest"]], cwd=ROOT)
        while True:
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                code = None
            if stage["runner"] == "e2b":
                snapshot = read(f"runs/{identifier(stage_spec['gen_id'])}/jobs_status.json")
                updated = snapshot["jobs"] if snapshot else record["jobs"]
            else:
                updated = {}
                for name in job_names:
                    summary = read(f"runs/{name}/artifacts/train_summary.json")
                    evaluated = read(f"evals/{name}/metrics.json") if summary else None
                    updated[name] = {"state": "evaluated" if evaluated else "trained" if summary else "queued"}
            if updated != record["jobs"]:
                record["jobs"] = updated
                save()
            if code is not None:
                break
        record.update(state="complete" if code == 0 else "failed", exit_code=code)
        if code:
            status["state"] = "failed"
            save()
            return code
        save()
    status["state"] = "complete"
    save()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("provision", "launch", "worker", "validate"))
    parser.add_argument("manifest", nargs="?", type=Path)
    args = parser.parse_args()
    load_environment()
    if args.action == "worker":
        return supervise(args.manifest)
    sandbox = provision()
    sync(sandbox)
    if args.action == "provision":
        print(execute(sandbox, "nproc && modal volume ls doom-rl-vol-v2 >/dev/null && python -c 'import e2b, doom_env'"))
    elif args.action == "launch":
        from daytona.v0 import SessionExecuteRequest

        if args.manifest is None:
            parser.error("launch requires a coordinator manifest")
        spec = json.loads(args.manifest.read_text())
        generation = identifier(spec["gen_id"])
        for stage in spec["stages"]:
            name = relative(stage["manifest"])
            dependency = ROOT / name
            remote = f"{REMOTE_ROOT}/{name}"
            execute(sandbox, f"mkdir -p {shlex.quote(str(Path(remote).parent))}")
            sandbox.fs.upload_file(str(dependency), remote)
        remote = f"{REMOTE_ROOT}/{generation}.json"
        sandbox.fs.upload_file(str(args.manifest), remote)
        worker = (f"cd {REMOTE_ROOT} && python -u tools/remote_coord.py worker {shlex.quote(remote)} "
                  f"> {shlex.quote(generation + '.log')} 2>&1")
        sandbox.process.create_session(generation)
        result = sandbox.process.execute_session_command(generation, SessionExecuteRequest(command=worker, run_async=True))
        print(f"Started {generation} as Daytona session command {result.cmd_id}", flush=True)
    elif args.action == "validate":
        if args.manifest:
            filename = "v2_weights.pt" if args.manifest.name == "v2_weights.pt" else "v1_weights.pt"
            sandbox.fs.upload_file(str(args.manifest), f"{REMOTE_ROOT}/submission/{filename}")
        else:
            with tempfile.TemporaryDirectory(prefix="doom-validator-") as directory:
                weights = Path(directory) / "v1_weights.pt"
                fetch("runs/gen04_explore_doors/artifacts/best_weights.pt", weights)
                sandbox.fs.upload_file(str(weights), f"{REMOTE_ROOT}/submission/v1_weights.pt")
        print(execute(sandbox, f"cd {REMOTE_ROOT} && python validate.py --device cpu "
                              "&& python -m pytest -q tests",
                      timeout=240))
    return 0


if __name__ == "__main__":
    sys.exit(main())
