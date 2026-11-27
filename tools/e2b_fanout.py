"""Run a JSON job manifest on up to ten eight-vCPU E2B sandboxes."""

import argparse
import json
import os
import shlex
import tempfile
import time
from uuid import NAMESPACE_URL, uuid5
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from e2b import Sandbox

from build_e2b_template import TEMPLATE_NAME, modal_credentials
from cloud_common import identifier, load_environment, publish, relative, source_bundle
from e2b_template import THREAD_ENVS

HARD_LIMIT = 52 * 60
ROOT_IN_SANDBOX = "/tmp/doom-rl"


def dispatch(generation, job, bundle, credentials, api_key):
    run = identifier(job["id"])
    started = time.monotonic()
    detached = job.get("detach", False)
    hard_limit = min(job.get("sandbox_timeout", HARD_LIMIT), 2900 if detached else HARD_LIMIT)
    launched = False
    if job.get("expires_at", float("inf")) - time.time() <= 120:
        raise TimeoutError("Launch window closed")
    isolated=bool(job.get("arena_team") or job.get("isolated_policy"))
    create_ttl = min(hard_limit, int(job["expires_at"] - time.time())) if job.get("isolated_policy") and "sandbox_timeout" not in job else hard_limit
    sandbox = Sandbox.create(TEMPLATE_NAME, timeout=create_ttl, envs={**THREAD_ENVS, **({} if isolated else credentials)},
                             api_key=api_key, metadata={"generation": generation, "run_id": run},
                             idempotency_key=str(uuid5(NAMESPACE_URL, f"doom-rl/{generation}/{run}" + (f"/retry{job['attempt']}" if job.get("attempt") else ""))))
    try:
        if detached or job.get("hard_expiry"):
            # The service enforces this deadline even if the client disconnects immediately.
            sandbox.set_timeout(min(hard_limit, max(1, int(job["expires_at"] - time.time()))))
        sandbox.commands.run(f"mkdir -p {ROOT_IN_SANDBOX}", timeout=30)
        with bundle.open("rb") as stream:
            sandbox.files.write(f"{ROOT_IN_SANDBOX}/source.tar.gz", stream)
        sandbox.files.write(f"{ROOT_IN_SANDBOX}/job.json", json.dumps(job))
        remaining = max(1, int(min(hard_limit - (time.monotonic() - started), job.get("expires_at", float("inf")) - time.time())))
        command = (f"cd {ROOT_IN_SANDBOX} && tar -xzf source.tar.gz && "
                   f"python -u tools/e2b_worker.py {shlex.quote(generation)} job.json {remaining}")
        # The template installs the simulator and SDK in the default user's site.
        # Allow traversal for the isolated learner while keeping its own HOME.
        if isolated:
            command = "chmod o+x /home/user && " + command
        options = {"user": "root", "envs": {**credentials, "PYTHONUSERBASE": "/home/user/.local"}} if isolated else {}
        if detached:
            process = sandbox.commands.run(command, timeout=remaining, background=True, **options)
            launched = True
            return dict(state="detached", sandbox_id=sandbox.sandbox_id, pid=process.pid)
        sandbox.commands.run(command, timeout=remaining, **options, on_stdout=lambda line: print(f"[{run}] {line}", end="", flush=True))
        return dict(state="complete", sandbox_id=sandbox.sandbox_id)
    finally:
        for attempt in range(0 if launched else 3):
            try:
                sandbox.kill()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)


def fanout(manifest, *, api_key=None):
    spec = json.loads(Path(manifest).read_text())
    generation = identifier(spec["gen_id"])
    jobs = spec["jobs"]
    concurrency = spec.get("concurrency", 10)
    if not isinstance(concurrency, int) or not 1 <= concurrency <= 10:
        raise ValueError("Concurrency must be in 1–10")
    ids = [identifier(job["id"]) for job in jobs]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Provide at least one job and unique job IDs")
    for job in jobs:
        for remote, local in job.get("inputs", {}).items():
            relative(remote)
            relative(local)
    credentials = modal_credentials()
    status = {run: {"state": "queued"} for run in ids}
    with tempfile.TemporaryDirectory(prefix="doom-fanout-") as folder:
        directory = Path(folder)
        bundle = directory / "source.tar.gz"
        source_bundle(bundle)
        status_file = directory / "status.json"

        def save():
            status_file.write_text(json.dumps(dict(gen_id=generation, jobs=status), indent=2) + "\n")
            publish(status_file, f"runs/{generation}/jobs_status.json")

        save()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(dispatch, generation, job, bundle, credentials, api_key): job["id"] for job in jobs}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    status[name] = future.result()
                except Exception as error:
                    status[name] = dict(state="failed", error=type(error).__name__)
                    print(f"[{name}] {type(error).__name__}: {str(error)[:1000]}", flush=True)
                save()
    return all(item["state"] == "complete" for item in status.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--api-key-env", help="environment variable holding the project key")
    args = parser.parse_args()
    load_environment()
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        parser.error(f"{args.api_key_env} is missing")
    raise SystemExit(0 if fanout(args.manifest, api_key=api_key) else 1)
