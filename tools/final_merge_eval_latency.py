"""Run paired one-CPU timing on the existing Daytona coordinator."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as wall_clock
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
import uuid
from zoneinfo import ZoneInfo

from daytona import Daytona
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloud_common import ROOT, identifier, load_environment
from final_merge_eval_inputs import OUT, CACHE, PANEL1, load, sha
from final_merge_eval_metrics import write

REFERENCES = ("B04", "Commute_B08", "Sanskar")
PROBE = Path(__file__).with_name("final_merge_eval_latency_probe.py")


def weights_path(choice):
    return CACHE / (identifier(choice["run_id"]) + ".pt")


def export(choice, root, files):
    name, abi = choice["run_id"], choice["abi"]
    dest = root / identifier(name)
    dest.mkdir()
    raw = weights_path(choice)
    if sha(raw) != choice["weights_sha256"]:
        raise ValueError("Source weight mismatch: " + name)
    prefix = f"code/{abi}/"
    originals = {}
    for path, expected in files.items():
        if not path.startswith(prefix):
            continue
        relative = Path(path).relative_to(prefix)
        if abi == "sanskar":
            if relative != Path("native/agent.py"):
                continue
            target = dest / "submission/agent.py"
        elif relative.parts[0] in ("models", "submission"):
            target = dest / relative
        else:
            continue
        source = OUT / "runtime" / path
        if sha(source) != expected:
            raise ValueError("Frozen evaluator source changed: " + path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        originals[path] = expected
    if not (dest / "submission/agent.py").is_file():
        raise FileNotFoundError("Scored agent source is missing for " + name)
    if abi == "sanskar":
        path = dest / "submission/weights/policy.pt"
        path.parent.mkdir()
        shutil.copy2(raw, path)
        source = Path(choice["code_root"]) / "submission/requirements.txt"
        shutil.copy2(source, dest / "submission/requirements.txt")
    else:
        state = torch.load(raw, map_location="cpu", weights_only=True)
        state["_policy_temperature"] = torch.tensor(choice["temperature"], dtype=torch.float64)
        path = dest / "submission/v2_weights.pt"
        torch.save(state, path)
    for relative in ("maps/two_rooms.wad", "docker/requirements.lock", "validate.py"):
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return dict(run_id=name, original_sha256=choice["weights_sha256"], exported_sha256=sha(path),
                temperature=choice["temperature"], sources=originals)

def p99_block_bootstrap(samples,draws):
    ordered=np.sort(np.concatenate(samples))
    distributions=np.stack([np.searchsorted(np.sort(v),ordered,side="right") for v in samples])
    n=len(samples)
    weights=np.stack([(draws==i).sum(axis=1) for i in range(n)],axis=1)
    count=weights@np.array([len(v) for v in samples])
    target=np.floor((count-1)*.99+.5).astype(int)+1
    lo=np.zeros(len(draws),dtype=int);hi=np.full(len(draws),len(ordered)-1,dtype=int)
    while np.any(lo<hi):
        mid=(lo+hi)//2;above=(weights*distributions[:,mid].T).sum(axis=1)>=target
        hi=np.where(above,mid,hi);lo=np.where(above,lo,mid+1)
    return float(ordered[int((len(ordered)-1)*.99+.5)]),ordered[lo]


def summarize(data,panels):
    result={}
    for label,reps in panels.items():
        draws=np.random.default_rng(724065).integers(len(reps),size=(12000,len(reps)))
        estimates={n:p99_block_bootstrap([np.array(samples[str(r)]) for r in reps],draws) for n,samples in data["samples"].items()}
        result[label]={}
        for name,(point,boot) in estimates.items():
            result[label][name]=dict(estimate=point,ci95=np.quantile(boot,[.025,.975]).tolist(),paired={})
            for ref in REFERENCES:
                base,other=estimates[ref]
                result[label][name]["paired"][ref]=dict(estimate=point-base,ci95=np.quantile(boot-other,[.025,.975]).tolist())
    return result


def verify(data, names, repeats):
    expected = {str(repeat) for repeat in repeats}
    if set(data["samples"]) != set(names) or set(data["traces"]) != expected:
        raise ValueError("Timing policy or replay inventory differs from the manifest")
    for name, samples in data["samples"].items():
        if set(samples) != expected:
            raise ValueError("Missing timing repeat for " + name)
        for repeat, elapsed in samples.items():
            if len(elapsed) != data["traces"][repeat]["steps"] or not np.all(np.isfinite(elapsed) & (np.array(elapsed) > 0)):
                raise ValueError("Incomplete timing block for " + name)


def execute(field, panels, deadline, controls):
    digests = load(OUT / "runtime_sha256.json")
    if sha(OUT / "runtime.tar.gz") != digests["archive_sha256"]:
        raise ValueError("Evaluator archive differs from its frozen hash")
    names = [choice["run_id"] for choice in field]
    repeats = [repeat for panel in panels.values() for repeat in panel]
    expected = {"reference": 3} if controls else {"reference": 3, "2-expert": 2, "3-expert": 2}
    if Counter(choice["cohort"] for choice in field) != expected or len(names) != len(set(names)):
        raise ValueError("Unexpected latency field")
    if not set(REFERENCES).issubset(names) or len(repeats) != len(set(repeats)):
        raise ValueError("Missing controls or overlapping repeat ranges")
    stage = "latency_controls" if controls else "latency"
    with tempfile.TemporaryDirectory(prefix="doom-daytona-latency-") as temporary:
        root = Path(temporary) / "payload"
        root.mkdir()
        with ThreadPoolExecutor(4) as pool:
            exports = list(pool.map(lambda choice: export(choice, root, digests["files"]), field))
        write(root / "manifest.json", dict(names=names, repeat_ids=repeats,
                                            exports=exports, deadline=deadline))
        shutil.copy2(PROBE, root / "probe.py")
        probe_sha = sha(root / "probe.py")
        bundle = Path(temporary) / "latency.tar.gz"
        with tarfile.open(bundle, "w:gz", compresslevel=1) as archive:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    archive.add(file, arcname=file.relative_to(root), recursive=False)
        bundle_sha = sha(bundle)
        box = next(box for box in Daytona().v0.list() if box.name == "doom-rl-coordinator")
        if str(box.state).lower().split(".")[-1] != "started":
            raise RuntimeError("Existing Daytona coordinator is unavailable")
        remote = "/tmp/doom-final-merge-latency-" + uuid.uuid4().hex
        box.fs.upload_file(str(bundle), remote + ".tgz")
        remaining = int(deadline - time.time())
        if remaining < 25:
            raise TimeoutError("Daytona timing would overlap the reserved validation window")
        budget = min(remaining - 5, 350)
        command = (f'mkdir -p {remote}/home && tar xzf {remote}.tgz -C {remote} && cd {remote} && '
                   f'env -i PATH="$PATH" HOME={remote}/home OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                   f'OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 timeout --kill-after=2s {budget}s '
                   f'python -u probe.py {remote}')
        response = box.process.exec(command, timeout=budget + 4)
        if response.exit_code:
            raise RuntimeError("Daytona timing failed:\n" + response.result)
        raw = box.fs.download_file(remote + "/timings.json")
    data = json.loads(raw)
    verify(data, names, repeats)
    raw_path = OUT / (stage + "_observations.json")
    temporary = raw_path.with_suffix(".json.tmp")
    temporary.write_bytes(raw)
    temporary.replace(raw_path)
    report = dict(official_validate=data["official"], cpu=data["cpu"], environment=data["environment"],
                  protocol=data["observations"], replay_blocks=data["traces"], sample_unit="milliseconds",
                  CI_unit="pooled IPC p99; 12,000 paired whole-repeat bootstrap draws",
                  raw_daytona_sha256=hashlib.sha256(raw).hexdigest(), raw_local_sha256=sha(raw_path),
                  probe_sha256=probe_sha, bundle_sha256=bundle_sha,
                  evaluator_archive_sha256=digests["archive_sha256"],
                  exports=exports, panels=summarize(data, panels))
    write(OUT / (stage + ".json"), report)
    for label, timing in report["panels"].items():
        print(label, {name: (round(item["estimate"], 3), [round(x, 3) for x in item["ci95"]])
                      for name, item in timing.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", help="time the three matched reference policies")
    parser.add_argument("--wait", action="store_true", help="wait for the frozen finalists and local weights")
    parser.add_argument("--deadline", default="09:08:00", help="latest time to use Daytona, in IST")
    args = parser.parse_args()
    load_environment()
    zone = ZoneInfo("Asia/Kolkata")
    deadline = datetime.combine(datetime.now(zone).date(), wall_clock.fromisoformat(args.deadline), zone).timestamp()
    if args.controls:
        execute(load(OUT / "controls.json"), {"panel1": PANEL1}, deadline, controls=True)
        return

    finalists = OUT / "finalists.json"
    reveal = OUT / "seed_reveal.json"
    while time.time() < deadline - 25:
        if finalists.is_file() and reveal.is_file():
            field = load(finalists)["choices"]
            if all(weights_path(choice).is_file() for choice in field):
                fresh = load(reveal)["repeats"]
                if len(fresh) != 5:
                    raise ValueError("Expected exactly five held-out timing repeats")
                execute(field, {"panel1": PANEL1, "panel2": fresh}, deadline, controls=False)
                return
        if not args.wait:
            raise FileNotFoundError("Frozen finalists, unseen repeat reveal, or cached finalist weights are missing")
        time.sleep(2)
    raise TimeoutError("Finalist inputs arrived too late for the reserved Daytona testing window")


if __name__ == "__main__":
    main()
