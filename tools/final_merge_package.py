"""Validate and stage the selected championship policy as a portable submission."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import torch

from cloud_common import fetch
from final_merge_validate import ROOT, RECORD, Daytona, load_environment, validate


STAGING = ROOT / "final_submission_staging"
CHAMPIONSHIP = RECORD / "championship"
BASELINE = ROOT / "venue_handoff/baseline_0720"
TEMPERATURE = "_policy_temperature"
WEIGHTS = Path("submission/v2_weights.pt")
ARCHIVE = "cross_team_submission.zip"
SUPPORT = (Path("validate.py"), Path("docker/requirements.lock"), Path("maps/two_rooms.wad"))
HOME_MODELS = ("v0_net", "v1_spatial_net")
GATE_MODELS = HOME_MODELS + ("commute_moe", "cross_gate", "final_gate", "sanskar_policy")
FINAL_EPISODES = 3885
CONTROL_NAMES = {"B04", "Commute_B08"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def source_files(row):
    models = GATE_MODELS if row["abi"] == "gate" else HOME_MODELS
    return (Path("submission/agent.py"), Path("submission/requirements.txt"),
            *(Path(f"models/{name}.py") for name in models))


def fresh_control_winner(folder, controls):
    from final_merge_eval_metrics import panel, summarize

    panel_path = folder / "panel2.json"
    if not panel_path.is_file():
        return "B04"
    fresh = read(panel_path)
    if not CONTROL_NAMES.issubset(fresh["per_seed"]):
        return "B04"
    protocol = read(folder / "protocol.json")
    repeats = fresh["repeats"]
    if (len(set(repeats)) != protocol["unseen_count"] or len(repeats) != protocol["unseen_count"]
            or set(repeats).intersection(protocol["matched_repeats"])):
        raise ValueError("Fresh control comparison does not use the complete unseen panel")
    with (folder / "final_episodes.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    records = [row for row in records if row["checkpoint"] in CONTROL_NAMES and row["repeat"] in repeats]
    choices = [row for row in controls if row["run_id"] in CONTROL_NAMES]
    scores, digest = panel(choices, records, repeats)
    if digest != fresh["map_seed_sha256"] or any(scores[name] != fresh["per_seed"][name] for name in CONTROL_NAMES):
        raise ValueError("Fresh control comparison differs from the paired episode records")
    b08 = summarize(scores, refs=("B04",))["Commute_B08"]["paired"]["B04"]["composite"]["estimate"]
    return "Commute_B08" if b08 > 0 else "B04"


def validate_decision(report, folder, controls):
    from final_merge_eval_metrics import promote

    if report.get("complete") is True:
        if report.get("episodes") != FINAL_EPISODES or report.get("missing"):
            raise ValueError("Completed championship does not contain 3,885 episodes")
        finalists = read(folder / "finalists.json")["choices"]
        panels = read(folder / "metrics.json")["panels"]
        expected = promote([row for row in finalists if row["cohort"] != "reference"],
                           (panels["panel1"], panels["panel2"]))["winner"]
        scored = next(row for row in finalists if row["run_id"] == expected)
        if report["candidate"] != scored:
            raise ValueError("Decision checkpoint differs from the scored finalist")
    elif report.get("complete") is False:
        expected = fresh_control_winner(folder, controls)
    else:
        raise ValueError("Championship decision has no completion status")
    if report["winner"] != expected:
        raise ValueError(f"Championship evidence selects {expected}, not {report['winner']}")


def select_row(decision):
    controls = read(CHAMPIONSHIP / "controls.json")
    if decision is None:
        return next(row for row in controls if row["run_id"] == "B04")
    report = read(decision)
    winner, candidate = report["winner"], report["candidate"]
    validate_decision(report, decision.parent, controls)
    if candidate["run_id"] != winner:
        raise ValueError("Decision checkpoint does not match the winner")
    if winner in CONTROL_NAMES:
        expected = next(row for row in controls if row["run_id"] == winner)
        if candidate != expected:
            raise ValueError("Winning control differs from its frozen reference")
    else:
        expected = next(row for row in read(RECORD / "manifest.json") if row["run_id"] == winner)
        if any(candidate[key] != expected[key] for key in ("cohort", "temperature", "weights_path")):
            raise ValueError("Winning candidate differs from the training manifest")
    return candidate


def certified_source(row):
    abi = row["abi"]
    if abi not in {"home", "gate"}:
        raise ValueError(f"Unsupported winner ABI {abi}")
    source = CHAMPIONSHIP / "runtime/code" / abi
    checksum = read(CHAMPIONSHIP / "runtime_sha256.json")
    if sha(CHAMPIONSHIP / "runtime.tar.gz") != checksum["archive_sha256"]:
        raise ValueError("Frozen evaluation archive changed")
    index = checksum["files"]
    for relative in source_files(row):
        # The evaluator's recorded source takes precedence over the mutable training tree.
        key = f"code/{abi}/{relative}"
        if sha(source / relative) != index[key]:
            raise ValueError(f"Scored source changed: {key}")
    return source


def write_sources(row, source, folder):
    submission = folder / "submission"
    models = submission / "models"
    models.mkdir(parents=True)
    (submission / "__init__.py").touch()
    (models / "__init__.py").touch()
    for relative in source_files(row):
        if relative.name == "requirements.txt":
            shutil.copy2(source / relative, folder / relative)
            continue
        original = (source / relative).read_text()
        if relative.parts[0] == "models":
            body = original.replace("from models.", "from .")
            (submission / relative).write_text(body)
        else:
            body = original.replace("from models.", "from .models.")
            entry = body.index("from .models.")
            package = ('# The DevForge scorer loads this file by filename.\n'
                       'if not __package__:\n'
                       '    __package__ = "submission"\n\n')
            (folder / relative).write_text(body[:entry] + package + body[entry:])


def cpu_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(f"Expected a tensor state dictionary in {path.name}")
    return state


def certify_weights(row, source, folder):
    raw = Path(row.get("local_weights", CHAMPIONSHIP / "weights" / f"{row['run_id']}.pt"))
    if not raw.is_file():
        raw = folder.parent / "scored_checkpoint.pt"
        load_environment()
        fetch(row["weights_path"], raw)
    if sha(raw) != row["weights_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from the scored weights")
    expected = cpu_state(raw)
    expected.pop(TEMPERATURE, None)
    temperature = row["temperature"]
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Invalid deployment temperature")
    target = folder / WEIGHTS
    if row["run_id"] == "B04":
        role = read(BASELINE / "roles.json")["overall"]
        reference = BASELINE / role["source"]
        if role["run_id"] != row["source_run_id"] or role["temperature"] != temperature:
            raise ValueError("B04 differs from the certified overall policy")
        for relative in source_files(row):
            if sha(reference / relative) != sha(source / relative):
                raise ValueError(f"B04 scored source differs from the certified export: {relative}")
        if sha(reference / WEIGHTS) != role["export_sha256"]:
            raise ValueError("B04 baked weights differ from the certified export")
        shutil.copy2(reference / WEIGHTS, target)
    else:
        baked = {name: value.detach().cpu() for name, value in expected.items()}
        baked[TEMPERATURE] = torch.tensor(temperature, dtype=torch.float64)
        torch.save(baked, target)
    actual = cpu_state(target)
    if float(actual.pop(TEMPERATURE)) != temperature or actual.keys() != expected.keys():
        raise ValueError("The exported state differs from the scored policy")
    for name, value in expected.items():
        if value.dtype != actual[name].dtype or not torch.equal(value, actual[name]):
            raise ValueError(f"Export changed learned tensor {name}")
    return raw


def replay(row, source, raw, folder):
    script = ROOT / "external/faceoff_0655/replay_parity.py"
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="final-policy-replay-") as tmp:
        scratch = Path(tmp)
        original = scratch / "original"
        for relative in source_files(row):
            target = original / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
        shutil.copy2(raw, original / WEIGHTS)
        args = (sys.executable, str(script))
        wad = str(ROOT / "maps/two_rooms.wad")
        original_output = subprocess.check_output(
            (*args, str(original), wad, str(row["temperature"])), cwd=scratch,
            env=env, text=True, timeout=120,
        )
        portable_output = subprocess.check_output(
            (*args, str(folder), wad), cwd=scratch, env=env, text=True, timeout=120,
        )
    original_digest = original_output.strip().splitlines()[-1]
    if original_digest != portable_output.strip().splitlines()[-1]:
        raise ValueError("Staging changed the seeded action trace")
    return original_digest


def zip_submission(folder):
    paths = [folder / ".gitattributes", *(folder / "submission").rglob("*")]
    with zipfile.ZipFile(folder / ARCHIVE, "w", zipfile.ZIP_DEFLATED) as out:
        for path in sorted(p for p in paths if p.is_file()):
            entry = zipfile.ZipInfo(path.relative_to(folder).as_posix())
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    hashes = {path.relative_to(folder).as_posix(): sha(path) for path in paths if path.is_file()}
    with zipfile.ZipFile(folder / ARCHIVE) as archive:
        archived = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    if archived != hashes:
        raise ValueError("Staging and validator input differ")
    return hashes


def verify_lfs(folder):
    with tempfile.TemporaryDirectory(prefix="final-policy-git-") as tmp:
        repo = Path(tmp)
        with zipfile.ZipFile(folder / ARCHIVE) as archive:
            archive.extractall(repo)
        def git(*args):
            return subprocess.check_output(("git", *args), cwd=repo, text=True, stderr=subprocess.PIPE)
        git("init", "-q")
        git("lfs", "install", "--local", "--skip-repo")
        git("add", ".gitattributes", str(WEIGHTS))
        pointer = git("show", f":{WEIGHTS}")
    size = (folder / WEIGHTS).stat().st_size
    if f"oid sha256:{sha(folder / WEIGHTS)}\n" not in pointer or f"size {size}\n" not in pointer:
        raise ValueError("Git LFS did not index the exact submission weights")
    return pointer


def docker_proof(folder):
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(folder.parent),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        (sys.executable, "validate.py", "--docker", "--no-gpu"), cwd=folder,
        env=env, capture_output=True, text=True, timeout=900,
    )
    output = result.stdout + result.stderr
    (folder / "validate_docker.log").write_text(output)
    if result.returncode == 2 and "docker not found." in output:
        return {"status": "unavailable", "exit_code": result.returncode, "p99_ms": None}
    timings = re.findall(r"p99 ([\d.]+) ms", output)
    if result.returncode or not timings or max(map(float, timings)) >= 10:
        raise ValueError("Official Docker validation failed: " + output)
    return {"status": "passed", "exit_code": 0, "p99_ms": max(map(float, timings))}


def daytona_peak_ram(folder):
    output = (folder / "validate_daytona.log").read_text()
    sample = re.search(r"Peak RAM: (\d+) MB resident \(limit (\d+) MB", output)
    if not sample:
        raise ValueError("Daytona validator did not record peak RAM")
    peak, limit = map(int, sample.groups())
    if not 0 < peak <= limit:
        raise ValueError(f"Daytona peak RAM {peak} MB exceeds {limit} MB")
    return peak


def cached_receipt(row):
    receipt = STAGING / "validation.json"
    if not receipt.is_file():
        return None
    result = read(receipt)
    if (result["run_id"] != row["run_id"] or result["source_weights_sha256"] != row["weights_sha256"]
            or result["temperature"] != row["temperature"]):
        return None
    if result["local_exit_code"] or result["daytona_exit_code"] or result["daytona_p99_ms"] >= 10:
        raise ValueError("Cached validation did not meet the submission requirements")
    if sha(STAGING / ARCHIVE) != result["zip_sha256"]:
        raise ValueError("The staged archive changed after validation")
    payload = [STAGING / ".gitattributes", *(STAGING / "submission").rglob("*")]
    current = {path.relative_to(STAGING).as_posix(): sha(path) for path in payload if path.is_file()}
    if current != result["files"]:
        raise ValueError("The staged submission changed after validation")
    for rel in SUPPORT:
        if sha(STAGING / rel) != sha(ROOT / rel):
            raise ValueError(f"The staged validator support file changed: {rel}")
    if verify_lfs(STAGING) != result["git_lfs_pointer"]:
        raise ValueError("Current Git LFS pointer differs from the validated pointer")
    result["daytona_peak_ram_mb"] = daytona_peak_ram(STAGING)
    return result


def stage(row, folder):
    source = certified_source(row)
    write_sources(row, source, folder)
    raw = certify_weights(row, source, folder)
    for path in SUPPORT:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, folder / path)
    (folder / ".gitattributes").write_text("submission/*.pt filter=lfs diff=lfs merge=lfs -text\n")
    action_digest = replay(row, source, raw, folder)
    hashes = zip_submission(folder)
    lfs_pointer = verify_lfs(folder)
    load_environment()
    box = next(box for box in Daytona().v0.list() if box.name == "doom-rl-coordinator")
    local, linux = validate(folder, box)
    docker = docker_proof(folder)
    size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    if size >= 1_000_000_000:
        raise ValueError(f"Staging exceeds 1 GB: {size} bytes")
    result = dict(run_id=row["run_id"], temperature=row["temperature"], action_trace_sha256=action_digest,
                  source_weights_sha256=sha(raw), weights_sha256=hashes[str(WEIGHTS)], zip_sha256=sha(folder / ARCHIVE),
                  local_exit_code=0, local_p99_ms=local, daytona_exit_code=0, daytona_p99_ms=linux,
                  daytona_peak_ram_mb=daytona_peak_ram(folder), docker=docker,
                  staged_bytes=size, git_lfs_pointer=lfs_pointer, files=hashes)
    (folder / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def publish(folder):
    backup = folder.parent / "previous"
    if STAGING.exists():
        STAGING.rename(backup)
    try:
        folder.rename(STAGING)
    except OSError:
        if backup.exists():
            backup.rename(STAGING)
        raise


def write_ready_receipt(result, decision):
    receipt = dict(run_id=result["run_id"], weights_sha256=result["weights_sha256"],
                   zip_sha256=result["zip_sha256"], validation_sha256=sha(STAGING / "validation.json"))
    if decision is not None:
        receipt.update(decision_sha256=sha(decision), championship_complete=read(decision)["complete"])
    else:
        receipt.update(decision_sha256=None, championship_complete=False)
    target = STAGING / "package_ready.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    finalization = parser.add_mutually_exclusive_group()
    finalization.add_argument("--decision", type=Path, help="Championship promotion JSON with a winner")
    finalization.add_argument("--mark-fallback", action="store_true", help="Mark the verified B04 fallback ready")
    args = parser.parse_args()
    row = select_row(args.decision)
    result = cached_receipt(row)
    if result is None:
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".final-submission-") as tmp:
            folder = Path(tmp) / "new"
            result = stage(row, folder)
            publish(folder)
    else:
        target = STAGING / "validation.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(target)
    if args.decision is not None or args.mark_fallback:
        write_ready_receipt(result, args.decision)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
