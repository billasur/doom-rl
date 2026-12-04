"""Keep the selected ten-slot E2B projects checkpointed until a 50/50 clear."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
from threading import Lock
import time

from e2b import Sandbox, SandboxQuery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_e2b_template import modal_credentials
from cloud_common import identifier, load_environment, volume
from e2b_fanout import dispatch
from keycard_junction_audit import FIELD, change_fields, mirror
from maps.gen_wads import CARDS, TIERS, layout, textmap, write_wad

OUT = ROOT / "orchestrator/results/keycard_fleet"
THINGS = re.compile(r"thing\s*\{([^}]+)\}")
RELEASE = ROOT / "venue_handoff/billasur_submission/submission"


def pickup_start(seed):
    text = textmap(2, seed, reverse_stage="branch")
    placements = [(match, dict(FIELD.findall(match[1]))) for match in THINGS.finditer(text)]
    spawn = next(fields for _, fields in placements if fields["type"] == "1")
    key_types = {str(number) for number, _ in CARDS}
    match, _ = next((match, fields) for match, fields in placements if fields["type"] in key_types)
    thing = "thing{" + change_fields(match[1], {"x": spawn["x"], "y": spawn["y"]}) + "}"
    return text[:match.start()] + thing + text[match.end():]


def make_bundle(archive):
    with TemporaryDirectory(prefix="doom-fleet-assets-") as tmp, tarfile.open(archive, "w:gz") as tar:
        for folder in ("train", "eval", "models", "submission", "maps"):
            for path in sorted((ROOT / folder).glob("*.py")):
                tar.add(path, path.relative_to(ROOT).as_posix(), recursive=False)
        overlays = {"gate_overlay": ("models/commute_moe.py", "train/commute_moe.py"),
                    "cross_gate_overlay": ("models/cross_gate.py", "models/sanskar_policy.py", "train/cross_curriculum.py"),
                    "final_gate_overlay": ("models/final_gate.py", "train/final_gate.py")}
        for overlay, paths in overlays.items():
            for name in paths:
                tar.add(ROOT / "tools" / overlay / name, name, recursive=False)
        for name in ("arena_cpu_vector.py", "cloud_common.py", "e2b_worker.py",
                     "keycard_junction_audit.py", "keycard_junction_job.py"):
            tar.add(ROOT / "tools" / name, f"tools/{name}", recursive=False)
        tar.add(ROOT / "configs/v1.yaml", "configs/v1.yaml", recursive=False)
        for path in sorted(RELEASE.rglob("*.py")):
            tar.add(path, f"released/submission/{path.relative_to(RELEASE).as_posix()}", recursive=False)
        tar.add(RELEASE / "v2_weights.pt", "released/submission/v2_weights.pt", recursive=False)
        coach = archive.parent / "coach_initial.pt"
        if coach.is_file():
            tar.add(coach, "coach_initial.pt", recursive=False)
            qualification = coach.with_name("coach_manifest.json")
            if qualification.is_file():
                tar.add(qualification, "coach_manifest.json", recursive=False)
        cpu_density = archive.parent / "cpu_density.json"
        if cpu_density.is_file():
            tar.add(cpu_density, "cpu_density.json", recursive=False)
        tmp = Path(tmp)

        def mirrored_pair(folder, seed, text):
            for orientation, contents in (("original", text), ("mirror", mirror(text))):
                path = tmp / f"map_{seed}_{orientation}.wad"
                write_wad(path, contents)
                tar.add(path, f"{folder}/{path.name}", recursive=False)

        for index, tier in enumerate(TIERS):
            if index == 2:
                for seed in range(991000, 991096):
                    mirrored_pair(f"training_maps/{tier}", seed, textmap(2, seed))
            else:
                path = sorted((ROOT / "maps/train" / tier).glob("*.wad"))[0]
                tar.add(path, f"training_maps/{tier}/{path.name}", recursive=False)
        for seed in range(994000, 994096):
            variant = "dead_end" if len(layout(2, random.Random(seed))[0]) == 6 else "direct"
            mirrored_pair("pickup_maps", f"{seed}_{variant}", pickup_start(seed))
        for seed in range(995000, 995048):
            mirrored_pair("key_room_maps", seed, textmap(2, seed, reverse_stage="room"))
        start_seeds = (seed for seed in range(1001000, 1001200) if len(layout(2, random.Random(seed))[0]) == 6)
        for seed in list(start_seeds)[:64]:
            mirrored_pair("junction_maps", seed, textmap(2, seed, reverse_stage="junction"))
        dead_end_seeds = (seed for seed in range(1013000, 1013200) if len(layout(2, random.Random(seed))[0]) == 6)
        for seed in list(dead_end_seeds)[:64]:
            mirrored_pair("dead_end_maps", seed, textmap(2, seed, reverse_stage="dead_end"))
        for seed in range(1011000, 1011064):
            mirrored_pair("key_room_passage_maps", seed, textmap(2, seed, key_room_door=False))


def read_json(path):
    return json.loads(b"".join(volume().read_file(path)))


def profile(slot, generation, records):
    family = slot % 5
    related = [row for row in records if row["slot"] % 5 == family]
    workers = (8, 12, 16)[slot // 5 % 3]
    if generation >= 2 and related and slot % 4:
        fastest = max(related, key=lambda row: row["fps"])
        workers = fastest["profile"]["workers"]
    return {"workers": workers, "learner_threads": 2 if workers <= 8 else 3,
            "drills": (.25, .50, .70, .40, .55)[family],
            "shaping": (12, 18, 20, 14, 26)[family],
            "heads": family == 3 and generation == 1, "anchor": family != 4,
            "lr": (1e-4, 1.5e-4, 2e-4, 1.2e-4, 2e-4)[family] / (1 if generation == 1 else 1.4)}


def rank(row):
    fused, specialist = row["fused"], row["specialist"]
    return (fused["clears"], fused["unlocks"], fused.get("lock_approaches", 0), fused["pickups"],
            -fused["dead_end"], specialist["clears"], specialist["unlocks"])


def full_clear(row):
    return row.get("fused_fresh", {}).get("clears") == 50


def restore_point(prefix):
    try:
        marker = read_json(f"{prefix}/recovery/checkpoint.json")
    except FileNotFoundError:
        return None
    return {"checkpoint": f"{prefix}/recovery/state.pt", "sha256": marker["sha256"],
            "bytes": marker["bytes"]}


def read_segment(campaign, slot, generation):
    prefix = f"runs/{campaign}/s{slot:02}_g{generation:03}"
    result = read_json(f"{prefix}/segment.json")
    return {**result, "prefix": prefix, "slot": slot, "generation": generation}


def wait_for_previous(campaign, slot, record, smoke):
    generation = record["generation"]
    prefix = f"runs/{campaign}/s{slot:02}_g{generation:03}"
    expiry = record["since"] + (480 if smoke else 1260) + 30
    while True:
        try:
            status = read_json(f"{prefix}/status.json")
        except FileNotFoundError:
            status = None
        if status and status["state"] != "running":
            if status["state"] == "complete":
                return read_segment(campaign, slot, generation), None
            break
        remaining = expiry - time.time()
        if remaining <= 0:
            break
        time.sleep(min(15, remaining))
    return None, restore_point(prefix)


def retire_previous(campaign, slot, generation, key):
    run = f"s{slot:02}_g{generation:03}"
    query = SandboxQuery(metadata={"generation": campaign, "run_id": run})
    for sandbox in Sandbox.list(query=query, api_key=key).next_items():
        if sandbox.metadata.get("generation") == campaign and sandbox.metadata.get("run_id") == run:
            Sandbox.connect(sandbox.sandbox_id, api_key=key).kill()


def launch(key, campaign, bundle, credentials, slot, generation, settings, parent, smoke):
    run = f"s{slot:02}_g{generation:03}"
    inputs = {}
    if parent:
        path = parent.get("checkpoint") or f"{parent['prefix']}/training/state.pt"
        inputs[path] = "resume/state.pt"
    spec = dict(id=run, seed=984100 + 1009 * generation + slot, profile=settings, resume=parent,
                steps=512 if smoke else 120_000 if generation == 1 else 210_000,
                seconds=90 if smoke else 780, smoke=smoke)
    timeout = 480 if smoke else 1260
    job = dict(id=run, argv=["python", "-u", "tools/keycard_junction_job.py", json.dumps(spec, separators=(",", ":"))],
               isolated_policy=True, hard_expiry=True, sandbox_timeout=timeout, expires_at=time.time() + timeout,
               checkpoint="training/state.pt", inputs=inputs)
    try:
        dispatch(campaign, job, bundle, credentials, key)
    except Exception:
        prefix = f"runs/{campaign}/{run}"
        try:
            status = read_json(f"{prefix}/status.json")
        except Exception:
            status = None
        if status is None or status["state"] != "complete":
            raise
    return read_segment(campaign, slot, generation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=identifier)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--projects", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--adopt-live", action="store_true", help="Reconcile and release leases from an interrupted controller")
    args = parser.parse_args()
    load_environment()
    projects = tuple(dict.fromkeys(args.projects))
    suffixes = ("", "_2", "_3")
    keys = {project - 1: os.environ["E2B_API_KEY" + suffixes[project - 1]] for project in projects}
    if len({hashlib.sha256(key.encode()).digest() for key in keys.values()}) != len(keys):
        raise ValueError("Expected distinct E2B credentials for each selected project")
    slots = [10 * project + lane for project in keys for lane in range(10)]
    work = OUT / args.campaign
    work.mkdir(parents=True, exist_ok=True)
    archive = work / "source.tar.gz"
    state_file = work / "state.json"
    credentials = modal_credentials()
    with (work / "controller.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if archive.exists() and state_file.exists():
            state = json.loads(state_file.read_text())
        else:
            make_bundle(archive)
            state = {"campaign": args.campaign, "running": {}, "segments": [], "errors": [],
                     "recovery": {}, "target": None}
        state.setdefault("recovery", {})
        lock = Lock()
        blocked_projects = set()

        def save():
            temp = state_file.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2) + "\n")
            temp.replace(state_file)

        def lane(slot):
            project = slot // 10
            consecutive_errors = 0
            transport_errors = 0
            with lock:
                previous = state["running"].get(str(slot))
            if previous:
                record, checkpoint = wait_for_previous(args.campaign, slot, previous, args.smoke)
                if args.adopt_live:
                    try:
                        retire_previous(args.campaign, slot, previous["generation"], keys[project])
                    except Exception as error:
                        print(f"Slot {slot:02} could not release its prior lease ({type(error).__name__})", flush=True)
                with lock:
                    state["running"].pop(str(slot))
                    if record is None:
                        state["errors"].append({"slot": slot, "generation": previous["generation"],
                                                "error": "ExpiredPreviousLease"})
                        if checkpoint:
                            state["recovery"][str(slot)] = checkpoint
                    else:
                        state["segments"].append(record)
                        if full_clear(record):
                            state["target"] = record
                    save()
            while True:
                with lock:
                    if (work / "STOP").exists() or state["target"] or project in blocked_projects:
                        return
                    own = [row for row in state["segments"] if row["slot"] == slot]
                    failures = [row for row in state["errors"] if row["slot"] == slot]
                    generation = 1 + len(own) + len(failures)
                    contenders = [row for row in state["segments"] if row["slot"] % 5 == slot % 5]
                    parent = state["recovery"].get(str(slot))
                    if parent is None and own:
                        parent = max(contenders, key=rank) if slot % 3 else own[-1]
                    if parent is not None and "checkpoint" not in parent:
                        parent = {"checkpoint": f"{parent['prefix']}/training/state.pt",
                                  "sha256": parent.get("state_sha256")}
                    settings = profile(slot, generation, state["segments"])
                    state["running"][str(slot)] = {"generation": generation, "project": project + 1,
                                                   "since": time.time()}
                    save()
                try:
                    record = launch(keys[project], args.campaign, archive, credentials, slot, generation,
                                    settings, parent, args.smoke)
                except Exception as error:
                    message = str(error)
                    detail = message.lower()
                    terminal = any(word in detail for word in ("402", "credit", "401", "403", "invalid api key"))
                    checkpoint = None
                    if not terminal:
                        try:
                            checkpoint = restore_point(f"runs/{args.campaign}/s{slot:02}_g{generation:03}")
                        except Exception as recovery_error:
                            print(f"Slot {slot:02} checkpoint lookup failed: {type(recovery_error).__name__}", flush=True)
                    with lock:
                        state["running"].pop(str(slot))
                        state["errors"].append({"slot": slot, "generation": generation,
                                                "error": type(error).__name__, "detail": message[:350]})
                        if terminal:
                            blocked_projects.add(project)
                        if checkpoint:
                            state["recovery"][str(slot)] = checkpoint
                        save()
                    print(f"Slot {slot:02} attempt {generation} failed: {type(error).__name__} {message[:180]}", flush=True)
                    if args.smoke or terminal:
                        return
                    if "connection reset" in detail:
                        consecutive_errors = 0
                        transport_errors += 1
                        time.sleep(min(12 * transport_errors, 108) + random.uniform(0, 12))
                        continue
                    transport_errors = 0
                    consecutive_errors += 1
                    if consecutive_errors >= 3:
                        return
                    time.sleep(12 * consecutive_errors)
                    continue
                with lock:
                    state["running"].pop(str(slot))
                    state["recovery"].pop(str(slot), None)
                    state["segments"].append(record)
                    if full_clear(record):
                        state["target"] = record
                    save()
                print(json.dumps(record), flush=True)
                if args.smoke:
                    return
                consecutive_errors = 0
                transport_errors = 0

        if args.smoke:
            lane(slots[0])
            if not state["segments"]:
                raise SystemExit(1)
            return
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            list(pool.map(lane, slots))
        if not state["target"] and not (work / "STOP").exists():
            raise SystemExit("Training fleet stopped without a confirmed 50/50 checkpoint")


if __name__ == "__main__":
    main()
