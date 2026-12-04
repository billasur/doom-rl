"""Recover one merged candidate's paired commute evaluation from frozen inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from arena_policy_source import snapshot
from arena_scoring import score_panels
from championship_eval import suite
from championship_metrics import check_common_panels
from cloud_common import fetch, load_environment
from commute_funnel import FINAL_REPEATS, SCREEN_MAPS, SCREEN_REPEATS, best_screen, digest, screen, temperatures
from e2b_template import THREAD_ENVS
from v2_night_eval import proxy

GATE = "b0f5343c2a0dae770d1f5eba260a594610524f50ab34be3e20727dde095483cc"
SOURCE = f"runs/commute_finale/inference_source/{GATE}.tar.gz"
TRAINERS = ("commute_moe_3", *(f"arena_a_r4_{i:02d}" for i in range(1, 9)))
FROZEN = {
    HERE / "champ_eval.tar.gz": "993ff0564e8d28f3c3382de3987c22116e12784be4eccdd41168d3e4193566a1",
    HERE / "panel-source.tar.gz": "c2bc7aa1771160f601aed0ff1f873f45a1465e37459a93f05fe7de8bc987d3d9",
    HERE / "arrival_home_episodes.jsonl": "5476aa356464239c9efab2e80c5ab6966b106e5378a29ebedfdbe9f2801331a9",
    HERE / "arrival_sanskar_episodes.jsonl": "4f7bcaf62d5ca955700e2493d2514996bdfee1a5eafa672791cbe029b51d3bd8",
    ROOT / "maps/two_rooms.wad": "24f8fe53389a76c07ee09c3d25aa136d3fc95ad0e1c07357ee43082a65ac352a",
    ROOT / "tools/arena_eval_shard.py": "3b1ce6820ef1ab2983f155a8b47f4579306913e349f95d937d83ded8e016ee03",
    ROOT / "tools/arena_scoring.py": "d3eded217156454b9cb77ba1da0d487acafd42a13b03576e2eaeb42a76467233",
}
EVAL_CODE = ("tools/wave1_eval.py", "tools/championship_eval.py", "tools/v2_night_eval.py",
             "eval/eval_suite.py", "eval/progression.py", "maps/gen_wads.py", "maps/pool.py",
             "train/universal_reward.py")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def dump(path, value):
    write(path, json.dumps(value, indent=2, allow_nan=False).encode())


def identity(row):
    return tuple(row[k] for k in ("suite", "tier", "wad", "map", "repeat", "seed"))


def frozen_inputs():
    for path, checksum in FROZEN.items():
        if sha(path) != checksum:
            raise ValueError(f"Frozen artifact changed: {path}")
    controls = read(HERE / "arrival_controls.json")
    panels = []
    for side in ("home", "sanskar"):
        choice = controls[side]
        rows = records(HERE / f"arrival_{side}_episodes.jsonl")
        score = paired_score(choice, rows)
        if score["composite_score"] != choice["composite_score"] or score["real_per_map"] != choice["real_per_map"]:
            raise ValueError(f"Control scores changed for {side}")
        panels.append({identity(r) for r in rows})
    if panels[0] != panels[1]:
        raise ValueError("Standalone controls used different episodes")
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        with tarfile.open(HERE / "champ_eval.tar.gz") as bundle:
            bundle.extractall(work, filter="data")
        games = [(s, tier, wad.name, m) for s, wad, m, tier in suite(work)]
    return panels[0], games


def paired_score(choice, rows, reference=None):
    check_common_panels([choice], rows, 10, [choice["temperature"]], FINAL_REPEATS[0])
    if reference is not None and {identity(r) for r in rows} != reference:
        raise ValueError("Candidate and controls used different maps or seeds")
    if any("events" in r and r["competition_proxy"] != proxy(r) for r in rows):
        raise ValueError("Stored proxy differs from original episode scorer")
    return score_panels([choice], rows, 10, [choice["temperature"]])[0]


def payload(bundle_path, code, weights):
    with tarfile.open(bundle_path, "w:gz") as bundle, tarfile.open(HERE / "panel-source.tar.gz") as frozen:
        for name in EVAL_CODE:
            member = frozen.getmember(name)
            bundle.addfile(member, frozen.extractfile(member))
        for name in ("tools/arena_eval_shard.py", "maps/two_rooms.wad"):
            bundle.add(ROOT / name, arcname=name)
        bundle.add(HERE / "champ_eval.tar.gz", arcname="runtime/eval.tar.gz")
        bundle.add(code, arcname=f"runtime/{GATE}.tar.gz")
        bundle.add(weights, arcname="runtime/0.pt")


def command(tasks, weights_sha):
    policy = {"0": {"policy": f"runtime/{GATE}.tar.gz", "weight": "runtime/0.pt", "sha256": weights_sha}}
    args = [json.dumps(tasks), json.dumps(policy)]
    return "DOOM_OUTPUT=$PWD PYTHONPATH=$PWD python tools/arena_eval_shard.py " + shlex.join(args)


def dispatch(tasks, count, bundle, checksum, stage, folder):
    """Cache each returned shard under its checkpoint and exact task signature."""
    from e2b import Sandbox
    if not tasks:
        return []
    if count == 0:
        raise RuntimeError(f"{stage} requires {len(tasks)} more episodes; --boxes controls E2B dispatch")
    def run_part(spec):
        i, jobs = spec
        job_digest = hashlib.sha256(json.dumps(jobs).encode()).hexdigest()
        cache = folder / f"{stage}-{checksum}-{job_digest}.jsonl"
        if not cache.is_file():
            keys = [os.environ[k] for k in ("E2B_API_KEY", "E2B_API_KEY_2", "E2B_API_KEY_3") if os.environ.get(k)]
            if not keys:
                raise ValueError("No E2B account key configured")
            box = Sandbox.create("doom-rl-cpu", api_key=keys[i % len(keys)], timeout=1100, envs=THREAD_ENVS,
                                 metadata={"generation": "merged-arrival-fallback", "run_id": folder.name})
            try:
                box.files.write("/tmp/arrival.tgz", bundle.read_bytes())
                box.commands.run("mkdir /tmp/arrival && cd /tmp/arrival && tar xzf /tmp/arrival.tgz && "
                                 + command(jobs, checksum), timeout=1020)
                raw = box.files.read("/tmp/arrival/episodes.jsonl", format="bytes")
                if len(raw.splitlines()) != len(jobs):
                    raise ValueError(f"Incomplete {stage} shard")
                write(cache, raw)
            finally:
                box.kill()
        return records(cache)
    parts = [(i, tasks[i::count]) for i in range(min(count, len(tasks)))]
    with ThreadPoolExecutor(len(parts)) as pool:
        return [r for group in pool.map(run_part, parts) for r in group]


def main(args):
    load_environment()
    reference, games = frozen_inputs()
    folder = args.output / args.run_id
    folder.mkdir(parents=True, exist_ok=True)
    def get(name, optional=False):
        path = folder / "volume" / name
        source = args.volume_dir / name if args.volume_dir else None
        if source is not None:
            if source.is_file():
                return source
            if optional:
                return None
            raise FileNotFoundError(source)
        try:
            fetch(name, path)
        except FileNotFoundError:
            if optional:
                return None
            raise
        return path
    name = args.run_id
    gpu = name == "commute_moe_3"
    prefix = f"runs/{name}/artifacts" if gpu else f"runs/e2b_wave4/{name}/training"
    summary = read(get(prefix + "/train_summary.json"))
    if (summary["run_id"] != name or not summary.get("frozen_experts_equal") or
            summary.get("gate_delta_l2", 0) <= 0 or summary.get("route_delta_l2", 0) <= 0):
        raise ValueError("Missing trained gate or frozen-expert evidence")
    weights_path = prefix + "/final_weights.pt"
    weight = get(weights_path)
    checksum = sha(weight)
    screen_path = get("runs/commute_finale/commute_screen.json", optional=True)
    reg = read(screen_path) if screen_path else {}
    screens = [r for r in reg.get("gpu", []) + reg.get("e2b", []) if r["run_id"] == name]
    if not screens and not gpu:
        self_path = get(f"runs/e2b_wave4/{name}/commute_screen.json", optional=True)
        if self_path:
            self_report = read(self_path)
            if self_report.get("complete"):
                screens = [best_screen(self_report)]
    temps = temperatures(read(ROOT / "orchestrator/results/arena/round_3/decision.json"))
    choice = dict(run_id=name, step=summary["global_step"], weights_path=weights_path,
                  state_path=prefix + "/state.pt", weights_sha256=checksum,
                  family="moe", team="L4" if gpu else "E2B", best=False,
                  policy_digest=GATE, policy_volume_path=SOURCE, standalone_certified=False)
    if screens:
        row, = screens
        if (row["weights_sha256"] != checksum or row.get("policy_digest", GATE) != GATE or
                row["temperature"] not in temps or row["run_id"] != name):
            raise ValueError("Screen differs from the trained gate")
    code = get(SOURCE, optional=True)
    source_available = code is not None
    if not source_available:
        if snapshot(HERE / "gate-r3", folder) != GATE:
            raise ValueError("Rehearsed gate source changed")
        code = folder / f"{GATE}.tar.gz"
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        with tarfile.open(code) as tar:
            tar.extractall(tmp / "source", filter="data")
        if snapshot(tmp / "source", tmp) != GATE:
            raise ValueError("Remote policy source differs from the frozen gate")
        bundle = tmp / "scorer.tar.gz"
        payload(bundle, code, weight)
        if not screens:
            jobs = [("0", t, r, m) for t in temps for r in SCREEN_REPEATS for m in SCREEN_MAPS]
            scored = screen(choice, dispatch(jobs, args.boxes, bundle, checksum, "screen", folder), temps)
            dump(folder / "fallback_screen.json", scored)
            row = best_screen(scored)
        choice["temperature"] = row["temperature"]
        t = choice["temperature"]
        all_jobs = {(*game, repeat): ("0", t, repeat, m)
                    for repeat in FINAL_REPEATS for m, game in enumerate(games)}
        existing = []
        report_file = get("runs/commute_finale/commute_finale_10seed.json", optional=True)
        if report_file:
            report = read(report_file)
            for index, other in enumerate(report["choices"]):
                if other["run_id"] != name:
                    continue
                if (other["weights_sha256"], other["policy_digest"], other["temperature"]) != (checksum, GATE, t):
                    raise ValueError("Arrival bracket names a different checkpoint or temperature")
                episodes = get(report["episode_volume_path"], optional=True)
                if episodes:
                    existing = [dict(r, checkpoint="0") for r in records(episodes) if str(r["checkpoint"]) == str(index)]
                break
        for r in existing:
            key = identity(r)
            if r["temperature"] != t or key not in reference or key[:-1] not in all_jobs:
                raise ValueError("Invalid or duplicate official episode")
            del all_jobs[key[:-1]]
        rows = existing + dispatch(list(all_jobs.values()), args.boxes, bundle, checksum, "arrival", folder)
    score = paired_score(choice, rows, reference)
    write(folder / "episodes.jsonl", b"".join((json.dumps(r, allow_nan=False) + "\n").encode() for r in rows))
    dump(folder / "score.json", score)
    dump(folder / "provenance.json", dict(official_episodes=len(existing), independent_episodes=len(rows)-len(existing),
         screen_source="published" if screens else "independent", source_on_volume=source_available,
         source_local=str(code), panel_digest=digest(rows), freeze_sha256=FROZEN[HERE / "champ_eval.tar.gz"]))
    print(json.dumps({k: score[k] for k in ("run_id", "temperature", "composite_score", "real_sum")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, choices=TRAINERS)
    parser.add_argument("--boxes", type=int, default=0, choices=range(9))
    parser.add_argument("--output", type=Path, default=HERE / "fallback")
    parser.add_argument("--volume-dir", type=Path, help="Use an existing local mirror of the volume")
    main(parser.parse_args())
