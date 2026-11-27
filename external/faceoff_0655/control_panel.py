"""Evaluate the unmodified submission at its shipped temperature on the referee panel."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "tools").is_dir() else HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import wave1_eval
from championship_eval import suite
from v2_night_eval import proxy
from doom_env import action_space, observation_space
from importlib.util import module_from_spec, spec_from_file_location

WEIGHTS = "0407a610c015e797081bbc4d280f6394e3edb8b3baadc89a4ae3833027faddc5"


def init(submission):
    wave1_eval.initialize({})
    spec = spec_from_file_location("sanskar_policy", submission / "agent.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.TEMPERATURE == 0.8
    wave1_eval._AGENT = module.DoomAgent(observation_space(), action_space(), "cpu")
    # The referee enables both image buffers through its depth flag. This export consumes RGB.
    wave1_eval._AGENT.depth = wave1_eval._AGENT.use_rgb
    wave1_eval._ACTIVE = "0"


def episode(job):
    row = wave1_eval.evaluate(job)
    if wave1_eval._AGENT.reported:
        raise RuntimeError("The external agent raised an inference exception")
    row["competition_proxy"] = proxy(row)
    row["events"] = [e for e in row["events"] if e["event"] in ("key_pickup","unlock","sector_transition","branch_return")]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("parts", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source = HERE / "control"
    if not source.exists():
        source = HERE.parent / "sanskar_run/submission"
    if hashlib.sha256((source / "weights/policy.pt").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Weight mismatch")
    work = HERE / f"panel-{args.index}"
    work.mkdir(exist_ok=True)
    asset = HERE / "champ_eval.tar.gz"
    if hashlib.sha256(asset.read_bytes()).hexdigest() != "993ff0564e8d28f3c3382de3987c22116e12784be4eccdd41168d3e4193566a1":
        raise ValueError("Panel asset mismatch")
    with tarfile.open(asset) as tar:
        tar.extractall(work, filter="data")
    games = suite(work)
    jobs = [("0", 0.8, repeat, *game) for repeat in (1280,1281,*range(1300,1310)) for game in games]
    jobs = jobs[args.index::args.parts]
    if args.smoke:
        jobs = jobs[:1]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init, initargs=(source,)) as pool:
        with (work / "episodes.jsonl").open("w", buffering=1) as out:
            for row in pool.map(episode, jobs):
                print(json.dumps(row, allow_nan=False), file=out)
