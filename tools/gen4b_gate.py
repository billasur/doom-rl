"""Read the CPU and Linux gates before preparing any Gen 4b GPU manifest."""

import argparse
import json
import re
import sys
from pathlib import Path

from cloud_common import ROOT, load_environment, publish, volume


def read(path):
    return json.loads(b"".join(volume().read_file(path)))


def record(validation):
    spec = json.loads((ROOT / "orchestrator/e2b_wave2.json").read_text())
    status = read(f"runs/{spec['gen_id']}/jobs_status.json")["jobs"]
    results = {}
    temperature_results = {}
    for job in spec["jobs"]:
        if job["id"] == "use_audit":
            continue
        name = job["id"]
        try:
            results[name] = read(f"runs/{spec['gen_id']}/{name}/gate.json")
        except FileNotFoundError:
            continue
        try:
            temperature_results[name] = read(f"runs/gen4b_wave2_temperature/{name}/gate.json")
        except FileNotFoundError:
            pass
    eligible = [(name, label, row) for group in (results, temperature_results) for name, outcomes in group.items()
                for label, row in outcomes.items() if row["go"]]
    eligible.sort(key=lambda x: (x[2]["stage_b_unlocks_after_pickup"], x[2]["stage_a_unlocks"]), reverse=True)
    linux_log = validation.read_text() if validation.is_file() else ""
    latencies = [float(value) for value in re.findall(r"p99 ([\d.]+) ms", linux_log)]
    linux_ok = ("agent pinned to 1 CPU" in linux_log and "PASSED" in linux_log and latencies
                and max(latencies) < 4 and re.search(r"\d+ passed in", linux_log)) and " failed" not in linux_log
    complete = all(status[job["id"]]["state"] in ("complete", "failed") for job in spec["jobs"])
    report = dict(wave2_complete=complete, depth_linux_pass=bool(linux_ok), p99_ms=latencies,
                  go=bool(eligible) and bool(linux_ok), eligible=eligible, results=results,
                  temperature_results=temperature_results, job_status=status)
    output = ROOT / "orchestrator/results/gen4b"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "phase3_gate.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    publish(path, "runs/gen4b_gate/phase3_gate.json")
    return report


def prepare(report):
    name, checkpoint, _ = report["eligible"][0]
    wave2 = json.loads((ROOT / "orchestrator/e2b_wave2.json").read_text())
    job = next(row for row in wave2["jobs"] if row["id"] == name)
    path = ROOT / job["argv"][job["argv"].index("--config") + 1]
    config = json.loads(path.read_text())
    config.update(workers=32, fresh_actor=False, fresh_keycard_layouts=True,
                  checkpoint_role="keycard", checkpoint_eval_ticks=2100)
    config["stages"] = [
        {"start": 0.0, "weights": [0, 0, 1, 0], "reverse_stage": "micro_lock"},
        {"start": 0.10, "weights": [0, 0, 1, 0], "reverse_stage": "branch"},
        {"start": 0.35, "weights": [0, 0, 1, 0]},
    ]
    (ROOT / "configs/gen4b_keycard.yaml").write_text(json.dumps(config, indent=2) + "\n")
    parents = {
        "keycard": f"runs/gen4b_wave2/{name}/training/state.pt",
        "explore": "runs/gen04_explore_doors/artifacts/state.pt",
        "combat": "runs/gen02_t4_mixed/artifacts/state.pt",
        "mixed": "runs/gen02_t4_mixed/artifacts/state.pt",
    }
    jobs = []
    for role, parent in parents.items():
        jobs.append(dict(run_id=f"gen4b_{role}", kind="train", wall_budget_sec=900, early_stop_patience=0,
                         init_from=parent, resume_best=checkpoint == "best" if role == "keycard" else True,
                         obsidian_pool="obsidian_v20_compact", train_obsidian=role in ("explore", "mixed"),
                         config_file=f"configs/gen4b_{role}.yaml"))
    (ROOT / "orchestrator/gen4b_manifest.json").write_text(json.dumps(dict(gen_id="gen4b", jobs=jobs), indent=2) + "\n")
    prior = json.loads((ROOT / "orchestrator/e2b_wave1.json").read_text())["jobs"][0]["inputs"]
    common = {source: dest for source, dest in prior.items() if not source.startswith("runs/")}
    evaluation = []
    for row in jobs:
        run_id = row["run_id"]
        source = f"runs/{run_id}/artifacts"
        evaluation.append(dict(id=run_id, argv=["python", "tools/wave1_eval.py", run_id, "--temperatures", "0.35",
                                                "--repeats", "3", "--full-frozen"],
                               inputs={**common, f"{source}/best_weights.pt": "runtime/best_weights.pt",
                                       f"{source}/state.pt": "runtime/state.pt"}))
    (ROOT / "orchestrator/e2b_gen4b_eval.json").write_text(
        json.dumps(dict(gen_id="gen4b_full_eval", concurrency=4, jobs=evaluation), indent=2) + "\n")
    stages = [{"runner": "modal", "manifest": "orchestrator/gen4b_manifest.json"},
              {"runner": "e2b", "manifest": "orchestrator/e2b_gen4b_eval.json"}]
    (ROOT / "orchestrator/daytona_gen4b.json").write_text(json.dumps(dict(gen_id="gen4b", stages=stages), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    load_environment()
    report = record(args.validation)
    print(json.dumps({key: report[key] for key in ("wave2_complete", "depth_linux_pass", "p99_ms", "go", "eligible")}))
    if report["go"]:
        prepare(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
