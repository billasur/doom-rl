"""Compare four polished arms on ten fresh paired seeds and fetch the selected weights."""

import json
import sys
from pathlib import Path

import torch

from cloud_common import ROOT, fetch, load_environment
from v2_night import BASE, EVAL_INPUTS, RESULTS, launch, persist, read

sys.path.insert(0, str(ROOT))
from submission.agent import TEMPERATURE_KEY

GROUP = "v2_gen01_final_eval"


def main():
    selected = read(f"{BASE}/scoreboard/fresh_selection.json")
    if not selected or len(selected["ranking"]) < 2:
        raise RuntimeError("A fresh checkpoint selection is required")
    manifest = json.loads((RESULTS.parents[1] / "v2_gen01_polish.json").read_text())
    parents = {row["state_path"]: row for row in selected["ranking"]}
    jobs, evidence = [], {}
    scored_parents = set()
    for job in manifest["jobs"]:
        name = job["run_id"]
        path = job.get("artifacts", f"runs/{name}/artifacts")
        summary = read(f"{path}/train_summary.json")
        if not summary or summary.get("status") == "failed":
            raise RuntimeError(f"{name} has no complete training export")
        parent = parents[job["init_from"]]
        temperature = parent["temperature"]
        argv = ["python", "tools/v2_night_eval.py", name, str(summary["global_step"]),
                "--repeats", "10", "--first-repeat", "300", "--temperatures", str(temperature),
                "--extra-checkpoint"]
        inputs = {**EVAL_INPUTS, f"{path}/final_weights.pt": "runtime/weights.pt",
                  f"{path}/best_weights.pt": "runtime/best_weights.pt"}
        score_parent = job["init_from"] not in scored_parents
        if score_parent:
            argv.append("--parent-checkpoint")
            inputs[parent["weights_path"]] = "runtime/parent_weights.pt"
            scored_parents.add(job["init_from"])
        evidence[name] = dict(summary=summary, artifacts=path, temperature=temperature,
                              parent=parent, score_parent=score_parent)
        jobs.append(dict(id=name, argv=argv, inputs=inputs, timeout_seconds=2200))
    if not launch(GROUP, jobs, 4):
        raise RuntimeError("At least one final evaluation failed")
    ranking = []
    for name, source in evidence.items():
        report = read(f"runs/{GROUP}/{name}/report.json")
        checkpoints = [("snapshot", "final", source["summary"]["global_step"]),
                       ("best", "best", source["summary"]["best_eval_step"])]
        if source["score_parent"]:
            checkpoints.append(("parent", "parent", source["parent"]["step"]))
        for label, checkpoint, step in checkpoints:
            groups = {item["suite"]: item for item in report["scores"] if item["checkpoint"] == label}
            if groups["real"]["episodes"] != 130 or groups["generated"]["episodes"] != 240:
                raise ValueError(f"{name}/{checkpoint} is missing paired episodes")
            parent = source["parent"]
            weights = parent["weights_path"] if label == "parent" else f"{source['artifacts']}/{checkpoint}_weights.pt"
            ranking.append(dict(run_id=parent["run_id"] if label == "parent" else name,
                                checkpoint=checkpoint, step=step, report=groups,
                                temperature=source["temperature"],
                                weights_path=weights,
                                score_reference=f"runs/{GROUP}/{name}/episodes.jsonl"))
    ranking.sort(key=lambda row: (-row["report"]["real"]["proxy"], -row["report"]["generated"]["proxy"]))
    persist(dict(ranking=ranking, training=evidence), "final_selection")
    winner = ranking[0]
    export = RESULTS / "selected_weights.pt"
    download = RESULTS / ".selected_weights_download.pt"
    fetch(winner["weights_path"], download)
    try:
        weights = torch.load(download, map_location="cpu", weights_only=True)
        weights[TEMPERATURE_KEY] = torch.tensor(winner["temperature"], dtype=torch.float64)
        torch.save(weights, download)
        download.replace(export)
    finally:
        download.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in ranking[0].items() if key != "report"}), flush=True)


if __name__ == "__main__":
    load_environment()
    main()
