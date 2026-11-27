"""Verify all immutable training exports and release the evaluator at the freeze."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_common import fetch, load_environment, publish
from final_merge_eval_inputs import BASE, CACHE, OUT, load, manifest, sha
from final_merge_eval_metrics import write
from final_merge_eval_fleet import inventory
from v2_night import marker


def recover(row, weights, summary_file):
    """After shutdown, restore the last durable PPO update if the final upload failed."""
    import torch

    name = row["run_id"]
    prefix = row["weights_path"].split("/training/")[0]
    if any(box.metadata.get("run_id") == name for group in inventory() for box in group):
        raise RuntimeError("A writer is still active for " + name)
    directory = BASE / "restored" / name
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "state.pt"
    marker_file = directory / "checkpoint.json"
    fetch(prefix + "/recovery/state.pt", state_path)
    fetch(prefix + "/recovery/checkpoint.json", marker_file)
    if sha(state_path) != load(marker_file)["sha256"]:
        raise ValueError("Recovery checkpoint digest mismatch for " + name)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if state["global_step"] < 1 or state["updates"] < 1:
        raise ValueError("Empty recovery checkpoint for " + name)
    model = state["model"]
    roles = (["combat"] if row["cohort"] == "3-expert" else []) + ["keycard", "sanskar"]
    for i, role in enumerate(roles):
        reference = torch.load(BASE / "assets" / (role + ".pt"), map_location="cpu", weights_only=True)
        prefix_key = f"experts.{i}."
        saved = {k[len(prefix_key):]: v for k, v in model.items() if k.startswith(prefix_key)}
        if not saved or any(k not in reference or not torch.equal(reference[k], v) for k,v in saved.items()):
            raise ValueError("Frozen expert mismatch in recovery for " + name)
    if weights.exists():
        raise FileExistsError("Refusing to overwrite an existing export for " + name)
    torch.save(model, weights)
    publish(weights, row["weights_path"])
    publish(state_path, row["state_path"])
    summary = dict(run_id=name, global_step=state["global_step"], updates=state["updates"],
                   frozen_experts_equal=True, source="last verified recovery checkpoint")
    write(summary_file, summary)
    print("Recovered", name, "at", state["global_step"], flush=True)
    return name, sha(weights), summary


def collect(row):
    name = row["run_id"]
    receipt = BASE / "receipts" / (name + ".json")
    while time.time() < marker("09:00:05"):
        if receipt.is_file() and load(receipt).get("state") == "complete":
            break
        time.sleep(.4)
    summary_file = BASE / "summaries" / (name + ".json")
    weights = CACHE / (name + ".pt")
    last_error = None
    for attempt in range(4):
        try:
            fetch(row["weights_path"].rsplit("/", 1)[0] + "/train_summary.json", summary_file)
            summary = load(summary_file)
            if summary["run_id"] != name or summary["global_step"] <= 0 or not summary["frozen_experts_equal"]:
                raise ValueError("invalid training summary for " + name)
            fetch(row["weights_path"], weights)
            return name, sha(weights), summary
        except Exception as error:
            last_error = error
            time.sleep(attempt + .5)
    if time.time() < marker("09:00:00"):
        time.sleep(max(0, marker("09:00:00") - time.time()))
    if weights.is_file():
        raise RuntimeError("Existing export could not be certified for " + name) from last_error
    return recover(row, weights, summary_file)


def main():
    load_environment()
    rows = manifest()
    while (remaining := marker("08:58:45") - time.time()) > 0:
        time.sleep(min(30, remaining))
    hashes, summaries = {}, {}
    with ThreadPoolExecutor(18) as pool:
        for future in as_completed([pool.submit(collect, row) for row in rows]):
            name, digest, summary = future.result()
            hashes[name], summaries[name] = digest, summary
            print(name, summary["global_step"], flush=True)
    write(BASE / "freeze_summary.json", dict(runs=summaries, total_steps=sum(s["global_step"] for s in summaries.values())))
    for _ in range(8):
        groups = inventory()
        if not any(groups):
            break
        time.sleep(1)
    if any(groups):
        raise RuntimeError("E2B has active sandboxes at training handover")
    write(OUT / "training_clearance.json", dict(verified_at=time.time(), frozen_weights=hashes, e2b_active=[len(g) for g in groups]))
    print("Cleared all", len(hashes), "exports", flush=True)


if __name__ == "__main__":
    main()
