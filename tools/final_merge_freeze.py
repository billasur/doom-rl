"""Verify all immutable training exports and release the evaluator at the freeze."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_common import fetch, load_environment
from final_merge_eval_inputs import BASE, CACHE, OUT, load, manifest, sha
from final_merge_eval_metrics import write
from final_merge_eval_fleet import inventory
from v2_night import marker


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
    raise RuntimeError("Unavailable final export: " + name) from last_error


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
