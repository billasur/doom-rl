"""Collect the final bracket, validate the best merged entry on Daytona, and archive that exact ZIP."""
from pathlib import Path
import json
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/"tools"),str(ROOT)]
from cloud_common import load_environment,volume
from v2_night import marker
from export_merged import export,read,sha
from daytona import Daytona

if __name__=="__main__":
    load_environment()
    result_path=HERE/"arrival_tournament.json"
    while (delay:=marker("08:00")-time.time())>0:
        time.sleep(min(45,delay))
    while time.time()<marker("08:15"):
        try:
            data=b"".join(volume().read_file("runs/commute_finale/commute_finale_10seed.json"))
            report=json.loads(data)
            result_path.write_bytes(data)
            break
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(12)
    else:
        raise TimeoutError("No final bracket yet")
    if len(report["ranking"])!=8 or report["episodes"]!=8*37*10:
        raise ValueError("Incomplete final bracket; independent scoring needed")
    box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
    release=ROOT/"venue_handoff/cross_team_submission"
    candidates=[r for r in report["ranking"] if r.get("family")=="moe"]
    failures=[]
    for row in candidates:
        try:
            receipt=export(row,box)
            break
        except ValueError as e:
            failures.append(dict(run_id=row["run_id"],error=str(e)))
    else:
        raise RuntimeError(failures)
    controls=read(HERE/"arrival_controls.json")
    comparisons=[row,controls["home"],controls["sanskar"]]
    best_single=next((r for r in report["ranking"] if r.get("family")!="moe"),None)
    if best_single:
        comparisons.append(best_single)
    fields=("run_id","temperature","composite_score","real_sum","obsidian_mean","tier_exits","t3_keys","postkey_unlock_episodes","real_kills","real_deaths")
    comparison=dict(repeats=list(range(1510,1520)),map_count=37,bracket_complete=report["complete"],selection="Highest-scoring validated cross-team finalist",
                    finalist_validation_failures=failures,models=[{k:r[k] for k in fields} for r in comparisons])
    (release/"arrival_comparison.json").write_text(json.dumps(comparison,indent=2))
    with volume().batch_upload(force=True) as arch:
        for name in ("cross_team_submission.zip","release_receipt.json","arrival_comparison.json",
                     "validate_local.log","validate_daytona.log","train_summary.json"):
            arch.put_file(release/name,"runs/commute_finale/merged_submission/"+name)
    print(json.dumps(receipt,indent=2),flush=True)
