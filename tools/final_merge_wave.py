"""Launch and recover the thirty bounded CPU learners for the final submission sprint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import tempfile
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from championship import BASE, keys
from cloud_common import ROOT, load_environment, source_bundle, publish
from e2b_fanout import dispatch, modal_credentials
from v2_night import marker

RECORD = ROOT / "orchestrator/results/final_merge"


def manifest():
    rows = []
    for i in range(30):
        n, j = 2 + i // 15, i % 15
        cohort = f"{n}-expert"
        mode = ("soft","soft","hard")[j % 3]
        cfg = dict(mode=mode, tau=(.20,.35,.20)[j%3], architecture=("gru","mlp")[(j//3)%2],
                   seed=27501+i, lr=(3e-4,1e-4)[(j//6)%2], aux=.5)
        name = f"sprint{n}_{j+1:02d}"
        prefix=f"runs/final_merge/{name}/training"
        rows.append(dict(run_id=name, cohort=cohort, family=cohort, project=i%3+1, config=cfg,
                         weights_path=prefix+"/final_weights.pt",state_path=prefix+"/state.pt",
                         stop_at=marker("08:59:00"),temperature=.5 if cohort=="single" else 1.,
                         code_root=str(ROOT if cohort=="single" else RECORD/"runtime_gate")))
    return rows


def run(only=None, recover=False):
    from e2b import Sandbox, SandboxQuery, SandboxState
    rows=json.loads((RECORD/"manifest.json").read_text())
    if only:
        rows=[r for r in rows if r["run_id"] in only]
        if len(rows)!=len(only):raise ValueError("Unknown training job")
    roles=json.loads((RECORD/"roles.json").read_text())
    receipts=RECORD/"receipts";receipts.mkdir(exist_ok=True)
    licenses=keys()
    if not only:
        for key in licenses:
            if Sandbox.list(api_key=key,query=SandboxQuery(state=[SandboxState.RUNNING])).next_items():
                raise RuntimeError("Occupied E2B project before final wave")
    if time.time() >= marker("08:58"):
        raise TimeoutError("Training window has closed")
    creds=modal_credentials()
    with tempfile.TemporaryDirectory() as td:
        bundle=Path(td)/"final.tgz";source_bundle(bundle)
        def one(r):
            inputs={BASE+"/inputs/procedural.tar.gz":"runtime/procedural.tar.gz",BASE+"/inputs/obs100.tar.gz":"runtime/obs100.tar.gz"}
            if recover:
                if not only:
                    raise ValueError("Recovery requires explicit run IDs")
                r["recover"] = True
                inputs[f"runs/final_merge/{r['run_id']}/recovery/state.pt"] = "runtime/gate_state.pt"
            for role in ("sanskar","keycard","combat"):
                if role=="combat" and r["cohort"]!="3-expert":continue
                inputs[roles[role]["weights_path"]]=f"runtime/{role}.pt"
            if r["cohort"]=="single":inputs[roles["keycard"]["state_path"]]="runtime/keycard_state.pt"
            job=dict(id=r["run_id"],argv=["python","tools/final_merge_runtime.py",json.dumps(r)],
                     inputs=inputs,expires_at=marker("09:00"),sandbox_timeout=1800,hard_expiry=True,isolated_policy=True)
            if only:job["attempt"]=int(time.time())
            try:record=dispatch("final_merge",job,bundle,creds,licenses[r["project"]-1])
            except Exception as exc:record=dict(state="failed",error=type(exc).__name__,message=str(exc)[:350])
            (receipts/(r["run_id"]+".json")).write_text(json.dumps(record))
            print(r["run_id"],record["state"],flush=True)
            return record
        with ThreadPoolExecutor(len(rows)) as pool:
            completed=list(pool.map(one,rows))
    if not all(r.get("state")=="complete" for r in completed):raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--recover",action="store_true")
    args=parser.parse_args()
    load_environment()
    if args.prepare:
        RECORD.mkdir(exist_ok=True,parents=True)
        (RECORD/"manifest.json").write_text(json.dumps(manifest(),indent=2))
    else:run(args.only,args.recover)
