"""Run one budget-bounded gate trainer against the two certified frozen experts."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def train_gate(job, deadline, repo, data, volume, checkpoint):
    from commute_runtime import gate_runtime
    cross_team=bool(job.get("cross_team"))
    if len(job["experts"])!=(3 if cross_team else 2):
        raise ValueError("Gate expert count does not match selected fork")
    run=data/"runs"/job["run_id"]
    out=run/"artifacts"
    volume.reload()
    out.mkdir(parents=True,exist_ok=True)
    (run/"job_meta.json").write_text(json.dumps(dict(job=job,deadline=deadline)))
    volume.commit()
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        work=gate_runtime(repo,tmp/"repo",cross_team=cross_team)
        proc=tmp/"maps"
        shutil.copytree(data/"maps"/"train",proc)
        obs=tmp/"obsidian"
        shutil.copytree(data/"map_pools"/"obsidian_v20_compact"/"train"/"packs",obs/"packs")
        shutil.copy2(data/"map_pools"/"obsidian_v20_compact"/"train"/"manifest.json",obs/"manifest.json")
        args=[]
        for name,row in zip(("a","b","c"),job["experts"]):
            path=checkpoint(row["weights_path"])
            with path.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=row["weights_sha256"]:
                    raise ValueError("Gate expert checksum mismatch")
            args += [f"--expert-{name}",str(path),f"--expert-{name}-temperature",str(row["temperature"])]
        seconds=min(job["wall_budget_sec"],int(deadline-time.time())-27)
        if seconds<7:raise TimeoutError("No time left to train the gate")
        args=[sys.executable,"-u","-m","train.commute_moe",*args,"--device","cuda","--seconds",str(seconds),
              "--maps",str(proc),"--obsidian-train",str(obs),"--out-dir",str(out),"--run-id",job["run_id"],
              "--seed",str(job["config"]["seed"]),"--workers","8",
              "--learning-rate",str(job["config"].get("learning_rate",3e-4))]
        env={**os.environ,"PYTHONPATH":str(work),"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
        with subprocess.Popen(args,cwd=work,env=env) as process:
            while process.poll() is None:
                try:process.wait(timeout=max(.1,min(12,deadline-time.time()-5)))
                except subprocess.TimeoutExpired:
                    if time.time()>=deadline-6:
                        process.kill();raise TimeoutError("Gate deadline reached")
                    volume.commit()
            if process.returncode:raise RuntimeError(f"Gate trainer failed with exit {process.returncode}")
    summary=json.loads((out/"train_summary.json").read_text())
    if not summary.get("frozen_experts_equal") or summary.get("gate_delta_l2",0)<=0:
        raise ValueError("Gate/expert training evidence missing")
    summary["final_weights_path"]=str((out/"final_weights.pt").relative_to(data))
    volume.commit()
    return summary
