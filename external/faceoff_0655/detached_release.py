"""Build and certify one portable cross-team submission on the persistent Daytona host."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

import modal
import torch

HERE=Path(__file__).resolve().parent
VOLUME=modal.Volume.from_name("doom-rl-vol-v2",version=2)
PREFIX="runs/commute_finale/merged_submission"
def get(path):
    return b"".join(VOLUME.read_file(path))
def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()
def persist(files):
    with VOLUME.batch_upload(force=True) as upload:
        for path in files:
            upload.put_file(path,PREFIX+"/"+path.name)
def build(row,folder,parents):
    deployed=get(row["weights_path"])
    if hash_bytes(deployed)!=row["weights_sha256"]:
        raise ValueError("Weights differ from scored checkpoint")
    path=folder/"original.pt"
    path.write_bytes(deployed)
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["_moe_version"].item()!=2 or len(state["_expert_temperatures"])!=3:
        raise ValueError("Checkpoint is not the three-expert gate")
    for i,p in enumerate(parents):
        raw=get(p["weights_path"])
        if hash_bytes(raw)!=p["weights_sha256"]:
            raise ValueError("Parent weights mismatch")
        path.write_bytes(raw)
        parent=torch.load(path,map_location="cpu",weights_only=True)
        parent.pop("_policy_temperature",None)
        prefix=f"experts.{i}."
        subset={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        if subset.keys()!=parent.keys() or not all(torch.equal(v,subset[k]) for k,v in parent.items()):
            raise ValueError("Selected expert tensor does not match the frozen parent")
    source=folder/"source"
    source.mkdir()
    path=folder/"source.tgz"
    path.write_bytes(get(row["policy_volume_path"]))
    with tarfile.open(path) as archive:
        for entry in archive.getmembers():
            fn=Path(entry.name)
            if not entry.isfile() or fn.is_absolute() or ".." in fn.parts or fn.parts[0] not in ("submission","models") or (fn.suffix!=".py" and entry.name!="submission/requirements.txt"):
                raise ValueError("Invalid inference bundle")
        archive.extractall(source,filter="data")
    hashes={p.relative_to(source).as_posix():hash_bytes(p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    if hash_bytes(json.dumps(hashes,sort_keys=True).encode())!=row["policy_digest"]:
        raise ValueError("Inference code differs from the scored policy")
    runtime=folder/"release"
    submission=runtime/"submission"
    code=submission/"cross_team_models"
    code.mkdir(parents=True)
    (submission/"__init__.py").touch()
    (code/"__init__.py").touch()
    for p in [source/"submission/agent.py",*(source/"models").glob("*.py")]:
        dest=(submission if p.parent.name=="submission" else code)/p.name
        dest.write_text(p.read_text().replace("from models.","from submission.cross_team_models."))
    shutil.copy2(source/"submission/requirements.txt",submission/"requirements.txt")
    state["_policy_temperature"]=torch.tensor(row["temperature"],dtype=torch.float64)
    ckpt=submission/"v2_weights.pt"
    torch.save({k:v.detach().cpu() for k,v in state.items()},ckpt)
    prefix=f"runs/e2b_wave4/{row['run_id']}/training" if row["run_id"].startswith("arena_") else f"runs/{row['run_id']}/artifacts"
    proof=json.loads(get(prefix+"/train_summary.json"))
    if not proof.get("frozen_experts_equal") or proof.get("route_delta_l2",0)<=0:
        raise ValueError("Missing PPO proof")
    for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
        dst=runtime/name
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(HERE/name,dst)
    env={k:os.environ[k] for k in ("PATH","LANG") if k in os.environ}
    env.update(HOME=str(runtime),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    result=subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=runtime,env=env,capture_output=True,text=True,timeout=100)
    log=folder/"validate_daytona.log"
    log.write_text(result.stdout+result.stderr)
    times=list(map(float,re.findall(r"p99 ([\d.]+) ms",result.stdout)))
    if result.returncode or "agent pinned to 1 CPU" not in result.stdout or not times or max(times)>=10:
        raise ValueError(f"Single-CPU validation failed, p99={times}")
    archive=folder/"cross_team_submission.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(submission.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p,p.relative_to(runtime))
    receipt=dict(run_id=row["run_id"],temperature=row["temperature"],source_checkpoint_sha256=row["weights_sha256"],
                 source_policy_digest=row["policy_digest"],source_policy_volume_path=row["policy_volume_path"],
                 submission_sha256=hash_bytes(ckpt.read_bytes()),zip_sha256=hash_bytes(archive.read_bytes()),experts=parents,
                 composite_score=row["composite_score"],real_sum=row["real_sum"],daytona_exit_code=0,daytona_p99_ms=max(times),
                 ppo_steps=proof["global_step"],route_delta_l2=proof["route_delta_l2"],tier_exits=row["tier_exits"],
                 ordered_t3_unlocks=row["postkey_unlock_episodes"],created_at=time.time())
    output=folder/"release_receipt.json"
    output.write_text(json.dumps(receipt,indent=2))
    persist([archive,log,output])
    print("Certified",row["run_id"],"p99",max(times),"checkpoint",receipt["submission_sha256"],flush=True)

if __name__=="__main__":
    cfg=json.loads((HERE/"config.json").read_text())
    with (HERE/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Confirm the persistent coordinator can reach the volume before the GPU launch.
        meta=json.loads(get("arena/round_3/control3/fork.json"))
        if not meta.get("authorized"):
            raise RuntimeError("Missing validated cross-team fork")
        print("Ready",time.time(),flush=True)
        while time.time()<cfg["earliest"]:
            time.sleep(min(30,max(0,cfg["earliest"]-time.time())))
        while time.time()<cfg["expires"]:
            try:
                report=json.loads(get("runs/commute_finale/commute_finale_10seed.json"))
            except (FileNotFoundError,json.JSONDecodeError):
                time.sleep(10)
                continue
            if report.get("episodes")!=8*370 or len(report["ranking"])!=8:
                raise ValueError("Finalist panel is incomplete")
            errors=[]
            for row in report["ranking"]:
                if row.get("family")!="moe":
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    try:
                        build(row,Path(tmp),cfg["parents"])
                        sys.exit(0)
                    except Exception as error:
                        errors.append((row["run_id"],str(error)))
            raise RuntimeError(errors)
        raise TimeoutError("Finalist results did not arrive")
