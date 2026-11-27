"""Build a portable drop-in submission from one scored and trained three-expert checkpoint."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
import zipfile
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT)]
from cloud_common import fetch,load_environment
from daytona import Daytona

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def safe_members(tar):
    seen=set()
    for member in tar.getmembers():
        path=Path(member.name)
        if (path.as_posix()!=member.name or not path.parts or path.parts[0] not in ("submission","models")
                or ".." in path.parts or not member.isfile() or path in seen):
            raise ValueError("Unexpected archive member")
        seen.add(path)
        if path.suffix!=".py" and member.name!="submission/requirements.txt":
            raise ValueError("Unexpected inference source file")
    if not {Path("submission/agent.py"),Path("submission/requirements.txt"),Path("models/cross_gate.py")} <= seen:
        raise ValueError("Incomplete inference source")
    return tar.getmembers()

def install_source(folder,source):
    submission=folder/"submission"
    package=submission/"cross_team_models"
    package.mkdir(parents=True)
    (submission/"__init__.py").touch()
    (package/"__init__.py").touch()
    for prefix,destination in (("submission",submission),("models",package)):
        for p in (source/prefix).rglob("*.py"):
            dst=destination/p.relative_to(source/prefix)
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_text(p.read_text().replace("from models.","from submission.cross_team_models."))
    shutil.copy2(source/"submission/requirements.txt",submission/"requirements.txt")
    return submission

def populate(row,folder,source,weights):
    submission=install_source(folder,source)
    state=torch.load(weights,map_location="cpu",weights_only=True)
    if int(state["_moe_version"])!=2 or len(state["_expert_temperatures"])!=3:
        raise ValueError("Expected three fused experts")
    approval=read(ROOT/"orchestrator/results/arena/round_3/control3_fork.json")
    certificate=approval["certificate"]
    if not approval["authorized"] or not certificate["passed"]:
        raise ValueError("Invalid cross-team launch receipt")
    parents=certificate["experts"]
    if list(state["_expert_temperatures"].tolist())!=[p["temperature"] for p in parents]:
        raise ValueError("Frozen expert temperatures differ from the certified parents")
    if not math.isfinite(row["temperature"]) or row["temperature"]<0:
        raise ValueError("Invalid scored policy temperature")
    parent_hashes=[]
    decision=read(ROOT/"orchestrator/results/arena/round_3/decision.json")
    cache=ROOT/"orchestrator/results/arena/round_3/inputs"
    raw_paths=[cache/decision["fusion"][k]["cached_weights"] for k in ("real_combat","keycard")]
    raw_paths.append(HERE.parent/"sanskar_run/submission/weights/policy.pt")
    for i,path in enumerate(raw_paths):
        digest=sha(path)
        if digest!=parents[i]["weights_sha256"]:
            raise ValueError(f"Local expert {i} differs from its certified export")
        original=torch.load(path,map_location="cpu",weights_only=True)
        original.pop("_policy_temperature",None)
        prefix=f"experts.{i}."
        frozen={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        if original.keys()!=frozen.keys() or not all(v.dtype==frozen[k].dtype and torch.equal(v,frozen[k]) for k,v in original.items()):
            raise ValueError("An expert differs from its certified frozen tensors")
        parent_hashes.append(digest)
    state["_policy_temperature"]=torch.tensor(row["temperature"],dtype=torch.float64)
    export=submission/"v2_weights.pt"
    torch.save({k:v.detach().cpu() for k,v in state.items()},export)
    shutil.copy2(weights,source/"submission/v2_weights.pt")
    for part in ("validate.py","maps/two_rooms.wad","docker/requirements.lock"):
        (folder/part).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/part,folder/part)
    return export,parent_hashes

def validate(folder,box):
    cmd=[sys.executable,"validate.py","--device","cpu"]
    with tempfile.TemporaryDirectory(prefix="doom-portable-submission-") as tmp:
        standalone=Path(tmp)/"repo"
        with zipfile.ZipFile(folder/"cross_team_submission.zip") as archive:
            archive.extractall(standalone)
        support=("validate.py","maps/two_rooms.wad","docker/requirements.lock")
        for part in support:
            (standalone/part).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(folder/part,standalone/part)
        local=subprocess.run(cmd,cwd=standalone,capture_output=True,text=True,timeout=120)
    (folder/"validate_local.log").write_text(local.stdout+local.stderr)
    if local.returncode:
        raise ValueError("Local validator failed")
    with tempfile.TemporaryDirectory() as tmp:
        input_path=Path(tmp)/"export.tgz"
        with tarfile.open(input_path,"w:gz") as tar:
            for part in ("cross_team_submission.zip",*support):
                tar.add(folder/part,arcname=part)
        remote="/tmp/doom-merged-release-"+uuid.uuid4().hex
        box.fs.upload_file(str(input_path),remote+".tgz")
        command=(f'mkdir {remote} && tar xzf {remote}.tgz -C {remote} && cd {remote} && '
                 f'echo "{sha(folder/"cross_team_submission.zip")}  cross_team_submission.zip" | sha256sum -c - && '
                 'python -m zipfile -e cross_team_submission.zip . && '
                 'env -i PATH="$PATH" HOME="$PWD" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate.py --device cpu')
        linux=box.process.exec(command,timeout=120)
    (folder/"validate_daytona.log").write_text(linux.result)
    if linux.exit_code or "agent pinned to 1 CPU" not in linux.result:
        raise ValueError("Daytona validator failed")
    local_ms=max(map(float,re.findall(r"p99 ([\d.]+) ms",local.stdout)))
    linux_ms=max(map(float,re.findall(r"p99 ([\d.]+) ms",linux.result)))
    if linux_ms>=10:
        raise ValueError(f"Daytona p99 {linux_ms} ms exceeds the requested threshold")
    return local_ms,linux_ms

def export(row,box):
    release=ROOT/"venue_handoff/cross_team_submission"
    if (release/"release_receipt.json").exists():
        receipt=read(release/"release_receipt.json")
        if (receipt["source_checkpoint_sha256"]==row["weights_sha256"] and receipt["run_id"]==row["run_id"]
                and receipt["temperature"]==row["temperature"] and receipt["source_policy_digest"]==row["policy_digest"]
                and receipt["submission_sha256"]==sha(release/"submission/v2_weights.pt")
                and receipt["zip_sha256"]==sha(release/"cross_team_submission.zip")
                and receipt.get("validated_zip_sha256")==receipt["zip_sha256"]):
            with zipfile.ZipFile(release/"cross_team_submission.zip") as archive:
                for entry in archive.infolist():
                    if hashlib.sha256(archive.read(entry)).hexdigest()!=sha(release/entry.filename):
                        raise ValueError("Released code differs from its validated archive")
            return receipt
        raise ValueError("Existing release has a different checksum")
    release.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=release.parent,prefix=".cross-team-") as tmp:
        tmp=Path(tmp)
        source=tmp/"source"
        folder=tmp/"export"
        archive=tmp/"source.tgz"
        weights=tmp/"checkpoint.pt"
        fetch(row["policy_volume_path"],archive)
        fetch(row["weights_path"],weights)
        if sha(weights)!=row["weights_sha256"]:
            raise ValueError("Selected weights differ from scored checkpoint")
        with tarfile.open(archive) as tar:
            tar.extractall(source,members=safe_members(tar),filter="data")
        index={p.relative_to(source).as_posix():sha(p) for p in source.rglob("*") if p.is_file()}
        if hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()!=row["policy_digest"]:
            raise ValueError("Inference source differs from scored code")
        export_path,parent_hashes=populate(row,folder,source,weights)
        prefix=f"runs/e2b_wave4/{row['run_id']}/training" if row["run_id"].startswith("arena_") else f"runs/{row['run_id']}/artifacts"
        fetch(prefix+"/train_summary.json",folder/"train_summary.json")
        training=read(folder/"train_summary.json")
        update=training.get("route_delta_l2",0)
        if (training.get("frozen_experts_equal") is not True or not math.isfinite(update) or update<=0
                or training.get("run_id")!=row["run_id"] or not 0<row["step"]==training.get("global_step")):
            raise ValueError("Missing learned gate and frozen-expert proof")
        digests=[]
        for target in (source,folder):
            with tempfile.TemporaryDirectory() as scratch:
                args=[sys.executable,str(HERE/"replay_parity.py"),str(target),str(ROOT/"maps/two_rooms.wad")]
                if target==source:
                    args.append(str(row["temperature"]))
                text=subprocess.check_output(args,cwd=scratch,text=True,timeout=120)
            digests.append(text.strip().splitlines()[-1])
        if digests[0]!=digests[1]:
            raise ValueError("Portable submission changed the action sequence")
        zip_path=folder/"cross_team_submission.zip"
        with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as out:
            for p in sorted((folder/"submission").rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    out.write(p,arcname=p.relative_to(folder))
        local,linux=validate(folder,box)
        receipt=dict(run_id=row["run_id"],temperature=row["temperature"],composite_score=row["composite_score"],
                     real_sum=row["real_sum"],tier_exits=row["tier_exits"],ordered_t3_unlocks=row["postkey_unlock_episodes"],
                     source_checkpoint_sha256=sha(weights),source_policy_digest=row["policy_digest"],
                     submission_sha256=sha(export_path),frozen_expert_export_sha256=parent_hashes,action_trace_sha256=digests[0],
                     local_exit_code=0,daytona_exit_code=0,local_p99_ms=local,daytona_p99_ms=linux,
                     weight_file="submission/v2_weights.pt",ppo_steps=training["global_step"],route_delta_l2=training["route_delta_l2"])
        receipt["zip_sha256"]=receipt["validated_zip_sha256"]=sha(zip_path)
        (folder/"release_receipt.json").write_text(json.dumps(receipt,indent=2))
        folder.rename(release)
        return receipt

if __name__=="__main__":
    load_environment()
    report_path=HERE/"arrival_tournament.json"
    fetch("runs/commute_finale/commute_finale_10seed.json",report_path)
    report=read(report_path)
    if len(report["ranking"])!=8 or report["episodes"]!=8*37*10:
        raise ValueError("Arrival finalist panel is incomplete")
    choices=[r for r in report["ranking"] if r.get("family")=="moe"]
    if not choices:
        raise ValueError("No trained three-expert finalist")
    box=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
    for r in choices:
        try:
            print(json.dumps(export(r,box),indent=2))
            break
        except ValueError as error:
            print(r["run_id"],error,file=sys.stderr)
    else:
        raise RuntimeError("No qualified merged export")
