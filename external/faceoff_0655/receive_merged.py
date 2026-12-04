"""Verify the exact portable submission certified and published by Daytona."""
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
import zipfile

from export_merged import HERE,ROOT,safe_members,sha,read
from cloud_common import load_environment,fetch,volume

def receive():
    prefix="runs/commute_finale/merged_submission/"
    destination=ROOT/"venue_handoff/cross_team_submission"
    if (destination/"release_receipt.json").exists():
        receipt=read(destination/"release_receipt.json")
        if sha(destination/"cross_team_submission.zip")!=receipt["zip_sha256"]:
            raise ValueError("Existing release bytes differ")
        return receipt
    with tempfile.TemporaryDirectory() as td:
        scratch=Path(td)
        release=scratch/"release"
        release.mkdir()
        for name in ("cross_team_submission.zip","release_receipt.json","validate_daytona.log"):
            fetch(prefix+name,release/name)
        receipt=read(release/"release_receipt.json")
        packed=release/"cross_team_submission.zip"
        if sha(packed)!=receipt["zip_sha256"]:
            raise ValueError("Archive checksum mismatch")
        with zipfile.ZipFile(packed) as archive:
            for entry in archive.infolist():
                p=Path(entry.filename)
                if p.is_absolute() or ".." in p.parts or p.parts[0]!="submission" or (p.suffix not in (".py",".pt") and p.name!="requirements.txt"):
                    raise ValueError("Unexpected path in submission ZIP")
            archive.extractall(release)
        ckpt=release/"submission/v2_weights.pt"
        if sha(ckpt)!=receipt["submission_sha256"] or receipt["daytona_exit_code"] or receipt["daytona_p99_ms"]>=10:
            raise ValueError("Incomplete or changed Daytona export")
        fetch("runs/commute_finale/commute_finale_10seed.json", HERE/"arrival_tournament.json")
        result=read(HERE/"arrival_tournament.json")
        row=next(x for x in result["ranking"] if x["run_id"]==receipt["run_id"] and x["temperature"]==receipt["temperature"])
        if row["weights_sha256"]!=receipt["source_checkpoint_sha256"] or row["policy_digest"]!=receipt["source_policy_digest"]:
            raise ValueError("Scored identity mismatch")
        archive=scratch/"source.tgz"
        fetch(row["policy_volume_path"],archive)
        original=scratch/"original"
        with tarfile.open(archive) as tar:
            tar.extractall(original,members=safe_members(tar),filter="data")
        manifest={p.relative_to(original).as_posix():sha(p) for p in original.rglob("*") if p.is_file()}
        if hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()!=row["policy_digest"]:
            raise ValueError("Frozen original inference code mismatch")
        shutil.copy2(ckpt,original/"submission/v2_weights.pt")
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        traces=[subprocess.check_output([sys.executable,str(HERE/"replay_parity.py"),str(p),str(ROOT/"maps/two_rooms.wad")],
                                        cwd=scratch,env=env,text=True).strip().splitlines()[-1] for p in (original,release)]
        if traces[0]!=traces[1]:
            raise ValueError("Portable policy changed the matched replay")
        for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
            target=release/name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(ROOT/name,target)
        val=subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=release,env=env,capture_output=True,text=True,timeout=120)
        (release/"validate_local.log").write_text(val.stdout+val.stderr)
        if val.returncode:
            raise ValueError("Portable CPU validator failed")
        receipt.update(local_exit_code=0,action_trace_sha256=traces[0],local_p99_ms=max(map(float,re.findall(r"p99 ([\d.]+) ms",val.stdout))))
        (release/"release_receipt.json").write_text(json.dumps(receipt,indent=2))
        private=destination.with_name(".cross-team-verified-"+receipt["submission_sha256"][:12])
        shutil.copytree(release,private)
        private.rename(destination)
        return receipt

if __name__=="__main__":
    load_environment()
    print(json.dumps(receive(),indent=2))
