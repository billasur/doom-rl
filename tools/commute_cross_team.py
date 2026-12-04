"""Attach the external benchmark and gate a cross-team allocation on paired evidence."""
import json
from pathlib import Path
import subprocess
import sys
import time

from cloud_common import ROOT, publish
from v2_night import marker

RECORD = ROOT/"orchestrator/results/arena/round_3"


def review(report):
    from arena_schedule import dump
    registration=json.loads((RECORD/"control3_registration.json").read_text())
    work=ROOT/"external/faceoff_0655"
    target=RECORD/"control3_fork.json"
    result=dict(authorized=False,control=registration)
    def record():
        dump(target,result)
        publish(target,"arena/round_3/control3/fork.json")
    while not all((work/f"shard-{i}.jsonl").is_file() for i in range(2)) and time.time()<marker("07:15"):
        time.sleep(2)
    try:
        subprocess.run([sys.executable,str(work/"compare.py"),"preliminary","final"],check=True)
        for name in ("preliminary","final"):
            path=work/f"{name}_comparison.json"
            publish(path,"arena/round_3/control3/"+path.name)
        comparison=json.loads((work/"final_comparison.json").read_text())
        result.update(meaningful_subsets=comparison["meaningful_subsets"],opponent=comparison["opponent"])
        if comparison["meaningful_subsets"]:
            cert_path=work/"gate-r3-certificate.json"
            matching=[report["fusion"]["real_combat"],report["fusion"]["keycard"],registration]
            expected=[{k:r[k] for k in ("run_id","temperature","weights_sha256")} for r in matching]
            if (work/"gate-r3").exists() and not cert_path.exists():
                until=time.monotonic()+30
                while not cert_path.exists() and time.monotonic()<until:
                    time.sleep(1)
            certificate=json.loads(cert_path.read_text()) if cert_path.exists() else {}
            if not certificate.get("passed") or certificate.get("experts")!=expected:
                subprocess.run([sys.executable,str(work/"rehearse.py"),"final"],check=True,timeout=120)
                subprocess.run([sys.executable,str(work/"validate_gate.py"),"3"],check=True,timeout=120)
                certificate=json.loads(cert_path.read_text())
            if not certificate["passed"] or any(certificate["experts"][i] !=
                {k:r[k] for k in ("run_id","temperature","weights_sha256")} for i,r in enumerate(matching)):
                raise ValueError("Cross-team gate certificate has different experts")
            for name in ("gate-r3-certificate.json","validate_gate_r3_daytona.log","validate_gate_r3_local.log"):
                publish(work/name,"arena/round_3/control3/"+name)
            result.update(authorized=True,certificate=certificate)
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        result.update(error=str(error))
    record()
    return result
