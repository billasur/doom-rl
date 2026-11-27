"""Train an isolated PPO gate and run the standard Wave 4 self-screen in the same E2B box."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

from commute_runtime import gate_runtime


def run(name, experts, temperatures, until, seed, learning_rate):
    source=Path(__file__).resolve().parents[1]
    output=Path(os.environ["DOOM_OUTPUT"])
    with tempfile.TemporaryDirectory() as td:
        work=gate_runtime(source,Path(td)/"repo",cross_team=True)
        for asset in ("procedural","obs100"):
            with tarfile.open(source/f"runtime/{asset}.tar.gz") as archive:
                archive.extractall(work,filter="data")
        runtime=work/"runtime"
        runtime.mkdir(exist_ok=True)
        (runtime/"eval.tar.gz").symlink_to(source/"runtime/eval.tar.gz")
        cfg=[]
        for letter,spec in zip("abc",experts,strict=True):
            path=source/spec["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=spec["sha"]:
                raise ValueError("Frozen gate expert differs from registration")
            cfg.extend((f"--expert-{letter}",str(path),f"--expert-{letter}-temperature",str(spec["temp"])))
        env={**os.environ,"PYTHONPATH":str(work)+os.pathsep+str(work/"tools")}
        args=[sys.executable,"-u","-m","train.commute_moe",*cfg,"--device","cpu","--maps",str(work/"maps/train"),
              "--obsidian-train",str(runtime/"obs100"),"--obsidian-count","100","--out-dir",str(output/"training"),
              "--run-id",name,"--workers","8","--seconds",str(int(until-time.time())),"--seed",str(seed),"--learning-rate",str(learning_rate)]
        subprocess.run(args,cwd=work,env=env,check=True)
        code=("import sys,json;from pathlib import Path;from commute_self_eval import evaluate;"
              "evaluate(sys.argv[1],Path.cwd(),Path(sys.argv[2]),json.loads(sys.argv[3]))")
        subprocess.run([sys.executable,"-c",code,name,str(output),json.dumps(temperatures)],cwd=work,env=env,check=True)


if __name__=="__main__":
    name,experts,temps,until,seed,lr=sys.argv[1:]
    run(name,json.loads(experts),json.loads(temps),float(until),int(seed),float(lr))
