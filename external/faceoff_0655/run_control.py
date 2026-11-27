"""Route both paired panels into two fresh CPU boxes, isolated from live trainers."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import json
import os
import sys
import tarfile
import time
from zoneinfo import ZoneInfo
from e2b import Sandbox

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from cloud_common import load_environment
from e2b_template import THREAD_ENVS
SRC = ("tools/wave1_eval.py", "tools/championship_eval.py", "tools/v2_night_eval.py",
       "eval/eval_suite.py", "eval/progression.py", "maps/gen_wads.py", "maps/pool.py",
       "submission/agent.py", "models/v0_net.py", "models/v1_spatial_net.py", "train/universal_reward.py")


def clock(h, m):
    return datetime.now(ZoneInfo("Asia/Kolkata")).replace(hour=h,minute=m,second=0,microsecond=0).timestamp()


def dispatch(index):
    key = os.environ[("E2B_API_KEY", "E2B_API_KEY_2")[index]]
    last = None
    while time.time() < clock(7, 7):
        try:
            box = Sandbox.create("doom-rl-cpu", api_key=key, timeout=840, envs=THREAD_ENVS,
                                 metadata={"generation": "sanskar-control3", "run_id": f"panel-{index}"})
            break
        except Exception as error:
            last = error
            if not any(x in str(error).lower() for x in ("429","concurren","rate limit","limit reached")):
                raise
            time.sleep(3)
    else:
        raise RuntimeError("Control box capacity unavailable") from last
    (HERE / f"box-{index}.json").write_text(json.dumps({"id":box.sandbox_id, "started":time.time()}))
    try:
        box.files.write("/tmp/faceoff.tar.gz", (HERE / "panel-source.tar.gz").read_bytes())
        cmd = f"mkdir -p /tmp/control && cd /tmp/control && tar xzf /tmp/faceoff.tar.gz && python control_panel.py {index} 2"
        box.commands.run(cmd, timeout=780)
        raw = box.files.read(f"/tmp/control/panel-{index}/episodes.jsonl", format="bytes")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != 222:
            raise ValueError("Incomplete control shard")
        (HERE / f"shard-{index}.jsonl").write_bytes(raw)
        print("Completed shard", index, len(rows), flush=True)
    finally:
        box.kill()


if __name__ == "__main__":
    load_environment()
    with tarfile.open(HERE / "panel-source.tar.gz", "w:gz") as bundle:
        for path in SRC:
            bundle.add(ROOT/path, arcname=path)
        for path in ("champ_eval.tar.gz","control_panel.py"):
            bundle.add(HERE/path, arcname=path)
        for path in ("agent.py","weights/policy.pt"):
            bundle.add(HERE.parent/"sanskar_run/submission"/path, arcname=f"control/{path}")
    for _ in iter(int, 1):
        delay = clock(6,55) - time.time()
        if delay <= 0:
            break
        time.sleep(min(delay, 30))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(dispatch, range(2)))
