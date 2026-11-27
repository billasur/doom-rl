from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from cloud_common import fetch, load_environment
from championship import ASSET


def validate():
    from daytona import Daytona
    box = next(b for b in Daytona().v0.list() if b.name == "doom-rl-coordinator")
    clone = HERE.parent / "sanskar_run"
    archive = HERE / "control-validator.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        for base, name in ((clone, "submission/agent.py"), (clone, "submission/requirements.txt"),
                           (clone, "submission/weights/policy.pt"), (ROOT, "validate.py"),
                           (ROOT, "docker/requirements.lock"), (ROOT, "maps/two_rooms.wad")):
            out.add(base/name, arcname=name)
    tmp = "/tmp/doom-control3-" + uuid.uuid4().hex
    box.fs.upload_file(str(archive), tmp + ".tgz")
    cmd = (f"mkdir -p {tmp} && tar xzf {tmp}.tgz -C {tmp} && cd {tmp} && "
           "env -i PATH=\"$PATH\" HOME=\"$PWD\" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
           "MKL_NUM_THREADS=1 python validate.py --device cpu")
    result = box.process.exec(cmd, timeout=120)
    (HERE / "validate_daytona.log").write_text(result.result)
    print("Daytona validator exit", result.exit_code, flush=True)
    if result.exit_code or "agent pinned to 1 CPU" not in result.result:
        raise RuntimeError("Daytona validation failed")


def maps():
    path = HERE / "champ_eval.tar.gz"
    fetch(ASSET, path)
    print("Frozen asset", ASSET, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    load_environment()
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(task) for task in (maps, validate)]
        for f in futures:
            f.result()
