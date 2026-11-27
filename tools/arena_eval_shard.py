"""Evaluate frozen inference sources in a private directory per distinct policy bundle."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


def main(tasks, policies):
    root = Path(__file__).resolve().parents[1]
    groups = {}
    for label, policy in policies.items():
        with (root / policy["weight"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != policy["sha256"]:
                raise ValueError("Checkpoint bytes changed since arena registration")
        groups.setdefault(policy["policy"], set()).add(label)
    target = Path(os.environ["DOOM_OUTPUT"]) / "episodes.jsonl"
    with target.open("wb") as output, tempfile.TemporaryDirectory() as tmp:
        for index, (policy, labels) in enumerate(groups.items()):
            work = Path(tmp)/str(index)
            for folder in ("tools","eval","maps","train"):
                (work/folder).mkdir(parents=True)
                for source in (root/folder).glob("*.py"):
                    shutil.copyfile(source,work/folder/source.name)
            shutil.copyfile(root/"maps/two_rooms.wad",work/"maps/two_rooms.wad")
            (work/"runtime").mkdir()
            (work/"runtime/eval.tar.gz").symlink_to(root/"runtime/eval.tar.gz")
            for label in labels:
                (work/f"runtime/{label}.pt").symlink_to(root/policies[label]["weight"])
            with tarfile.open(root / policy) as bundle:
                bundle.extractall(work, filter="data")
            manifest = {}
            for folder in ("submission","models"):
                for path in (work/folder).rglob("*"):
                    if path.is_file():
                        with path.open("rb") as stream:
                            manifest[path.relative_to(work).as_posix()] = hashlib.file_digest(stream,"sha256").hexdigest()
            digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
            if Path(policy).name != digest+".tar.gz":
                raise ValueError("Inference code digest differs from registered source")
            part = [row for row in tasks if row[0] in labels]
            env = dict(os.environ, DOOM_OUTPUT=str(work), PYTHONPATH=str(work), DOOM_ARENA_COMPACT="1")
            subprocess.run([sys.executable, "tools/championship_eval.py", json.dumps(part)],env=env,cwd=work,check=True)
            with (work/"episodes.jsonl").open("rb") as stream:
                shutil.copyfileobj(stream,output)
            output.flush()


if __name__ == "__main__":
    main(json.loads(sys.argv[1]), json.loads(sys.argv[2]))
