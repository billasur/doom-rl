"""Freeze and identify the exact inference code used in a scored arena export."""
import hashlib
import json
import tarfile


def snapshot(folder, storage):
    files = sorted(path for name in ("submission", "models") for path in (folder/name).rglob("*")
                   if path.is_file() and not path.is_symlink() and
                   (path.suffix == ".py" or path.relative_to(folder).as_posix() == "submission/requirements.txt")
                   and "__pycache__" not in path.parts)
    if folder/"submission/agent.py" not in files:
        raise ValueError(f"Missing submission/agent.py in {folder}")
    index = {}
    for path in files:
        with path.open("rb") as stream:
            index[path.relative_to(folder).as_posix()]=hashlib.file_digest(stream,"sha256").hexdigest()
    digest = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    archive = storage / f"{digest}.tar.gz"
    if not archive.exists():
        with tarfile.open(archive, "w:gz") as tar:
            for p in files:
                tar.add(p, arcname=p.relative_to(folder), recursive=False)
    return digest
