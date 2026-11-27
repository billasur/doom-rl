"""Shared artifact transport for the DOOM cloud workers."""

import re
import tarfile
from pathlib import Path, PurePosixPath

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "doom-rl-vol-v2"
SOURCE_DIRS = ("tools", "eval", "train", "submission", "models", "maps", "configs", "orchestrator", "tests", "docs")
SOURCE_FILES = ("AGENTS.md", "validate.py", "modal_fleet.py", "pyproject.toml", "README.md", "docker/requirements.lock")


def load_environment():
    path = ROOT / ".env"
    if path.is_file():
        from dotenv import load_dotenv

        load_dotenv(path)


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


def relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a safe relative path, got {value!r}")
    return path.as_posix()


def volume():
    return modal.Volume.from_name(VOLUME, version=2)


def fetch(remote, local):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(local.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            for chunk in volume().read_file(relative(remote)):
                stream.write(chunk)
        temporary.replace(local)
    finally:
        temporary.unlink(missing_ok=True)


def publish(file, remote):
    with volume().batch_upload(force=True) as batch:
        batch.put_file(file, relative(remote))


def source_bundle(destination, *, team_root=None):
    with tarfile.open(destination, "w:gz") as archive:
        paths = [ROOT / name for name in SOURCE_FILES]
        for name in SOURCE_DIRS:
            paths.extend((ROOT / name).rglob("*"))
        for path in sorted(paths):
            relative_path = path.relative_to(ROOT)
            if (path.is_file() and not path.is_symlink()
                    and (path.suffix in {".py", ".json", ".yaml", ".md", ".toml", ".lock"}
                         or relative_path.as_posix() == "maps/two_rooms.wad"
                         or (relative_path.parts[:2] == ("tests", "fixtures") and path.suffix == ".wad"))
                    and not any(part.startswith(".") or part in {"results", "phase0", "plots", "__pycache__"}
                                for part in relative_path.parts)):
                if team_root is not None and relative_path.parts[0] in {"train", "models", "submission", "configs"}:
                    path = team_root / relative_path
                    if not path.is_file() or path.is_symlink():
                        continue
                archive.add(path, arcname=relative_path, recursive=False)
        if team_root is not None:
            for folder in ("train","models","submission"):
                for path in (team_root/folder).rglob("*.py"):
                    relative_path=path.relative_to(team_root)
                    if (not path.is_symlink() and not (ROOT/relative_path).exists()
                        and all(not part.startswith(".") for part in relative_path.parts)):
                        archive.add(path,arcname=relative_path,recursive=False)
