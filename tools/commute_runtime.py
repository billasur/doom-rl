"""Materialize the separate inference source for the two-expert entry."""
import shutil
from pathlib import Path


def gate_runtime(source, dest, *, cross_team=False):
    dest=Path(dest)
    for name in ("eval","maps","models","submission","tools","train"):
        folder=dest/name
        folder.mkdir(parents=True,exist_ok=True)
        for path in (source/name).glob("*.py"):
            shutil.copy2(path,folder/path.name)
    for path in (source/"tools"/"gate_overlay").glob("*/*.py"):
        shutil.copy2(path,dest/path.relative_to(source/"tools"/"gate_overlay"))
    if cross_team:
        overlay=source/"tools"/"cross_gate_overlay"
        for path in overlay.glob("*/*.py"):
            shutil.copy2(path,dest/path.relative_to(overlay))
    for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad","submission/requirements.txt"):
        origin=source/name
        if origin.is_file():
            (dest/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(origin,dest/name)
    return dest
