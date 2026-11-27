"""Two deadline-bounded L4 students. Referee dispatch uses a separate app from the commute."""
import json
import sys
import time
from pathlib import Path

import modal
if Path("/root/repo/modal_fleet.py").is_file():
    sys.path.insert(0, "/root/repo")
from commute_fleet import train_before
from modal_fleet import DATA, image, vol

app = modal.App("doom-rl-arena-fusion")


@app.function(image=image, volumes={"/data": vol}, gpu="L4", cpu=(4,4), memory=(10240,10240),
              timeout=3050, max_containers=2, scaledown_window=2, retries=0)
def fusion_l4(job, deadline):
    return train_student(job,deadline)


def train_student(job, deadline):
    if deadline <= time.time()+60 or deadline > time.time()+3050:
        raise ValueError("Invalid fusion deadline")
    reservation = modal.Dict.from_name("doom-rl-arena-fusion-reservations", create_if_missing=True)
    name = job["run_id"]
    if not reservation.put(name, modal.current_function_call_id(), skip_if_exists=True):
        return {"duplicate":name}
    manifest = DATA/"map_pools"/job["obsidian_pool"]/"train/manifest.json"
    vol.reload()
    print("Training on OBSIDIAN pool", job["obsidian_pool"], "manifest bytes", manifest.stat().st_size, flush=True)
    return train_before(job,deadline)
