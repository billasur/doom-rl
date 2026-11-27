"""Ordered GPU alternatives for the same two frozen arena students."""
from pathlib import Path
import sys

import modal

if Path("/root/repo/arena_fusion_fleet.py").is_file():
    sys.path.insert(0,"/root/repo")
from arena_fusion_fleet import train_student
from modal_fleet import image,vol

app=modal.App("doom-rl-arena-fusion-fallback")


@app.function(image=image,volumes={"/data":vol},gpu=["L4","T4","A10"],cpu=(4,4),
              memory=(10240,10240),timeout=3050,max_containers=2,scaledown_window=2,retries=0)
def student(job,deadline):
    return train_student(job,deadline)
