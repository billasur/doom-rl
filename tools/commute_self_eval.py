"""Screen the final E2B export locally before the trusted transport uploads it."""
import hashlib
import json
import os
from championship_eval import run_shard
from commute_funnel import SCREEN_MAPS, SCREEN_REPEATS, screen


def evaluate(name, root, output, temps):
    weights=output/"training/final_weights.pt"
    rows_path=output/"self_eval.jsonl"
    tasks=[("0",t,r,m) for t in temps for r in SCREEN_REPEATS for m in SCREEN_MAPS]
    os.environ.update(DOOM_ARENA_COMPACT="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    run_shard(tasks,{"0":weights},root/"runtime/eval.tar.gz",root,rows_path)
    rows=[json.loads(line) for line in rows_path.read_text().splitlines()]
    with weights.open("rb") as src:
        checksum=hashlib.file_digest(src,"sha256").hexdigest()
    summary=json.loads((output/"training/train_summary.json").read_text())
    choice=dict(run_id=name,step=summary["global_step"],family="e2b_polish",team="E2B",best=False,
                weights_sha256=checksum,weights_path=f"runs/e2b_wave4/{name}/training/final_weights.pt",
                state_path=f"runs/e2b_wave4/{name}/training/state.pt",standalone_certified=False)
    result=screen(choice,rows,temps)
    (output/"commute_screen.json").write_text(json.dumps(result,allow_nan=False))
