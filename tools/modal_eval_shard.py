import json
import sys
from pathlib import Path
from championship_eval import run_shard

if __name__=='__main__':
    root=Path(sys.argv[1]); tasks=json.loads(sys.argv[3])
    run_shard(tasks,{tasks[0][0]:Path('/data')/sys.argv[2]},Path('/data/runs/v2_gen01/inputs/champ_eval.tar.gz'),
              root,root/'rows.jsonl',workers=4)
