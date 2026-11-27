from pathlib import Path
import sys
import tempfile
import json
here=Path(__file__).resolve().parent
repo=here/"gate-r2"
sys.path[:0]=[str(repo),str(repo/"tools")]
from championship_eval import run_shard

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        output=here/"gate_screen_probe.jsonl"
        run_shard([("0",.5,1500,0),("0",.85,1501,19)],{"0":repo/"out/final_weights.pt"},
                  here/"champ_eval.tar.gz",root,output,workers=1)
        print([(r["tier"],r["map"],r["seed"],r["competition_proxy"]) for r in map(json.loads,output.read_text().splitlines())])
