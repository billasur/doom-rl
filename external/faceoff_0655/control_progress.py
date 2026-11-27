from concurrent.futures import ThreadPoolExecutor
import os,json
from pathlib import Path
from dotenv import load_dotenv
from e2b import Sandbox
here=Path(__file__).resolve().parent
load_dotenv(here.parents[1]/".env")
def snapshot(i):
    receipt=here/f"box-{i}.json"
    if (here/f"shard-{i}.jsonl").exists():
        return (i,"finished")
    box=Sandbox.connect(json.loads(receipt.read_text())["id"],api_key=os.environ[("E2B_API_KEY","E2B_API_KEY_2")[i]])
    result=box.commands.run(f"wc -l /tmp/control/panel-{i}/episodes.jsonl",timeout=10)
    return (i,result.stdout.strip())
with ThreadPoolExecutor(2) as pool:
    print(list(pool.map(snapshot,range(2))))
