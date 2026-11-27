from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"tools"))
from cloud_common import load_environment,volume
load_environment()
with volume().batch_upload(force=True) as batch:
    for name in ("shard-0.jsonl","shard-1.jsonl","native_2seed.json","native_10seed.json","control_panel.py"):
        batch.put_file(here/name,"arena/round_3/control3/"+name)
print("Archived 444 paired episodes and their native-temperature score records")
