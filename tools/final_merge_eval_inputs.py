"""Freeze evaluator source, seed plan, benchmark references, and training exports."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import secrets
import shutil
import tarfile
from cloud_common import ROOT,fetch,identifier
from final_merge_eval_metrics import QUOTAS,write

BASE=ROOT/"orchestrator/results/final_merge"
OUT=BASE/"championship"
CACHE=OUT/"weights"
ASSET=ROOT/"external/faceoff_0655/champ_eval.tar.gz"
ASSET_SHA="993ff0564e8d28f3c3382de3987c22116e12784be4eccdd41168d3e4193566a1"
PANEL1=tuple(range(1510,1520))
SCREEN=(37001,37002)
ENGINE=("tools/wave1_eval.py","tools/championship_eval.py","tools/v2_night_eval.py","tools/arena_skill_evidence.py",
        "eval/eval_suite.py","eval/progression.py","maps/gen_wads.py","maps/pool.py","train/universal_reward.py")


def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def load(path):return json.loads(Path(path).read_text())


def manifest():
    choices=load(BASE/"manifest.json")
    if len({c["run_id"] for c in choices})!=30:raise ValueError("Expected 30 distinct final runs")
    for k,n in (("2-expert",15),("3-expert",15)):
        if sum(c["cohort"]==k for c in choices)!=n:raise ValueError("Final cohort inventory differs")
    for c in choices:
        name=identifier(c["run_id"])
        if c["weights_path"]!=f"runs/final_merge/{name}/training/final_weights.pt" or c["state_path"]!=f"runs/final_merge/{name}/training/state.pt":
            raise ValueError("Wrong training artifact for "+name)
        if c["config"]["aux"] != .5:raise ValueError("Unexpected auxiliary coefficient")
        c["abi"]="gate"
        if c["temperature"]!=(.5 if c["abi"]=="home" else 1.):raise ValueError("Unexpected deployment temperature")
    return choices


def seed_plan():
    OUT.mkdir(parents=True,exist_ok=True)
    secret=OUT/"seed_draw.private.json"
    if not secret.exists():
        start=10_000_000+secrets.randbelow(900_000_000)
        write(secret,dict(start=start,salt=secrets.token_hex(32)))
        secret.chmod(0o600)
    raw=load(secret)
    h=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    plan=dict(matched_repeats=list(PANEL1),unseen_count=5,unseen_commit_sha256=h,screen_repeats=SCREEN,
              map_asset_sha256=ASSET_SHA,screen_maps=16,repeats_per_screen=2,cohort_quotas=QUOTAS,
              final_temperatures="Predeclared deployment temperature per policy. No test-panel selection.",
              interval="12,000 matched whole-repeat bootstrap draws, equal map weights within the competition domains",
              screen_metric="Mean 13-map real sum + twice mean three-map T3 sum; ties by ordered unlocks then run ID.",
              promotion="Positive point composite deltas against B04 on both panels and at least 10/30 ordered unlocks on the primary panel. Rank eligible gates by mean of the two panel composites. Otherwise use B08 if its fresh-panel point composite exceeds B04, else B04. Report fresh unlocks and paired 95% intervals.")
    marker=OUT/"protocol.json"
    if marker.exists() and load(marker)["unseen_commit_sha256"]!=h:raise ValueError("Seed commitment mismatch")
    write(marker,plan)
    return tuple(range(raw["start"],raw["start"]+5))


def references():
    old=ROOT/"orchestrator/results/arena/round_3"
    b04=load(old/"decision.json")["winner"]
    commute=load(ROOT/"venue_handoff/commute_0810/runs/commute_finale/commute_finale_10seed.json")
    b08=next(r for r in commute["ranking"] if r["run_id"]=="arena_b_r4_08")
    control=load(old/"control3_registration.json")
    copies=[("B04",b04,old/"inputs"/b04["cached_weights"]),("Commute_B08",b08,None),
            ("Sanskar",control,ROOT/"external/sanskar_run/submission/weights/policy.pt")]
    CACHE.mkdir(exist_ok=True,parents=True)
    refs=[]
    for name,row,source in copies:
        target=CACHE/(name+".pt")
        if not target.exists():
            if source:shutil.copy2(source,target)
            else:fetch(row["weights_path"],target)
        if sha(target)!=row["weights_sha256"]:raise ValueError("Reference weight mismatch: "+name)
        refs.append(dict(run_id=name,source_run_id=row["run_id"],abi="sanskar" if name=="Sanskar" else "home",
                         cohort="reference",temperature=row["temperature"],weights_path=row["weights_path"],
                         state_path=row.get("state_path"),weights_sha256=row["weights_sha256"],local_weights=str(target),
                         code_root=str(ROOT/"external/sanskar_run") if name=="Sanskar" else b04["code_root"]))
    write(OUT/"controls.json",refs)
    return refs


def build_code(include_gate=True):
    if sha(ASSET)!=ASSET_SHA:raise ValueError("Evaluation map asset changed")
    dest=OUT/"runtime";dest.mkdir(parents=True,exist_ok=True)
    files={}
    roots={"home":ROOT,"sanskar":ROOT}
    if include_gate:roots["gate"]=Path(next(c["code_root"] for c in manifest() if c["abi"]=="gate"))
    for abi,source in roots.items():
        if not (source/"submission/agent.py").is_file():raise FileNotFoundError(f"Missing {abi} source")
        target=dest/"code"/abi;target.mkdir(parents=True,exist_ok=True)
        sourcefiles={p:ROOT/p for p in ENGINE}
        for folder in ("models","submission"):
            for p in (source/folder).rglob("*"):
                if p.is_file() and (p.suffix==".py" or p.name=="requirements.txt") and "__pycache__" not in p.parts:
                    sourcefiles[p.relative_to(source).as_posix()]=p
        if abi=="sanskar":sourcefiles["native/agent.py"]=ROOT/"external/sanskar_run/submission/agent.py"
        for rel,p in sourcefiles.items():
            out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out);files[out.relative_to(dest).as_posix()]=sha(out)
    worker=dest/"referee.py";shutil.copy2(ROOT/"tools/final_merge_eval_worker.py",worker);files["referee.py"]=sha(worker)
    with tarfile.open(ASSET) as arc:arc.extractall(dest/"asset",filter="data")
    for p in (dest/"asset").rglob("*"):
        if p.is_file():files[p.relative_to(dest).as_posix()]=sha(p)
    bundle=OUT/"runtime.tar.gz"
    with tarfile.open(bundle,"w:gz") as arc:
        for rel in sorted(files):arc.add(dest/rel,arcname=rel,recursive=False)
    write(OUT/"runtime_sha256.json",dict(archive_sha256=sha(bundle),files=files))
    return dest


def fetch_candidate(c):
    target=CACHE/(c["run_id"]+".pt")
    if not target.is_file() or sha(target)!=c["weights_sha256"]:
        incoming=target.with_suffix(".unverified")
        try:
            fetch(c["weights_path"],incoming)
            if sha(incoming)!=c["weights_sha256"]:
                raise ValueError("Stored export differs from the screened neural weights: "+c["run_id"])
            incoming.replace(target)
        finally:
            incoming.unlink(missing_ok=True)
    return dict(c,local_weights=str(target))
