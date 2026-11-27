"""Evaluate frozen exported policies without credentials or training code execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import sys

_AGENT=None
_GAMES=None
_SPEC=None


def init(policy,asset,spec,weights):
    global _AGENT,_GAMES,_SPEC
    sys.path[:0]=[str(policy/"tools"),str(policy)]
    import torch
    torch.set_num_threads(1)
    from championship_eval import suite
    from doom_env import action_space, observation_space
    from submission.agent import DoomAgent
    os.chdir(tempfile.mkdtemp(prefix="doom-merge-worker-"))
    _GAMES=suite(asset);_SPEC=spec
    if spec["abi"]=="sanskar":
        from importlib.util import module_from_spec,spec_from_file_location
        native=spec_from_file_location("native_sanskar",policy/"native/agent.py")
        module=module_from_spec(native);native.loader.exec_module(module)
        if module.TEMPERATURE!=spec["temperature"]:raise ValueError("Native temperature mismatch")
        _AGENT=module.DoomAgent(observation_space(),action_space(),"cpu")
        _AGENT.depth=_AGENT.use_rgb
    else:
        _AGENT=DoomAgent(observation_space(),action_space(),"cpu")
        _AGENT.load_checkpoint(weights)
        _AGENT.temperature=spec["temperature"]


def episode(job):
    from eval.eval_suite import run_episode
    from v2_night_eval import proxy
    from arena_skill_evidence import ordered_unlock
    repeat,index=job
    suite,path,map_name,tier=_GAMES[index]
    seed=(int.from_bytes(hashlib.sha256(f"{tier}/{path.name}/{map_name}".encode()).digest()[:4],"big")+repeat*104729)%2**32
    row,_,_=run_episode(_AGENT,path,map_name,tier,seed,2100)
    if getattr(_AGENT,"reported",False):raise ValueError("Native policy reported an inference failure")
    compact={k:row[k] for k in ("tier","wad","map","seed","dead","exit","kills","keys_picked","locked_opened","steps")}
    compact.update(checkpoint=_SPEC["run_id"],temperature=_SPEC["temperature"],suite=suite,repeat=repeat,
                   competition_proxy=proxy(row),ordered_t3_proof=ordered_unlock(row) if tier=="tier3_keycard" else None)
    return compact


def main(root,config,out,workers):
    spec=json.loads(config.read_text())
    weights=root/"weights"/(spec["run_id"]+".pt")
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=spec["weights_sha256"]:raise ValueError("Frozen weight digest differs")
    policy=root/"code"/spec["abi"]
    if spec["abi"]=="sanskar":
        location=policy/"native/weights/policy.pt";location.parent.mkdir(parents=True,exist_ok=True)
        if not location.exists():os.link(weights,location)
    ctx=get_context("fork" if sys.platform=="linux" else "spawn")
    with ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=init,initargs=(policy,root/"asset",spec,weights)) as pool,out.open("w",buffering=1) as stream:
        futures=[pool.submit(episode,task) for task in spec["tasks"]]
        for future in as_completed(futures):
            row=future.result()
            stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("config",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args();main(a.root.resolve(),a.config.resolve(),a.out.resolve(),a.workers)
