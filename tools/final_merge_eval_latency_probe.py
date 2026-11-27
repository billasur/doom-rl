"""One-CPU Linux IPC latency on identical observation traces for every export."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from doom_env import limits as limits,make_env,remote

SEEDED_SERVER = (
    'import runpy, torch; '
    'torch.random.default_generator.manual_seed(681); '
    'runpy.run_module("doom_env.remote", run_name="__main__")'
)


def seed_for(repeat):
    base=int.from_bytes(hashlib.sha256(b"two_rooms/two_rooms.wad/MAP01").digest()[:4],"big")
    return (base+repeat*104729)%2**32


def observe(trace, value):
    for key, field in sorted(value.items()):
        trace.update(key.encode() + b"\0")
        if isinstance(field, dict):
            observe(trace, field)
        else:
            array = np.ascontiguousarray(field)
            trace.update(f"{array.dtype}:{array.shape}".encode() + b"\0")
            trace.update(array.tobytes())


@contextlib.contextmanager
def agent_server(repo,core,scratch):
    server=remote.listen(scratch/"agent.sock")
    env={**os.environ,**limits.THREAD_ENV}
    with (scratch/"agent.log").open("w") as log:
        proc=subprocess.Popen([sys.executable,"-c",SEEDED_SERVER,"serve","--socket",remote.address(server),
                               "--repo",str(repo),"--device","cpu"],cwd=scratch,env=env,
                              stdout=log,stderr=subprocess.STDOUT,preexec_fn=lambda:os.sched_setaffinity(0,{core}))
        conn=None
        try:
            conn=remote.AgentConnection.accept(server,limits.INIT_TIMEOUT_S,alive=lambda:proc.poll() is None)
            conn.init("cpu",timeout=limits.INIT_TIMEOUT_S)
            if os.sched_getaffinity(proc.pid)!={core}:raise RuntimeError("Agent process is not on the requested CPU")
            yield conn
        finally:
            if conn:conn.close()
            server.close()
            try:proc.wait(timeout=3)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()

def main(root):
    manifest=json.loads((root/"manifest.json").read_text())
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Timing requires Linux CPU affinity")
    names = manifest["names"]
    affinity = os.sched_getaffinity(0)
    if len(affinity) < 2 or "B04" not in names:
        raise RuntimeError("Timing requires separate game and agent CPUs and the frozen B04 reference")
    core = max(affinity)
    official={}
    for name in names:
        repo=root/name
        result=subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=repo,capture_output=True,text=True,timeout=65)
        log = result.stdout + result.stderr
        stats=re.findall(r"p99 ([\d.]+) ms",log)
        official[name]=dict(exit_code=result.returncode,p99_ms=max(map(float,stats)) if stats else None,
                            pinned="agent pinned to 1 CPU" in log,
                            log_sha256=hashlib.sha256(log.encode()).hexdigest(), log=log)
        if not official[name]["pinned"] or result.returncode or not stats:
            print("Official Daytona validation failed", name, log, flush=True)
        else:
            print("Official validator", name, official[name]["p99_ms"], "ms", flush=True)
    output = dict(cpu=core, environment=dict(platform=platform.platform(), python=sys.version.split()[0]),
                  official=official, observations="Identical two_rooms RGB/depth observations and episode resets for every policy. "
                  "The environment follows independently seeded action-space samples up to 96 decisions per repeat. "
                  "The scorer round trip is timed. Agent CPU generators start with seed 681. "
                  "All agent processes share one CPU and are queried serially in rotated order.",
                  sample_unit="milliseconds", samples={n: {} for n in names}, traces={})
    with contextlib.ExitStack() as stack:
        clients={}
        for n in names:
            scratch=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            clients[n]=stack.enter_context(agent_server(root/n,core,scratch))
        os.sched_setaffinity(0, affinity - {core})
        for seq,rep in enumerate(manifest["repeat_ids"]):
            e=make_env(root/"B04/maps/two_rooms.wad","MAP01",episode_ticks=2100,render_buffers=True)
            trace = hashlib.sha256()
            try:
                seed=seed_for(rep);obs,_=e.reset(seed=seed);e.action_space.seed(seed)
                for n,c in clients.items():
                    c.reset(limits.RESET_TIMEOUT_S);output["samples"][n][str(rep)]=[]
                for t in range(96):
                    observe(trace, obs)
                    offset=(seq+t)%len(names)
                    timeout = limits.FIRST_ACT_TIMEOUT_S if t == 0 else limits.ACT_TIMEOUT_S
                    for n in names[offset:]+names[:offset]:
                        start=time.perf_counter_ns();clients[n].act(obs,timeout=timeout)
                        output["samples"][n][str(rep)].append((time.perf_counter_ns()-start)/1e6)
                    obs,_,terminated,truncated,_=e.step(e.action_space.sample())
                    if terminated or truncated:break
                output["traces"][str(rep)] = {"seed": seed, "steps": t + 1, "sha256": trace.hexdigest()}
            finally:e.close()
        print("Captured", len(output["traces"]), "paired repeat blocks on CPU", core, flush=True)
    target=root/"timings.json";target.write_text(json.dumps(output,allow_nan=False))

if __name__=="__main__":main(Path(sys.argv[1]).resolve())
