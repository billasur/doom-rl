import hashlib
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
import numpy as np
import torch
from doom_env import make_env

package=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(package),str(package/"submission")]
spec=spec_from_file_location("candidate",package/"submission/agent.py")
module=module_from_spec(spec)
spec.loader.exec_module(module)
env=make_env(sys.argv[2],"MAP01",episode_ticks=2100,render_buffers=True)
try:
    agent=module.DoomAgent(env.observation_space,env.action_space,"cpu")
    if len(sys.argv)==4:
        agent.temperature=float(sys.argv[3])  # The scorer overrides temperature after loading the raw checkpoint.
    agent.reset()
    torch.manual_seed(2704)
    obs,_=env.reset(seed=9103)
    actions=[]
    for i in range(256):
        action=agent.act(obs)
        actions.append(np.asarray(action,dtype=np.int8).tobytes())
        obs,_,terminated,truncated,_=env.step(action)
        if terminated or truncated:
            obs,_=env.reset(seed=9104+i)
            agent.reset()
    assert len(set(actions))>1
    print(hashlib.sha256(b"".join(actions)).hexdigest())
finally:
    env.close()
