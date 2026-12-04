"""Fine-tune the released router on keycard training maps with frozen experts."""

import argparse
import copy
import json
from functools import partial
import math
from pathlib import Path
import time

import gymnasium as gym
import torch

from doom_env import action_space, observation_space
from models.commute_moe import TEMPERATURE_KEY
from models.final_gate import FinalGate
from train.cross_curriculum import CrossCurriculum
from train.final_gate import collect, update
from train.train_v1 import TIERS, isolated_vizdoom_worker

ROUTE_TEMPERATURE = "_route_temperature"


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    route_metadata = initial.pop(ROUTE_TEMPERATURE, None)
    action_temperature = float(initial[TEMPERATURE_KEY])
    route_temperature = float(route_metadata) if route_metadata is not None else 1.0
    if not all(math.isfinite(t) and t > 0 for t in (action_temperature, route_temperature)):
        raise ValueError("Router training requires positive finite sampling temperatures")
    model = FinalGate.from_checkpoint((observation_space(), action_space()), initial)
    model.training_action_temperature = action_temperature
    if model.mode == "hard":
        model.training_route_temperature = route_temperature
    anchor = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=9e-5, eps=1e-5)
    maps_root, pickup_root = args.maps.resolve(), args.pickup.resolve()
    maps = [tuple(sorted((maps_root / tier).glob("*.wad"))) for tier in TIERS]
    drill = tuple(sorted(pickup_root.glob("*.wad")))
    if not all(maps) or not drill:
        raise ValueError("Expected training WADs for the four tiers and pickup drills")
    workers = 6
    worker = partial(CrossCurriculum, maps, (.25, .25, .25, .25), 2100,
                     reward_settings=dict(key_pickup=10, locked_open=22, exit=24, locked_progress=8, exit_progress=8),
                     reward_mode="v2_generalist", categorical=True, depth=True, visits=model.visits,
                     label_teacher_domains=True, reverse_maps={"branch": drill},
                     fusion_episode_mix={"tier3": .70, "keycard": .15, "combat": .05, "procedural": .05, "tier4": .05})
    deadline = time.monotonic() + args.seconds
    env = gym.vector.AsyncVectorEnv([worker] * workers, context="spawn", worker=isolated_vizdoom_worker,
                                   autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    try:
        observations, info = env.reset(seed=args.seed)
        state = (observations, info, None, None, None)
        steps = 0
        while time.monotonic() < deadline:
            batch, state = collect(env, model, state, 64)
            update(model, optimizer, batch, aux_weight=args.aux_weight, anchor=anchor, anchor_weight=1.25)
            steps += len(batch["choice"])
    finally:
        env.close(timeout=3)
    if not steps:
        raise RuntimeError("The router did not complete a training update")
    result = model.checkpoint(temperature=action_temperature)
    if route_metadata is not None:
        result[ROUTE_TEMPERATURE] = route_metadata.cpu()
    if any(not torch.equal(value, initial[name]) for name, value in result.items() if name.startswith("experts.")):
        raise RuntimeError("The router trial changed frozen expert weights")
    if torch.equal(result["head.weight"], initial["head.weight"]):
        raise RuntimeError("The router weights did not change")
    torch.save(result, args.output)
    args.summary.write_text(json.dumps({"steps": steps, "action_temperature": action_temperature,
                                        "route_temperature": route_temperature, "aux_weight": args.aux_weight}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "maps", "pickup", "output", "summary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=85)
    parser.add_argument("--aux-weight", type=float, default=.04)
    args = parser.parse_args()
    if not math.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("The auxiliary loss weight must be finite and nonnegative")
    train(args)
