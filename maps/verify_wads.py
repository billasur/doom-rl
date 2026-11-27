"""Smoke-test generated maps using the official wrapper."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from doom_env import make_env

from gen_wads import TIERS


def verify(path, seed, steps):
    env = make_env(path, render_buffers=False)
    try:
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        assert env.mapinfo.format == "udmf", path
        tier = TIERS.index(path.parent.name)
        geometry = env.mapinfo.lines
        neighbors = defaultdict(set)
        for front, back in zip(geometry.front, geometry.back):
            if front >= 0 and back >= 0:
                neighbors[front].add(back)
                neighbors[back].add(front)
        seen, pending = set(), [0]
        while pending:
            sector = pending.pop()
            seen.add(sector)
            pending.extend(neighbors[sector] - seen)
        assert len(seen) == env.mapinfo.num_sectors, (path, "disconnected sectors")
        if tier == 0:
            objects = env._game.get_state().objects
            assert 1 <= sum(obj.category == "Monster" for obj in objects) <= 5, path
        if tier == 1:
            assert env.mapinfo.door_sectors, path
            assert max(map(len, neighbors.values())) >= 3, (path, "missing branch")
        if tier >= 2:
            locks = [lock for lock in env.mapinfo.door_sectors.values() if lock > 0]
            assert len(locks) == 1, path
            assert {1: "RedCard", 2: "BlueCard", 3: "YellowCard"}[locks[0]] in env._sensors.present_keys.values(), path
        if tier == 3:
            assert 0 in env.mapinfo.door_sectors.values(), path
        for _ in range(steps):
            assert env.observation_space.contains(obs), path
            assert np.isfinite(obs["rays"]["distance"]).all(), path
            entities = obs["visible_entities"]
            assert np.isfinite(entities["features"]).all(), path
            assert not entities["entity_type"][entities["mask"] == 0].any(), path
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                obs, _ = env.reset()
        assert env.observation_space.contains(obs), path
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-per-tier", type=int, default=30)
    args = parser.parse_args()
    seed_sets = {}
    for split, expected in (("train", args.train_per_tier), ("eval", 3)):
        seed_sets[split] = set()
        for tier in TIERS:
            files = sorted((args.root / split / tier).glob("*.wad"))
            assert len(files) == expected, (split, tier, len(files))
            for path in files:
                seed = int(path.stem.removeprefix("seed_"))
                assert seed not in seed_sets[split], seed
                seed_sets[split].add(seed)
                verify(path, seed, 20)
            print(f"{split}/{tier}: verified {len(files)} WADs", flush=True)
    assert seed_sets["train"].isdisjoint(seed_sets["eval"])
    print(f"Verified {sum(map(len, seed_sets.values()))} WADs with disjoint seeds and 20 random decisions per map")


if __name__ == "__main__":
    main()
