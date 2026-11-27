"""Compare live Freedoom MAP01 ray hits with nearby floor-height boundaries."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import vizdoom
from doom_env import make_env
from doom_env.sensors import _RAY_ANGLES, _ray_line_t
from doom_env.spaces import RAY_HIT_TYPES, RAY_RANGE
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from submission.agent import DoomAgent

FLEET_MAP01_SEED = 2439498569


def inspect_rays(env, obs, state):
    geometry = env._geometry
    origin = np.array([state["x"], state["y"]])
    indices = geometry.nearby(*origin, RAY_RANGE)
    two_sided = indices[~geometry.one_sided[indices]]
    a, b = geometry.sec_a[two_sided], geometry.sec_b[two_sided]
    height = np.abs(geometry.floor[a] - geometry.floor[b])
    passable = (height > 0) & ~geometry.move_block[two_sided]
    lines = two_sided[passable]
    if not lines.size:
        return
    ray_ids = np.array([-2, -1, 0, 1, 2]) % len(_RAY_ANGLES)
    headings = np.deg2rad(state["angle"]) + _RAY_ANGLES[ray_ids]
    directions = np.stack((np.cos(headings), np.sin(headings)), axis=1)
    intersections = _ray_line_t(origin, directions, geometry.p1[lines], geometry.p2[lines])
    for ray, distances in zip(ray_ids, intersections):
        reported = float(obs["rays"]["distance"][ray] * RAY_RANGE)
        crossed = np.flatnonzero((distances >= 1) & (distances < reported - 1))
        if not len(crossed):
            continue
        crossed = sorted(crossed, key=lambda i: distances[i])
        boundaries = []
        for i in crossed:
            line = lines[i]
            floor_a = geometry.floor[geometry.sec_a[line]]
            floor_b = geometry.floor[geometry.sec_b[line]]
            boundaries.append({"linedef": int(line), "distance": round(float(distances[i]), 2),
                               "floor_heights": [float(floor_a), float(floor_b)]})
        yield dict(ray_index=int(ray), ray_hit_distance=round(reported, 2),
                   ray_hit_type=RAY_HIT_TYPES[obs["rays"]["hit_type"][ray]], skipped_boundaries=boundaries)


def evidence_image(path, obs, sample):
    rgb = Image.fromarray(obs["rgb"])
    depth = obs["depth"]
    pooled = depth.reshape(8, 15, 32, 5).mean(axis=(1, 3))
    scale = 255 / max(float(depth.max()), 1)
    image = Image.new("RGB", (984, 304), "#151c27")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    panels = ((rgb, "RGB"), (Image.fromarray((depth * scale).round().astype(np.uint8)), "Rendered depth"),
              (Image.fromarray((pooled * scale).round().astype(np.uint8)), "8 x 32 mean-pooled depth"))
    for i, (panel, title) in enumerate(panels):
        x = 8 + 328 * i
        draw.text((x, 8), title, fill="white", font=font)
        image.paste(panel.resize((320, 240), Image.Resampling.NEAREST), (x, 28))
    boundaries = sample["skipped_boundaries"]
    distances = ", ".join(f"{b['distance']:g}" for b in boundaries[:4])
    draw.text((12, 271), f"Ray {sample['ray_index']} skipped floor boundaries at {distances} units and reported "
              f"{sample['ray_hit_type']} at {sample['ray_hit_distance']:g} units.", fill="white", font=font)
    draw.text((12, 288), "The depth panels use the same brightness scale.", fill="#a4b3c3", font=font)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    wad = Path(vizdoom.__file__).with_name("freedoom2.wad")
    best, best_obs, best_rank = None, None, None
    frames_with_skips = 0
    with make_env(wad, "MAP01", episode_ticks=2100, render_buffers=True) as env:
        agent = DoomAgent(env.observation_space, env.action_space, "cpu")
        agent.load_checkpoint(args.checkpoint)
        torch.manual_seed(FLEET_MAP01_SEED)
        obs, _ = env.reset(seed=FLEET_MAP01_SEED)
        agent.reset()
        step = 0
        while True:
            state = env.privileged_state()
            samples = list(inspect_rays(env, obs, state))
            frames_with_skips += bool(samples)
            for sample in samples:
                boundaries = sample["skipped_boundaries"]
                count = sum(b["distance"] <= 192 for b in boundaries)
                rank = (min(count, 4), sample["ray_index"] == 0, -boundaries[0]["distance"])
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best = dict(step=step, tic=state["tic"], position=[state[k] for k in ("x", "y", "z")],
                                heading_deg=state["angle"], **sample)
                    best_obs = {"rgb": obs["rgb"].copy(), "depth": obs["depth"].copy()}
            obs, _, terminated, truncated, _ = env.step(agent.act(obs))
            step += 1
            if terminated or truncated:
                break
    args.output.mkdir(parents=True, exist_ok=True)
    if best is not None:
        evidence_image(args.output / "map01_depth.png", best_obs, best)
    report = dict(map="MAP01", wad=wad.name, seed=FLEET_MAP01_SEED, checkpoint=str(args.checkpoint),
                  frames_inspected=step, frames_with_skips=frames_with_skips, sample=best)
    (args.output / "map01_rays.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
