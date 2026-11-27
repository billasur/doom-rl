"""Play a WAD with the submission agent and display the game at Doom's tick rate."""

import argparse
import math
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from doom_env import action_space, make_env, observation_space
from doom_env.spaces import FRAME_SKIP

from demo_v0 import draw_frame
from submission.agent import DoomAgent
from train.universal_reward import UniversalReward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wad", type=Path)
    parser.add_argument("--map", default="MAP01")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--temperature", type=float, help="override the checkpoint's sampling temperature")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--record", type=Path, help="save gameplay as an MP4 at the original game speed")
    parser.add_argument("--headless", action="store_true", help="record without opening a window")
    args = parser.parse_args()
    if not args.wad.is_file() or (args.checkpoint is not None and not args.checkpoint.is_file()):
        parser.error("The WAD and any explicit checkpoint must exist")
    if args.ticks < 4 or args.seed < 0:
        parser.error("Use at least four ticks and a nonnegative seed")
    if args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature < 0):
        parser.error("Temperature must be finite and nonnegative")
    if args.headless and args.record is None:
        parser.error("--headless requires --record")
    if not args.headless:
        import cv2

    window = "DOOM RL live (Q to quit)"
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    if args.checkpoint is not None:
        agent.load_checkpoint(args.checkpoint)
    if args.temperature is not None:
        agent.temperature = args.temperature
    env = UniversalReward(make_env(args.wad, args.map, episode_ticks=args.ticks, render_buffers=agent.depth))
    with ExitStack() as stack:
        stack.callback(env.close)
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
        writer = None
        if args.record is not None:
            import imageio.v2 as imageio

            args.record.parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(imageio.get_writer(
                args.record, fps=35 / FRAME_SKIP, codec="libx264", pixelformat="yuv420p"
            ))
        torch.manual_seed(args.seed)
        obs, _ = env.reset(seed=args.seed)
        agent.reset()
        total_reward = 0.0
        step = 0
        while True:
            start = time.perf_counter()
            action = agent.act(obs)
            latency = (time.perf_counter() - start) * 1000
            obs, _, terminated, truncated, info = env.step(action)
            total_reward += info["base_reward"]
            step += 1
            frame = draw_frame(obs["rgb"], step, action, total_reward, latency)
            if writer is not None:
                writer.append_data(frame)
            quit_requested = False
            if not args.headless:
                cv2.imshow(window, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                delay = max(1, round(1000 * (FRAME_SKIP / 35 - (time.perf_counter() - start))))
                quit_requested = cv2.waitKey(delay) & 0xFF in (ord("q"), 27)
            if quit_requested or terminated or truncated:
                print(f"{step} steps | reward {total_reward:+.3f} | exit {info['exit_reached']} | "
                      f"dead {info['dead']} | kills {info['kills']} | keys {info['keys_picked']} | "
                      f"unlocks {info['locked_opened']}")
                break


if __name__ == "__main__":
    main()
