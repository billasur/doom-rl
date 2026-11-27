"""Record a trained v0 episode on the template map at 15 FPS."""

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from submission.agent import WEIGHTS_PATH, DoomAgent

ROOT = Path(__file__).resolve().parent
BUTTONS = ("FWD", "BACK", "LEFT", "RIGHT", "TURN-L", "TURN-R", "ATK", "USE", "NEXT")
SIZE = (640, 480)
FPS = 15


def draw_frame(rgb, step, action, reward, latency_ms):
    frame = Image.fromarray(rgb).resize(SIZE, Image.Resampling.NEAREST)
    hud = ImageDraw.Draw(frame)
    buttons = " ".join(name for name, pressed in zip(BUTTONS, action) if pressed) or "NONE"
    hud.rectangle((0, 0, SIZE[0], 27), fill=(15, 16, 19))
    hud.text((10, 14), f"Step {step:03d}   Action {buttons}", anchor="lm", fill="white")
    hud.text(
        (SIZE[0] - 10, 14),
        f"Return {reward:+.2f}   Act {latency_ms:.2f} ms",
        anchor="rm",
        fill="white",
    )
    return np.asarray(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="preview while recording (press Q to hide)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "demo_v0.mp4")
    args = parser.parse_args()

    from doom_env import make_env

    if not WEIGHTS_PATH.is_file():
        parser.error(f"trained weights missing at {WEIGHTS_PATH}")
    cv2 = None
    if args.live:
        try:
            import cv2
        except ImportError:
            parser.error("--live requires opencv-python")

    torch.manual_seed(args.seed)
    env = make_env(str(ROOT / "maps" / "two_rooms.wad"), "MAP01", episode_ticks=2100)
    window = "DOOM RL v0"
    try:
        agent = DoomAgent(env.observation_space, env.action_space, "cpu")
        agent.load_checkpoint(WEIGHTS_PATH)
        obs, _ = env.reset(seed=args.seed)
        agent.reset()
        latency_sum = total_reward = 0.0
        step = 0
        with imageio.get_writer(args.output, fps=FPS, codec="libx264", pixelformat="yuv420p") as writer:
            while True:
                start = time.perf_counter()
                action = agent.act(obs)
                latency_ms = (time.perf_counter() - start) * 1000
                latency_sum += latency_ms
                step += 1
                next_obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                frame = draw_frame(obs["rgb"], step, action, total_reward, latency_ms)
                writer.append_data(frame)
                if cv2 is not None:
                    cv2.imshow(window, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(round(1000 / FPS)) & 0xFF == ord("q"):
                        cv2.destroyAllWindows()
                        cv2 = None
                if terminated or truncated:
                    break
                obs = next_obs
    finally:
        env.close()
        if cv2 is not None:
            cv2.destroyAllWindows()
    print(f"Saved {args.output} | {SIZE[0]}x{SIZE[1]} at {FPS} FPS | {step} steps")
    outcome = "exit reached" if info["exit_reached"] else "died" if terminated else "tick cap"
    print(f"{outcome.capitalize()} | reward {total_reward:+.3f} | mean CPU act latency {latency_sum / step:.3f} ms")


if __name__ == "__main__":
    main()
