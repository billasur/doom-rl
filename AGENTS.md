# Project Rules (DOOM RL — MacBook Air M3 Local)

## Environment
- OS: macOS Apple Silicon (M3). Homebrew is NOT installed. Do not run `brew`.
- Always execute Python with `.venv/bin/python`. Do not create new virtualenvs.
- Never use `mps`. Use `cpu` for local inference, replays, and validation. `DoomAgent` must still respect the `device` argument passed to `__init__`.
- Guard all multiprocessing / `AsyncVectorEnv` code with `if __name__ == "__main__":` (macOS uses `spawn`).

## Competition Hard Constraints
- NEVER modify `env/`, `validate.py`, or `docs/CONTRACT.md`.
- `submission/agent.py` must define `DoomAgent(observation_space, action_space, device)`, `reset(self)`, and `act(self, observation)`.
- Decisions must come strictly from trained neural weights—no hardcoded if/else rules, A*, Dijkstra, or `atan2` aimbots.
- Save all model weights as CPU tensors (`{k: v.cpu() ...}`) and load with `torch.load(..., map_location=self.device, weights_only=True)`.
- Keep step latency well under 40 ms on 1 CPU thread.

## Verification Gate
- After any change to `submission/` or `models/`, run `.venv/bin/python validate.py` and confirm exit code 0.

## Cloud routing
- Run all training on E2B, including PPO, fine-tuning, distillation, and training smoke tests. Never train on the MacBook. If E2B is unavailable, report the blocker and keep training paused.
- E2B also runs multi-seed evaluation, temperature sweeps, and CPU ablations below 45 minutes. `tools/e2b_fanout.py` runs at most ten sandbox jobs at once and reserves time for artifact upload by minute 52.
- Modal's `doom-rl-vol-v2` is the source of truth for maps, checkpoint exports, and job status.
- Daytona hosts the persistent coordinator and the Linux one-thread validator.
- Use runtime credentials from the local environment or active Modal profile. Keep dotenv files and credentials out of Git, archives, and template images.
