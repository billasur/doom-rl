# Team plan: Can It Play DOOM? (Track 1)

Team: Prudhvi, Prahlad, Sanskar. Deadline: 2:00 AM IST. Only the last commit on `main` at the deadline is scored.

Read `docs/CONTRACT.md` (observation and action spaces, `DoomAgent` interface) and `docs/EVALUATION.md` (tiers, scoring, timeouts) before writing code.

## Ownership

### Prahlad: model and training loop
- Owns `training/` (PPO training loop) and `submission/model.py` (network definition).
- Recurrent PPO with a GRU for memory across rooms. Inputs: `rays`, `vitals`, `visible_entities`. Keep it small enough for one CPU thread at inference (target well under 40 ms per decision).
- Runs training on CPU (no NVIDIA GPU locally). Saves checkpoints to `submission/weights/` through Git LFS.
- Milestones: a learning agent by about hour 3; architecture frozen by about hour 7.

### Sanskar: rewards, maps and local evaluation
- Owns `training/rewards.py`, `training/maps.py` and `training/eval/`.
- Reward shaping for training: exit, keycards, doors, kills, damage taken and exploration. Use `env.privileged_state()` for training only. The agent never sees it.
- Training maps: Freedoom2 MAP01–MAP32 (bundled with vizdoom through `make_env`). Hold out about five levels for our own testing.
- Local score script that mirrors the categories in `docs/EVALUATION.md`, so we can compare agents on the held-out maps.

### Prudhvi: integration and submission
- Owns `submission/agent.py` and the shared observation preprocessing. Both training and evaluation must use the same preprocessing.
- Sets up Git LFS for weights (`git lfs track` is already in `.gitattributes`). Keeps the repo under 1 GB.
- Runs `python validate.py` on each push, and `python validate.py --docker` if Docker is available.
- Writes the README and the 2-page brief, and records the 5-minute demo.

## Working rules
- Agree the observation preprocessing in `submission/` early, so training and evaluation see identical inputs.
- Commit small and often. Keep `main` in a state that passes `validate.py`.
- Never commit secrets or API keys. The repo is public.
- Keep training code in the repo, since reviewers read it.
- Do not add a Dockerfile or change `docs/` without telling the team.
