# Move DOOM RL to another Mac

Use an Apple Silicon Mac with Git, Git LFS, and uv. Git LFS provides an Apple Silicon download and uv provides a standalone installer. [Git LFS installation](https://git-lfs.com/) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

The project and submission weights are on [the code branch](https://github.com/billasur/doom-rl/tree/codex/mac-migration). The 1.5 GB archive, SHA-256 checksum, and pinned Python packages are in [the migration data folder](https://github.com/billasur/doom-rl/tree/codex/mac-migration-data/migration/mac). The archive contains the local checkpoints, logs, evaluations, replays, videos, handoff files, and six nested Git histories. Keeping the archive on the data branch lets the project checkout pass the 1 GB competition size check.

## Download the project and data

Run these commands on the destination Mac. They create two sibling folders in your home directory.

```bash
cd "$HOME"
git lfs install
git clone --branch codex/mac-migration https://github.com/billasur/doom-rl.git
git clone --single-branch --branch codex/mac-migration-data \
  https://github.com/billasur/doom-rl.git doom-rl-migration-data

git -C "$HOME/doom-rl" lfs pull
git -C "$HOME/doom-rl-migration-data" lfs pull
```

## Restore and validate

Check the archive checksum before extracting it. The `git archive` command restores `env/` from the official wrapper in the submitted `main` revision. The commands then restore the data paths inside the project and rebuild the Python 3.13 environment from the lockfile and package list.

```bash
cd "$HOME/doom-rl-migration-data/migration/mac"
shasum -a 256 -c doom-rl-local-data.tar.gz.sha256

cd "$HOME/doom-rl"
git archive 9665222ccfa4db74cc6baae58e7e6ad44e8bfaa7 env | tar -xf -
tar -xzf "$HOME/doom-rl-migration-data/migration/mac/doom-rl-local-data.tar.gz"

uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python \
  -r "$HOME/doom-rl-migration-data/migration/mac/macos-requirements.txt"
.venv/bin/python validate.py
```

The validator runs on CPU by default. The restored nested Git bundles and their original checkout paths are listed in `orchestrator/results/.mac-migration-history/repositories.json`. For the three shallow Git histories, the original boundary commits are in `nested-shallow-boundaries.tsv` beside the archive.

## Reconnect cloud services

- Restore your local `.env` from your password manager or cloud provider accounts. The archive excludes `.env`, credentials, and the old `.venv`.
- Sign in to the same Modal workspace for the `doom-rl-vol-v2` maps, checkpoint exports, and job status.
- Restore access to E2B for training and to Daytona for the persistent coordinator and Linux validator. Follow `AGENTS.md` for compute routing.
