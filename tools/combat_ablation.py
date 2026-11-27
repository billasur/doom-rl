"""Train a Tier 4 CPU variant and compare opening survival on frozen seeds."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doom_env import action_space, observation_space
from eval.eval_suite import run_episode
from submission.agent import DoomAgent


def evaluate(checkpoint):
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    agent.load_checkpoint(checkpoint)
    agent.temperature = 0.35
    rows = []
    for map_seed in (90301, 90302):
        wad = ROOT / f"maps/eval/tier4_gauntlet/seed_{map_seed}.wad"
        seed = int.from_bytes(hashlib.sha256(f"tier4_gauntlet/{wad.name}/MAP01".encode()).digest()[:4], "big")
        for repeat in range(3):
            row, _, _ = run_episode(agent, wad, "MAP01", "tier4_gauntlet", (seed + repeat * 104729) % 2**32, 2100)
            rows.append(dict(row, repeat=repeat))
    return dict(openings_with_kill=sum(row["combat"]["first_room_clear_step"] is not None for row in rows),
                survivors=sum(not row["dead"] for row in rows), kills=sum(row["kills"] for row in rows),
                decisions=sum(row["steps"] for row in rows), episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    args = parser.parse_args()
    output = Path(os.environ["DOOM_OUTPUT"])
    with tarfile.open(ROOT / "runtime/train_maps.tar.gz") as archive:
        archive.extractall(ROOT, filter="data")
    folder = output / "training"
    subprocess.run([sys.executable, "train/train_burst.py", "--run-id", args.variant, "--config",
                    f"configs/gen4b_combat_ablation_{args.variant}.yaml",
                    "--init-from", "runtime/state.pt", "--resume-best", "--out-dir", str(folder),
                    "--wall-budget-sec", "390", "--early-stop-patience", "0"], check=True)
    source = {"initial": ROOT / "runtime/best_weights.pt",
              **{name: folder / f"{name}_weights.pt" for name in ("best", "final")}}
    rows = {name: evaluate(weights) for name, weights in source.items()}
    (output / "combat_report.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print({name: {key: val for key, val in row.items() if key != "episodes"} for name, row in rows.items()})


if __name__ == "__main__":
    main()
