"""Evaluate a Gen 4 policy on fresh, evaluation-only procedural scenarios."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from doom_env import action_space, observation_space
from eval.eval_suite import run_episode
from maps.gen_wads import TIERS, textmap, write_wad
from submission.agent import DoomAgent


def evaluate_gate(agent):
    rows = []
    with tempfile.TemporaryDirectory(prefix="doom-gen4-gate-") as folder:
        for tier, name in enumerate(TIERS):
            for map_seed in range(96000 + tier * 100, 96003 + tier * 100):
                wad = Path(folder) / f"seed_{map_seed}.wad"
                write_wad(wad, textmap(tier, map_seed))
                digest = hashlib.sha256(wad.read_bytes()).hexdigest()
                for repeat in range(3 if tier == 1 else 1):
                    seed = 97000 + tier * 100 + repeat
                    row, _, _ = run_episode(agent, wad, "MAP01", name, seed, 2100)
                    row.pop("events")
                    rows.append(dict(row, repeat=repeat, map_seed=map_seed, wad_sha256=digest))

    combat, explore, keycard, gauntlet = [[row for row in rows if row["tier"] == tier] for tier in TIERS]
    counts = {
        "tier1_exits": sum(row["exit"] for row in combat),
        "tier2_exits_by_seed": [sum(row["exit"] for row in explore if row["repeat"] == repeat)
                               for repeat in range(3)],
        "tier3_pickups": sum(row["keys_picked"] > 0 for row in keycard),
        "tier3_unlocks": sum(row["locked_opened"] > 0 for row in keycard),
        "tier4_room1_clears_with_kill": sum(row["combat"]["first_room_clear_step"] is not None for row in gauntlet),
    }
    checks = {
        "tier1": counts["tier1_exits"] == 3,
        "tier2": min(counts["tier2_exits_by_seed"]) >= 2,
        "tier3": counts["tier3_pickups"] >= 2 and counts["tier3_unlocks"] >= 1,
        "tier4": counts["tier4_room1_clears_with_kill"] >= 2,
    }
    return dict(go=all(checks.values()), counts=counts, checks=checks, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    agent.load_checkpoint(args.checkpoint)
    report = evaluate_gate(agent)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("go", "checks", "counts")}))


if __name__ == "__main__":
    main()
