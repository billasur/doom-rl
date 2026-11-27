"""Assemble the release brief from the referee and exact-package receipts."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "orchestrator/results/final_merge"
IST = ZoneInfo("Asia/Kolkata")
METRICS = {
    "composite": "Tier-weighted composite", "real_sum": "13-map real sum",
    "freedoom2_sum": "Freedoom2 sum", "tier2_exits": "Tier 2 exits",
    "tier3_ordered_unlocks": "Tier 3 key → unlock", "tier3_unlock_then_exits": "Tier 3 key → unlock → exit",
    "obsidian_sum": "12-map OBSIDIAN sum", "real_deaths": "Deaths on real maps",
    "all_map_deaths": "Deaths on all maps", "real_kills": "Kills on real maps",
}
PANELS = (("panel1", "Matched", 30), ("panel2", "Fresh", 15))


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read(path) if path.is_file() else {}


def save(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(data)
    pending.replace(path)


def interval(value):
    if not value:
        return "—"
    low, high = value["ci95"]
    return f"{value['estimate']:,.2f} [{low:,.2f}, {high:,.2f}]"


def ist(timestamp):
    return datetime.fromtimestamp(timestamp, IST).strftime("%H:%M:%S IST")


def create(results, stage):
    championship = results / "championship"
    decision = read(championship / "decision.json")
    validation = read(stage / "validation.json")
    winner = validation["run_id"]
    if winner != decision["winner"]:
        raise ValueError(f"Referee selected {decision['winner']}, but the certified package contains {winner}")
    if validation["daytona_exit_code"] or validation["daytona_p99_ms"] >= 10:
        raise ValueError("Staged package fails its Daytona release gate")
    for name, expected in validation["files"].items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Staged bytes changed for " + name)
    metrics = optional(championship / "metrics.json").get("panels", {})
    selected = optional(championship / "screen.json")
    latency = optional(championship / "latency.json") or optional(championship / "latency_controls.json")
    freeze = optional(results / "freeze_summary.json")
    idle = optional(championship / "cloud_zero.json")
    panels = {key: optional(championship / (key + ".json")) for key, _, _ in PANELS}
    public_decision = {k: v for k, v in decision.items() if k not in {"candidate", "metric_file"}}
    data = dict(winner=winner, decision=public_decision, gameplay=metrics, latency_ms=latency.get("panels", {}),
                repeat_ids={k: p.get("repeats", []) for k,p in panels.items()},
                map_seed_checksums={k:p.get("map_seed_sha256") for k,p in panels.items()},
                weights_sha256=validation["weights_sha256"], cloud_inventory=idle,
                screen_episodes=decision.get("screen_episodes"), training_steps=freeze.get("total_steps"))
    lines = ["# Final DOOM submission", "",
             f"**{winner}** · deployment temperature {validation['temperature']:g} · Daytona Linux, one CPU, "
             f"**{validation['daytona_p99_ms']:.1f} ms p99**, exit 0, {validation['daytona_peak_ram_mb']} MB peak RAM.",
             "", decision["reason"], ""]
    if freeze:
        run_steps = [row["global_step"] for row in freeze["runs"].values()]
        lines.extend([f"{len(run_steps)} sharp gates trained for **{freeze['total_steps']:,} aggregate environment steps** "
                      f"({min(run_steps):,}–{max(run_steps):,} per candidate). The routing supervision coefficient decreased "
                      "from 0.50 to zero over the first 60% of the scheduled training time.", ""])
    if selected:
        names = ", ".join(c["run_id"] for c in selected["selected"])
        lines.extend([f"The two-seed screen compared {len(selected['all_candidates'])} gates on 13 real maps and 3 Tier 3 maps. "
                      f"The finalists were {names}.", ""])
    count = decision.get("episodes")
    if count is not None:
        lines.extend([f"The championship recorded **{count:,} / 3,885 episodes** across four gates and three reference agents.", ""])
    if not decision.get("complete"):
        lines.extend(["**Evaluation incomplete.** Only verified complete map/seed panels appear below.", ""])
    lines.extend(["## Championship", "", "Each repeat of the frozen competition-proxy suite covers 13 real maps, three maps at each tier, and 12 OBSIDIAN maps. "
                  "Composite = real + 0.5 × T1 + T2 + 2 × T3 + 2.5 × T4 + OBSIDIAN. "
                  "Map scores are averaged across repeats. Unlock and exit columns count episodes with events in that order.", "",
                  "| Agent | Matched composite | Δ vs B04 [95% CI] | T3 unlocks / 30 | T3 exits after unlock | Fresh composite | Δ vs B04 [95% CI] | T3 unlocks / 15 | T3 exits after unlock |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    field = set().union(*(panel.keys() for panel in metrics.values()))
    for name in sorted(field, key=lambda n: (n != winner, n)):
        cells = [name]
        for key, _, _ in PANELS:
            row = metrics.get(key, {}).get(name, {})
            if not row:
                cells.extend(["—"] * 4)
                continue
            values = row["absolute"]
            cells.extend([f"{values['composite']['estimate']:,.2f}", interval(row["paired"].get("B04", {}).get("composite")),
                          str(round(values["tier3_ordered_unlocks"]["estimate"])), str(round(values["tier3_unlock_then_exits"]["estimate"]))])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Selected agent", "", "Brackets give 95% bootstrap intervals across whole repeats. "
                  "The two panels use 10 and 5 repeats respectively. A positive point difference on each panel and at least 10 matched ordered unlocks qualified a gate for promotion.", "",
                  "| Metric | Matched estimate [95% CI] | Fresh estimate [95% CI] |", "|---|---:|---:|"])
    for name, label in METRICS.items():
        values = [metrics.get(key, {}).get(winner, {}).get("absolute", {}).get(name) for key, _, _ in PANELS]
        lines.append(f"| {label} | {interval(values[0])} | {interval(values[1])} |")
    timing = [latency.get("panels", {}).get(key, {}).get(winner) for key, _, _ in PANELS]
    lines.append(f"| Paired replay p99 (ms) | {interval(timing[0])} | {interval(timing[1])} |")
    lines.extend(["", "The paired replay latency uses identical observation traces on one Daytona CPU. "
                  "The release validator separately measures the actual staged agent playing its own episode. "
                  "Complete paired intervals against B04, B08, and Sanskar accompany the brief. [Paired measurements](FINAL_PAIRED_METRICS.json)", "",
                  "## Release checks", "", f"- Local validator exited {validation['local_exit_code']} with {validation['local_p99_ms']:g} ms p99.",
                  f"- Daytona validator exited {validation['daytona_exit_code']} with {validation['daytona_p99_ms']:g} ms p99 and "
                  f"{validation['daytona_peak_ram_mb']} MB peak RAM. [Validator log](validate_daytona.log)",
                  f"- Staged validation footprint was {validation['staged_bytes']:,} bytes. Weights SHA-256 `{validation['weights_sha256']}`.",
                  f"- Official Docker check recorded **{validation['docker']['status']}**. [Docker log](validate_docker.log)"])
    if idle:
        counts = ", ".join(str(i) for i in idle["e2b_active"].values())
        lines.append(f"- Cloud inventory at {ist(idle['checked_at'])} showed E2B project counts {counts} and {idle['modal_tasks']} Modal tasks.")
    save(stage / "FINAL_PAIRED_METRICS.json", json.dumps(data, indent=2, allow_nan=False) + "\n")
    save(stage / "FINAL_BRIEF_NUMBERS.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--stage", type=Path, default=ROOT / "final_submission_staging")
    args = parser.parse_args()
    create(args.results, args.stage)
