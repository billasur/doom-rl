"""Run a time-bounded consolidation learner in a private runtime."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def apply_overlay(overlay, dest):
    for path in sorted(overlay.rglob("*.py")):
        target = dest / path.relative_to(overlay)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def materialize(source, dest, cohort):
    from commute_runtime import gate_runtime
    if cohort != "single":
        gate_runtime(source, dest, cross_team=True)
        apply_overlay(source / "tools/final_gate_overlay", dest)
    else:
        for name in ("train", "models", "maps", "tools", "submission", "configs", "eval"):
            folder = dest / name
            folder.mkdir(parents=True, exist_ok=True)
            for path in (source / name).iterdir():
                if path.is_file() and path.suffix in (".py", ".yaml", ".wad", ".txt"):
                    shutil.copy2(path, folder / path.name)
        apply_overlay(source / "tools/final_single_overlay", dest)
    return dest


def run(row):
    import yaml
    out = Path(os.environ["DOOM_OUTPUT"]) / "training"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = materialize(ROOT, Path(scratch), row["cohort"])
        for name in ("procedural", "obs100"):
            with tarfile.open(ROOT / f"runtime/{name}.tar.gz") as tar:
                tar.extractall(work, filter="data")
        runtime = work / "runtime"
        runtime.mkdir(exist_ok=True)
        for path in (ROOT / "runtime").glob("*.pt"):
            (runtime / path.name).symlink_to(path)
        seconds = int(min(38 * 60, row["stop_at"] - time.time()))
        if seconds < 30:
            raise TimeoutError("Training window closed")
        env = dict(os.environ, PYTHONPATH=str(work) + os.pathsep + str(work/"tools"),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DOOM_CPU_ROLLOUT_THREADS="1")
        common = ["--run-id", row["run_id"], "--out-dir", str(out), "--maps", str(work / "maps/train"),
                  "--obsidian-train", str(runtime / "obs100"), "--device", "cpu"]
        if row["cohort"] == "single":
            cfg = yaml.safe_load((work/"configs/v2_generalist.yaml").read_text())
            cfg.update(row["config"])
            config_path = work / "settings.json"
            config_path.write_text(json.dumps(cfg))
            cmd = [sys.executable, "-u", "-m", "train.train_burst", *common,
                   "--config", str(config_path), "--init-from", str(runtime/"keycard_state.pt"),
                   "--wall-budget-sec", str(seconds), "--early-stop-patience", "0"]
            env.update(DOOM_CPU_LEARNER_THREADS="6", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
        else:
            cmd = [sys.executable, "-u", "-m", "train.final_gate", *common, "--seconds", str(seconds),
                   "--workers", "8", "--save-reserve", "5", "--obsidian-count", "100", *gate_args(row, runtime)]
        subprocess.run(cmd, cwd=work, env=env, check=True)


def gate_args(row, assets):
    args = ["--sanskar", str(assets/"sanskar.pt"), "--sanskar-temperature", ".8",
            "--keycard", str(assets/"keycard.pt"), "--keycard-temperature", ".5"]
    if row.get("polish"):
        args[:4] = ["--real-expert", str(assets/"real.pt"), "--real-expert-temperature", ".85"]
        p = row["polish"]
        args += ["--resume", str(assets/"parent_state.pt"), "--reset-learning-rate",
                 "--keycard-share", str(p["keycard_share"]), "--anchor-weight", str(p["anchor_weight"]),
                 "--aux-floor", str(p["aux_floor"]), "--lock-reward", str(p["lock_reward"])]
        if "real_share" in p:
            args += ["--real-share", str(p["real_share"])]
    if row["cohort"] == "3-expert":
        args += ["--combat", str(assets/"combat.pt"), "--combat-temperature", ".5"]
    if row.get("recover"):
        elapsed = max(0, time.time() - row["stop_at"] + 22 * 60)
        args += ["--resume", str(assets/"gate_state.pt"), "--elapsed-before", str(elapsed)]
    flags = {"mode":"gate-mode", "tau":"gate-tau", "architecture":"gate-architecture", "lr":"learning-rate",
             "aux":"aux-weight", "seed":"seed"}
    return args + [v for key, flag in flags.items() for v in ("--"+flag, str(row["config"][key]))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("row", type=json.loads)
    run(parser.parse_args().row)
