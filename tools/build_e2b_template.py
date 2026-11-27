"""Build doom-rl-cpu and verify it with a disposable E2B sandbox."""

import argparse
import os
import shlex
from pathlib import Path

from dotenv import load_dotenv
from e2b import Sandbox, Template, default_build_logger

from e2b_template import THREAD_ENVS, template

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_NAME = "doom-rl-cpu"
CPU_COUNT = 8
MEMORY_MB = 8192
FREE_DISK_MB = 2048
SMOKE_CODE = f"""\
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version

import torch
import vizdoom
import doom_env

cpus = len(os.sched_getaffinity(0))
free_bytes = shutil.disk_usage("/").free
if sys.version_info[:2] != (3, 13) or version("vizdoom") != "1.3.3":
    raise SystemExit("Unexpected Python or ViZDoom version")
if cpus != {CPU_COUNT}:
    raise SystemExit(f"Expected {CPU_COUNT} visible CPUs, found {{cpus}}")
if free_bytes <= {FREE_DISK_MB} * 1024**2:
    raise SystemExit(f"Expected more than {FREE_DISK_MB} MiB free, found {{free_bytes // 1024**2}} MiB")
if torch.version.cuda is not None:
    raise SystemExit("Expected CPU-only PyTorch")
if torch.get_num_threads() != 1 or any(os.getenv(key) != "1" for key in {tuple(THREAD_ENVS)!r}):
    raise SystemExit("Expected one-thread defaults in the sandbox command environment")
modal_version = subprocess.check_output(["modal", "--version"], text=True).strip()
subprocess.run(["modal", "volume", "ls", "doom-rl-vol-v2"], check=True, stdout=subprocess.DEVNULL, timeout=60)
print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, vizdoom=version("vizdoom"),
                      visible_cpus=cpus, torch_threads=torch.get_num_threads(), free_disk_mib=free_bytes // 1024**2,
                      modal=modal_version, modal_volume_read=True)))
"""


def modal_credentials():
    from modal.config import config

    credentials = {f"MODAL_{key.upper()}": config.get(key) for key in ("token_id", "token_secret")}
    if not all(credentials.values()):
        raise SystemExit("Modal CLI tokens are missing from the active profile.")
    return credentials


def smoke_check(credentials, api_key):
    sandbox = Sandbox.create(TEMPLATE_NAME, timeout=300, envs=credentials, api_key=api_key)
    try:
        result = sandbox.commands.run(f"python -c {shlex.quote(SMOKE_CODE)}", timeout=120)
        print(result.stdout.strip())
    finally:
        sandbox.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true", help="check an existing template")
    parser.add_argument("--api-key-env", default="E2B_API_KEY", help="environment variable holding the project key")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"{args.api_key_env} is missing. Set it in {ROOT / '.env'} or in the local environment.")
    credentials = modal_credentials()
    if not args.smoke_only:
        Template.build(
            template,
            name=TEMPLATE_NAME,
            cpu_count=CPU_COUNT,
            memory_mb=MEMORY_MB,
            min_free_disk_mb=FREE_DISK_MB,
            on_build_logs=default_build_logger(),
            api_key=api_key,
        )
    smoke_check(credentials, api_key)


if __name__ == "__main__":
    main()
