"""Dependency-only E2B image for the CPU DOOM fleet."""

from shlex import quote

from e2b import Template

APT_PACKAGES = ["libsdl2-2.0-0", "libfluidsynth3", "git", "libgl1"]
WRAPPER_COMMIT = "63b90c441ca92bcdf043de9ee3930ac6370a44bc"
DOOM_ENV = (
    "doom-env @ git+https://github.com/Reinforce-SST/devforge-doom-template.git"
    f"@{WRAPPER_COMMIT}#subdirectory=env"
)
PYTHON_PACKAGES = (
    "vizdoom==1.3.3", "gymnasium==1.4.0", "numpy", "scipy",
    "opencv-python-headless", "pyyaml", "matplotlib", "imageio",
    "pillow", "pytest", "modal", "boto3",
)
THREAD_ENVS = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
# E2B command sessions start a login shell and may not inherit the build environment.
THREAD_PROFILE = " ".join(quote(f"export {name}={value}") for name, value in THREAD_ENVS.items())
FILE_IGNORE_PATTERNS = [
    ".git", ".git/**", ".venv", ".venv/**", ".env", ".env.*", "**/.env", "**/.env.*",
    "orchestrator/results", "orchestrator/results/**", "**/*.mp4", "**/*.pt",
    "**/*.[wW][aA][dD]", "**/__pycache__/**",
]

template = (
    Template(file_context_path=".", file_ignore_patterns=FILE_IGNORE_PATTERNS)
    .from_python_image("3.13")
    .apt_install(APT_PACKAGES)
    .run_cmd("python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu")
    .run_cmd(f"python -m pip install --no-cache-dir {' '.join(PYTHON_PACKAGES)}")
    .run_cmd(f"python -m pip install --no-cache-dir '{DOOM_ENV}'")
    .set_envs(THREAD_ENVS)
    .run_cmd(f"printf '%s\\n' {THREAD_PROFILE} > /etc/profile.d/doom-rl-threads.sh", user="root")
)
