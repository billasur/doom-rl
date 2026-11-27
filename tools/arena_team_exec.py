"""Run team edits under the macOS sandbox with only the selected worktree writable."""
import os
import subprocess
import signal
from datetime import datetime
from zoneinfo import ZoneInfo
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main(team, command):
    if team not in ('a','b','c'):raise ValueError('Unknown team')
    work=ROOT/'arena'/('team_'+team)
    scratch=work/'.tmp';scratch.mkdir(exist_ok=True)
    env=dict(PATH=f"{ROOT}/.venv/bin:/usr/bin:/bin",HOME=str(scratch),TMPDIR=str(scratch),
             PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',DOOM_TEAM=team)
    now=datetime.now(ZoneInfo("Asia/Kolkata"))
    sec=now.hour*3600+now.minute*60+now.second
    closes=next((b for a,b in ((4*3600+5*60,4*3600+15*60),(5*3600+2*60,5*3600+12*60),
                            (6*3600,6*3600+10*60)) if a<=sec<b),None)
    write_rule=f'(allow file-write* (subpath "{work}"))' if closes else ''
    profile=f'''(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (literal "/dev/null"))
{write_rule}
(deny file-write* (subpath "{work}/eval") (literal "{work}/validate.py") (subpath "{work}/docs"))
(deny file-read* (subpath "{Path.home()}/.codex") (literal "{Path.home()}/.modal.toml")
                 (literal "{ROOT}/.env") (subpath "{ROOT}/orchestrator/results")
                 (subpath "{ROOT}/arena/team_{'b' if team=='a' else 'a'}")
                 (subpath "{ROOT}/arena/team_{'b' if team=='c' else 'c'}"))
'''
    process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',profile,*command],cwd=work,env=env,start_new_session=True)
    try:
        return process.wait(timeout=min(600,closes-sec) if closes else 600)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL);process.wait();return 124


if __name__=='__main__':raise SystemExit(main(sys.argv[1],sys.argv[2:]))
