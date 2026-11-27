"""Package the certified arena champion and launch the cloud-only commute finale."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from arena_schedule import RECORD,ROOT,TEAMS,dump,train_team
from championship import OUT
from championship_handoff import certified_roles, package
from cloud_common import fetch
from commute_verify import report as verify_departure
from run_championship import file,wait_until
from v2_night import marker
import time


def finish(report, *, fresh=False):
    control_registered=(RECORD/"round_3/control3_registration.json").is_file()
    if control_registered and not fresh:
        # The long-lived scheduler loaded its dispatch functions before Control 3 was registered.
        subprocess.run([sys.executable,str(ROOT/"tools/arena_commute.py"),"--control3-finale"],cwd=ROOT,check=True)
        return
    if control_registered:
        from commute_cross_team import review
        report=dict(report,cross_team_gate=review(report))
    from arena_modal import launch_slot2
    ranking = report['qualified_ranking']
    if not ranking or ranking[0]['run_id'] != report['winner']['run_id']:
        raise ValueError('Certified ranking must start with the promoted champion')
    from commute_gate import select_fork
    fork = select_fork(report)
    if fork['mode'] == 'polish':
        if not fork.get('parent'):
            raise ValueError('Polish requires a certified parent')
        from championship_handoff import verify_certified_role
        verify_certified_role(fork['parent'], Path(fork['parent']['artifacts_path']))
        parents = [fork['parent']]
    elif fork['mode'] == 'fusion_moe':
        parents = [report['fusion']['real_combat'], report['fusion']['keycard']]
        if parents[0]['policy_digest'] != parents[1]['policy_digest']:
            raise ValueError('Fusion E2B parents have different inference sources')
    else:
        raise ValueError('Unknown commute gate decision')
    dump(RECORD/'finale_fork.json', fork)
    overall = certified_roles(report)['overall']
    training_parent = parents[0]
    def install(row):
        code=Path(row['artifacts_path'])
        for directory in ('models','submission'):
            for src in (code/directory).rglob('*'):
                if src.is_file() and (src.suffix=='.py' or src.name=='requirements.txt'):
                    dst=ROOT/src.relative_to(code);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        shutil.copy2(code/'submission/v2_weights.pt',ROOT/'submission/v2_weights.pt')
        subprocess.run([sys.executable,'validate.py','--device','cpu'],cwd=ROOT,check=True)
    install(overall)
    panel=Path(report['episodes'])
    output=OUT/'final_10seed_episodes.jsonl'
    if not output.exists():os.link(panel,output)
    shutil.copyfile(report['candidates'],OUT/'final_10seed_candidates.json')
    backup=dict(report,checkpoint_roles={k:r['run_id'] for k,r in certified_roles(report).items()})
    dump(OUT/'final_10seed.json',backup)
    package(backup)
    # Build the deployment from an isolated source overlay.  Keep the
    # installed overall champion and its validated weights coherent.
    with tempfile.TemporaryDirectory(prefix='doom-commute-source-') as tmp:
        staging=Path(tmp)/'repo'
        ignore=shutil.ignore_patterns('.git','.venv','.env','.env.*','.codex','__pycache__',
                '*.pyc','arena','external','venue_handoff','results','*.wad','*.mp4','*.log')
        shutil.copytree(ROOT,staging,ignore=ignore,symlinks=False)
        (staging/'maps').mkdir(exist_ok=True)
        shutil.copy2(ROOT/'maps/two_rooms.wad',staging/'maps/two_rooms.wad')
        code=Path(training_parent['artifacts_path'])
        from championship_handoff import verify_certified_role
        verify_certified_role(training_parent,code)
        for part in ('models','submission'):
            shutil.rmtree(staging/part,ignore_errors=True)
            shutil.copytree(code/part,staging/part,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        subprocess.run([sys.executable,'validate.py','--device','cpu'],cwd=staging,check=True)
        subprocess.run([sys.executable,'-m','modal','deploy','commute_fleet.py'],cwd=staging,check=True)
    if time.time()>=marker('07:28'):raise TimeoutError('Departure launch window closed')
    wait_until('07:20')
    with ThreadPoolExecutor(4) as pool:
        coordinator=pool.submit(launch_slot2,report,ranking,fork)
        workers=[pool.submit(train_team,4,t,parents) for t in TEAMS]
        call=coordinator.result()
        for f in workers:f.result()
    verify_departure(call,file('slot2_jobs'))


if __name__=="__main__":
    if sys.argv[1:]!=["--control3-finale"]:
        raise SystemExit("Expected --control3-finale")
    from cloud_common import load_environment
    load_environment()
    finish(json.loads((RECORD/"round_3/decision.json").read_text()),fresh=True)
