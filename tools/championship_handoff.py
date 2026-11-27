"""Export a self-contained, validated championship submission and matched replays."""
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch
import vizdoom
from arena_skill_evidence import ordered_unlock
from championship import OUT
from cloud_common import ROOT, fetch
from maps.pool import freedoom_wad
from submission.agent import TEMPERATURE_KEY


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def export(row,dest):
    fetch(row['weights_path'],dest)
    weights=torch.load(dest,map_location='cpu',weights_only=True)
    weights[TEMPERATURE_KEY]=torch.tensor(row['temperature'],dtype=torch.float64)
    torch.save(weights,dest)


def validation(command,log):
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    content=result.stdout+result.stderr
    log.write_text(content)
    result.check_returncode()
    latency=re.findall(r'p99 ([\d.]+) ms',content)
    if not latency or max(map(float,latency))>=4:raise RuntimeError(f'Latency gate failed, see {log}')
    return float(latency[-1])


def replay(row,weights,path,source_root=ROOT):
    if row['tier']=='freedoom2':wad=freedoom_wad()
    elif row['tier']=='two_rooms':wad=ROOT/'maps/two_rooms.wad'
    elif row['suite']=='real':wad=Path(vizdoom.scenarios_path)/row['wad']
    else:wad=ROOT/'maps/eval'/row['tier']/row['wad']
    # Load the recorded policy first and keep engine scratch files outside the package.
    script = ("import runpy, sys; sys.path[:0] = sys.argv[1:3]; sys.argv = sys.argv[3:]; "
              "runpy.run_path(sys.argv[0], run_name='__main__')")
    with tempfile.TemporaryDirectory() as work:
        result=subprocess.run([sys.executable,'-B','-c',script,str(source_root),str(ROOT),str(ROOT/'watch_live.py'),
                str(wad),'--map',row['map'],'--seed',str(row['seed']),
                '--ticks','2100','--checkpoint',str(weights),'--temperature',str(row['temperature']),
                '--headless','--record',str(path)],cwd=work,capture_output=True,text=True,check=True)
    expected=f"{row['steps']} steps"
    if expected not in result.stdout or f"exit {row['exit']}" not in result.stdout or f"kills {row['kills']}" not in result.stdout:
        raise RuntimeError(f'Replay disagrees with scored episode: {result.stdout}')
    return dict(wad=wad.name,map=row['map'],seed=row['seed'],outcome=result.stdout.strip())


def certified_roles(report):
    fusion = report['fusion']
    overall = fusion.get('overall', report['winner'])
    identity = ('run_id', 'temperature', 'export_sha256')
    if any(overall[field] != report['winner'][field] for field in identity):
        raise ValueError('The certified overall role differs from the arena winner')
    roles = {'overall': overall, 'real_combat': fusion['real_combat'], 'keycard': fusion['keycard']}
    if fusion.get('distilled') is not None:
        roles['distilled'] = fusion['distilled']
    return roles


def verify_certified_role(row, root):
    checkpoint = root/'submission/v2_weights.pt'
    if sha(checkpoint) != row['export_sha256']:
        raise ValueError(f"Certified checkpoint digest mismatch for {row['run_id']}")
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if weights[TEMPERATURE_KEY].item() != row['temperature']:
        raise ValueError(f"Certified temperature mismatch for {row['run_id']}")
    paths = [p for folder in ('submission', 'models') for p in (root/folder).rglob('*')
             if p.is_file() and (p.suffix == '.py' or p == root/'submission/requirements.txt')]
    index = {p.relative_to(root).as_posix(): sha(p) for p in paths}
    digest = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    if digest != row['policy_digest']:
        raise ValueError(f"Certified inference source mismatch for {row['run_id']}")
    for name in ('local', 'daytona'):
        content = (root/f'validate_{name}.log').read_text()
        timings = [float(value) for value in re.findall(r'p99 ([\d.]+) ms', content)]
        if row[f'{name}_exit_code'] or 'PASSED' not in content or not timings or max(timings) != row[f'{name}_p99_ms']:
            raise ValueError(f"Missing exact {name} validation for {row['run_id']}")
        if name == 'daytona' and (max(timings) >= 4 or 'agent pinned to 1 CPU' not in content):
            raise ValueError(f"Daytona single-CPU validation failed for {row['run_id']}")


def package_certified_roles(report, stage, checkpoints):
    roles = certified_roles(report)
    manifest = {}
    for i, (name, row) in enumerate(roles.items(), 1):
        source = Path(row['artifacts_path'])
        archive = source/'export.tar.gz'
        if sha(archive) != row['archive_sha256']:
            raise ValueError(f"Certified archive digest mismatch for {name}")
        destination = stage/'roles'/name
        with tarfile.open(archive, 'r:gz') as tar:
            tar.extractall(destination, filter='data')
        for platform in ('local', 'daytona'):
            log = f'validate_{platform}.log'
            shutil.copy2(source/log, destination/log)
        verify_certified_role(row, destination)
        checkpoint = checkpoints/f'{i}_{row["run_id"]}.pt'
        shutil.copy2(destination/'submission/v2_weights.pt', checkpoint)
        manifest[name] = dict(run_id=row['run_id'], temperature=row['temperature'],
                              export_sha256=row['export_sha256'], policy_digest=row['policy_digest'],
                              source=str(destination.relative_to(stage)), checkpoint=str(checkpoint.relative_to(stage)))
    (stage/'roles.json').write_text(json.dumps(manifest, indent=2) + '\n')
    primary = stage/'roles/overall'
    for name in ('submission', 'models', 'docker', 'maps'):
        if (primary/name).is_dir():
            shutil.copytree(primary/name, stage/name)
    for name in ('validate.py', 'validate_local.log', 'validate_daytona.log'):
        shutil.copy2(primary/name, stage/name)
    return roles['overall']


def package(report):
    target=ROOT/'venue_handoff/baseline_0720'
    certified = bool(report.get('fusion'))
    if (target/'SHA256SUMS').is_file():
        if certified:
            from commute_verify import baseline_ok
            if not baseline_ok():
                raise ValueError('Existing baseline is incomplete or has invalid role checksums')
            manifest = json.loads((target/'roles.json').read_text())
            roles = certified_roles(report)
            if set(manifest) != set(roles) or any(
                manifest[name]['run_id'] != row['run_id'] or
                manifest[name]['temperature'] != row['temperature'] or
                manifest[name]['export_sha256'] != row['export_sha256'] for name,row in roles.items()
            ):
                raise ValueError('Existing baseline belongs to a different certified report')
        return
    if not report['complete'] or (not certified and len(report['ranking']) < 3):
        raise ValueError('Incomplete championship')
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'baseline';stage.mkdir()
        checkpoints=stage/'checkpoints';checkpoints.mkdir()
        if certified:
            r = package_certified_roles(report, stage, checkpoints)
        else:
            top = report['ranking'][:3]
            for i, row in enumerate(top, 1):
                export(row, checkpoints/f'{i}_{row["run_id"]}.pt')
            r = top[0]
        winning=checkpoints/f'1_{r["run_id"]}.pt';dest=ROOT/'submission/v2_weights.pt'
        staged=dest.with_suffix('.tmp');shutil.copyfile(winning,staged);os.replace(staged,dest)
        if certified:
            validation([sys.executable,'validate.py'],stage/'validate_installed.log')
            local, linux = r['local_p99_ms'], r['daytona_p99_ms']
        else:
            local=validation([sys.executable,'validate.py'],stage/'validate_local.log')
            linux=validation([sys.executable,'tools/remote_coord.py','validate',str(dest)],stage/'validate_daytona.log')
            ignore=shutil.ignore_patterns('__pycache__','*.pyc')
            for folder in ('submission','models'):shutil.copytree(ROOT/folder,stage/folder,ignore=ignore)
            shutil.copy2(ROOT/'validate.py',stage/'validate.py')
            (stage/'docker').mkdir();shutil.copy2(ROOT/'docker/requirements.lock',stage/'docker/requirements.lock')
            (stage/'maps').mkdir();shutil.copy2(ROOT/'maps/two_rooms.wad',stage/'maps/two_rooms.wad')
        tools = stage/'tools'; tools.mkdir(exist_ok=True)
        for name in ('harvest_commute.py', 'cloud_common.py'):
            shutil.copy2(ROOT/'tools'/name, tools/name)
        (tools/'harvest_requirements.txt').write_text(''.join(
            f"{name}=={importlib.metadata.version(name)}\n" for name in ('modal','e2b','python-dotenv')))
        (tools/'HARVEST.md').write_text(
            "Install the pinned harvest requirements in your runtime, configure Modal and E2B credentials "
            "outside this package, then run python tools/harvest_commute.py from the package root.\n")
        (stage/'final_10seed.json').write_text(json.dumps(report,indent=2))
        candidates=json.loads((OUT/'final_10seed_candidates.json').read_text())
        with (OUT/'final_10seed_episodes.jsonl').open() as f:
            all_episodes=[json.loads(line) for line in f]
        selected = certified_roles(report) if certified else {'overall': r, 'keycard': r, 'real_combat': r}
        videos=stage/'replays';videos.mkdir()
        evidence={}
        for name in ('overall','keycard','real_combat'):
            role=selected[name]
            label=str(next(i for i,c in enumerate(candidates) if c['run_id']==role['run_id']))
            scored=[entry for entry in all_episodes if entry['checkpoint']==label and entry['temperature']==role['temperature']]
            if name=='keycard':
                pool=[entry for entry in scored if entry['tier']=='tier3_keycard']
                def key_rank(entry):
                    proof=ordered_unlock(entry)
                    return (proof is not None and proof['exit_step'] is not None, proof is not None,
                            entry['keys_picked'],entry['milestones']['branch_return'],entry['competition_proxy'])
                choices=sorted(pool,key=key_rank,reverse=True)
            else:
                pool=[entry for entry in scored if entry['suite']=='real']
                choices=sorted(pool,key=(lambda entry:(entry['kills'],not entry['dead'],entry['competition_proxy']))
                           if name=='real_combat' else (lambda entry:(entry['exit'],entry['competition_proxy'])),reverse=True)
            if certified:
                role_names=list(selected)
                weight=checkpoints/f"{role_names.index(name)+1}_{role['run_id']}.pt"
                source=stage/'roles'/name
            else:
                weight=winning
                source=ROOT
            for choice in choices:
                try:
                    matched=replay(choice,weight,videos/(name+'.mp4'),source)
                except RuntimeError as error:
                    if not str(error).startswith('Replay disagrees'):raise
                    continue
                evidence[name]=dict(matched,run_id=role['run_id'],temperature=role['temperature'],
                                    repeat=choice['repeat'],ordered_t3=ordered_unlock(choice) if name=='keycard' else None)
                break
            if name not in evidence:raise RuntimeError(f'No matched replay for {name}')
        (videos/'episodes.json').write_text(json.dumps(evidence,indent=2))
        roles_note = "The submission and model code are included alongside three temperature-tagged CPU checkpoints."
        if certified:
            roles_note = "\n".join(f"- {name.title()} {row['run_id']} at temperature {row['temperature']}"
                                   for name, row in certified_roles(report).items())
        (stage/'SUMMARY.md').write_text(f"""# 07:20 IST offline submission

{r['run_id']} at {r['step']:,} steps, sampled at temperature {r['temperature']}. The 10 paired repeats gave {r['real_mean']:.2f} points per real map and {r['real_sum']:.2f} across the 13-map suite. The 95% bootstrap interval for the mean was {r['real_ci95']}. Local p99 was {local} ms. Daytona Linux 1-CPU p99 was {linux} ms.

Across 130 real episodes there were {r['real_exits']} exits and {r['real_deaths']} deaths. The enemy-visible attack rate was {r['attack_rate_when_enemy_visible']:.1%}. Tier exits were {r['tier_exits']}, with {r['t3_keys']} Tier 3 pickups and {r['t3_unlocks']} unlocks. The OBSIDIAN mean was {r['obsidian_mean']:.2f}.

{roles_note}

Exact replay outcomes are in replays/episodes.json. The JSON scoreboard contains the full ranking.
""")
        sums={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}
        (stage/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(sums.items())))
        os.replace(stage,target)
