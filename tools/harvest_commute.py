"""Download commute exports, compare scores, and verify that every compute project is idle."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import modal
from e2b import Sandbox, SandboxQuery, SandboxState
from cloud_common import ROOT, fetch, load_environment, volume

BASELINE=ROOT if (ROOT/'final_10seed.json').is_file() else ROOT/'venue_handoff/baseline_0720'
VENUE=BASELINE.parent/'commute_0810'


def inventory():
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    stats={}
    for name in ('coordinator','l4','t4','eval_shard'):
        s=modal.Function.from_name('doom-rl-commute',name).get_current_stats()
        stats[name]=dict(backlog=s.backlog,runners=s.num_total_runners,active=s.num_running_inputs)
    boxes=[]
    for suf in ('','_2','_3'):
        page=Sandbox.list(api_key=os.environ['E2B_API_KEY'+suf],query=SandboxQuery(state=[SandboxState.RUNNING]))
        while page.has_next:boxes.extend(i.sandbox_id for i in page.next_items())
    return dict(modal_containers=len(containers),modal_functions=stats,e2b_sandboxes=len(boxes))


def files(prefix):
    try:items=volume().listdir(prefix,recursive=True)
    except FileNotFoundError:return []
    return [(i.path,i.size) for i in items if i.path.endswith(('.pt','.json','.jsonl'))
            or ('/inference_source/' in i.path and i.path.endswith('.tar.gz'))]


def transfer(pair):
    remote,size=pair
    path=PurePosixPath(remote)
    if path.is_absolute() or '..' in path.parts:raise ValueError(remote)
    dst=VENUE/path
    fetch(remote,dst)
    if dst.stat().st_size!=size:raise IOError(f'Size mismatch for {remote}')
    with dst.open('rb') as stream:return remote,hashlib.file_digest(stream,'sha256').hexdigest()


def line(name,r):
    rate=r.get('attack_rate_when_enemy_visible')
    values=(name,f"{r['real_mean']:.2f}",f"{r['real_sum']:.2f}",r['real_deaths'],
            f'{rate:.1%}' if rate is not None else '—','/'.join(map(str,r['tier_exits'])),
            f"{r['t3_keys']}/{r['t3_unlocks']}",f"{r['obsidian_mean']:.2f}",r['repeats'])
    print('| '+' | '.join(map(str,values))+' |')


def main():
    load_environment();VENUE.mkdir(parents=True,exist_ok=True)
    active=inventory();print(json.dumps(active,indent=2))
    heartbeat=json.loads(b''.join(volume().read_file('runs/commute_finale/heartbeat.json')))
    jobs=sorted(heartbeat['jobs'])
    if len(jobs)!=3 or not all(name in {'commute_l4_1','commute_l4_2','commute_l4_3','commute_moe_3'} for name in jobs):
        raise ValueError('Unexpected commute job inventory')
    prefixes=['runs/commute_finale','runs/e2b_wave4']+[f'runs/{n}/artifacts' for n in jobs]
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        objects=dict(obj for group in pool.map(files,prefixes) for obj in group)
        sums=dict(pool.map(transfer,objects.items()))
    (VENUE/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(sums.items())))
    reports=list((VENUE/'runs/e2b_wave4').glob('*/commute_screen.json'))
    final=VENUE/'runs/commute_finale/commute_finale_10seed.json'
    print('| Checkpoint | Real mean | 13-map sum | Deaths | Attack when visible | Tier exits | T3 keys/unlocks | OBS mean | Seeds |')
    print('|---|---:|---:|---:|---:|---|---|---:|---:|')
    baseline_report=json.loads((BASELINE/'final_10seed.json').read_text())
    baseline=baseline_report.get('winner') or baseline_report['ranking'][0]
    line('07:20 '+baseline['run_id'],baseline)
    finale=json.loads(final.read_text()) if str(final.relative_to(VENUE)) in sums else {}
    for r in finale.get('ranking',[]):line(r['run_id'],r)
    if finale.get('scoreboard'):
        print('\n'.join(finale['scoreboard']))
    for row in finale.get('ranking',[]):
        archive=row.get('policy_volume_path')
        if archive and (archive not in sums or not (VENUE/archive).is_file()):
            raise IOError(f'Missing inference source for {row["run_id"]}')
    screens=[json.loads(p.read_text()) for p in reports if str(p.relative_to(VENUE)) in sums]
    finished=sum(bool(s.get('complete') and s.get('scores')) for s in screens)
    count=sum(all(f'runs/{n}/artifacts/{f}.pt' in sums for f in (('state','final_weights') if n=='commute_moe_3' else ('state','final_weights','best_weights'))) for n in jobs)
    # Gate PPO exports a last checkpoint and its optimizer state, like the Modal gate.
    def cpu_checkpoint_set(report):
        summary=report.parent/"training/train_summary.json"
        gate=summary.is_file() and json.loads(summary.read_text()).get("frozen_experts_equal") is True
        fields=('state','final_weights') if gate else ('state','final_weights','best_weights')
        return all(str((report.parent/'training'/(f+'.pt')).relative_to(VENUE)) in sums for f in fields)
    e2b_count=sum(cpu_checkpoint_set(p) for p in reports)
    print(f'Modal checkpoint sets {count}/{len(jobs)}. E2B checkpoint sets {e2b_count}/30. E2B two-seed screens {finished}/30. Ten-seed finalists {len(finale.get("ranking",[]))}/8.')
    idle=not active['modal_containers'] and not active['e2b_sandboxes'] and not any(x['backlog'] or x['runners'] or x['active'] for x in active['modal_functions'].values())
    return 0 if idle and finale.get('complete') and finished==30 and count==len(jobs) and e2b_count==30 else 1


if __name__=='__main__':raise SystemExit(main())
