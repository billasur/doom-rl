"""Run the assigned subset of a paired competition evaluation."""
import json
import os
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import vizdoom
from wave1_eval import ROOT, evaluate, initialize
from v2_night_eval import SCENARIOS, proxy
from maps.gen_wads import TIERS
from maps.pool import V2_FREEDOOM_EVAL, freedoom_wad, obsidian_maps


def suite(root):
    games = [('real', freedoom_wad(), n, 'freedoom2') for n in V2_FREEDOOM_EVAL if n != 'MAP06']
    games += [('real', Path(vizdoom.scenarios_path) / (n+'.wad'), 'MAP01', n) for n in SCENARIOS]
    games.append(('real', root/'maps/two_rooms.wad','MAP01','two_rooms'))
    games += [('generated', w, 'MAP01', t) for t in TIERS for w in sorted((root/'maps/eval'/t).glob('*.wad'))]
    games += [('generated', w, n, 'obsidian') for w,n in obsidian_maps(root/'runtime/obsidian/eval','eval')]
    assert len(games)==37
    return games


def run_shard(tasks, checkpoints, asset, root, output, workers=8):
    with tarfile.open(asset) as t:
        t.extractall(root,filter='data')
    games=suite(root)
    jobs=[(label,temp,repeat,*games[m]) for label,temp,repeat,m in tasks]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),initializer=initialize,
                             initargs=(checkpoints,)) as pool, output.open('w',buffering=1) as stream:
        for row in pool.map(evaluate,jobs,chunksize=2):
            row['competition_proxy']=proxy(row)
            if os.environ.get('DOOM_ARENA_COMPACT'):
                row['events'] = [e for e in row['events'] if e['event'] in
                                 ('key_pickup', 'unlock', 'sector_transition', 'branch_return')]
            stream.write(json.dumps(row,allow_nan=False)+'\n')


if __name__=='__main__':
    tasks=json.loads(sys.argv[1])
    weights={label:ROOT/'runtime'/f'{label}.pt' for label,*_ in tasks}
    run_shard(tasks,weights,ROOT/'runtime/eval.tar.gz',ROOT,Path(os.environ['DOOM_OUTPUT'])/'episodes.jsonl')
