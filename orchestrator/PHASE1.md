# Phase 1

## Checkpoint selection

`train_burst.py` evaluates the starting policy, candidates every 60 seconds, and the final update with the same four development WADs, episode seeds, and 840-tic cap. The score is the mean of the existing competition-style episode scores. A higher score replaces `best_weights.pt` and its paired optimizer snapshot. A tie keeps the earlier winner. Rolling return and coverage still drive progress logging and optional early stopping.

A resumed run compares scores only when the saved evaluation protocol matches. Older proxy scores are discarded while the model, optimizer, and step count can still resume. The mini-evaluator preserves the trainer's sampling RNG and uses a one-thread CPU copy of the policy.

## Map pool and Tier 4

The Modal volume `doom-rl-vol-v2` stores 491 distinct training WADs, 16 training packs, and 12 evaluation WADs under `map_pools/obsidian_v20_compact`. The generator reserves the evaluation maps first, removes duplicate training maps, and rejects maps above ViZDoom's 2,048-sector reporting limit. The largest training and evaluation maps have 2,042 and 703 sectors respectively. Training stages only the packs and training manifest. Workers keep a map open for three consecutive episodes in the Phase 1 config. A map change creates a new environment with the official wrapper. [Pool manifest](results/phase1_survival_compact/map_pool_manifest.json) · [OBSIDIAN v20 source](https://github.com/obsidian-level-maker/Obsidian/tree/cdb1b64dcca39483e1dc78ec9d33b3ef9e0594f3)

| Split | Freedoom maps |
| --- | --- |
| Training | MAP03, MAP05, MAP07–MAP15 |
| Evaluation | MAP01, MAP02, MAP04, MAP06 |

The first 15% of training uses the combat-focused stage. Its Tier 4 draws use 16 short warmup maps with two to four enemies and spawn facing a protected first corridor. After warmup, Tier 4 draws from procedural maps, OBSIDIAN, and Freedoom with probabilities of 50%, 35%, and 15%. For Tier 4 only, damage costs 0.040 per point and each new exploration cell earns 0.030. Those values were previously 0.022 and 0.050 in Gen 3 Mixed.

The CPU manifest evaluates the selected checkpoint on the 12 OBSIDIAN holdouts and four reserved Freedoom maps. It separately compares the initial, selected, and final-update weights on the same three procedural Tier 4 episodes used in Phase 0.

## CPU run results

The compact-pool burst ran 30,208 decisions across four workers. The selected update scored 2.5575 on the development suite, up from 2.4125 at initialization. The four mini-evaluations took 14.64 seconds in total. The selected weights averaged 0.3781 across the 16 held-out OBSIDIAN and Freedoom episodes, with zero exits.

| Phase 0 Tier 4 map | Starting policy | Selected policy |
| --- | --- | --- |
| `seed_90300` | Survived 525 decisions | Died at 460 |
| `seed_90301` | Died at 143 | Died at 230 |
| `seed_90302` | Died at 249 | Died at 158 |

The policy lasted longer on the replayed room-one death and took 48 less damage there. Overall survival fell from one of three episodes to zero of three, and mean damage rose from 96 to 106. The short CPU run does not establish a Tier 4 survival gain. [Generation report](results/phase1_survival_compact/generation_report.json) · [Map verification](results/phase1_survival_compact/map_verification.json)

## Reproduce

```sh
.venv/bin/python -m modal run --detach modal_maps.py::generate_pool
.venv/bin/python -m modal run --detach modal_fleet.py::main \
  --manifest orchestrator/phase1_manifest.json --retry-tag rerun
```
