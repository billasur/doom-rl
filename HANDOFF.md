# DOOM RL project handoff

**Status through 26 November 2026, IST**

The repository has a working telemetry-only competition agent, recurrent PPO training, a procedural curriculum, and a Modal fleet that has completed three generations of specialist training. **Gen 2 Mixed has the highest recorded mean holdout score, 2.7207. Gen 3 Mixed produced the first recorded Tier 2 clear, but its overall score was 2.5843.** No evaluated cloud checkpoint has opened a locked door or finished Tier 3, Tier 4, or either Freedoom 2 map. The next useful experiment is to measure where the keycard route breaks and train that missing behavior directly.

## Start here

| What you need | Where to find it |
| --- | --- |
| Rules and interfaces | [AGENTS.md](AGENTS.md), [competition contract](docs/CONTRACT.md), [evaluation rules](docs/EVALUATION.md) |
| Current default entry point | [submission/agent.py](submission/agent.py) loads [submission/v1_weights.pt](submission/v1_weights.pt) and falls back to [v0_weights.pt](submission/v0_weights.pt) when v1 is absent |
| Highest recorded mean holdout score | [Gen 2 Mixed weights](orchestrator/results/gen02/best_weights.pt) and [full report](orchestrator/results/gen02/generation_report.json) |
| First Tier 2 clear | [Gen 3 Mixed weights](orchestrator/results/gen03_recovery/best_weights.pt) and [full report](orchestrator/results/gen03_recovery/generation_report.json) |
| Run history and operational notes | [Ledger](orchestrator/ledger.tsv), [fleet playbook](orchestrator/SOL_PLAYBOOK.md) |
| Proven single-map demo | [v0 gameplay video](demo_trained.mp4) shows a 64-step clear of the starter level |

The default v1 file is still the original local smoke checkpoint. The downloaded Gen 1, Gen 2, and Gen 3 winners remain in their result directories. Use an explicit checkpoint path when evaluating or watching a cloud winner. The latest recorded validator pass exited 0 with **0.6 ms median** and **1.2 ms p99** local action latency. At that check, the validator reported untracked submission files and macOS limitations for CPU affinity and peak RAM measurement.

## What we built

### Local setup and v0

- Created the project rules and inspected the official contract. The wrapper uses nine binary buttons and legal ego-centric telemetry. The local template copy lacked the wrapper source, so the official wrapper was installed into the existing `.venv` from the [organizer’s template](https://github.com/Reinforce-SST/devforge-doom-template/tree/main/env).
- Built a telemetry encoder, a 128-unit GRU actor-critic, and a custom recurrent PPO trainer. The first 90-second CPU run collected **147,456 transitions at 1,638 FPS**. Mean reward was **0.000 before and after** on the same four evaluation seeds. [v0 model](models/v0_net.py) · [v0 trainer](train/train_v0.py)
- Added starter-map training rewards for approaching and crossing the door, combat, movement through the second room, and exit. A **155-second** run collected **203,264 transitions**. On 12 separate seeds on the same map, the original checkpoint cleared **0/12**. The shaped checkpoint cleared **12/12**, opened **12/12** doors, killed 11 monsters, and recorded zero deaths. Median winning length was **82 decisions**. The recorder produced [the original 525-step demo](demo_v0.mp4) and [the successful 64-step demo](demo_trained.mp4).
- The v1 upgrade replaced that map-specific training reward with the universal wrapper. The v0 checkpoint and recordings remain historical baselines. [Reward wrapper](train/universal_reward.py)

### Spatial policy and procedural curriculum

- The v1 actor uses 64 ray distances and hit types, 32 visible-entity slots, and 17 vitals. It applies circular ray convolutions and masked entity attention, then updates a differentiably warped **16×16×16** ego grid and a **256-unit GRU**. The contract provides ego velocity and no yaw channel, so rotation is estimated from consecutive ray scans. The asymmetric critic sees training-only engine features, and an auxiliary head predicts the next ray scan. The evaluator receives the actor’s nine binary button outputs. [v1 model](models/v1_spatial_net.py) · [submission interface](submission/agent.py)
- Built a pure-Python UDMF generator for combat, exploration, keycard backtracking, and mixed gauntlets. The initial dataset was **40 training WADs plus 12 fixed holdouts**. A structural audit caught an absent regular door in one gauntlet and absent branches in some small exploration maps. The generator and verification checks were corrected before the final v1 smoke and evaluation.
- Gen 3 expanded training to **120 WADs, 30 per tier**, with 80 new seeds. All **132 WADs** loaded and passed 20 random decisions each through the official wrapper. The original 40 training WADs and all 12 holdouts are byte-for-byte unchanged. [Generator](maps/gen_wads.py) · [Verification](maps/verify_wads.py)
- The v1 CPU smoke collected **48,128 transitions in 120.2 seconds** across four worker processes. It cleared **2/3 Tier 1** holdouts and **0/3** on each of Tiers 2–4, plus **0/2** on Freedoom 2. It recorded no keycard pickups or locked-door openings. [Local v1 report](eval/eval_report.json) · [Evaluator](eval/eval_suite.py)
- A controlled engine audit of `seed_90200.wad` collected the yellow keycard, opened all four doors including the lock, and exited in **192 decisions**. A later audit verified that the Gen 3 reward credited the return through the key-branch door. These checks establish that the route works and triggers the rewards. Learned-policy results are in the holdout reports.

### Modal fleet, training, and recovery

- The burst trainer runs recurrent PPO with two asynchronous environment groups, packed telemetry, and time-limited atomic checkpointing. The fleet dispatches T4 specialists, L4 compiler jobs, and separate CPU-only holdout evaluation. It uses Modal Volume v2 `doom-rl-vol-v2`, hashes map files before uploading, and collects one winning checkpoint and four worst trajectories per generation. [Burst trainer](train/train_burst.py) · [Fleet](modal_fleet.py) · [Compiler template](orchestrator/compile_manifest_template.json)
- The first cloud smoke failed during worker initialization when multiple ViZDoom subprocesses tried to create the same `_vizdoom/` directory. Per-worker temporary directories fixed the race. The retry completed at **171.7 FPS**. Packing worker observations removed **76,800 bytes of unused RGB and depth per observation**, explicit thread caps reduced oversubscription risk, and larger batches reduced transfer and dispatch overhead. A matched four-worker Mac benchmark improved from **589 to 673 FPS**. The following T4 smoke reached **547.4 FPS**.
- Gen 1 used 32 workers per T4 but stopped all four runs during warm-up. Gen 2 disabled early stopping for the generation, added a default **350,000-new-step gate** for other runs, set **128 decisions per environment per rollout**, and reused each loaded WAD for six episodes. Modal stages maps on container-local disk. PPO batches its stateless encoder, grid summaries and output heads around the sequential grid and GRU scans. A matched local rollout-128 benchmark improved from **696 to 757 FPS**, with PPO falling from **270 to 251 ms per update**.
- Gen 2 T4 logs showed BF16 autocast with no gradient scaler. Gen 3 uses capability-based selection, with **FP16 and GradScaler on T4**, BF16 on compute capability 8+, and FP32 locally. Gen 3 uses **64-step BPTT on Tiers 2–4**, a 128-step rollout, and training rewards for door traversal, key approach, post-pickup return, locked-door approach, and exit. The mixed curriculum starts with more combat exposure before emphasizing gauntlets.
- Gen 2 logged `resumed_from_step=0` because its warm starts used weights-only exports. Gen 3 used full checkpoints to carry forward the step count and observation statistics, selecting the parent’s best model and restoring an optimizer only when it matched those weights. After the network disconnect, the recovery resumed each run’s **latest** state, including the optimizer. All four recovery logs confirmed optimizer restoration and FP16 autocast. The recovery used the remaining wall budget under new run IDs and adjusted the mixed curriculum schedule to reflect elapsed progress. [Gen 3 manifest](orchestrator/gen03_manifest.json) · [Recovery manifest](orchestrator/gen03_recovery_manifest.json)
- The L4 compiler can distill frozen specialists with tier and critic-value weighting. Single-teacher and two-teacher CPU checks completed, and SWA merge and validation completed in an isolated copy. A cloud compile generation has yet to run. [SWA merger](train/swa_merge.py)

## Results by run

The fleet benchmark runs one seeded episode on each of **12 fixed procedural holdouts plus Freedoom 2 MAP01 and MAP02**. Exit counts and scores below come from that benchmark. The score is the project evaluator’s weighted score. It differs from shaped training reward and from the rolling proxy used to save a burst’s best checkpoint. Steps are **new transitions during the listed run**, excluding the parent’s global step count. [Scoring implementation](eval/eval_suite.py)

| Batch | Specialist | New steps | Transitions/s | Mean score | Exits T1/T2/T3/T4/Freedoom |
| --- | --- | ---: | ---: | ---: | --- |
| Smoke retry | Mixed smoke | 12,800 | 171.7 | 1.8757 | 2/0/0/0/0 |
| Faster smoke | Mixed smoke | 32,768 | 547.4 | 1.4093 | 2/0/0/0/0 |
| Gen 1 | Combat | 38,912 | 318.5 | **2.6236** | 3/0/0/0/0 |
| Gen 1 | Explore | 31,744 | 483.3 | 1.7157 | 2/0/0/0/0 |
| Gen 1 | Keycard | 77,824 | 739.1 | 1.3650 | 2/0/0/0/0 |
| Gen 1 | Mixed | 34,816 | 537.3 | 2.1186 | 3/0/0/0/0 |
| Gen 2 | Combat | 647,168 | 818.1 | 1.4714 | 2/0/0/0/0 |
| Gen 2 | Explore | 798,720 | 1,004.8 | 2.5686 | 3/0/0/0/0 |
| Gen 2 | Keycard | 802,816 | 1,013.2 | 1.7864 | 2/0/0/0/0 |
| Gen 2 | Mixed | 770,048 | 969.6 | **2.7207** | 3/0/0/0/0 |
| Gen 3 recovery | Combat | 843,776 | 1,354.7 | 0.7414 | 1/0/0/0/0 |
| Gen 3 recovery | Explore | 794,624 | 1,280.9 | 2.3793 | 3/0/0/0/0 |
| Gen 3 recovery | Keycard | 823,296 | 1,325.5 | 2.5243 | 3/0/0/0/0 |
| Gen 3 recovery | Mixed | 540,672 | 874.1 | **2.5843** | 2/1/0/0/0 |

- **Gen 1:** 183,296 transitions. All four bursts stopped early at 65–122 seconds. Combat won while spending 85.8 seconds on rollout collection and showing 2% median GPU utilization. Keycard spent 47.0 seconds in PPO and 46.1 seconds in rollout. Explore opened 50% of Tier 2 doors and cleared none of those maps. [Gen 1 report](orchestrator/results/gen01/generation_report.json)
- **Gen 2:** 3,018,752 transitions, with no early stops. Mixed won and cleared 3/3 combat maps. Keycard picked up one of three Tier 3 cards, on `seed_90202.wad`, and ran out of time before unlocking. All four worst trajectories died in the spawn room or first corridor on Tier 4. [Gen 2 report](orchestrator/results/gen02/generation_report.json)
- **Gen 3:** The DNS disconnect interrupted orchestration after four jobs had saved **1,146,880 transitions**. Recovery added **3,002,368**, for **4,149,248 new Gen 3 transitions** across both attempts. All four recovery runs finished and evaluated. Mixed cleared the first recorded Tier 2 holdout, `seed_90100.wad`, but lost one Tier 1 clear relative to Gen 2 Mixed. Keycard again picked up one card on `seed_90202.wad` and opened no lock. The four worst evaluations were again Tier 4 deaths on `seed_90301.wad` or `seed_90302.wad`, all with zero kills. [Interrupted run report](orchestrator/results/gen03/generation_report.json) · [Recovery report](orchestrator/results/gen03_recovery/generation_report.json)
- **Performance:** The Keycard PPO/rollout wall-time ratio was about **0.91 in Gen 2** and **0.49 in Gen 3 recovery**. The T4 dtype changed, along with sequence length, maps, and the starting checkpoint, so the reports cannot isolate the speedup to FP16 alone. Mixed still spent **426 seconds in rollouts vs 170 seconds in PPO** in recovery. Throughput is now sufficient for targeted experiments, and the biggest gameplay gap remains progression. [Gen 2 timing](orchestrator/results/gen02/generation_report.json) · [Gen 3 timing](orchestrator/results/gen03_recovery/generation_report.json)

### Gen 3 progression detail

| Specialist | Tier 2 regular door rate | Tier 3 card pickup | Tier 3 lock opening | Tier 4 door rate | Freedoom MAP01 / MAP02 score |
| --- | ---: | ---: | ---: | ---: | --- |
| Mixed | 20% | 0/3 | 0/3 | 58.33% | +0.13 / +0.92 |
| Keycard | 30% | 1/3 | 0/3 | 8.33% | +0.33 / +3.25 |
| Explore | 40% | 0/3 | 0/3 | 50% | +1.88 / −1.08 |
| Combat | 20% | 0/3 | 0/3 | 50% | +0.45 / −1.02 |

Freedoom had zero exits, card pickups, and locked-door openings for every Gen 3 specialist. The one Tier 3 pickup and zero unlocked doors isolate the failure interval to the period after pickup and before unlock. The available aggregate records cannot distinguish a failed return from a failed approach or `USE` action at the lock. Repeated loops can also produce low stuck-step percentages because the metric measures net displacement over a 16-decision window. [Episode records](orchestrator/results/gen03_recovery/generation_report.json) · [Stuck metric](train/universal_reward.py)

## Operating instructions

Run commands from `/Users/billasur/doom-rl` using the existing `.venv/bin/python`. Keep local execution on CPU and worker creation behind the main guard. Competition changes must preserve the official wrapper and validator, the legal actor interface, and the one-thread latency gate. [AGENTS.md](AGENTS.md)

```bash
.venv/bin/python -m pytest -q tests/test_v1_net.py
.venv/bin/python validate.py
.venv/bin/python maps/verify_wads.py
```

To replay Gen 3’s first Tier 2 clear, use the seed recorded for that evaluation. The command below reads it directly from the report.

```bash
seed=$(.venv/bin/python -c 'import json; from pathlib import Path; r=json.loads(Path("orchestrator/results/gen03_recovery/generation_report.json").read_text()); print(next(x["seed"] for j in r["runs"] if j["training"]["run_id"]==r["winner"] for x in j["evaluation"]["episodes"] if x["wad"]=="seed_90100.wad" and x["exit"]))')
.venv/bin/python watch_live.py maps/eval/tier2_explore/seed_90100.wad \
  --map MAP01 --checkpoint orchestrator/results/gen03_recovery/best_weights.pt --seed "$seed"
```

For a fresh local evaluation, select the checkpoint and use distinct output paths. The local evaluator uses its own default seed schedule. Use the recorded fleet seeds for a direct score comparison.

```bash
.venv/bin/python eval/eval_suite.py \
  --checkpoint orchestrator/results/gen02/best_weights.pt \
  --report /tmp/doom-gen02-local-report.json --plots /tmp/doom-gen02-local-plots
```

Cloud jobs use generation and run IDs as storage keys. A fresh experiment needs fresh IDs. The fleet CLI reads a manifest, dispatches work, evaluates each finished run, and downloads the aggregate report, worst plots, and one winning checkpoint. It appends the per-run result to the ledger. [Example manifest](orchestrator/gen03_manifest.json) · [Playbook](orchestrator/SOL_PLAYBOOK.md)

| Artifact | Location or handling |
| --- | --- |
| Latest resumable state | `runs/<run_id>/artifacts/state.pt` on `doom-rl-vol-v2`. Contains model, optimizer, observation moments, global step, and best-model tracking |
| Best deployable weights | `runs/<run_id>/artifacts/best_weights.pt`. Weights-only file accepted by the live watcher or evaluator |
| CPU evaluation output | `evals/<run_id>/metrics.json` and `evals/<run_id>/plots/` on the volume |
| Generation deliverables | `orchestrator/results/<gen_id>/generation_report.json`, `best_weights.pt`, and `worst_01.png` through `worst_04.png` |
| Resume after a disconnect | Check active apps and the volume’s training summaries before rerunning. If the saved run is partial, resume its `state.pt` with `resume_best: false`, use fresh recovery IDs, and subtract elapsed time from its budget. If training is complete, recover or rerun only evaluation |
| Start from the best model for a new objective | Use `state.pt` with `resume_best: true` to carry observation statistics and step count, restore a matching optimizer when available, and start fresh best-score tracking |

The failed Gen 3 local report records DNS errors even though each remote worker saved usable state. The detached retry completed, but Modal warned that detaching a local entry point does not guarantee that every call or later aggregation survives another disconnect. Check the volume before committing another GPU budget. [Failed report](orchestrator/results/gen03/generation_report.json) · [Recovery manifest](orchestrator/gen03_recovery_manifest.json)

## Potential next steps

1. **Capture progression events before another full generation.** Record door approach, `USE` attempts and clearance, sector transitions, key pickup step, return through the key branch, lock approach, unlock, and exit. Save one trajectory per failed milestone and tier. The four worst-score plots have repeatedly come from Tier 4, leaving the one Tier 3 pickup without a useful path trace. Re-evaluate the Gen 2 and Gen 3 candidates with the same seeds and richer event logs.
2. **Make the keycard sequence a short curriculum.** On training-only maps, start one cohort near a key and another already holding it on the far side of the branch. Teach the return and lock operation with short episodes. Then move the spawn back and vary door orientation, hallway length, key placement, and branch layout. Track pickup rate, return rate conditional on pickup, unlock rate conditional on pickup, and exit rate conditional on unlock. A useful first gate is a reproducible pickup-to-unlock sequence on multiple unseen seeds.
3. **Do a small focused training comparison.** For Tier 2, test door traversal and room coverage around the successful Gen 3 Mixed behavior, then check at least two clears out of three fixed holdouts across repeat seeds. For Tier 4, use an easier combat-to-progression curriculum before increasing ambush difficulty. Measure survival through the first corridor and reaching the card branch separately. Use intermediate fixed-seed evaluation to choose checkpoints. The current rolling reward plus exploration proxy can favor checkpoints that score well on training while regressing on holdout, as the Gen 3 Combat result illustrates.
4. **Preserve a fresh test set.** Keep the current 12 WADs for regression tracking. Create a separate evaluation-only seed set with different layouts for the final check, since current holdout results have already influenced several generations of checkpoint and reward choices. Evaluate on both sets across repeat seeds before promoting a checkpoint.
5. **Revisit compilation after the specialists cover the missing behavior.** Gen 2 Mixed remains the broad score baseline. Gen 3 Mixed has an observed Tier 2 clear, and Gen 3 Keycard is a useful pickup candidate. Start an L4 compile once teachers reliably demonstrate door traversal and pickup-to-unlock. Compare a distilled model and any same-basin SWA candidate against the individual checkpoints before changing the default submission.
6. **Make recovery independent of the local launcher if running longer batches.** Persist run status, checkpoint paths, and evaluation state as each job finishes, or run the coordinator remotely. The recovered Gen 3 run preserved progress, and the current local coordinator still has to stay connected to aggregate the remaining results.
