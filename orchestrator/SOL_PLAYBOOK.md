# Fleet director playbook

1. Read the latest generation report and ledger. Compare exits, keycards, locked-door openings, and mean score by tier on the same held-out maps.
2. Inspect the four worst trajectories. Check whether the agent reaches the door or key branch, repeats a route, or dies before making progress. Reproduce suspected map or reward bugs with a local engine test.
3. Change the smallest relevant training setting in the next manifest. Freedoom MAP03, MAP05, and MAP07–MAP15 are available for training. Keep MAP01, MAP02, MAP04, MAP06, and the OBSIDIAN holdouts in evaluation.
4. Give each generation and burst a fresh ID. Set `init_from` to `repo:v1`, a specialist's `best_weights.pt`, or a prior run's `state.pt` for model and optimizer resume. Both checkpoint files live under `runs/<run_id>/artifacts/` on the volume.
5. Select teachers by tier from the report and align `teacher_tier_weights` with their order in the manifest. For SWA, select 2–4 compatible checkpoints fine-tuned from a common initialization. Re-evaluate any merged policy against individual candidates.
6. Run the smoke manifest before Gen 1. Start a compile generation once the selected teachers and their evaluation results exist.

Gen 3 uses `state.pt` with `resume_best: true` to select the parent's best model while carrying forward observation statistics and total steps. The optimizer is restored when its snapshot matches the selected weights. Each generation starts a new best-score record when it changes the training objective.

Phase 1 checkpoint selection compares the starting weights, periodic candidates, and final weights on four fixed development maps. The burst records the test protocol in `state.pt` and starts a fresh comparison if an earlier run used a different protocol. The [Phase 1 CPU manifest](phase1_manifest.json) also runs the held-out pool and checks Tier 4 survival against the starting policy.

To retry a failed manifest, add a fresh `--retry-tag` such as `retry1` to the original command. The tag creates new generation and run IDs and preserves the failed reports. Checkpoint references stay as written in the manifest.

## Multi-cloud routing

- Run fixed-seed CPU evaluation and short ablations on the `doom-rl-cpu` E2B template. Use `tools/e2b_fanout.py` with at most ten concurrent jobs. The supervisor reserves the end of the 52-minute budget for uploads and kills each sandbox.
- Use the persistent Daytona coordinator for Linux validation and detached multi-stage manifests. Verify it can read and write Modal Volume before dispatch. Store coordinator and per-job state under `runs/<gen_id>/`.
- Use Modal for T4 or L4 GPU training and gated distillation. Keep artifacts on `doom-rl-vol-v2` and keep AWS compute idle unless quota, offering, and shutdown behavior have been verified. Skip Paperspace.
- Gen 4b requires at least 90% Stage A unlocks and at least 50% Stage B pickup-to-unlock on a single E2B checkpoint, plus a passing Daytona Linux depth validation with p99 below 4 ms. Evaluate both selected and final weights.
