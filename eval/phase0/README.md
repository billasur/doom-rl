# Phase 0 results

All 42 local CPU episodes matched the recorded fleet seeds, scores, and decision counts across the 12 procedural holdouts and two Freedoom maps.

| Checkpoint | Mean score | Exits T1 / T2 / T3 / T4 / Freedoom | Tier 3 pickups | Unlocks | Report |
| --- | ---: | --- | ---: | ---: | --- |
| Gen 2 Mixed | 2.7207 | 3 / 0 / 0 / 0 / 0 | 0 | 0 | [JSON](gen02_mixed/report.json) |
| Gen 3 Mixed | 2.5843 | 2 / 1 / 0 / 0 / 0 | 0 | 0 | [JSON](gen03_mixed/report.json) |
| Gen 3 Keycard | 2.5243 | 3 / 0 / 0 / 0 / 0 | 1 | 0 | [JSON](gen03_keycard/report.json) |

## Replay findings

- **Tier 2 clear, Gen 3 Mixed, `seed_90100.wad`, seed `2642508815`.** The policy attempted an aligned USE at decision 18. The door reached player clearance at 32, the policy reached the far side at 84, and it exited at 176. The replay shows wall-following and a brief delay at the doorway before it got through. [Replay](replays/gen03_mixed_90100.mp4) · [Trajectory](gen03_mixed/plots/tier2_explore/seed_90100_MAP01.png)
- **Tier 3 pickup, Gen 3 Keycard, `seed_90202.wad`, seed `2341940437`.** The policy spent most of the episode circling the spawn room and first reached the junction at 387. It picked up the yellow card at 439 and returned to the junction at 505. At 520 it approached the regular door on the lock route, then timed out at 525 without opening that door or reaching the lock. [Replay](replays/gen03_keycard_90202.mp4) · [Trajectory](gen03_keycard/plots/tier3_keycard/seed_90202_MAP01.png)
- **Tier 4 room-one death, Gen 3 Mixed, `seed_90301.wad`, seed `3616506919`.** The policy entered the first corridor at 39 and returned to spawn at 48. All observed damage occurred after the return. Its position barely changed from the hit at 125 until death at 143. It attacked on 13 of 22 decisions with enemies visible to its sensors and scored zero kills. The footage shows wall-facing turns and corner trapping under fire. [Replay](replays/gen03_mixed_90301.mp4) · [Trajectory](gen03_mixed/plots/tier4_gauntlet/seed_90301_MAP01.png)

## Reading the events

An approach begins when the player is in an adjacent sector and within 96 map units of a door boundary. A USE event records each decision with the button pressed, its nearby door if any, and whether a 64-unit ray along the pre-action heading intersects the boundary. Engine clearance is recorded separately when a door first reaches a 56-unit opening. A held button or a press during movement may produce a different engine result from the pre-action ray estimate.

Branch return is the first reentry after pickup into the shared junction on the procedural spawn-to-card and spawn-to-lock routes. Sector transitions use engine sector IDs. The wrapper supplies no fresh sector ID on the terminal step.

## Freedoom MAP01 depth plan before Gen 5

The movement rays skipped a floor-height boundary in 159 of 525 sampled frames on the Gen 3 Mixed fleet replay. At decision 506 the forward ray passed over two 16-unit floor changes at 1.77 and 99.90 map units, reporting a wall at 312.51. The wrapper's movement mask ignores traversable floor changes of up to 24 units when clearance is sufficient. Larger floor changes can register as walls, with the hit type carrying no height value. [Probe JSON](freedoom/map01_rays.json) · [RGB and depth comparison](freedoom/map01_depth.png)

1. Add one experimental depth input using the legal 120 × 160 buffer. Average each 15 × 5 pixel block to form an 8 × 32 grid, normalize by 255, and project the 256 values to 32 features. Fuse those features before the recurrent policy. Initialize the new fusion weights to zero so a telemetry checkpoint can warm-start with its existing behavior.
2. Enable render buffers for the depth variant and measure rollout throughput and one-thread action latency, including pooling. Compare depth-enabled and telemetry-only agents with the same initial checkpoint, seeds, and training budget. Include a render-enabled telemetry run when measuring throughput to isolate the cost of rendering.
3. Compare stair traversal and sector coverage on Freedoom MAP01 across repeat seeds. Check procedural progression scores for regressions and keep action latency well under 40 ms before considering the depth input for Gen 5.

## Reproduce

```sh
.venv/bin/python eval/eval_suite.py --fleet-seeds --legacy-freedoom \
  --checkpoint eval/phase0/checkpoints/gen03_keycard.pt \
  --report eval/phase0/gen03_keycard/report.json --plots eval/phase0/gen03_keycard/plots

.venv/bin/python eval/audit_map01_rays.py \
  --checkpoint orchestrator/results/gen03_recovery/best_weights.pt --output eval/phase0/freedoom
```

The Keycard weights were retrieved from the existing Modal volume at `runs/gen03_t3_keycard_recovery/artifacts/best_weights.pt`. The Mixed checkpoints are the winners in the `gen02` and `gen03_recovery` result directories. All replay, benchmark, and probe execution ran locally on CPU.
