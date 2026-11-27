# Gen 4

The fleet manifest gives each specialist a 900-second T4 burst. Each starts from the best weights in its parent `state.pt`, along with the saved step counter and observation statistics. The Gen 3 parents also supply matching optimizer snapshots. The Gen 2 Mixed parent starts with fresh Adam state because its exported best weights have no matching optimizer snapshot.

| Run | Parent | Focus |
| --- | --- | --- |
| Keycard Reverse | Gen 3 Keycard | 22% near lock, 30% in key branch, 48% on full Tier 3 maps |
| Keycard Branch | Gen 3 Keycard | 12% near lock, 39% in key branch, 49% on full Tier 3 maps |
| Explore and Doors | Gen 3 Mixed | Procedural exploration and compact OBSIDIAN maps with ordinary doors |
| Combat and Survival | Gen 2 Mixed | Protected spawns, an intermediate ambush, then full Tier 4 maps |

In the first keycard stage, a short training-environment setup gives the player a real engine key before the policy's first decision. The policy starts within USE range of the matching lock. The second stage starts beside the key and includes routes with and without a door between the key and the junction. The final stage uses full procedural maps. Training targets supervise the yaw estimate used in the spatial grid and a head that predicts forward lock visibility and the relative first-hit offset. The lock head is skipped during inference. The exploration actor gets one-hot states for the previous action's nine buttons and the difference between the current and four-decisions-ago ray distances.

Checkpoint selection uses the fixed development maps from Phase 1, with weights for the burst's target tiers. The Phase 3 gate runs on 12 fresh procedural maps with 18 total episodes per checkpoint. Tier 2 must clear at least two of its three maps on each of three fixed episode seeds. Tier 4 requires a kill and 32 consecutive decisions outside spawn or an exit after departure, on at least two of three maps. A single checkpoint passing all four criteria is the fleet's go signal. The per-tier counts also show whether separate specialists cover the requirements.

## Results

All four T4 jobs completed with 3,280,896 new decisions. The Phase 3 gate returned **no-go**. Both keycard runs and Explore and Doors kept their warm starts. Combat and Survival selected the update at 73,728 new decisions.

| Run | New decisions | Tier 1 clears | Tier 2 clears by seed | Tier 3 pickups / unlocks | Tier 4 room-one clears with kills |
| --- | ---: | ---: | --- | --- | ---: |
| Keycard Reverse | 798,720 | 3/3 | 0/3, 0/3, 0/3 | 0/3, 0/3 | 1/3 |
| Keycard Branch | 868,352 | 3/3 | 0/3, 0/3, 0/3 | 0/3, 0/3 | 1/3 |
| Explore and Doors | 671,744 | 2/3 | 0/3, 0/3, 0/3 | 0/3, 0/3 | 1/3 |
| Combat and Survival | 942,080 | 2/3 | 0/3, 0/3, 0/3 | 0/3, 0/3 | 0/3 |

On an identical replay of 1,036 scan pairs, the final keycard updates reduced mean absolute yaw error from 2.78° to 2.11° and 2.07°. The final branch-focused policy picked up six of six cards and returned once in six shortened branch drills, compared with five pickups and zero returns for the parent. Both final policies opened three of six locks when started with the card, compared with four of six for the parent. These drill scores reflect the final training updates. [Keycard diagnostics](results/gen04/keycard_diagnostics.json)

The exploration run sampled 392 training episodes from a filtered set of 134 OBSIDIAN maps. The combat run sampled 517 intermediate-ambush episodes. [Fleet manifest](gen04_manifest.json) · [Gate](results/gen04/phase3_gate.json) · [Generation report](results/gen04/generation_report.json)
