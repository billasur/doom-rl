# Gen 4b cloud work

## Infrastructure

- E2B runs the dependency-only `doom-rl-cpu` template with eight visible CPUs per sandbox. The smoke check verified 7,923 MiB of free disk, CPU-only PyTorch with one thread, the pinned official wrapper, and runtime access to `doom-rl-vol-v2`. The fan-out ran ten concurrent sandboxes and published each job's artifacts to the Volume.
- Daytona provisioned `doom-rl-coordinator` with a four-CPU cgroup quota, 8 GiB RAM, and idle auto-stop disabled. Linux validation is working. Modal's two API hosts reset TLS connections from the sandbox and Daytona denied a scoped outbound allow list under the organization policy. A separate E2B SDK probe returned `ConnectError` from Daytona. The E2B waves ran from the local launcher while the coordinator was blocked. [Daytona network policy](https://www.daytona.io/docs/en/network-limits/)
- AWS STS authentication succeeded in `ap-south-1`. IAM denied `servicequotas:GetServiceQuota` for `L-1216C47A`, `L-34B43A08`, and `L-DB2E81BA`, and denied `ec2:DescribeInstanceTypeOfferings` for the CPU and GPU examples. Launchable instance families are unverified. [Infrastructure status](results/gen4b/infra_status.json)
- The November Modal billing summary showed $3.60 in applied credits and $0.00 billed for the cycle so far. Remaining balances are unverified. The AWS credentials also lacked `freetier:GetAccountPlanState`. [Modal billing](https://modal.com/docs/guide/billing) · [E2B billing](https://docs.e2b.dev/billing) · [AWS credits](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/useconsolidatedbilling-credits.html)

## Wave 1 and USE audit

All 12 completed specialists from Gen 2, Gen 3 recovery, and Gen 4 ran their selected and final checkpoints at four temperatures on 28 holdouts, totaling 2,688 episodes. Historical final weights were reconstructed from the saved CPU `state.pt` model tensors. Per-decision six-milestone logs and the reconstructed weights are on Modal Volume under `runs/gen4b_wave1/<run_id>/`. [Wave 1 summary](results/gen4b/wave1_summary.json)

| Temperature | Mean score | Decisions in spawn sector | Moving alongside a wall |
| --- | ---: | ---: | ---: |
| 0.00 | 0.7352 | 55.0% | 36.6% |
| 0.20 | 1.0143 | 49.0% | 37.7% |
| 0.35 | **1.2653** | 48.4% | 38.9% |
| 0.50 | 1.2563 | 46.4% | 39.5% |

Wall-following counts moving at least four map units in a decision with a wall ray within 48 units directly to one side. The best mean score was at 0.35, and greater sampling reduced time spent in spawn while the wall-following proxy rose. No policy unlocked a door in the full-map sweep. At 0.50 the final Gen 4 reverse-keycard checkpoint averaged 2.6340 versus 1.4297 for its selected warm start. Its 0.35 mean was 1.9361 versus 1.9486. Final exploration weights underperformed the selected weights at every tested temperature.

The physical key was held and the center ray reported a lock on all audited Stage A resets. In the controlled comparison, moving into USE range and sending one pulse opened 20/20 locks and cleared 20/20 maps. Alternating USE presses closed the doors before they provided clearance and opened 0/20. The Gen 3 warm-start actor's mean first-decision USE probability was 0.412 and it opened 8/20 in the same drill. Both final Gen 4 keycard actors opened 8/20 in the same audit. Their first-decision USE probabilities averaged 0.650 and 0.625, and mean USE entropy was 0.665 and 0.656 nats. The audit shows neither a missing held key nor collapsed USE entropy. Both Stage A and Stage B teach actual engine lock operations. Stage A has a 15-decision cap and an exit directly beyond the lock. The ten Stage A→B E2B variants vary entropy, actor-head initialization, and reward scale. [USE audit](results/gen4b/use_audit.json)

## Depth and training gates

The two-layer convolution over the legal 8×32 depth strip has a zero-initialized fusion projection for warm starts. The actor can also use previous button state, four-decision ray changes, and an estimated revisited-cell flag. The offensive reward lowers HP-loss weight and adds dealt damage, opening kills, and lateral movement while enemies are visible. The three-way CPU combat comparison uses the exact same two Tier 4 maps and three episode seeds per map.

The actual depth-enabled export passed Daytona Linux validation at **2.7 ms p99**, with the agent pinned to one CPU. All 59 unit tests passed. The Wave 2 hard gate requires one checkpoint to open at least 18 of 20 unseen Stage A locks and open a Stage B lock in at least half its pickup episodes. [Linux validation](results/gen4b/linux_validation.txt) · [Gate status](results/gen4b/phase3_gate.json)

At temperature 1.0, `keycard_03` selected weights opened 20/20 Stage A locks. In Stage B they picked up 18 keys, returned to the junction in three episodes, and never approached the locked door. `keycard_01` final weights picked up 19 keys, returned to the junction 17 times, approached the lock 12 times, unlocked it 10 times, and exited twice. They opened 17/20 Stage A locks. No single checkpoint passed both thresholds at temperature 1.0.

At the preselected temperature of 0.35, the same `keycard_01` final checkpoint returned to the junction 17 times and reached the lock eight times. It opened the lock all eight times in Stage B and converted 8/20 pickups to unlocks. It opened 16/20 Stage A locks. The 20 exports from ten runs completed 1,600 unseen episodes across both temperatures with zero joint passes. **Gen 4b was held at the gate.** Modal T4 training and its subsequent regression and frozen-suite evaluations were skipped. [Final keycard gate](results/gen4b/phase3_gate.json)

## Tier 4 comparison

Each checkpoint ran three episode seeds on each of `seed_90301.wad` and `seed_90302.wad` at temperature 0.35. All three specialist mini-evals selected the warm start. The final control cleared one opening with a kill and logged five kills. The offensive variants cleared zero openings with kills and logged three and two kills, respectively. Every episode ended in death. This comparison did not verify improved survival or kills from the offensive reward. [Combat comparison](results/gen4b/combat_summary.json)

| Checkpoint | Room 1 clears with a kill | Episode survivors | Total kills |
| --- | ---: | ---: | ---: |
| Warm start and all selected exports | 0/6 | 0/6 | 2 |
| Control final | 1/6 | 0/6 | 5 |
| Offensive reward final | 0/6 | 0/6 | 3 |
| Offensive reward + depth final | 0/6 | 0/6 | 2 |
