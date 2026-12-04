# Final DOOM submission

**Commute_B08** · deployment temperature 0.5 · Daytona Linux, one CPU, **3.7 ms p99**, exit 0, 267 MB peak RAM.

No gate qualified and Commute B08 had the higher fresh-panel point composite.

30 sharp gates trained for **17,263,616 aggregate environment steps** (444,928–636,928 per candidate). The routing supervision coefficient decreased from 0.50 to zero over the first 60% of the scheduled training time.

The two-seed screen compared 30 gates on 13 real maps and 3 Tier 3 maps. The finalists were sprint2_15, sprint2_07, sprint3_09, sprint3_06.

The championship recorded **3,885 / 3,885 episodes** across four gates and three reference agents.

## Championship

Each repeat of the frozen competition-proxy suite covers 13 real maps, three maps at each tier, and 12 OBSIDIAN maps. Composite = real + 0.5 × T1 + T2 + 2 × T3 + 2.5 × T4 + OBSIDIAN. Map scores are averaged across repeats. Unlock and exit columns count episodes with events in that order.

| Agent | Matched composite | Δ vs B04 [95% CI] | T3 unlocks / 30 | T3 exits after unlock | Fresh composite | Δ vs B04 [95% CI] | T3 unlocks / 15 | T3 exits after unlock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Commute_B08 | 1,843.00 | -9.03 [-231.50, 211.54] | 14 | 8 | 1,885.30 | 172.65 [-155.12, 528.73] | 8 | 5 |
| Bo04 | 1,852.03 | 0.00 [0.00, 0.00] | 10 | 6 | 1,712.65 | 0.00 [0.00, 0.00] | 5 | 3 |
| Sanskar | 1,824.95 | -27.08 [-201.73, 127.52] | 0 | 0 | 1,869.86 | 157.21 [-28.28, 326.96] | 0 | 0 |
| sprint2_07 | 1,657.86 | -194.17 [-331.67, -55.20] | 0 | 0 | 1,900.58 | 187.93 [22.07, 342.25] | 0 | 0 |
| sprint2_15 | 1,734.67 | -117.36 [-291.02, 42.02] | 0 | 0 | 1,826.03 | 113.38 [-13.27, 254.74] | 0 | 0 |
| sprint3_06 | 1,717.52 | -134.51 [-298.71, 23.68] | 11 | 5 | 1,740.67 | 28.02 [-59.56, 156.35] | 6 | 2 |
| sprint3_09 | 1,754.31 | -97.72 [-291.69, 88.25] | 11 | 5 | 1,742.10 | 29.45 [-144.66, 203.56] | 6 | 3 |

## Selected agent

Brackets give 95% bootstrap intervals across whole repeats. The two panels use 10 and 5 repeats respectively. A positive point difference on each panel and at least 10 matched ordered unlocks qualified a gate for promotion.

| Metric | Matched estimate [95% CI] | Fresh estimate [95% CI] |
|---|---:|---:|
| Tier-weighted composite | 1,843.00 [1,730.97, 1,952.27] | 1,885.30 [1,568.72, 2,265.59] |
| 13-map real sum | 446.85 [412.46, 484.48] | 382.22 [303.88, 457.31] |
| Freedoom2 sum | 282.00 [258.44, 310.80] | 286.00 [260.00, 310.32] |
| Tier 2 exits | 14.00 [11.00, 17.00] | 7.00 [5.00, 9.00] |
| Tier 3 key → unlock | 14.00 [10.00, 18.00] | 8.00 [5.00, 12.00] |
| Tier 3 key → unlock → exit | 8.00 [4.00, 12.00] | 5.00 [1.00, 10.00] |
| 12-map OBSIDIAN sum | 426.16 [404.15, 448.72] | 487.72 [419.88, 556.36] |
| Deaths on real maps | 82.00 [75.00, 91.00] | 45.00 [41.00, 49.00] |
| Deaths on all maps | 196.00 [180.00, 212.00] | 103.00 [98.00, 108.00] |
| Kills on real maps | 231.00 [200.00, 263.00] | 110.00 [99.00, 122.00] |
| Paired replay p99 (ms) | 3.57 [3.22, 4.09] | 4.07 [4.06, 4.64] |

The paired replay latency uses identical observation traces on one Daytona CPU. The release validator separately measures the actual staged agent playing its own episode. Complete paired intervals against B04, B08, and Sanskar accompany the brief. [Paired measurements](FINAL_PAIRED_METRICS.json)

## Release checks

- Local validator exited 0 with 0.9 ms p99.
- Daytona validator exited 0 with 3.7 ms p99 and 267 MB peak RAM. [Validator log](validate_daytona.log)
- Staged validation footprint was 3,644,465 bytes. Weights SHA-256 `5c0a5653f3728503fde05596df22245032dca7fbc0b955e582b132c9e7a69fc1`.
- Official Docker check recorded **unavailable**. [Docker log](validate_docker.log)
- Cloud inventory at 09:01:41 IST showed E2B project counts 0, 0, 0 and 0 Modal tasks.
