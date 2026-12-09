# How often did CA-AdamW hit its multiplier bounds?

The original tuned CA-AdamW used eight workers and correction strength $\gamma=0.5$ in all four setups. The applied FP32 multiplier ranged from $1$ to $8^{1/4}\approx1.681793$. We replayed held-out seed 45 at the original 10M-preset C4 recipes and counted every parameter coordinate on every worker and every update with positive LR. Each setup trained to 20 tokens per parameter and reached full validation.

| Vocabulary and mixing | At 1, correction active | At 1.681793, correction active | At 1, including warmup | At 1.681793, including warmup |
|---|---:|---:|---:|---:|
| 8,192 complete | 0% (0 hits) | 16.09% | 6.231% | 15.09% |
| 8,192 ring | 0% (0 hits) | 12.08% | 18.692% | 9.82% |
| 32,000 complete | 0.001365% | 41.75% | 0.035% | 41.73% |
| 32,000 ring | 0% (0 hits) | 52.11% | 16.667% | 43.43% |

The 32,000 ring reached the upper bound on just over half of active multipliers. The only active lower-bound hits occurred on 32,000 complete. Of 235,929,266,688 active multipliers there, 3,219,538 equaled 1 in FP32, including 969,105 for which the clamped input ratio itself equaled zero.

The active columns include steps on which the rule could choose the multiplier. In table order, 100, 300, 1 and 500 positive-LR steps forced the multiplier to 1. The 32,000 complete recipe started correction immediately after its first update supplied the preceding learning rate. The final scheduled LR was zero in every run. Counts use equality of the applied FP32 multiplier with its representable endpoint. The CSV also records clamping of the underlying ratio, which can differ slightly through rounding. [Counts and denominators](applied.csv)

The earlier seed-42 shadow diagnostic sampled 4,736 coordinates across eight workers at 31 or 59 recorded steps after step 100. Its full-strength estimate hit the upper bound on 31.31%, 29.66%, 36.60%, 33.19% of observations in table order, with zero lower-bound hits in each setup. Those trajectories used ordinary AWC updates with CA correction disabled. They used different settings and weighted tensors differently from the full-coordinate counts above. [Archived diagnostic counts](shadow.csv)

Counters were added to the original fused update at source revision `6a5ed9c`. Each worker and parameter block accumulated integer counts independently. The summed counts match the exact number of parameters, workers and eligible steps in every cell. SLURM array `6411849` ran on account `naiss2026-4-1026-gpu`. These are four instrumented seed-45 replays of nondeterministic BF16 training.
