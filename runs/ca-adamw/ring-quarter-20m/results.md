# Does quarter-strength second-moment correction improve the neighbor-only ring?

**Keep η = 1 on the neighbor-only ring.** With α = ½, reducing η to ¼ beat ring AWC by 0.00484 nats/token but showed no improvement over the previous ring correction. The matched synchronous baseline averaged 3.55666. The best complete recipe trailed it by 0.00135 and the previous ring recipe by 0.01319.

## A direct test on the ring

We transferred the [complete graph’s best tested recipe](../complete-timing-20m/results.md) to the [one-peer ring](../ring-timing-20m/results.md). Each worker uses and stores corrected momentum and uses corrected v only in the current denominator. Both messages use four-bit coordinate codes with separate block scales. The test changes only η, keeping the ring’s optimizer settings, partner schedule, message sizes and α fixed. [Protocol and equations](plan.md)

The new ring recipe averaged **3.57051** on seeds 53–68. Positive gain means the new recipe lowered loss. Each interval uses the 16 paired differences.

| Ring reference | Mean loss | Gain from the new recipe [95% CI] | New recipe wins | Holm p |
| --- | ---: | --- | ---: | ---: |
| Previous correction, η = 1 | 3.56985 | −0.00066 [−0.00194, 0.00062] | 6/16 | 0.288 |
| Tuned AWC AdamW | 3.57535 | 0.00484 [0.00200, 0.00767] | 13/16 | 0.00486 |

Against η = 1, the change was almost zero on seeds 53–60 and a loss increase of 0.00132 on seeds 61–68. The data allow a small benefit or a small penalty. The previous recipe retains the lower observed mean at the same message cost.

One reason to tune η separately is that it controls different amounts of neighbor information. With η = ¼, the complete graph gives the seven remote second moments a combined weight of 7/32. The ring gives its single neighbor a weight of 1/8, down from 1/2 at η = 1. This arithmetic explains how much mixing changes. The experiment does not isolate the cause of the different response across topologies.

## Matched synchronous comparison

We reran the tuned single-worker synchronous AdamW recipe on the same 16 seeds. Its earlier mean of 3.55482 came from selection seeds 42–44. The table uses the new runs throughout. Lower validation cross-entropy is better. Positive gaps favor sync. Differences are calculated before rounding.

| Scheme | Mean loss | Loss above sync [95% CI] | Sync wins | Holm p |
| --- | ---: | --- | ---: | ---: |
| Synchronous AdamW | **3.55666** | Reference | – | – |
| Complete AWC | 3.56979 | 0.01313 [0.01042, 0.01584] | 16/16 | <0.001 |
| Complete, η = 1 | 3.56095 | 0.00429 [0.00137, 0.00720] | 14/16 | 0.0137 |
| Complete, η = ¼ | **3.55801** | 0.00135 [−0.00102, 0.00371] | 11/16 | 0.244 |
| Ring AWC | 3.57535 | 0.01868 [0.01577, 0.02160] | 16/16 | <0.001 |
| Neighbor-only ring, η = 1 | **3.56985** | 0.01319 [0.01060, 0.01577] | 16/16 | <0.001 |
| Neighbor-only ring, η = ¼ | 3.57051 | 0.01385 [0.01112, 0.01658] | 16/16 | <0.001 |

![Validation loss by seed and paired excess loss above synchronous AdamW](figures/sync-comparison.svg)

At η = ¼, the observed gap between AWC and sync shrank by about 90% on complete and 26% on the ring. For complete, the interval includes zero. Equivalence remains untested, and the same complete results were used to select the recipe. Sync achieved lower loss than either ring correction on every seed.

## Coverage and checks

All 112 assignments reached full validation. SLURM job 6630431 ran 16 synchronous and 16 ring assignments under `naiss2026-3-205-gpu`. We verified 80 archived endpoints against their original logs and hashes. All used the 20M preset, 32K-vocabulary C4, 20 TPP, 6,227 updates, 408,092,672 training tokens and 197,411,295 validation tokens. Sync clips the global batch gradient. The two decentralized schemes emulate eight workers with local clipping in packed mode and evaluate the mean model. Each scheme keeps its own tuned learning rate, weight decay and betas.

The individual 95% intervals use two-sided paired Student tests. Holm adjustment covers the two ring comparisons and the six sync comparisons as separate families. A second calculation reconstructed settings from raw configurations and checked all losses, wins, intervals, adjusted p-values and eight-seed splits. In the comparison files, gain is left loss minus right loss and wins count lower losses on the right.

[Means and dispersion](data/means.csv) · [Paired comparisons](data/comparisons.csv) · [Seed splits](data/split-seeds.csv) · [Run ledger](data/trials.csv) · [Inputs and revisions](data/inputs.json) · [SLURM records](data/slurm-jobs.csv) · [Local checksums](data/sha256.json)
