# What limits CA-AdamW on packed C4 pretraining?

**The bounded CA update has more headroom than the original communication estimator realizes.** At the original CA recipe, projecting the common-weight teacher direction onto feasible worker updates beat estimated CA in all 80 paired cell–seed comparisons. The four mean gains ranged from **0.01089 to 0.02682 nats/token**, equivalent to **1.08% to 2.65% lower perplexity**. All four simultaneous 95% intervals excluded zero. The exact denominator oracle at matched lag gained only 0.00147–0.00692 nats/token. Its simultaneous intervals included zero in every cell.

The largest separation was on the 8,192-vocabulary ring. Across 32 paired seeds the lagged denominator gained 0.00204, while projection gained 0.02682. Comparing those two oracles directly gives a gain of 0.02478 [0.02163, 0.02794] for projection. Better estimation of the existing pooled denominator could recover some loss, particularly on complete mixing. The larger gain came from choosing how much to scale each worker's direction to match a common-weight AdamW update. That oracle observes gradients unavailable to the communication estimator. [Protocol and formulas](plan.md)

## Primary comparisons at the original CA recipe

The outcome is full-validation loss of the arithmetic-mean model after 20 tokens per parameter (TPP). A positive gain is the comparator’s loss minus the candidate’s loss, in nats/token. Both oracles use the original CA winner’s LR, weight decay, betas, correction onset and strength. Strength 0.5 gives an active cap of $8^{1/4}$, about 1.68. The individual intervals use paired Student statistics over seeds. The simultaneous intervals apply a Bonferroni correction across the eight prespecified comparisons.

| Cell | Oracle | Gain over estimated CA | 95% interval | Simultaneous 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | Lagged pooled | +0.00692 | [+0.00173, +0.01212] | [-0.00082, +0.01466] | 13/16 |
| 8,192 complete | Teacher projection | +0.02078 | [+0.01598, +0.02559] | [+0.01362, +0.02795] | 16/16 |
| 8,192 ring | Lagged pooled | +0.00204 | [-0.00228, +0.00635] | [-0.00417, +0.00825] | 16/32 |
| 8,192 ring | Teacher projection | +0.02682 | [+0.02307, +0.03057] | [+0.02143, +0.03221] | 32/32 |
| 32,000 complete | Lagged pooled | +0.00502 | [+0.00155, +0.00850] | [-0.00015, +0.01020] | 13/16 |
| 32,000 complete | Teacher projection | +0.01419 | [+0.01178, +0.01659] | [+0.01060, +0.01778] | 16/16 |
| 32,000 ring | Lagged pooled | +0.00147 | [-0.00141, +0.00436] | [-0.00283, +0.00578] | 10/16 |
| 32,000 ring | Teacher projection | +0.01089 | [+0.00800, +0.01378] | [+0.00658, +0.01520] | 16/16 |

![Fixed-recipe oracle gains over estimated CA with individual paired 95% intervals](figures/fixed-effects.svg)

The projection point estimate exceeded the equivalent of 1% lower perplexity in every cell. Its simultaneous lower limit cleared that scale in three cells. The 32,000 ring interval also permits a smaller gain. The matched-lag oracle’s individual intervals excluded zero on both complete topologies. On the rings its simultaneous upper limits were 0.00825 and 0.00578, both below the 1% scale. [Paired effects and both interval families](data/paired-effects.csv) · [Per-seed observations](data/paired-seeds.csv)

## Which information helped?

The four denominator controls compute exact moments of gradients at the workers’ own weights. The lagged-to-current comparison gives the multiplier access to the current batch. The worker-bounded control uses each worker’s own Adam denominator. The unrestricted worker control also allows attenuation and amplification beyond the CA cap. The projection receives a different target, computed by evaluating those same training minibatches at the current mean weights. It retains the bounded CA multiplier family. Each row below gives the loss of the first arm minus the loss of the second, at the same fixed recipe.

| Change in the fixed recipe | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| Lagged pooled → Current pooled | -0.00011 | -0.00352 | -0.00121 | -0.00060 |
| Current pooled → Worker bounded | +0.00603 | +0.00567 | +0.00089 | +0.00077 |
| Worker bounded → Worker unrestricted | -0.00545 | -0.00214 | +0.00539 | +0.00317 |
| Worker unrestricted → Teacher projection | +0.01339 | +0.02477 | +0.00409 | +0.00608 |

Including the current gradient in the pooled denominator produced no positive mean gain in these four cells. Worker-specific denominators helped most at 8,192. Removing the cap helped both 32,000 cells and hurt both 8,192 cells. Projection had the lowest mean loss of the fixed-recipe oracle arms in every cell. Relative to the lagged pooled oracle its advantage was 0.01386, 0.02478, 0.00917 and 0.00942 in table order, with individual paired intervals above zero in all four. These adjacent comparisons are exploratory. [All fixed and tuned contrasts](data/paired-effects.csv)

## Independent tuning and baseline losses

Each active arm had its own nine-setting LR and strength screen. The settings below were frozen on seeds 42–44 and evaluated on fresh seeds only. Every loss in a column uses the same seed set. The 8,192 synchronous entries differ because the complete column averages 16 seeds and the ring column averages 32. Each shared synchronous run is reused on matching seeds.

| Arm | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| Synchronous AdamW | 3.92899 | 3.93059 | 3.86607 | 3.86607 |
| Independently tuned AWC | 3.96448 | 3.99173 | 3.89202 | 3.91838 |
| AWC at the CA recipe | 3.96688 | 3.99760 | 3.89910 | 3.92027 |
| Estimated CA | 3.96124 | 3.98437 | 3.89323 | 3.91289 |
| Lagged pooled | 3.95037 | 3.98233 | 3.89007 | 3.91105 |
| Current pooled | 3.95388 | 3.98843 | 3.89128 | 3.91225 |
| Worker bounded | 3.94785 | 3.98018 | 3.89039 | 3.91126 |
| Worker unrestricted | 3.95553 | 3.98232 | 3.88500 | 3.90808 |
| Teacher projection | 3.93570 | 3.95852 | 3.88324 | 3.90176 |

| Cell | Projection gain over tuned estimated CA [95% interval] | Projection gain over tuned AWC [95% interval] | Loss gap remaining to synchronous AdamW |
| --- | ---: | ---: | ---: |
| 8,192 complete | +0.02554 [+0.02102, +0.03007] | +0.02878 [+0.02563, +0.03194] | 0.00671 |
| 8,192 ring | +0.02585 [+0.02204, +0.02966] | +0.03321 [+0.02346, +0.04296] | 0.02793 |
| 32,000 complete | +0.00999 [+0.00616, +0.01383] | +0.00879 [+0.00405, +0.01352] | 0.01717 |
| 32,000 ring | +0.01113 [+0.00810, +0.01417] | +0.01663 [+0.01281, +0.02045] | 0.03569 |

![Independently tuned oracle gains over independently tuned estimated CA with individual paired 95% intervals](figures/tuned-effects.svg)

Tuning selected strength 1 for projection in every cell, opening the active multiplier range to $[1,\sqrt{8}]$. The selected 32,000 complete projection used half the original peak LR and had a smaller held-out gain than the original-strength projection. The three-seed selection result therefore carries meaningful uncertainty even at this small model size. Tuned projection had the lowest mean loss among the decentralized arms in all four cells. All four independently trained synchronous references still achieved lower mean loss.

The original estimated CA recipe improved on correction-off AWC by 0.00619, 0.01323, 0.00400 and 0.00738 in table order. Its comparison with independently tuned ordinary AWC was +0.00379, +0.00736, −0.00307 and +0.00549. [Absolute losses at both recipe settings](data/validation-losses.csv) · [Finalist scores](data/finalists.csv) · [Frozen optimizer recipes](data/selected-recipes.json)

## How closely could the updates match the teacher?

At every step of each projection run, we computed the common-weight AdamW target, the closest feasible mean update, and the update the communication estimator would have chosen from the same local directions and history. The relative RMS errors below divide summed squared update error by summed squared teacher energy and take the square root. The out-of-bounds percentage counts every coordinate-step equally, including correction warmup when the multiplier is fixed at 1. Worker-weight disagreement is the RMS deviation from the mean weight over workers, coordinates and steps. The table uses the original CA recipe.

| Cell | CA relative RMS error | Projected relative RMS error | Squared error removed | Teacher outside bounds | Worker-weight RMS disagreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | 0.482 | 0.402 | 30.4% | 67.2% | 0.00163 |
| 8,192 ring | 0.611 | 0.539 | 22.0% | 75.8% | 0.00335 |
| 32,000 complete | 0.473 | 0.383 | 34.3% | 63.5% | 0.00147 |
| 32,000 ring | 0.478 | 0.424 | 21.2% | 71.9% | 0.00231 |

![Fraction of squared teacher error removed by projection during LR warmup, middle decay and the final tenth](figures/projection-fit.svg)

Projection removed 21–34% of the estimated update’s squared teacher error. The teacher fell outside the attainable interval on 64–76% of coordinate-steps. Restricting the calculation to the two phases after LR warmup gives 64.0%, 70.1%, 64.2% and 66.2% in table order. By then the full correction range was available in every cell. On both rings the correction was inactive for most of LR warmup, and projection removed only 1.6% and 2.6% of squared error in that phase. In the middle decay phase those fractions rose to 35.6% and 36.4%. Aggregated over training, every measured layer showed some reduction. The range went from 12.5% in the final norm on 8,192 ring to 51.0% in the final norm on 32,000 complete. [Diagnostics by recipe, phase and layer](data/projection-diagnostics.csv)

The projection is the closest possible **one-step mean update** to this particular teacher, for the current directions and multiplier cap. Its fixed-recipe runs closed approximately 66%, 50%, 49% and 23% of the estimated-CA loss gap to the independently trained synchronous control. The remaining gap includes the effects of local gradient and momentum histories, the feasible range, and later trajectory changes. This experiment establishes headroom in the update family at this scale. It leaves open how much a communication-only estimator can recover and how the gains change at larger model sizes. The projection also chooses the minimum-variance worker assignment when multiple assignments yield the same mean, so these runs measure that choice together with teacher matching.

## Runs, selection and checks

We ran the 10M preset on C4 at context 512 and 65,536 tokens per global update, with eight packed workers on one GH200 and local gradient clipping at norm 1. The tied embedding gives 5,262,528 actual parameters at 8,192 vocabulary and 9,833,664 at 32,000. The two tokenizers therefore consumed 105,250,816 and 196,673,536 unique training tokens. Full validation covered 205,067,297 and 197,411,295 tokens respectively. All reported gains compare runs within the same tokenizer and topology.

| Stage | Recipe–seed evaluations | What was tested |
|---|---:|---|
| Pilot | 14 | Six active arms plus synchronous AdamW in 8,192 complete and 32,000 ring. |
| Screen | 216 | Six active arms × four cells × three LRs × three strengths at seed 42. Twelve outcomes also appear in the pilot. |
| Finalists | 219 | The 73 advancing settings at seeds 42–44. The 73 seed-42 results were already available. |
| Fresh confirmation | 896 | Fixed and selected recipes, both AWC controls, and independently trained synchronous references. Seeds 53–68 in every cell, plus 69–84 on 8,192 ring. Identical runs were reused. |

All **1,260 distinct trials** completed full validation on their first attempt. There were zero numerical divergences in every arm and stage, and all planned seed pairs were available. All 457 SLURM allocation records, including the three GPU verification jobs, report account `naiss2026-4-1026-gpu`. We checked source identity, resolved optimizer settings, C4 cache identity, training cursor, validation token counts and captured execution for each training run. Every synchronous control reported zero worker disagreement at each of its 40 evaluations. The confirmation manifest was frozen before submission with SHA-256 `5e827c6485e895dc3f849ebcc8431b051ae8def1d919cd4cf40304d1ac10f6d2`. [Study inputs](data/inputs.json) · [Trial ledger and artifact checksums](data/trial-ledger.csv) · [SLURM records](data/slurm-jobs.csv)

The numerical checks compared the projection with independent enumeration of all 81 box faces for four workers on 192 sampled cases, and compared the teacher with separate single-model backward passes and local clipping. CPU and CUDA tests covered oracle moment updates, zero LR, correction warmup, checkpoint continuation and captured teacher batches. The repository’s CPU suite passed all 1,504 selected tests. The final targeted GH200 suite passed 59 tests. A second calculation from the raw full-validation endpoints reproduced all eight primary gains and both sets of confidence intervals. [Numerical verification manifest](checks/validated/manifest.json) · [Data and figure checksums](data/sha256.json)
