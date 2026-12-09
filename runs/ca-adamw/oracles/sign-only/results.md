# How much gain did the teacher’s sign retain?

**Keeping aligned coordinates and suppressing disagreeing ones retained 67–91% of the full zero-floor teacher’s validation-loss gain at the original learning rate.** With $a^+=1$ fixed, all four tuning grids selected $a^-=0$. This rule beat ordinary decentralized AdamW in all 80 paired seed comparisons. The largest gain was on the 8,192-vocabulary ring, where loss fell by 0.04238 nats/token, or 4.15% in perplexity.

The norm-matched control isolates the choice of coordinates. The sign rule beat that control in every setup, while the mean loss of the norm control was slightly higher than ordinary AdamW in all four. A decentralized estimator could target the same decision by predicting which local coordinates to suppress. The measured gains use exact teacher signs from an extra gradient evaluation at the mean weights. Performance with signs estimated from local information remains an open question.

## Gain retained at the original recipe

Each sign-only update keeps the local AdamW direction when its sign agrees with the teacher at the mean weights, and scales it by the selected disagreement multiplier otherwise. Every contrast here uses the same peak LR of 0.015625 and the same underlying optimizer recipe within its tokenizer and topology. A positive gain is a reduction in full-validation loss relative to correction-off AdamW. The full teacher is the earlier zero-floor projection with an upper bound of $8^{1/4}$. Units are nats per validation token at 20 TPP.

The sign-gain intervals in this table and the control intervals below are simultaneous 95% intervals across all 16 predeclared primary contrasts. The retention intervals are individual paired 95% Fieller intervals. The numerator and denominator use the same seeds and correction-off baseline. A gain of 0.01005 nats/token corresponds to approximately 1% lower perplexity. [Per-seed losses](data/paired-seeds.csv) · [Paired gains, wins and both interval families](data/paired-effects.csv) · [Retention estimates](data/retention.csv)

| Vocabulary and mixing | Disagreement multiplier | Peak LR | Sign gain over off [95% interval] | Full teacher gain over off | Gain retained [Fieller 95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | 0 | 0.015625 | +0.02200 [+0.01549, +0.02851] | +0.02925 | 75.2% [62.0, 89.6] |
| 8,192 ring | 0 | 0.015625 | +0.04238 [+0.03623, +0.04853] | +0.05506 | 77.0% [72.1, 81.9] |
| 32,000 complete | 0 | 0.015625 | +0.02390 [+0.01762, +0.03018] | +0.02628 | 91.0% [75.7, 110.1] |
| 32,000 ring | 0 | 0.015625 | +0.01757 [+0.01377, +0.02137] | +0.02627 | 66.9% [60.6, 73.4] |

### What did knowing the coordinate signs contribute?

The norm control takes the same proposed sign update on its own trajectory, then gives every coordinate of a worker and layer the same multiplier to reproduce the proposed update norm. The capped projection uses the full teacher direction with multipliers in $[0,1]$. The last column also allows amplification up to $8^{1/4}$. Signs of the comparisons are indicated in the column headings.

| Vocabulary and mixing | Sign advantage over norm matching | Capped projection advantage over sign | Full zero-floor projection advantage over sign |
| --- | ---: | ---: | ---: |
| 8,192 complete | +0.03082 [+0.02370, +0.03793] | +0.00087 [-0.00838, +0.01011] | +0.00725 [-0.00001, +0.01452] |
| 8,192 ring | +0.04801 [+0.04283, +0.05319] | +0.00276 [-0.00260, +0.00812] | +0.01268 [+0.00820, +0.01717] |
| 32,000 complete | +0.02460 [+0.02004, +0.02916] | +0.00179 [-0.00236, +0.00593] | +0.00238 [-0.00538, +0.01013] |
| 32,000 ring | +0.02046 [+0.01637, +0.02456] | +0.00264 [-0.00243, +0.00770] | +0.00870 [+0.00531, +0.01209] |

The sign rule improved on norm matching by 0.02046–0.04801 nats/token. All four simultaneous intervals exclude zero. At the same $[0,1]$ bounds, allowing a continuous projection improved the point estimates by only 0.00087–0.00276 nats/token, and all four intervals include zero. These data allow small differences in either direction.

Allowing amplification in the full projection gave a further gain over the sign rule of 0.01268 on the 8,192 ring and 0.00870 on the 32,000 ring. Both survive adjustment for all 16 comparisons. Under complete mixing, the simultaneous intervals for the full teacher’s advantage include zero. The two magnitude-aware arms use the same projection, so their direct comparison isolates the upper bound. Raising it from 1 to $8^{1/4}$ improved mean loss by 0.00639, 0.00992, 0.00059 and 0.00606 in table order. Individual 95% intervals exclude zero on both rings and on 8,192 complete. [Direct paired contrasts](data/paired-effects.csv)

### How much disagreement should be suppressed?

These are gains over correction-off AdamW at fixed LR across the full prespecified confirmation curve. The identity endpoint shares its outcome with correction-off. The selections in the first table use only tuning seeds 42–44. [Curve data and individual intervals](data/fixed-curve.csv)

| Disagreement multiplier | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| 0 | +0.02200 | +0.04238 | +0.02390 | +0.01757 |
| 0.25 | +0.02255 | +0.03805 | +0.02186 | +0.01576 |
| 0.5 | +0.01707 | +0.02935 | +0.01632 | +0.01200 |
| 0.75 | +0.00772 | +0.01662 | +0.01046 | +0.00670 |
| 1 | +0.00000 | +0.00000 | +0.00000 | +0.00000 |

![Held-out loss gains as the disagreement multiplier varies, with paired 95% intervals](figures/fixed-curve.svg)

In three setups the held-out mean loss fell at every step from $a^-=1$ to 0. On 8,192 complete, $a^-=0.25$ had the lowest mean by 0.00055 nats/token over zero (paired 95% interval −0.00350 to +0.00459). Tuning selected zero before these measurements. The evidence on that setup supports strong suppression and leaves room for a small nonzero multiplier.

### Replay of the identity endpoint

The full-model runs use nondeterministic BF16 execution. As a sensitivity check added after inspecting the first five replay pairs, we used the independently run teacher-enabled identity as the baseline for both gains in the fixed-LR retention ratio. This uses all the same confirmation seeds and the same frozen sign rule. Intervals here are individual paired 95% intervals. [Replay data](data/identity-replay.csv) · [Calculation](checks/identity_replay.py)

| Vocabulary and mixing | Replay loss minus ordinary AdamW | Sign gain over replay | Gain retained using replay [Fieller 95%] |
| --- | ---: | ---: | ---: |
| 8,192 complete | +0.00120 [-0.00451, +0.00691] | +0.02320 [+0.01876, +0.02764] | 76.2% [63.8, 89.8] |
| 8,192 ring | +0.00043 [-0.00324, +0.00410] | +0.04281 [+0.03912, +0.04649] | 77.1% [72.1, 82.1] |
| 32,000 complete | +0.00108 [-0.00270, +0.00487] | +0.02499 [+0.02101, +0.02896] | 91.3% [76.6, 109.7] |
| 32,000 ring | -0.00005 [-0.00318, +0.00309] | +0.01753 [+0.01542, +0.01963] | 66.8% [60.9, 73.1] |

All 80 identity replays recorded zero removed update magnitude. Across paired seeds, the four mean differences between the replay and ordinary AdamW ranged from −0.00005 to +0.00120 nats/token, with intervals spanning zero. Individual pairs differed by as much as 0.02203. Using the replay in both parts of the ratio moved each retention estimate by less than one percentage point.

## Independent learning-rate tuning

Each cell crossed the five disagreement multipliers with peak LRs 0.0078125, 0.015625 and 0.03125. The capped projection and correction-off baseline had their own LR choices. The norm-matched control used the selected sign LR and disagreement multiplier. The full zero-floor teacher uses its own earlier tuned recipe, which could also change its upper cap. All intervals below are individual paired 95% intervals, conditional on the frozen recipes. [Frozen choices and their three-seed means](data/selected-recipes.json)

| Vocabulary and mixing | Disagreement multiplier | Peak LR | Sign gain over off [95% interval] | Full teacher gain over off | Gain retained [Fieller 95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | 0 | 0.015625 | +0.02200 [+0.01805, +0.02595] | +0.03305 | 66.6% [54.7, 79.9] |
| 8,192 ring | 0 | 0.015625 | +0.04238 [+0.03846, +0.04629] | +0.05347 | 79.3% [74.4, 84.0] |
| 32,000 complete | 0 | 0.015625 | +0.02390 [+0.02010, +0.02771] | +0.02726 | 87.7% [75.5, 101.9] |
| 32,000 ring | 0 | 0.03125 | +0.01304 [+0.00976, +0.01632] | +0.01649 | 79.1% [60.4, 100.1] |

| Vocabulary and mixing | Sign advantage over norm matching | Capped projection advantage over sign | Full zero-floor projection advantage over sign |
| --- | ---: | ---: | ---: |
| 8,192 complete | +0.03082 [+0.02650, +0.03513] | +0.00087 [-0.00474, +0.00647] | +0.01105 [+0.00606, +0.01604] |
| 8,192 ring | +0.04801 [+0.04471, +0.05130] | +0.00276 [-0.00065, +0.00617] | +0.01109 [+0.00849, +0.01370] |
| 32,000 complete | +0.02460 [+0.02184, +0.02736] | -0.00053 [-0.00376, +0.00270] | +0.00335 [-0.00046, +0.00717] |
| 32,000 ring | +0.01573 [+0.01120, +0.02025] | +0.00316 [+0.00098, +0.00535] | +0.00345 [-0.00002, +0.00691] |

After independent tuning, the sign rule retained 66.6–87.7% of the earlier tuned zero-floor projection’s gain. The 32,000 ring selected a peak LR of 0.03125 for both the sign rule and correction-off. The sign loss improved from 3.90270 to 3.89744, while the stronger baseline reduced the absolute sign advantage from 0.01757 to 0.01304. The other three sign recipes stayed at their original LR. The change in their retention percentages comes from the independently selected full teacher recipe. All four tuned sign advantages over correction-off have individual 95% intervals above zero.

Mean full-validation losses after independent tuning follow. [Absolute losses at both sets of recipes](data/validation-losses.csv)

| Arm | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| Correction-off AdamW | 3.96688 | 3.99760 | 3.89910 | 3.91048 |
| Norm-matched shrinkage | 3.97569 | 4.00323 | 3.89979 | 3.91317 |
| Sign-only teacher | 3.94487 | 3.95522 | 3.87519 | 3.89744 |
| Full projection capped at 1 | 3.94401 | 3.95246 | 3.87572 | 3.89428 |
| Earlier full zero-floor projection | 3.93382 | 3.94413 | 3.87184 | 3.89400 |

## How much of the update changed?

The following fractions pool the fixed-recipe confirmation seeds over active steps with positive LR. Disagreement means that a nonzero local direction lacks the teacher’s nonzero sign. Magnitude removed is the sum of absolute reductions divided by the original sum of absolute local directions. Both totals exclude weight decay. The sign and norm-matched runs follow separate trajectories. [Raw totals and fractions by layer, LR phase, recipe and multiplier](data/sign-diagnostics.csv)

| Cell | Selected multiplier | Disagree, sign | Magnitude removed, sign | Disagree, norm control | Magnitude removed, norm control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | 0 | 36.92% | 30.38% | 37.27% | 13.96% |
| 8,192 ring | 0 | 38.14% | 31.61% | 38.55% | 14.90% |
| 32,000 complete | 0 | 34.91% | 27.01% | 35.89% | 11.41% |
| 32,000 ring | 0 | 36.45% | 30.32% | 37.55% | 13.35% |

At $a^-=0$, 34.91–38.14% of nonzero worker directions were suppressed, removing 27.01–31.61% of the original absolute update magnitude. The suppressed coordinates had smaller average absolute directions than the full set in every cell. Matching the proposed $L_2$ norm by uniform layer scaling removed 11.41–14.90% of absolute update magnitude on the control trajectories. The largest sign advantage over that control coincided with the highest disagreement rate, on the 8,192 ring.

## Runs and checks

The 216 tuning runs selected the recipes. Confirmation covered 944 distinct seed–recipe runs, comprising 640 new runs and 304 audited archive matches. All 856 new runs completed their full budget on the first attempt. Every scheduled seed contributed to its assigned contrast. One archived trial had completed on a second attempt, and the historical allocation ledger includes one timeout. All new training and verification allocations completed successfully.

All runs used the original C4 caches, eight packed workers on one GH200 and SLURM account `naiss2026-4-1026-gpu`. Each run processed 105,250,816 unique training tokens and 205,067,297 full-validation tokens at vocabulary 8,192, and 196,673,536 training tokens and 197,411,295 validation tokens at vocabulary 32,000. For confirmation, seeds 53–68 were used in every cell, with 69–84 added on the 8,192 ring. These seeds were held out of the sign study’s tuning and had been used for confirmation in the earlier oracle studies. [Protocol](plan.md) · [Inputs and stage manifests](data/inputs.json) · [Trial ledger](data/trial-ledger.csv) · [Allocation accounting](data/slurm-jobs.csv)

On the GH200, 85 targeted optimizer and oracle tests passed, including captured updates, exact identity on identical gradients and checkpoint continuation. Across four shards of the non-CUDA regression suite, 1,528 tests passed and three were skipped. [Regression counts and log hashes](checks/regression.json)

A separate calculation using raw full-validation endpoints reproduced the sign recipe choices, 56 paired contrasts, 16 simultaneous intervals and eight retention estimates. Across 24 seeded numerical scenarios, all 5,784 test decisions agreed with direct inversion of paired Student tests for the Fieller confidence set. [Raw-endpoint check](checks/raw_endpoints.py) · [Fieller verification manifest](checks/fieller-final/manifest.json) · [Artifact checksums](data/sha256.json)
