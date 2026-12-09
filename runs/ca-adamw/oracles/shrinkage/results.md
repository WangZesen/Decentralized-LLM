# How much does shrinking worker updates improve CA-AdamW?

**Shrinking individual worker updates improved pretraining when a common-weight teacher chose which coordinates to shrink.** At the original CA recipe, a zero floor improved on floor 1 by **0.01501 nats/token** on the 8,192-vocabulary ring, equivalent to **1.49% lower perplexity**. It won all 32 seeds, with a simultaneous 95% interval of **[0.00971, 0.02031]**. It also improved loss on both 32,000-vocabulary setups. For the worker-denominator oracle, all 16 fixed-recipe intervals included zero. The choice of scaling signal matters even with the same upper and lower bounds.

The reciprocal floor was the more consistent choice after independent tuning. For the teacher it improved on floor 1 in all four setups, by 0.00551–0.01033 nats/token. Allowing exact suppression added a further 0.00456 on the 8,192 ring, while the reciprocal floor had a 0.00257 advantage on the 32,000 ring. These direct tuned comparisons have individual 95% intervals. The measured headroom belongs to an oracle with access to gradients at the mean weights. Recovering it from decentralized observations is an open estimator-design question.

## Holding the recipe fixed

Each value is the mean paired reduction in full C4 validation loss, in nats/token, after 20 tokens per parameter. Positive values favor the lower floor. The first two gain columns in each fixed-recipe table use simultaneous 95% intervals across all 32 primary comparisons. The direct zero-versus-reciprocal column uses individual 95% intervals. A gain of 0.01005 nats/token is about 1% lower perplexity. [Per-seed losses](data/paired-seeds.csv) · [Gains, wins, perplexity changes and both interval families](data/paired-effects.csv)

### Original CA recipe

Both methods used correction strength 0.5, peak LR 0.015625 and maximum multiplier $A=1.682$. The reciprocal floor was 0.595.

| Method and cell | Gain from 1/A | Gain from 0 | Extra gain from 0 versus 1/A |
| --- | ---: | ---: | ---: |
| Teacher projection, 8,192 complete | +0.00569 [-0.00477, +0.01615] | +0.00229 [-0.00757, +0.01214] | -0.00341 [-0.00977, +0.00295] |
| Teacher projection, 8,192 ring | +0.00732 [+0.00310, +0.01154] | +0.01501 [+0.00971, +0.02031] | +0.00770 [+0.00427, +0.01112] |
| Teacher projection, 32,000 complete | +0.00883 [+0.00101, +0.01665] | +0.00809 [+0.00234, +0.01383] | -0.00075 [-0.00514, +0.00365] |
| Teacher projection, 32,000 ring | +0.00356 [-0.00131, +0.00844] | +0.00800 [+0.00346, +0.01255] | +0.00444 [+0.00147, +0.00741] |
| Worker denominator, 8,192 complete | -0.00468 [-0.01393, +0.00458] | -0.00096 [-0.00831, +0.00640] | +0.00372 [-0.00128, +0.00873] |
| Worker denominator, 8,192 ring | -0.00100 [-0.00693, +0.00494] | -0.00004 [-0.00549, +0.00540] | +0.00096 [-0.00218, +0.00409] |
| Worker denominator, 32,000 complete | +0.00306 [-0.00717, +0.01328] | +0.00060 [-0.00682, +0.00802] | -0.00246 [-0.00800, +0.00309] |
| Worker denominator, 32,000 ring | +0.00257 [-0.00254, +0.00768] | +0.00213 [-0.00299, +0.00725] | -0.00044 [-0.00359, +0.00271] |

![Gains at the original CA recipe with simultaneous 95% intervals](figures/original-effects.svg)

### Previously tuned teacher-projection recipe

The correction strength was 1, so $A=2.828$ and the reciprocal floor was 0.354. The peak LR was 0.0078125 for 32,000 complete and 0.015625 elsewhere. The worker-denominator rule also used these settings. Each row isolates the effect of changing the floor.

| Method and cell | Gain from 1/A | Gain from 0 | Extra gain from 0 versus 1/A |
| --- | ---: | ---: | ---: |
| Teacher projection, 8,192 complete | +0.00551 [-0.00406, +0.01508] | +0.00187 [-0.00726, +0.01100] | -0.00364 [-0.00916, +0.00189] |
| Teacher projection, 8,192 ring | +0.00983 [+0.00424, +0.01543] | +0.01227 [+0.00738, +0.01717] | +0.00244 [-0.00061, +0.00549] |
| Teacher projection, 32,000 complete | +0.00835 [+0.00321, +0.01349] | +0.00686 [+0.00137, +0.01234] | -0.00149 [-0.00457, +0.00159] |
| Teacher projection, 32,000 ring | +0.01033 [+0.00628, +0.01438] | +0.00785 [+0.00496, +0.01074] | -0.00248 [-0.00492, -0.00004] |
| Worker denominator, 8,192 complete | +0.00172 [-0.01187, +0.01530] | +0.00423 [-0.00343, +0.01189] | +0.00251 [-0.00306, +0.00808] |
| Worker denominator, 8,192 ring | -0.00085 [-0.00711, +0.00540] | -0.00296 [-0.00965, +0.00373] | -0.00211 [-0.00669, +0.00248] |
| Worker denominator, 32,000 complete | +0.00077 [-0.00446, +0.00600] | +0.00126 [-0.00332, +0.00584] | +0.00049 [-0.00274, +0.00373] |
| Worker denominator, 32,000 ring | +0.00051 [-0.00345, +0.00446] | +0.00053 [-0.00350, +0.00457] | +0.00003 [-0.00276, +0.00281] |

![Gains at the wider fixed recipe with simultaneous 95% intervals](figures/wide-effects.svg)

Across both fixed recipes, 11 of 16 teacher gains had simultaneous lower bounds above zero. The 8,192 complete setup accounted for four of the five inconclusive contrasts. At the original recipe, exact suppression gave an extra 0.00770 nats/token over reciprocal on the 8,192 ring and 0.00444 on the 32,000 ring. At the wider recipe the 32,000 ring favored reciprocal by 0.00248. Opening the lower end all the way to zero therefore had different effects even on the same topology. For the worker denominator, fixed-recipe point estimates ranged from −0.00468 to +0.00423. Some upper limits still permit a gain around 0.01, especially on complete mixing.

## After independent tuning

For each method, floor, vocabulary and topology, seed 42 screened nine combinations of peak LR and correction strength. The three lowest-loss settings advanced to seeds 43 and 44. The best three-seed mean selected the recipe for confirmation. Each comparison here allows the selected LR and upper cap to change with the floor. Intervals in this section are individual paired 95% intervals. [Frozen learning rates and strengths](data/selected-recipes.json)

| Method and cell | Gain from 1/A | Gain from 0 | Extra gain from 0 versus 1/A |
| --- | ---: | ---: | ---: |
| Teacher projection, 8,192 complete | +0.00551 [+0.00022, +0.01080] | +0.00187 [-0.00318, +0.00692] | -0.00364 [-0.00916, +0.00189] |
| Teacher projection, 8,192 ring | +0.00983 [+0.00654, +0.01312] | +0.01439 [+0.01152, +0.01726] | +0.00456 [+0.00223, +0.00689] |
| Teacher projection, 32,000 complete | +0.00835 [+0.00550, +0.01120] | +0.01140 [+0.00819, +0.01460] | +0.00305 [-0.00164, +0.00774] |
| Teacher projection, 32,000 ring | +0.01033 [+0.00809, +0.01257] | +0.00776 [+0.00629, +0.00923] | -0.00257 [-0.00501, -0.00013] |
| Worker denominator, 8,192 complete | -0.00468 [-0.00980, +0.00044] | -0.01090 [-0.01511, -0.00670] | -0.00622 [-0.01104, -0.00140] |
| Worker denominator, 8,192 ring | -0.00508 [-0.00820, -0.00197] | -0.00719 [-0.01142, -0.00296] | -0.00211 [-0.00669, +0.00248] |
| Worker denominator, 32,000 complete | +0.00278 [-0.00296, +0.00852] | +0.00060 [-0.00351, +0.00470] | -0.00218 [-0.00941, +0.00506] |
| Worker denominator, 32,000 ring | +0.00092 [-0.00327, +0.00512] | -0.00219 [-0.00834, +0.00397] | -0.00311 [-0.00826, +0.00204] |

![Gain after independent tuning with individual 95% intervals](figures/tuned-effects.svg)

The teacher chose the same LR and strength for floor 1 and the reciprocal floor in every cell. Those four contrasts therefore isolate the floor even after tuning. For floor zero it chose lower strengths on the rings (0.25 at 8,192 and 0.5 at 32,000) and doubled the LR relative to the reciprocal recipe on 32,000 complete. Its gain over the tuned floor-1 teacher reached 0.01439 on the 8,192 ring and 0.01140 on 32,000 complete. In the worker-denominator runs, the tuned zero floor increased loss by 0.01090 on 8,192 complete and 0.00719 on the 8,192 ring. The 32,000 worker intervals included zero.

Mean full-validation losses after independent tuning are below. [Losses for all three recipe comparisons](data/validation-losses.csv)

| Method and floor | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| Teacher projection, 1 | 3.93570 | 3.95852 | 3.88324 | 3.90176 |
| Teacher projection, 1/A | 3.93019 | 3.94869 | 3.87489 | 3.89143 |
| Teacher projection, 0 | 3.93382 | 3.94413 | 3.87184 | 3.89400 |
| Worker denominator, 1 | 3.94785 | 3.98018 | 3.89039 | 3.91126 |
| Worker denominator, 1/A | 3.95253 | 3.98526 | 3.88761 | 3.91033 |
| Worker denominator, 0 | 3.95875 | 3.98737 | 3.88979 | 3.91344 |

### Comparison with the earlier baselines

These supplementary comparisons pair each tuned shrink-enabled teacher with the published, independently tuned estimated CA and synchronous AdamW runs at the same seed. Positive gains favor the teacher. Both baselines and their trial identities come from the earlier oracle study. [Baseline contrasts](data/baseline-context.csv) · [Earlier seed-level endpoints](../data/paired-seeds.csv)

| Cell | Gain over estimated CA, 1/A | Gain over estimated CA, 0 | Gain over synchronous AdamW, 1/A | Gain over synchronous AdamW, 0 |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete | +0.03105 [+0.02544, +0.03666] | +0.02741 [+0.02306, +0.03177] | -0.00120 [-0.00712, +0.00473] | -0.00483 [-0.00885, -0.00081] |
| 8,192 ring | +0.03568 [+0.03160, +0.03976] | +0.04024 [+0.03674, +0.04374] | -0.01810 [-0.02128, -0.01492] | -0.01354 [-0.01712, -0.00996] |
| 32,000 complete | +0.01834 [+0.01353, +0.02316] | +0.02139 [+0.01674, +0.02604] | -0.00882 [-0.01349, -0.00415] | -0.00577 [-0.00996, -0.00158] |
| 32,000 ring | +0.02147 [+0.01914, +0.02379] | +0.01889 [+0.01562, +0.02217] | -0.02536 [-0.02980, -0.02091] | -0.02793 [-0.03299, -0.02287] |

On the 8,192 ring the tuned zero-floor teacher gained 0.04024 nats/token over estimated CA, or 3.94% lower perplexity. Of that gain, 0.01439 came from opening the floor and retuning the projection. Its loss still exceeded that of synchronous AdamW by 0.01354. On 8,192 complete, the reciprocal-floor teacher came within 0.00120 of the synchronous mean and the interval spanned zero. For 32,000, the smaller point-estimated gaps to synchronous AdamW were 0.00577 on complete and 0.02536 on ring.

## What the multipliers did

On eligible nonzero worker directions, “shrunk” means that the applied magnitude was smaller than the original AdamW magnitude. “Suppressed” means that it became exactly zero. The magnitude removed is the sum of absolute reductions divided by the original total absolute magnitude. For the teacher, the last column compares its squared mean-update error with the smallest error achievable using floor 1 on the **same** directions, target and upper cap. The counts below pool all confirmation seeds at the original recipe.

| Cell and method | Directions shrunk, 1/A / 0 | Directions suppressed, 0 | Magnitude removed, 1/A / 0 | Teacher error removed, 1/A / 0 |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete, Teacher projection | 46.32% / 53.88% | 36.68% | 16.15% / 42.04% | 23.02% / 43.05% |
| 8,192 ring, Teacher projection | 46.82% / 53.39% | 37.53% | 16.74% / 42.27% | 22.14% / 44.64% |
| 32,000 complete, Teacher projection | 48.60% / 53.53% | 33.29% | 14.86% / 38.42% | 16.75% / 32.73% |
| 32,000 ring, Teacher projection | 48.72% / 53.44% | 35.06% | 16.17% / 41.82% | 17.11% / 35.89% |
| 8,192 complete, Worker denominator | 0.49% / 0.49% | 0.00% | 0.06% / 0.13% | — |
| 8,192 ring, Worker denominator | 0.39% / 0.39% | 0.00% | 0.05% / 0.13% | — |
| 32,000 complete, Worker denominator | 13.11% / 13.13% | 0.00% | 1.35% / 2.02% | — |
| 32,000 ring, Worker denominator | 13.02% / 13.06% | 0.00% | 1.60% / 2.59% | — |

![Share of local update magnitude removed at the original recipe](figures/removed-magnitude.svg)

With floor zero, the teacher set 33–38% of eligible nonzero worker directions to exactly zero and removed 38–42% of local update magnitude at the original recipe. The worker-denominator rule removed only 0.13% of magnitude at 8,192 and 2.02–2.59% at 32,000. Every previously nonzero worker direction retained a nonzero magnitude. Its positive denominator ratio can shrink an update only when that worker’s local denominator is below the denominator of the mean gradient.

The teacher’s zero floor removed 33–45% of the best floor-1 squared error at the original recipe and 42–75% at the wider recipe. Smaller one-step errors can accompany different final-loss outcomes. For example, on 8,192 complete at the wider recipe, the zero floor removed 72.67% of one-step error versus 52.19% with reciprocal, yet the reciprocal trajectory had the lower mean validation loss. The direct loss interval included zero. Each error fraction is computed relative to floor 1 on that floor’s own trajectory.

The reference teacher evaluates the workers’ current training minibatches at their mean weights and maintains Adam moments of the mean clipped gradient. The worker-denominator oracle instead observes gradients at the separate workers' weights. Estimated CA maps its communication statistic into $[1,A]$ by construction. The pooled denominator ratio also has a mathematical lower bound of 1 because the squared mean gradient is at most the mean squared gradient. The earlier unrestricted worker oracle could already shrink, but also removed the upper cap. These experiments retain the same upper cap within each fixed-recipe pair. [Projection and denominator formulas](plan.md) · [Counts, magnitudes and squared errors by layer and LR phase](data/shrinkage-diagnostics.csv)

## Runs and verification

All **1,432 distinct recipe–seed runs** reached full validation. Of these, 1,072 ran on the new implementation and 360 exact-match floor-1 controls came from the earlier campaign. The seed-42 screen contained 216 runs. The finalist comparison contained 216 evaluations, including 72 shared with the screen. Confirmation contained 1,072 distinct runs (832 new and 240 archived) and yielded every planned pair. All related GPU work used SLURM account `naiss2026-4-1026-gpu`. Two interrupted 32,000 complete runs finished on a second attempt. A duplicate retry array was cancelled while waiting on the same trial locks. No numerical divergences occurred.

Both tokenizers used eight packed workers on one GH200 and the 10M preset on C4. The 8,192-vocabulary model trained for 1,606 updates (105,250,816 tokens) and its full validation covered 205,067,297 tokens. The 32,000-vocabulary model trained for 3,001 updates (196,673,536 tokens) and its validation covered 197,411,295 tokens. Each pair shares initialization and training data order. Seeds 53–68 were used in every cell, with 69–84 added for the 8,192 ring. These seeds were held out of floor tuning and had been used for confirmation in the earlier oracle study. [Protocol](plan.md) · [Input and manifest hashes](data/inputs.json) · [Trial ledger](data/trial-ledger.csv) · [SLURM accounting](data/slurm-jobs.csv)

New training used source `2429d5d` and archived controls used `6b8e38f`. On identical synthetic gradient streams, both versions produced bitwise-identical floor-1 parameters and optimizer states across the two methods, two topologies and both fixed strengths. The independent four-worker check verified 576 signed-box projection cases by enumerating all 81 faces. The repository CPU suite passed 1,521 tests, and 90 targeted GH200 tests passed on the final implementation. An independent calculation from the full-validation endpoints reproduced all 32 primary paired gains and both sets of intervals. [Floor-1 fingerprints](checks/floor-one-fingerprints.json) · [Numerical verification manifest](checks/projection/manifest.json) · [Independent paired calculation](checks/paired_endpoints.py) · [Artifact checksums](data/sha256.json)
