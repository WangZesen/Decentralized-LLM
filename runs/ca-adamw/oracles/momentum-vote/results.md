# Can low-precision momentum recover a useful vote?

**Pooling full-precision first moments improved validation loss over ordinary decentralized AdamW in all six comparisons.** With all eight workers, the vote agreed with the common teacher on 91.6–96.9% of coordinates and recovered 74.5–96.0% of the teacher gate’s loss gain. The sign-count vote agreed on 74.7–78.9% and made training worse than ordinary AdamW on both 32,000-vocabulary setups. A neighbor-only momentum vote also helped, with a smaller gain on both rings.

**The precision needed for a message differed from the precision needed for a running estimate.** Four-bit messages retained 69–99% of the global FP32 gain by point estimate. Four-bit recurrent estimates increased loss on every all-eight-worker setup. Eight-bit recurrence improved over ordinary AdamW in all six comparisons after adjustment. No compressed arm established 90% retention under the prespecified family-wide test.

## Separate optimizer tuning at vocabulary 8,192

On held-out C4 seeds at 20 TPP, all-worker FP32 momentum reached **3.94481** on complete and **3.95922** on ring. Independently tuned ordinary AWC AdamW reached **3.96448** and **3.99173**, respectively. Restricting the FP32 vote to the current ring neighbor gave **3.98004**. Eight-worker synchronous AdamW reached **3.92899** and **3.93059** on the same confirmation seeds.

| Method | Complete, all eight | Ring, all eight | Ring, neighbors |
| --- | ---: | ---: | ---: |
| Synchronous AdamW | 3.92899 | 3.93059 | 3.93059 |
| Tuned AWC AdamW | 3.96448 | 3.99173 | 3.99173 |
| FP32 vote | 3.94481 | 3.95922 | 3.98004 |
| 4-bit message | 3.95229 | 3.96453 | 3.97731 |
| 8-bit recurrence | 3.94753 | 3.96723 | 3.98332 |

Each voting estimator was tuned separately on seeds 42–44. The table reports 16 complete and 32 ring confirmation seeds. All-worker FP32 beat tuned AWC by 0.01967 [0.01374, 0.02560] on complete and 0.03251 [0.02650, 0.03853] on ring. The incremental benefits of retuning FP32 had individual paired intervals spanning zero. Four-bit messages and eight-bit recurrence also beat tuned AWC on both all-worker setups after adjustment. [All 27 recipes, screening comparisons and paired tests](tuning-8192/results.md)

## Absolute loss at the inherited momentum settings

Mean final C4 validation loss in nats/token at 20 TPP. **Lower is better.** Within each column, every method uses the same seeds. The complete setups and the 32,000 ring use seeds 53–68. The 8,192 ring uses seeds 53–84. A synchronous run supplies the reference for either topology on the same seed. The two 8,192 synchronous means differ because the ring includes 16 additional seeds.

| Method | 8,192 complete (16) | 8,192 ring (32) | 32,000 complete (16) | 32,000 ring (16) |
|---|---:|---:|---:|---:|
| Synchronous AdamW, eight workers, local clipping | 3.92899 | 3.93059 | 3.86607 | 3.86607 |
| Independently tuned AWC AdamW | 3.96448 | 3.99173 | 3.89202 | 3.91838 |
| AWC AdamW, correction off at the CA recipe | 3.96688 | 3.99760 | 3.89910 | 3.92027 |
| FP32 momentum, all eight workers | 3.94574 | 3.96502 | 3.88123 | 3.90718 |
| 4-bit momentum message, all eight workers | 3.95229 | 3.96899 | 3.88177 | 3.90728 |
| 8-bit momentum message, all eight workers | 3.94836 | 3.96347 | 3.88096 | 3.90737 |
| 8-bit recurrent momentum, all eight workers | 3.94753 | 3.96723 | 3.88223 | 3.90671 |
| FP32 momentum, current ring neighbor | — | 3.98425 | — | 3.91561 |
| 4-bit momentum message, current ring neighbor | — | 3.98763 | — | 3.91702 |
| 8-bit momentum message, current ring neighbor | — | 3.98584 | — | 3.91486 |
| 8-bit recurrent momentum, current ring neighbor | — | 3.98332 | — | 3.91485 |

The independently tuned AWC row uses the ordinary AdamW recipe selected for each topology. The correction-off row uses the oracle’s optimizer settings with the gate disabled. All momentum rows in the preceding four-setup table use the frozen learning rate 0.015625. A ring-wide vote consults all eight workers at each step. A neighbor vote consults the current mixing partner.

Across the four setups, the all-worker FP32 vote improved on independently tuned AWC by **0.01079–0.02670 nats/token**. Synchronous AdamW with local clipping still had **0.01516–0.04111** lower loss. The neighbor-only FP32 vote had smaller mean gains over tuned AWC, and both individual paired 95% intervals included zero.

| FP32 vote | Gain over tuned AWC [95% CI] | Remaining gap to synchronous local-clip AdamW [95% CI] |
|---|---:|---:|
| 8,192 complete, all eight | 0.01874 [0.01503, 0.02244] | 0.01675 [0.01099, 0.02252] |
| 8,192 ring, all eight | 0.02670 [0.01707, 0.03634] | 0.03443 [0.03064, 0.03823] |
| 8,192 ring, neighbors | 0.00748 [-0.00167, 0.01664] | 0.05365 [0.04913, 0.05818] |
| 32,000 complete, all eight | 0.01079 [0.00737, 0.01421] | 0.01516 [0.01027, 0.02005] |
| 32,000 ring, all eight | 0.01120 [0.00777, 0.01463] | 0.04111 [0.03656, 0.04566] |
| 32,000 ring, neighbors | 0.00277 [-0.00082, 0.00636] | 0.04954 [0.04418, 0.05491] |

The gain is tuned AWC loss minus vote loss. The remaining gap is vote loss minus synchronous loss. Intervals are individual, two-sided paired Student intervals and describe this follow-up comparison. [Seed-level baseline losses](../data/paired-seeds.csv) · [Frozen baseline recipes](../data/selected-recipes.json) · [Seed-level momentum losses](data/paired-seeds.csv)

### Synchronous and AWC tuning references

The historical tuning reports also contain the following full-validation means on seeds 42–44. Those seeds were used for recipe selection and are distinct from the momentum confirmation seeds above. On the 32,000 ring, the original AWC tuning winner and the later independently retuned AWC use different weight decay and second-moment decay.

| Previously selected baseline (seeds 42–44) | 8,192 | 32,000 |
|---|---:|---:|
| Synchronous AdamW, one worker | 3.95602 | 3.86547 |
| Synchronous AdamW, eight workers, global clipping | 3.93316 | 3.86894 |
| Synchronous AdamW, eight workers, global clipping at the local-clip winner’s settings | 3.92216 | 3.86624 |
| Synchronous AdamW, eight workers, local clipping | 3.92578 | 3.86391 |
| Synchronous AdamW, eight workers, local clipping and mean moments | 3.94735 | 3.87960 |
| Tuned AWC AdamW, complete | 3.97098 | 3.89099 |
| Tuned AWC AdamW, ring | 3.99064 | 3.91147 |

## Does pooling momentum improve on sign counting?

Positive gain means lower full-validation cross-entropy than ordinary decentralized AdamW on the same seeds, in nats/token. The teacher evaluates the students’ minibatches at their mean weights. The worker-vote gates choose their signs from worker information. The positive Adam denominator makes a majority of momentum signs identical to a majority of update signs. Pooling raw first moments lets larger signals change which sign wins. A ring-wide vote uses all eight workers. A ring-neighbor vote uses the worker and its current reciprocal mixing partner.

| Vocabulary, mixing and pool | Sign-count gain | Pooled Adam-direction gain | Pooled FP32 momentum gain [95% CI] | Perfect-teacher gain |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete · all eight | +0.01122 | +0.01948 | +0.02113 [+0.01646, +0.02580] | +0.02200 |
| 8,192 ring · all eight | +0.02266 | +0.02923 | +0.03258 [+0.02890, +0.03626] | +0.04238 |
| 8,192 ring · neighbors | +0.00556 | +0.01194 | +0.01336 [+0.00998, +0.01673] | +0.04238 |
| 32,000 complete · all eight | -0.01537 | +0.01493 | +0.01787 [+0.01495, +0.02079] | +0.02390 |
| 32,000 ring · all eight | -0.00644 | +0.01044 | +0.01309 [+0.00979, +0.01638] | +0.01757 |
| 32,000 ring · neighbors | -0.00251 | +0.00281 | +0.00466 [+0.00229, +0.00702] | +0.01757 |

| Vocabulary, mixing and pool | FP32 gain over sign count [95% CI] | Adjusted p | Fraction of teacher gain retained [95% Fieller CI] |
| --- | ---: | ---: | ---: |
| 8,192 complete · all eight | +0.00991 [+0.00417, +0.01565] | 0.123 | 96.0% [79.6, 113.9] |
| 8,192 ring · all eight | +0.00992 [+0.00640, +0.01344] | 0.00016 | 76.9% [70.4, 83.6] |
| 8,192 ring · neighbors | +0.00780 [+0.00430, +0.01130] | 0.00467 | 31.5% [24.6, 38.2] |
| 32,000 complete · all eight | +0.03324 [+0.03038, +0.03609] | 1.03e-11 | 74.7% [67.9, 82.2] |
| 32,000 ring · all eight | +0.01952 [+0.01655, +0.02250] | 3.81e-08 | 74.5% [61.0, 86.7] |
| 32,000 ring · neighbors | +0.00717 [+0.00496, +0.00938] | 0.000304 | 26.5% [14.1, 37.5] |

Magnitude matters for the vote. Pooling normalized Adam directions already recovered 80–92% of the all-worker FP32 momentum gain by point estimate. Pooling first moments added another 0.00165–0.00334 nats/token in those four setups. The individual paired intervals for this extra gain excluded zero on the two rings. Against scoped sign count, FP32 momentum improved the mean in all six comparisons, and five survived Holm adjustment. The exception was 8,192 complete (adjusted $p=0.123$).

Restricting the FP32 vote to the current ring neighbor retained 41% and 36% of the all-worker momentum gain on the 8,192 and 32,000 vocabularies, respectively. Using all eight reduced loss by a further 0.01922 [0.01604, 0.02240] and 0.00843 [0.00523, 0.01163] nats/token on paired seeds. Under the local information constraint, even exact momentum agreed with the common teacher on only 67–68% of coordinates.

Absolute loss, paired comparisons with pooled Adam directions, the local-versus-global ring comparisons and the fraction of the sign-count-to-teacher gap closed are available for each setup. [Absolute losses](data/endpoints.csv) · [Paired control comparisons](data/descriptive.csv) · [Teacher-gap estimates](data/teacher-gap.csv)

## How many bits does the vote need?

Messages quantize each worker’s current FP32 first moment. The recurrent estimator starts from zero and quantizes its own running first moment after every update, including warmup. The student’s actual Adam moments stay in FP32 in both cases. Each threshold requires improvement over ordinary AdamW and the scoped sign count, evidence for a positive FP32 gain, and at least 90% retention of that gain. All superiority and retention tests share a Holm family of 156. The four-bit columns give gains in nats/token over ordinary AdamW. The eight-bit columns give the percentage of the scoped FP32 momentum gain retained.

| Vocabulary, mixing and pool | 4-bit message gain | 4-bit recurrence gain | 8-bit message retention [95% CI] | 8-bit recurrence retention [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete · all eight | +0.01459 | -0.03024 | 87.6% [71.7, 106.3] | 91.5% [74.0, 112.3] |
| 8,192 ring · all eight | +0.02861 | -0.00944 | 104.8% [95.0, 115.5] | 93.2% [84.8, 102.5] |
| 8,192 ring · neighbors | +0.00998 | +0.00239 | 88.0% [65.7, 114.4] | 106.9% [82.4, 140.3] |
| 32,000 complete · all eight | +0.01733 | -0.04776 | 101.5% [88.5, 115.1] | 94.4% [82.0, 106.9] |
| 32,000 ring · all eight | +0.01300 | -0.06698 | 98.6% [80.5, 123.9] | 103.6% [82.8, 134.2] |
| 32,000 ring · neighbors | +0.00325 | -0.03231 | 116.1% [57.5, 231.1] | 116.4% [72.2, 217.8] |

Four-bit messages improved mean loss over ordinary AdamW across all six comparisons, with five clearing the adjusted superiority test. On the 32,000 vocabulary, the global four-bit message recovered 97.0% of the FP32 gain on complete mixing and 99.3% on the ring. At the same precision, recurrent quantization increased loss by 0.04776 and 0.06698 nats/token, respectively. The two-bit recurrence was the weakest arm in every setup. On 32,000 complete it increased loss by 0.77147 nats/token.

The lowest supported precision remains unresolved at both sites in all six comparisons. The strongest 90% retention result was the eight-bit message on the 8,192 ring. It retained an estimated 104.8% with an individual 95% Fieller interval of 95.0–115.5%, but its Holm-adjusted retention $p$ was 0.205. The other retention tests had larger adjusted $p$ values. Thus the results establish useful eight-bit directions and loss gains while leaving the exact 90% threshold open.

The first figure shows the loss range around ordinary AdamW. Some coarse recurrent estimates lie below its lower edge. The second includes every estimate.

![Paired loss gains near ordinary AdamW with individual 95% intervals](figures/loss-detail-by-precision.svg)

![Full range of paired validation-loss gains across message and recurrent precision](figures/loss-by-precision.svg)

Intervals in the figure and tables are individual two-sided 95% intervals. The precision decisions use the adjusted tests. A retention percentage has a practical interpretation when the corresponding FP32 gain is positive and sufficiently separated from zero. [All 156 contrasts and adjusted p-values](data/effects.csv) · [48 Fieller confidence sets](data/retention.csv) · [All qualifying bit widths](data/thresholds.csv)

## Which direction does each estimator recover?

The first table scores each candidate against the common teacher on its own training trajectory. Weighted accuracy gives proportionally more weight to coordinates with larger teacher updates. The second table scores compressed votes against the exact scoped FP32 vote computed on that same trajectory. Each worker-coordinate counts once, giving two observations per pair and eight per global vote.

| Vocabulary, mixing and pool | Sign count vs teacher | FP32 vs teacher | Weighted sign count vs teacher | Weighted FP32 vs teacher | Tied sign count / FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete · all eight | 78.9% | 94.6% | 88.8% | 99.1% | 24.1% / 0.0% |
| 8,192 ring · all eight | 77.3% | 91.6% | 87.4% | 97.4% | 24.8% / 0.0% |
| 8,192 ring · neighbors | 61.6% | 66.7% | 67.5% | 74.7% | 49.1% / 0.0% |
| 32,000 complete · all eight | 75.2% | 96.9% | 82.3% | 99.5% | 21.0% / 0.0% |
| 32,000 ring · all eight | 74.7% | 96.3% | 81.7% | 99.4% | 21.9% / 0.0% |
| 32,000 ring · neighbors | 62.3% | 68.3% | 65.7% | 73.9% | 45.7% / 0.0% |

| Vocabulary, mixing and pool | Message at 1 / 2 / 4 / 8 bits | Recurrence at 1 / 2 / 4 / 8 bits |
| --- | ---: | ---: |
| 8,192 complete · all eight | 81.8% / 63.6% / 92.3% / 99.5% | 61.4% / 48.1% / 74.7% / 98.6% |
| 8,192 ring · all eight | 81.2% / 63.3% / 92.3% / 99.5% | 60.9% / 47.8% / 75.2% / 98.5% |
| 8,192 ring · neighbors | 77.8% / 57.1% / 90.0% / 99.4% | 62.7% / 49.7% / 76.3% / 98.4% |
| 32,000 complete · all eight | 80.8% / 61.8% / 88.2% / 96.5% | 64.7% / 51.1% / 73.0% / 94.0% |
| 32,000 ring · all eight | 79.8% / 61.7% / 87.6% / 96.5% | 60.7% / 49.6% / 69.6% / 92.0% |
| 32,000 ring · neighbors | 81.5% / 56.4% / 84.3% / 95.0% | 62.9% / 50.7% / 69.6% / 91.3% |

![Agreement of quantized messages and quantized recurrence with the same-trajectory FP32 vote](figures/accuracy-by-precision.svg)

On the 32,000 ring, an eight-bit message agreed with the global FP32 vote on 96.5% of coordinates and 99.6% when weighted by teacher-update magnitude. Eight-bit recurrence reached 92.0% and 98.5% on the same measures. At four bits, weighted agreement was 96.6% for a message and 77.2% for recurrence. Repeated quantization can therefore change signs on coordinates that carry substantial teacher-update magnitude.

The bit-width curve is nonmonotone at low precision. The one-bit message preserves a signed block magnitude. The two-bit absmax quantizer can round every worker’s contribution on a coordinate to zero. On 32,000 ring-global, 64.4% of two-bit messages produced tied votes. Two-bit recurrence tied on 67.5% and agreed with the on-trajectory FP32 vote on 49.6%. At eight bits, global message flips were still more common near cancellation (8.3% at margins above zero through 0.05) than at intermediate margins (1.6% at 0.20–0.50). Exact zero FP32 margins were about one in 85 million decisions in this setup.

For the 32,000-vocabulary ring with all-eight-worker voting, the entries below are conditional flip rates against FP32. Margin is the magnitude of the signed momentum sum divided by the sum of magnitudes. Other setups, teacher-weighted FP32 agreement, ties, surviving directions, and all phase and layer counts are in the diagnostics. [Direction diagnostics](data/geometry.csv) · [Archived global sign-count diagnostics](../sign-accuracy/data/geometry.csv)

| Vote source | Zero margin | (0, .05] | (.05, .20] | (.20, .50] | Above .50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Message, 2 bits | 18.4% | 48.9% | 44.7% | 37.1% | 35.5% |
| Message, 4 bits | 47.6% | 40.3% | 17.2% | 6.1% | 11.3% |
| Message, 8 bits | 49.7% | 8.3% | 1.9% | 1.6% | 4.9% |
| Recurrent, 2 bits | 18.0% | 50.1% | 50.3% | 50.8% | 50.3% |
| Recurrent, 4 bits | 48.0% | 48.4% | 42.4% | 31.9% | 23.2% |
| Recurrent, 8 bits | 50.1% | 27.2% | 8.0% | 3.9% | 8.4% |

## Representation and verification

One FP32 scale serves each block of at most 256 real values, adding 0.125 bits per coordinate in a full block. One bit encodes a scaled sign. Its per-worker block scale still gives workers different weights in the vote. Two bits encode three levels. Four and eight bits use symmetric signed levels. The recurrent estimator actually stores packed bytes and scales. The message sizes below give the equivalent encoded payload per sending worker. Each global vote was emulated on one device. The study measures optimization quality with this packed implementation.

| Vocabulary | Blocks per worker | Padded coordinates | Scale bytes per worker | Bits/coordinate at 1 / 2 / 4 / 8 bits |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 20,561 | 1088 | 82,244 | 1.125 / 2.125 / 4.126 / 8.127 |
| 32,000 | 38,417 | 1088 | 153,668 | 1.125 / 2.125 / 4.125 / 8.126 |

The 10M-preset C4 runs used 20 TPP, eight workers, both tokenizers and seed-matched complete and alternating-ring mixing. Full validation scored 205,067,297 tokens for vocabulary 8,192 and 197,411,295 for vocabulary 32,000. The comparisons use 16 seeds per setup, with 32 on the 8,192 ring. All 1,328 new treatments completed on their first attempt, with zero divergences. The 240 archived ordinary, sign-count and perfect-teacher endpoints passed source and validation checks. All 664 new training allocations completed under `naiss2026-4-1026-gpu`. Training source was pinned at `33a4c4f`. The voting gains and precision estimates apply to the tested model, mixing groups, block quantizers and frozen optimizer recipes.

The final CPU/GH200 oracle suite passed all 129 tests, including eager–Triton numerical agreement, checkpoint continuation and captured training with teacher batches. The full CPU regression suite passed 1,541 tests with three skips. The independent analysis recomputed the 1,568 raw trial outcomes, all 156 paired effects and Holm tests, 48 Fieller comparisons and 12 precision decisions. [Frozen protocol](plan.md) · [Per-worker payload](data/payload.csv) · [Paired seed outcomes](data/paired-seeds.csv) · [Trial hashes](data/trial-ledger.csv) · [Allocation receipts](data/slurm-jobs.csv) · [Input identities](data/inputs.json) · [Regression checks](checks/regression.json) · [Independent check](checks/endpoint-audit/stdout.txt) · [Audit manifest](checks/endpoint-audit/manifest.json)
