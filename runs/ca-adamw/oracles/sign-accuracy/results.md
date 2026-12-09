# How much teacher-sign accuracy does decentralized AdamW need?

**Workers gained from choosing a direction that agreed with the teacher. Making them agree with each other at chance accuracy increased validation loss in all four setups.** At 50% teacher accuracy, sharing the sign eliminated cancellation but cost another 0.00594–0.01485 nats/token relative to independent signs. With coordination held fixed, choosing the exact teacher sign recovered 0.05016–0.10943 nats/token relative to the shared chance sign. All eight differences remained distinguishable from zero after adjustment for the primary comparisons.

The random-flip sweep gives a working accuracy range. At 75% correctness the shared gate showed a positive gain in three setups under the simultaneous criterion. At 87.5% it showed a positive gain everywhere and retained an estimated 74–83% of the exact-sign benefit. A worker majority vote illustrates why the location of sign errors also matters. It recovered about half the benefit on the 8,192 vocabulary, but made loss worse on the 32,000 vocabulary despite approximately 75% accuracy.

## Coordination and reference direction

At 50% accuracy, shared and independent draws both keep half the nonzero local directions in expectation on nonzero teacher coordinates. Sharing the draw ensures that all surviving directions on a coordinate have the same sign. The last intervention changes this common sign from random to the teacher’s exact sign. In each column a positive difference indicates a reduction in full C4 validation loss, in nats/token. Intervals are simultaneous paired 95% intervals across 20 preregistered contrasts.

| Vocabulary and mixing | Random thinning vs ordinary AdamW | Sharing the chance sign vs independent draws | Perfect teacher vs shared chance sign | Total perfect-sign gain |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete | -0.06270 [-0.07040, -0.05500] | -0.00729 [-0.01349, -0.00109] | +0.09198 [+0.08348, +0.10049] | +0.02200 |
| 8,192 ring | -0.06111 [-0.06749, -0.05474] | -0.00594 [-0.01122, -0.00065] | +0.10943 [+0.10361, +0.11524] | +0.04238 |
| 32,000 complete | -0.02491 [-0.03337, -0.01645] | -0.01485 [-0.02110, -0.00860] | +0.06366 [+0.05744, +0.06989] | +0.02390 |
| 32,000 ring | -0.02560 [-0.03041, -0.02079] | -0.00699 [-0.01256, -0.00143] | +0.05016 [+0.04488, +0.05545] | +0.01757 |

Random thinning alone increased loss by 0.02491–0.06270 nats/token. Sharing the chance sign made that penalty larger in every setup. The positive reference-direction term first paid back both penalties, then produced the observed 0.01757–0.04238 net gain over ordinary AdamW. On the 8,192 ring, for example, the three contributions were −0.06111, −0.00594 and +0.10943, giving +0.04238 overall.

The three differences add to the perfect-sign gain on common seeds. [Preregistered effects, wins and intervals](data/primary.csv) · [Common-seed decomposition](data/decomposition.csv)

## Loss along the sign-accuracy curve

The table gives gains over the ordinary optimizer for a shared sign. A negative value means higher validation loss. The figure also shows the independent-draw curve. Both curves share their endpoints at 0% and 100% accuracy.

| Probability of correct sign | 8,192 complete | 8,192 ring | 32,000 complete | 32,000 ring |
| --- | ---: | ---: | ---: | ---: |
| 0.0% | -7.10587 | -127.84205 | -10.89131 | -173.18900 |
| 25.0% | -0.57219 | -0.52968 | -0.39279 | -0.31333 |
| 50.0% | -0.06998 | -0.06705 | -0.03976 | -0.03259 |
| 62.5% | -0.02103 | -0.01173 | -0.00390 | -0.00455 |
| 75.0% | +0.00233 | +0.01706 | +0.00997 | +0.00703 |
| 87.5% | +0.01777 | +0.03335 | +0.01988 | +0.01292 |
| 95.0% | +0.01907 | +0.03981 | +0.01982 | +0.01511 |
| 100.0% | +0.02200 | +0.04238 | +0.02390 | +0.01757 |

![Validation-loss gain against ordinary AdamW across prescribed sign accuracies, with separate curves for shared and independent draws](figures/loss-curves.svg)

The full sweep uses a symmetric log scale, linear within ±0.025 nats/token. The second view uses a linear loss axis to show differences above chance accuracy.

![Shared and independent loss gains from 50% to 100% accuracy on a linear loss axis](figures/loss-curves-detail.svg)

At 62.5% accuracy the shared gate still had worse mean validation loss than ordinary AdamW everywhere. At 75%, its mean gain ranged from 0.00233 to 0.01706 nats/token. At 95%, it retained an estimated 82.9–93.9% of the perfect-sign gain across setups. Mean gain changed little between 87.5% and 95% on 32,000 complete. Always choosing the opposite common sign produced finite but severely degraded endpoints, especially on the rings. Their mean loss rose by 127.84 and 173.19 nats/token on the two vocabularies.

### Lowest tested accuracy supported by the confirmation seeds

“Positive” means the lower confidence bound exceeds zero. The other columns require the gain to exceed 50% or 90% of the *perfect sign gate’s* gain on the same seeds. The one-sided 95% bounds cover all 96 combinations of setup, accuracy and threshold simultaneously. An em dash means the tested grid did not establish the threshold.

| Vocabulary and mixing | Positive gain | At least half the perfect gain | At least 90% |
| --- | ---: | ---: | ---: |
| 8,192 complete | 87.5% | 100.0% | 100.0% |
| 8,192 ring | 75.0% | 87.5% | 100.0% |
| 32,000 complete | 75.0% | 87.5% | 100.0% |
| 32,000 ring | 75.0% | 95.0% | 100.0% |

The lowest supported positive-gain accuracy was 75% in three setups and 87.5% on 8,192 complete. Statistical resolution matters most for large retention targets. On 8,192 complete, the 87.5% gate had a point estimate of 80.8% retention and an individual 95% interval of 58.8–106.8%. Its lower bound under the joint 96-comparison procedure did not establish half retention. Only the exact teacher cleared the 90% criterion in every cell. These are the lowest *supported grid points* for uniform random errors. The experiment leaves break-even values between grid points open.

The curve data include absolute losses, the absolute benefit over ordinary AdamW, seed wins, and individual paired 95% Fieller confidence sets for retention. [Both curves](data/curves.csv) · [Grid thresholds](data/thresholds.csv) · [Every simultaneous lower bound](data/threshold-bounds.csv)

## Can workers choose the sign themselves?

A majority vote selects the most frequent nonzero local sign. Ties use a shared fair coin. The matched control measures vote accuracy separately by layer, step and teacher polarity on its own trajectory, and draws a shared noisy sign with each measured probability. Count accuracy weights each coordinate equally. Magnitude-weighted accuracy weights by the absolute teacher direction.

| Vocabulary and mixing | Vote accuracy | Weighted accuracy | Vote tie rate | Vote gain over ordinary AdamW [95%] | Perfect-sign gain retained [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 complete | 78.9% | 88.8% | 24.1% | +0.01122 [+0.00650, +0.01594] | 51.0% [28.5, 77.7] |
| 8,192 ring | 77.3% | 87.4% | 24.8% | +0.02266 [+0.01870, +0.02662] | 53.5% [46.1, 60.7] |
| 32,000 complete | 75.2% | 82.3% | 21.0% | -0.01537 [-0.01924, -0.01150] | -64.3% [-92.9, -42.8] |
| 32,000 ring | 74.7% | 81.7% | 21.9% | -0.00644 [-0.00873, -0.00414] | -36.6% [-55.1, -21.6] |

| Vocabulary and mixing | Matched control accuracy | Matched weighted accuracy | Vote advantage over matched control [simultaneous 95%] | Perfect teacher advantage over vote [simultaneous 95%] |
| --- | ---: | ---: | ---: | ---: |
| 8,192 complete | 78.1% | 78.1% | +0.00304 [-0.00798, +0.01406] | +0.01078 [-0.00018, +0.02174] |
| 8,192 ring | 75.5% | 75.5% | +0.00166 [-0.00388, +0.00720] | +0.01972 [+0.01432, +0.02512] |
| 32,000 complete | 76.2% | 76.9% | -0.02602 [-0.03160, -0.02045] | +0.03927 [+0.03422, +0.04433] |
| 32,000 ring | 74.9% | 74.6% | -0.01242 [-0.01714, -0.00771] | +0.02401 [+0.02067, +0.02735] |

Voting beat ordinary AdamW by 0.01122 and 0.02266 nats/token on the 8,192 vocabulary. Its advantage over the accuracy-matched control was unresolved there. On the 32,000 vocabulary the vote **increased** loss by 0.01537 on complete mixing and 0.00644 on the ring. The matched randomized control nevertheless improved over ordinary AdamW in both setups. It beat the vote by 0.02602 and 0.01242 nats/token respectively, with both simultaneous intervals excluding zero.

The vote agreed with the teacher more often on high-magnitude coordinates, yet this advantage in weighted accuracy did not guarantee lower loss. The matched control follows its own training trajectory, so its aggregate realized accuracy can differ from the vote run. Calibration also allows differences in which workers survive, how many survive, and whether errors persist on the same coordinates. The loss contrast identifies the cost of the vote’s full pattern of decisions, without assigning that cost to a particular error mechanism.

The vote uses all eight worker signs even on the ring. Teacher gradients are used to measure vote accuracy and to construct the matched control. [Vote gains and retention](data/votes.csv)

## What happened to the averaged update?

All entries below use the same three seeds per setup. Cosine is the mean of per-step cosines between the mean applied worker direction and the teacher. Norm is the step-average Euclidean norm relative to the ordinary replay. Cancellation is the fraction of total absolute applied direction lost when workers are averaged. A coordinate on which every worker’s update is zero contributes to the suppressed-coordinate fraction. The optimizer diagnostics exclude learning-rate multiplication and weight decay.

### 8,192 complete

| Update | Teacher cosine | Relative norm | Cancellation | Coordinates fully suppressed |
| --- | ---: | ---: | ---: | ---: |
| Ordinary AdamW replay | 0.921 | 1.000 | 58.3% | 0.0% |
| Independent chance signs | 0.710 | 0.663 | 45.6% | 0.4% |
| Shared chance sign | 0.428 | 1.113 | 0.0% | 1.8% |
| Accuracy-matched vote control | 0.719 | 1.307 | 0.0% | 0.7% |
| Worker vote | 0.815 | 1.404 | 0.0% | 0.0% |
| Perfect sign replay | 0.910 | 1.431 | 0.0% | 0.1% |

### 8,192 ring

| Update | Teacher cosine | Relative norm | Cancellation | Coordinates fully suppressed |
| --- | ---: | ---: | ---: | ---: |
| Ordinary AdamW replay | 0.857 | 1.000 | 59.1% | 0.0% |
| Independent chance signs | 0.661 | 0.670 | 46.4% | 0.4% |
| Shared chance sign | 0.395 | 1.133 | 0.0% | 1.1% |
| Accuracy-matched vote control | 0.667 | 1.300 | 0.0% | 0.6% |
| Worker vote | 0.790 | 1.418 | 0.0% | 0.0% |
| Perfect sign replay | 0.900 | 1.440 | 0.0% | 0.1% |

### 32,000 complete

| Update | Teacher cosine | Relative norm | Cancellation | Coordinates fully suppressed |
| --- | ---: | ---: | ---: | ---: |
| Ordinary AdamW replay | 0.913 | 1.000 | 51.4% | 0.0% |
| Independent chance signs | 0.680 | 0.699 | 38.9% | 0.4% |
| Shared chance sign | 0.420 | 1.107 | 0.0% | 5.4% |
| Accuracy-matched vote control | 0.669 | 1.235 | 0.0% | 2.5% |
| Worker vote | 0.729 | 1.299 | 0.0% | 0.0% |
| Perfect sign replay | 0.882 | 1.324 | 0.0% | 0.1% |

### 32,000 ring

| Update | Teacher cosine | Relative norm | Cancellation | Coordinates fully suppressed |
| --- | ---: | ---: | ---: | ---: |
| Ordinary AdamW replay | 0.900 | 1.000 | 57.6% | 0.0% |
| Independent chance signs | 0.669 | 0.711 | 44.7% | 0.4% |
| Shared chance sign | 0.404 | 1.187 | 0.0% | 3.2% |
| Accuracy-matched vote control | 0.662 | 1.323 | 0.0% | 2.1% |
| Worker vote | 0.738 | 1.388 | 0.0% | 0.0% |
| Perfect sign replay | 0.885 | 1.424 | 0.0% | 0.0% |

On the common replay seeds, switching from independent to shared chance signs removed 38.9–46.4% cancellation, taking it to zero. It also raised the mean update norm and **lowered** the mean cosine with the teacher from 0.661–0.710 to 0.395–0.428. Once the common sign was correct, mean cosine rose to 0.882–0.910.

One scalar cosine is also insufficient to explain final loss. On 32,000 complete, ordinary AdamW’s mean update already had teacher cosine 0.913, compared with 0.882 for the perfect sign gate, yet the perfect gate improved full-validation loss by 0.02390. Choosing the teacher-aligned coordinates altered both the size and distribution of the update over training.

The diagnostics file contains the additive totals and denominators by layer, learning-rate phase and seed cohort. [Update geometry](data/geometry.csv)

## Runs and verification

All 1,200 treatment runs and 24 instrumented control replays completed on their first attempts. All 160 archived controls had full-validation endpoints on the assigned seeds. This gives 1,384 distinct runs and all 80 assigned cell–seed pairs for each primary treatment comparison. Even the reversed-sign runs finished with finite loss. All 612 new training allocations completed successfully under SLURM account `naiss2026-4-1026-gpu`.

All four setups used eight packed workers on one GH200 and the original C4 data at 20 TPP. Full validation scored 205,067,297 tokens for vocabulary 8,192 and 197,411,295 for vocabulary 32,000. Confirmation used seeds 53–68 everywhere, plus 69–84 on the 8,192 ring. The ordinary and perfect-sign controls were authenticated against their earlier archive. The training source was pinned at `001f732`. [Frozen protocol and formulas](plan.md) · [Input identities](data/inputs.json) · [Paired seed outcomes](data/paired-seeds.csv) · [Trial ledger](data/trial-ledger.csv) · [SLURM allocation records](data/slurm-jobs.csv)

The final CPU/GH200 optimizer and oracle suite passed all 101 tests, including checkpoint continuation and captured teacher batches. The full non-CUDA regression suite passed 1,536 tests with three skips. An initial GPU check caught a signed-integer compilation error in the independent random stream, which was fixed before training. One unrelated tuning-controller regression shard exhausted its mock trial retries and passed on rerun. [Verification receipts and log hashes](checks/regression.json)

A second calculation read the raw validation endpoints and independently checked 20 primary contrasts and their simultaneous intervals, 72 retained-gain comparisons, 96 simultaneous threshold bounds and 12 reported grid thresholds. [Independent calculation](checks/raw_endpoints.py) · [Audit manifest](checks/endpoint-audit/manifest.json) · [Artifact hashes](data/sha256.json)
