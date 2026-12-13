# Which moment should a neighbor send, and when should Adam use it?

**The best mean loss on the neighbor-only ring came from using both messages immediately, storing corrected momentum and keeping the second-moment history local.** This four-bit method beat tuned AWC by 0.00550 nats/token on 16 paired seeds. Each single stream lost ground to the joint method. Applying the same two corrections only after the step raised mean loss from 3.56985 to 6.53816. A follow-up that preserved the pair’s total second moment avoided this large loss increase.

## One message or two?

Each row uses the same 16 seeds, 53–68, on the eight-worker alternating ring. The reference is tuned AWC at 3.57535 nats/token. All variants keep its optimizer settings. A positive gain means lower full-validation loss than AWC. Individual 95% intervals use paired differences. Holm p-values account for ten message comparisons. [All paired comparisons](data/comparisons.csv)

| Use of messages | Stream | Mean loss | Median loss | Gain over AWC [95% CI] | Wins | Holm p |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Previous policy | m only | 3.57345 | 3.57341 | 0.00189 [-0.00099, 0.00478] | 13/16 | 0.675 |
| Previous policy | v only | 3.57572 | 3.57635 | -0.00037 [-0.00190, 0.00116] | 6/16 | 0.771 |
| Previous policy | m and v | 3.56985 | 3.57044 | 0.00550 [0.00302, 0.00797] | 15/16 | 0.00145 |
| After update | m only | 3.57631 | 3.57585 | -0.00096 [-0.00326, 0.00133] | 7/16 | 0.771 |
| After update | v only | 3.91611 | 3.67936 | -0.34076 [-0.84316, 0.16164] | 0/16 | 0.675 |
| After update | m and v | 6.53816 | 7.19034 | -2.96282 [-3.95525, -1.97038] | 0/16 | 0.000115 |

Under the previous policy, momentum **m** affects the current parameter step and is written back. The second moment **v** affects only the current denominator. The After policy uses local moments for this step and stores the corrected values for future steps. Each enabled stream carries one four-bit code per coordinate and one FP32 scale per 256-coordinate block. The one-stream and two-stream payloads are 4.125 and 8.25 extra bits per coordinate for full blocks. Packed execution emulates this exchange.

Both streams together beat m alone by 0.00360 [0.00200, 0.00521] and v alone by 0.00587 [0.00401, 0.00773]. Both passed Holm adjustment. On seeds 61–68, where neither single-stream ablation had been run previously, both streams won all eight comparisons against each single stream. The respective gains were 0.00341 and 0.00619. Neither single stream established an improvement over AWC on its own. [Eight-seed splits](data/split-seeds.csv)

The two panels use different horizontal scales to show both the small gains and the large losses.

![Paired validation gains for one or two messages](figures/gains.svg)

## Does timing matter with feedback held fixed?

**Before** and **After** both store the corrected moment. Before also uses the correction immediately. **Current** uses it immediately and retains the worker’s local moment history. **Off** disables that stream. The timing comparisons below keep persistence fixed. [Protocol and equations](plan.md)

| Move from Before to After | Paired gain [95% CI] | Wins for After | Holm p |
| --- | --- | ---: | ---: |
| m only | -0.00286 [-0.00570, -0.00002] | 5/16 | 0.0975 |
| v only | 0.54608 [-0.58062, 1.67278] | 11/16 | 0.318 |
| Both | -1.48356 [-2.60101, -0.36611] | 5/16 | 0.038 |
| m, keeping v Current | -0.00442 [-0.00741, -0.00144] | 4/16 | 0.0257 |

Delaying just m while keeping the v correction temporary raised loss from 3.56985 to 3.57428. That isolates the benefit of using the neighbor’s momentum in the current step. For m alone, the timing difference was less certain after adjustment.

Storing the ordinary four-bit v blend was costly even with immediate use. Changing v from Current to Before in the previous joint method raised mean loss from 3.56985 to 5.05460, losing all 16 pairs. Delaying both streams raised the mean further to 6.53816. For v alone, every After run also scored worse than AWC. The v-only After median was 3.67936 and the maximum was 7.44670. The extreme losses widen the paired intervals and make the means sensitive to a few seeds.

### Full four-bit comparison

Rows give the use of m, columns the use of v. Each entry is mean full-validation cross-entropy, where lower is better. The previous recipe is in row Before and column Current. [Means, medians, ranges and consensus](data/means.csv) · [Per-seed results](data/trials.csv)

| m \ v | Off | Current | Before | After |
| --- | ---: | ---: | ---: | ---: |
| Off | 3.57535 | 3.57572 | 4.46219 | 3.91611 |
| Current | 3.57369 | 3.57141 | 4.14826 | 7.36084 |
| Before | 3.57345 | 3.56985 | 5.05460 | 7.81530 |
| After | 3.57631 | 3.57428 | 7.20955 | 6.53816 |

## Why did stored variance behave differently?

For the ordinary four-bit update, the change in the pair’s total second moment from the exchange alone is $[(u_i-v_i)+(u_j-v_j)]/2$, where $u_i$ is the square of the decoded RMS. Applying this approximation only to the current denominator keeps its error out of the stored history. Writing the approximation back lets the error enter the next Adam recurrence.

For example, consider two identical blocks with maximum RMS 15. The unsigned four-bit scale is 1. A coordinate with RMS 0.25 has second moment 0.0625 and decodes to zero on both workers. The ordinary full blend halves its second moment even though the workers agree exactly. With β₂ ≈ 0.999794, the next gradient’s square has weight only 0.000206 in the moving average. This example illustrates a mechanism that can amplify rounding errors. The experiment measures the resulting loss across training trajectories.

The diagnostic runs use seeds 53–60. All corrections in this table are applied after the update. FP32 uses exact messages and changes the precision of every enabled stream. The two weaker four-bit variants both use a second-moment weight of ¼. The last column also preserves the pair sum. [Precision controls](data/precision.csv) · [Exploratory paired results](data/feedback.csv)

| Streams | Four-bit, full weight | FP32, full weight | Four-bit, weaker blend | Four-bit, weaker and sum-preserving |
| --- | ---: | ---: | ---: | ---: |
| v only | 4.15059 | 3.57744 | 3.60117 | 3.57741 |
| m and v | 6.37400 | 3.57065 | 3.62392 | 3.57002 |

For v alone, changing just the message precision restored the post-update mean from 4.15059 to 3.57744. For both streams, FP32 reached 3.57065. These comparisons point to a problem with repeatedly feeding back rounded measurements. Deferring a correction by itself can work.

At the weaker weight, the ordinary rule adds $(u_j-v_i)/8$ to local v. The sum-preserving rule adds $(u_j-u_i)/8$. These transfers cancel across the pair. With both streams, switching between these rules lowered mean loss from 3.62392 to 3.57002 on the first eight seeds. The rule uses the same four-bit codes and adds no payload. [Exploratory design](plan.md)

### Replication on seeds 61–68

These eight seeds were reserved for the sum-preserving recipes after the initial diagnostic. The AWC, m-only and previous joint results were already known. The five comparisons below use a separate Holm adjustment. The m-only baseline also applies correction after the step. [Replication and pooled estimates](data/replication.csv)

| Reference | Post-update treatment | Treatment loss | Gain [95% CI] | Wins | Holm p |
| --- | --- | ---: | --- | ---: | ---: |
| AWC | v only | 3.57405 | 0.00038 [-0.00202, 0.00279] | 3/8 | 0.781 |
| AWC | m and v | 3.57163 | 0.00281 [-0.00074, 0.00635] | 6/8 | 0.412 |
| m only | m and v | 3.57163 | 0.00502 [0.00054, 0.00950] | 6/8 | 0.165 |
| v only | m and v | 3.57163 | 0.00242 [-0.00078, 0.00563] | 5/8 | 0.412 |
| Previous joint | m and v | 3.57163 | -0.00130 [-0.00466, 0.00206] | 3/8 | 0.781 |

On the new eight seeds the sum-preserving joint rule gained 0.00281 over AWC, winning six pairs. The interval included zero, and none of the five replication comparisons passed Holm adjustment. Across all 16 seeds it averaged 3.57083, a descriptive gain of 0.00452 over AWC and a gap of 0.00098 behind the previous joint policy. These pooled figures include the seeds that motivated replication. The experiment supports using both messages immediately and retaining only corrected m as the default in this setup. The sum-preserving rule is a viable candidate when correction needs to happen after the step.

## Coverage and verification

All 320 assignments reached full validation. The main four-bit comparison and AWC baseline cover 256 assignments, including 56 archived runs. The other 64 assignments are diagnostic. All 264 new runs used SLURM account `naiss2026-3-205-gpu`. Each complete trial trained the 20M preset on 408,092,672 tokens of 32K-vocabulary C4 at 20 TPP and evaluated the mean parameters on 197,411,295 validation tokens. The main study used the previous joint recipe’s correction strengths for all the single-stream ablations. The exploratory variance study varied only the stated settings.

The main study used revision `57b79dd` and the follow-up used `56b3393`. The two archived revisions and raw artifact hashes are recorded with each run. [Inputs and revisions](data/inputs.json) · [Main SLURM records](data/slurm-jobs.csv) · [Follow-up SLURM records](data/feedback-jobs.csv) · [Verification](data/checks.md)
