# Direct moment correction on 20M C4

**Four-bit moment correction beat tuned AWC on all three 20M comparisons, including a ring that exchanged messages only with its current neighbor.** The paired gains were 0.00392 nats/token for complete, 0.00583 for ring-wide messaging and 0.00550 for the neighbor-only ring. Every selected correction used ordinary AWC’s own tuned LR, weight decay and betas. Eight-bit and FP32 messages showed no additional benefit after adjustment for the six precision comparisons.

## How large was the gain?

Each mean is the full-validation cross-entropy in nats/token on the same 16 held-out seeds. Positive gain favors four-bit correction. Matched AWC uses the selected correction recipe’s LR, WD and betas. The last column adjusts the three primary comparisons for multiplicity. [Per-seed losses](data/paired-seeds.csv)

| Mixing and message scope | Tuned AWC | Matched AWC | Four-bit correction | Gain over tuned AWC [95% CI] | Wins | Holm p |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Complete, all eight | 3.56979 | 3.56979 | 3.56588 | 0.00392 [0.00117, 0.00666] | 13/16 | 0.00826 |
| Ring, all eight | 3.57535 | 3.57535 | 3.56952 | 0.00583 [0.00281, 0.00884] | 14/16 | 0.00181 |
| Ring, current pair | 3.57535 | 3.57535 | 3.56985 | 0.00550 [0.00302, 0.00797] | 15/16 | 0.000806 |

![Paired four-bit gains over tuned AWC](figures/paired-gains.svg)

## What changed when the messages carried more precision?

The three correction precisions use the same moment weights, feedback mode and optimizer settings. The sign-only vote and the common-weight teachers use their earlier selected vote recipe. The ring teachers have access to all eight workers. [All paired contrasts](data/comparisons.csv)

| Mixing and scope | Four-bit sign vote | Four-bit correction | Eight-bit correction | FP32 correction | Teacher sign | Teacher projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete, all eight | 3.57044 | 3.56588 | 3.56584 | 3.56480 | 3.56759 | 3.56072 |
| Ring, all eight | 3.57180 | 3.56952 | 3.56977 | 3.57004 | 3.56783 | 3.56797 |
| Ring, current pair | 3.57449 | 3.56985 | 3.57111 | 3.57179 | 3.56783 | 3.56797 |

Going from four to eight bits changed mean loss by less than 0.0013 nats/token in every scope. The largest FP32 change was on the neighbor-only ring, where FP32 scored 0.00194 worse than four bits. Its individual 95% interval favored four bits, but the result did not survive adjustment across the six precision comparisons. Direct four-bit correction also beat the earlier four-bit sign vote by 0.00456 on complete, 0.00228 with ring-wide messages and 0.00463 with neighbor-only messages. All three comparisons passed Holm adjustment. They compare two independently selected methods.

The common-weight teacher projection retained an advantage on complete. It scored 0.00516 below four-bit correction there (paired 95% interval 0.00229–0.00803). Its mean advantages on the two ring comparisons were 0.00155 and 0.00188. Neither ring difference passed the three-comparison Holm adjustment.

The archived synchronous AdamW winner averaged 3.55482 on selection seeds 42–44. Its single-worker setup and seed set differ from the held-out comparison.

## Which correction did tuning select?

A first-moment message moves local momentum toward the group’s decoded mean and preserves the group sum. A second-moment message brings the worker’s preconditioner toward the group’s mean squared-gradient history. Feedback carries the corrected first moment into the next Adam step. [Formula and protocol](plan.md)

| Mixing and scope | First weight | Second weight | Store corrected momentum | LR | WD | β₁ | β₂ |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Complete, all eight | 0.0 | 0.25 | No | 0.03125 | 0.025 | 0.9486833 | 0.9967129 |
| Ring, all eight | 0.5 | 0.0 | Yes | 0.015625 | 0.05 | 0.9740037 | 0.9997942 |
| Ring, current pair | 0.5 | 1.0 | Yes | 0.015625 | 0.05 | 0.9740037 | 0.9997942 |

The initial screen tested ten corrections per scope at the tuned AWC recipe on seed 42. The three best finite settings advanced. The best setting also received two single-coordinate refinements, halving LR or squaring β₂. Selection used mean loss on seeds 43–45. On the initial complete screen, with a first-moment weight of ½ and feedback enabled, adding the full second-moment correction changed loss from 3.63183 to 3.55711. The component checks below revisit the selected recipes on separate seeds. [Tuning results by setting](data/tuning.csv) · [All run endpoints](data/trials.csv)

## Which components helped?

Each row removes or toggles one component of the selected four-bit method on seeds 53–60. Positive gain favors the selected method. The paired intervals are individual and exploratory. [Component checks](data/component-checks.csv)

| Mixing and scope | Change to selected method | Gain of selected method [95% CI] | Wins |
| --- | --- | --- | ---: |
| Ring, all eight | Toggle feedback | 0.00040 [-0.00198, 0.00277] | 5/8 |
| Ring, current pair | Remove first | 0.00555 [0.00166, 0.00944] | 7/8 |
| Ring, current pair | Remove second | 0.00380 [0.00050, 0.00709] | 6/8 |
| Ring, current pair | Toggle feedback | 0.00246 [-0.00024, 0.00516] | 7/8 |

On the neighbor-only ring, removing the first-moment message raised mean loss by 0.00555, and removing the second-moment message raised it by 0.00380 on the eight component seeds. Both individual intervals excluded zero. The feedback toggle was inconclusive in each ring scope. In an exploratory comparison with exactly the same momentum-only recipe, receiving all eight workers’ messages improved loss over receiving just the current partner’s by 0.00412 [0.00267, 0.00556], winning all eight pairs. The selected neighbor method recovered similar mean loss to the ring-wide method by using both streams. Full 256-coordinate blocks require 8.25 bits per coordinate per sender for that two-stream method, versus 4.125 bits for the one-stream winners. [Matched message-scope comparison](data/matched-scopes.csv)

The mean worker-to-average parameter distance across 40 checkpoints fell from 7.08 under ring AWC to 1.77 with ring-wide momentum correction and 3.09 with neighbor-only joint correction. On complete it hardly changed, from 8.37 to 8.29, despite the validation gain. The complete result supports a change in per-coordinate scaling. Averaging the workers’ local squared-gradient histories also differs mathematically from the teacher’s squared common gradient, which includes cross-worker gradient products. [Loss and consensus by arm](data/means.csv)

## Coverage

The study completed 253 of 253 new assignments, including 32 screening, 45 refinement, 144 confirmation and 32 component assignments. Each full run trained eight logical workers for 6,227 updates on 408,092,672 tokens and evaluated the mean model on 197,411,295 validation tokens. The packed GH200 backend emulated the messages on one physical GPU. All new runs used source `3702445` and account `naiss2026-3-205-gpu`. [Implementation checks](data/implementation-checks.md) · [Frozen inputs](data/inputs.json) · [SLURM records](data/slurm-jobs.csv) · [Seed means and consensus errors](data/means.csv)
