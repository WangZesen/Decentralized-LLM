# Which moments should complete AWC exchange, and when?

**On the 20M complete graph, the best tested recipe used and stored corrected momentum and used the corrected second moment only for the current step.** With four-bit messages and correction strengths of ½ for m and ¼ for v, it reached 3.55801 nats/token. It beat tuned AWC by 0.01179 on average and won all 16 seed pairs. If correction must wait until after the update, sending only the second moment and preserving its sum across workers gained 0.00506 over AWC.

## What changed from the earlier complete recipe?

The [earlier complete study](../moment-correction-20m/results.md) selected a temporary quarter-strength correction to the second moment $v$. **Adding a half-strength correction to the first moment $m$ reduced loss by a further 0.00787** [0.00448, 0.01126], winning 14 of 16 pairs (planned Holm p = 0.00105). The gain over the earlier recipe was 0.00644 on seeds 53–60 and 0.00930 on seeds 61–68.

All settings use the complete AWC optimizer hyperparameters. Each worker contributes one four-bit code per coordinate per enabled stream and an FP32 scale per block of up to 256 coordinates. One stream adds 4.125 bits per coordinate for full blocks and two add 8.25, before collective transport overhead. Packed execution emulates exchange across eight workers. [Protocol and equations](plan.md)

- **Off** keeps the moment local and sends nothing for it.
- **Current** uses the correction for this step and stores the local moment.
- **Before** uses and stores the corrected moment.
- **After** uses the local moment for this step and stores the corrected moment for the next step.

### Main choices

Positive gains mean lower validation loss than tuned AWC. Intervals are individual paired 95% intervals. Each row has 16 finite pairs. The star marks the sum-preserving transfer described below.

| Momentum m | Second moment v | Mean loss | Gain over AWC [95% CI] | Wins |
| --- | --- | ---: | --- | ---: |
| Off | Off | 3.56979 | Reference | – |
| Off | Current ¼ | 3.56588 | 0.00392 [0.00117, 0.00666] | 13 |
| Before ½ | Current ¼ | **3.55801** | **0.01179 [0.00995, 0.01362]** | **16** |
| Before ½ | Current 1 | 3.56095 | 0.00884 [0.00602, 0.01167] | 15 |
| Current ½ | Current 1 | 3.56074 | 0.00906 [0.00593, 0.01219] | 15 |
| Before 1/16 | Off | 3.56601 | 0.00378 [0.00188, 0.00569] | 15 |
| After 1/16 | Off | 3.56517 | 0.00462 [0.00220, 0.00704] | 14 |
| Off | After ¼* | 3.56473 | 0.00506 [0.00289, 0.00724] | 14 |
| After ½ | After ¼* | 3.56396 | 0.00584 [0.00312, 0.00855] | 13 |

The comparison of the lowest-loss recipe against AWC comes from an exploratory analysis of all four-bit settings against both references (Holm p = 2.53 × 10⁻⁸). Its gains over AWC were 0.01150 and 0.01208 in the two seed halves. These seeds also determined the ranking. The experiment establishes a gain over the previous recipe and leaves the exact optimum open. The archived synchronous AdamW selection mean was 3.55482 on seeds 42–44 with one worker, so it serves only as context.

The left panel uses a wider scale. In the center panel every method applies temporary full-strength $v$. In the right panel the first two methods apply temporary quarter-strength $v$ and the starred methods store sum-preserving $v$ after the step.

![Paired gains over complete AWC for momentum alone, temporary second-moment correction, and quarter-strength correction](figures/gains.svg)

## Which message matters?

The grid uses the [one-peer ring study’s](../ring-timing-20m/results.md) correction strengths, α = ½ and η = 1. Each cell gives mean loss among finite runs. Parentheses show how many of 16 reached validation when any diverged.

| m ↓ / v → | Off | Current | Before | After |
| --- | ---: | ---: | ---: | ---: |
| Off | 3.56979 | 3.56686 | 7.60824 (2) | 7.64472 (6) |
| Current | 3.67193 | 3.56074 | 7.69778 (4) | 8.65241 (5) |
| Before | 3.64640 | 3.56095 | 8.48660 (1) | 7.64015 (3) |
| After | 3.63137 | 3.56612 | 8.21767 (2) | No finite runs (0) |

**The effect of momentum depends on the denominator.** At half strength, Before m alone lost to AWC on all 16 seeds. With temporary full-strength v, adding that same m correction improved loss over v alone by 0.00591 [0.00258, 0.00924] (Holm p = 0.0108). The joint policy also beat m alone by 0.08545. With v alone, full strength gained 0.00293 over AWC with an interval spanning zero [−0.00028, 0.00614].

**Timing matters even with identical storage rules.** Holding v at Current and moving m from Before to After raised loss by 0.00517 [0.00213, 0.00821] (Holm p = 0.00991). With m alone, delaying it reduced loss by 0.01502, though the resulting 3.63137 still trailed AWC. Reducing α to 1/16 made m alone useful in both modes (planned Holm p = 0.00361 Before and 0.00400 After).

The full-strength joint policy gained 0.00884 over complete AWC and 0.00550 over ring AWC in the earlier study. Each topology used its own tuned optimizer. The difference between the gains cannot be attributed solely to connectivity.

## Why did post-update correction fail, and what worked?

**105 of the 128 runs storing the ordinary full-strength four-bit v blend diverged.** The other 23 finished with losses of at least 7.32859. Every other setting reached validation. At quarter strength, ordinary v alone finished on all seeds but scored 3.59110 Before and 3.59077 After, both worse than 3.56588 with Current. Using the correction immediately cannot by itself fix the effect of repeatedly storing these rounded values.

Let $u_i$ be the square of worker $i$’s decoded RMS and let bars denote the eight-worker mean. The ordinary rule keeps each worker’s own contribution exact. Averaging the correction across workers gives

$$\overline{v^*}-\bar v = \frac{7\eta}{8}(\bar u-\bar v).$$

Rounding can therefore change the mean stored second moment at every step. The alternative uses $v_i^*=v_i+\eta(\bar u-u_i)$ at η = ¼. These changes sum to zero. The same four-bit messages suffice.

| Correct after the step | Ordinary 4-bit, η = 1 | FP32, η = 1 | Ordinary 4-bit, η = ¼ | Sum-preserving 4-bit, η = ¼ |
| --- | ---: | ---: | ---: | ---: |
| v only | 7.87812 (3/8 finite) | 3.56409 | 3.59216 | 3.56402 |
| m and v | 0/8 finite | 3.56531 | 4.09940 | 3.56378 |

This table uses the same eight assigned seeds, 53–60, for the precision controls. All FP32 runs finished. The missing four-bit pairs preclude a full paired precision test. The results implicate feedback of rounded messages. They do not measure how much of the failure came from any particular rounding error.

Across **all 16 seeds**, preserving the sum instead of using the ordinary quarter-strength blend improved post-update loss by 0.02604 for v alone and 0.49847 for both. Both changes won 16/16 pairs. Adding m to sum-preserving v gained just 0.00077 [−0.00225, 0.00379], winning 8/16 pairs (Holm p = 0.620). For post-update correction, **v alone is the simpler supported choice**. Neither sum-preserving variant established an advantage over the earlier temporary v recipe.

## Scope and evidence

The 20M preset trained on 32K-vocabulary C4 at 20 TPP. Full runs used 6,227 updates, 408,092,672 training tokens and 197,411,295 validation tokens. We evaluated mean model parameters. SLURM account `naiss2026-3-205-gpu` ran 384 new assignments, with 279 full validations and 105 nonfinite outcomes. Rechecking 32 archived controls brought the total to 416 assignments across 27 settings. We retained all high finite losses. Incomplete comparisons cannot establish an effect.

- [Planned tests](data/comparisons.csv) and [seed splits](data/split-seeds.csv) cover 38 contrasts with Holm adjustment by family.
- [Exploratory comparisons](data/exploratory.csv) and [their seed splits](data/exploratory-splits.csv) cover 47 contrasts added after inspecting interim results. These use one separate Holm adjustment.
- [All settings, medians, ranges and consensus](data/means.csv) · [Per-seed outcomes and failures](data/trials.csv)
- [Inputs and revisions](data/inputs.json) · [SLURM records](data/slurm-jobs.csv) · [Independent checks](data/checks.md) · [Local artifact hashes](data/sha256.json)
