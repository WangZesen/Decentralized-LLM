# Independent tuning of momentum votes at vocabulary 8,192

All-worker FP32 momentum reached **3.94481** on complete and **3.95922** on ring. Independently tuned ordinary AWC AdamW reached **3.96448** and **3.99173**, respectively. Restricting the FP32 vote to the current ring neighbor gave **3.98004**. Eight-worker synchronous AdamW reached **3.92899** and **3.93059** on the same confirmation seeds.

## Absolute losses on confirmation seeds

Mean full-validation C4 loss in nats/token at 20 TPP. Lower is better. Complete uses seeds 53–68 (16). Both ring columns use seeds 53–84 (32). An all-worker vote consults eight first moments, while a ring-neighbor update uses the two workers participating in that mixing step. Each precision and vote scope selected its own LR, weight decay and Adam betas using seeds 42–44. [Protocol](plan.md) · [Per-seed endpoints and comparator IDs](data/paired-seeds.csv)

| Method | Complete · all eight | Ring · all eight | Ring · neighbors |
| --- | ---: | ---: | ---: |
| Synchronous AdamW, local clipping | 3.92899 | 3.93059 | 3.93059 |
| Tuned ordinary AWC AdamW | 3.96448 | 3.99173 | 3.99173 |
| FP32 vote, inherited settings | 3.94574 | 3.96502 | 3.98425 |
| FP32 | 3.94481 | 3.95922 | 3.98004 |
| 1-bit message | 3.95995 | 3.96890 | 3.99509 |
| 2-bit message | 3.97246 | 4.00036 | 3.99456 |
| 4-bit message | 3.95229 | 3.96453 | 3.97731 |
| 8-bit message | 3.94836 | 3.96347 | 3.98813 |
| 1-bit recurrence | 4.03701 | 4.03275 | 3.98569 |
| 2-bit recurrence | 4.14887 | 4.22063 | 4.09824 |
| 4-bit recurrence | 3.97413 | 4.00523 | 3.98045 |
| 8-bit recurrence | 3.94753 | 3.96723 | 3.98332 |

The selected optimizer settings differed from the inherited settings in 19 of 27 cases. Of 27 paired tests against each reference, 10 established an improvement over the same voter at the inherited settings, 11 established an improvement over tuned AWC, and synchronous AdamW had lower loss in all 27 comparisons, including after adjustment. These counts use two-sided Holm-adjusted tests across all 81 comparisons at 0.05 and require all assigned seeds.

## What tuning changed

**Most of the FP32 gain over AWC was already present at the inherited settings.** Separately tuning FP32 improved the held-out mean by 0.00093 nats/token on complete and 0.00581 on ring with all workers. The paired intervals for the additional benefit include zero. The much larger seed-42 improvement on complete, 0.01925, shrank on confirmation. The neighbor FP32 vote also beat tuned AWC on the 32 paired ring seeds, by 0.01169 [0.00666, 0.01671]. Its remaining gap to synchronous AdamW was 0.04945.

**Four-bit messages and eight-bit recurrence beat tuned AWC on both all-worker setups after adjustment.** Their gains were 0.01219 and 0.01695 on complete, and 0.02719 and 0.02450 on ring. With only the current ring neighbor, four-bit recurrence reached 3.98045 and beat tuned AWC by 0.01128 (Holm-adjusted p = 0.0180). The four-bit neighbor message had the lowest observed neighbor loss, 3.97731. Its adjusted p against AWC was 0.0942. Ranking the neighbor options by their observed means is descriptive.

**Two-bit recurrence benefited most from retuning and still had the highest loss.** Both all-worker variants selected β₁ = 0.5. Their gains over their own inherited recipes were 0.29346 on complete [0.26911, 0.31780] and 0.19756 on ring [0.18245, 0.21267]. Their tuned losses remained 0.18439 and 0.22890 above tuned AWC. The tested optimizer settings therefore recovered part of the damage from repeatedly quantizing the running estimate.

Relative to the difference between tuned AWC and synchronous loss, the selected FP32 vote closed 55.4% on complete, 53.2% on ring with all workers, and 19.1% on ring with the neighbor. These are ratios of confirmation means. The paired effects below use comparator loss minus selected loss, so a positive value favors voting. The intervals are individual 95% paired Student intervals. Wins count seeds with strictly lower loss.

| FP32 vote | Comparator | Mean gain | Individual 95% CI | Holm p | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete · all eight | Inherited FP32 | +0.00093 | [-0.00313, +0.00499] | 1.0000 | 9/16 |
| Complete · all eight | Tuned AWC | +0.01967 | [+0.01374, +0.02560] | 0.0001 | 15/16 |
| Complete · all eight | Synchronous | -0.01582 | [-0.02318, -0.00846] | 0.0104 | 3/16 |
| Ring · all eight | Inherited FP32 | +0.00581 | [-0.00057, +0.01219] | 1.0000 | 25/32 |
| Ring · all eight | Tuned AWC | +0.03251 | [+0.02650, +0.03853] | <0.0001 | 31/32 |
| Ring · all eight | Synchronous | -0.02862 | [-0.03541, -0.02184] | <0.0001 | 1/32 |
| Ring · neighbors | Inherited FP32 | +0.00420 | [-0.00360, +0.01201] | 1.0000 | 23/32 |
| Ring · neighbors | Tuned AWC | +0.01169 | [+0.00666, +0.01671] | 0.0015 | 28/32 |
| Ring · neighbors | Synchronous | -0.04945 | [-0.05779, -0.04111] | <0.0001 | 0/32 |

The first figure magnifies the loss range around AWC, FP32 voting and synchronous AdamW. Some coarse recurrent estimates lie above its upper edge. The second figure shows all estimators. In each figure, a message quantizes the current FP32 first moment once. Recurrence uses the quantized estimate as the starting point for the next step. The student AdamW moments remain FP32.

![Selected loss by precision and voting scope near the reference losses](figures/tuned-loss-detail.svg)

![All selected losses across precision and voting scope](figures/tuned-loss.svg)

## Selected optimizer settings

Each row compares a voter at its inherited and selected optimizer settings on the same confirmation seeds. The inherited optimizer used LR 0.015625, WD 0.4, β₁ 0.9486832981, and β₂ 0.9869162814. A gain of zero with identical recipes represents the same archived runs. The table rounds the betas for display. [Exact recipes and three-seed selection means](data/selections.csv) · [All 81 paired comparisons with intervals, wins and adjusted p-values](data/comparisons.csv)

### Complete · all eight

| Vote estimator | Peak LR | WD | β₁ | β₂ | Inherited loss | Tuned loss | Gain | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.015625 | 0.2 | 0.9 | 0.98691628 | 3.94574 | 3.94481 | +0.00093 | 1.0000 |
| 1-bit message | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.95995 | 3.95995 | +0.00000 | 1.0000 |
| 2-bit message | 0.015625 | 0.2 | 0.9486833 | 0.98691628 | 3.97894 | 3.97246 | +0.00648 | 0.1997 |
| 4-bit message | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.95229 | 3.95229 | +0.00000 | 1.0000 |
| 8-bit message | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.94836 | 3.94836 | +0.00000 | 1.0000 |
| 1-bit recurrence | 0.015625 | 0.2 | 0.9486833 | 0.9486833 | 4.03054 | 4.03701 | -0.00647 | 0.7073 |
| 2-bit recurrence | 0.03125 | 0.2 | 0.5 | 0.9486833 | 4.44233 | 4.14887 | +0.29346 | <0.0001 |
| 4-bit recurrence | 0.015625 | 0.2 | 0.9 | 0.98691628 | 3.99711 | 3.97413 | +0.02299 | <0.0001 |
| 8-bit recurrence | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.94753 | 3.94753 | +0.00000 | 1.0000 |

### Ring · all eight

| Vote estimator | Peak LR | WD | β₁ | β₂ | Inherited loss | Tuned loss | Gain | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 3.96502 | 3.95922 | +0.00581 | 1.0000 |
| 1-bit message | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 3.97802 | 3.96890 | +0.00912 | 0.0008 |
| 2-bit message | 0.03125 | 0.2 | 0.9 | 0.98691628 | 4.00387 | 4.00036 | +0.00351 | 1.0000 |
| 4-bit message | 0.015625 | 0.4 | 0.9486833 | 0.9486833 | 3.96899 | 3.96453 | +0.00446 | 0.2714 |
| 8-bit message | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.96347 | 3.96347 | +0.00000 | 1.0000 |
| 1-bit recurrence | 0.015625 | 0.4 | 0.9486833 | 0.9486833 | 4.04399 | 4.03275 | +0.01125 | <0.0001 |
| 2-bit recurrence | 0.015625 | 0.4 | 0.5 | 0.98691628 | 4.41819 | 4.22063 | +0.19756 | <0.0001 |
| 4-bit recurrence | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 4.00704 | 4.00523 | +0.00181 | 1.0000 |
| 8-bit recurrence | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.96723 | 3.96723 | +0.00000 | 1.0000 |

### Ring · neighbors

| Vote estimator | Peak LR | WD | β₁ | β₂ | Inherited loss | Tuned loss | Gain | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.03125 | 0.2 | 0.9486833 | 0.98691628 | 3.98425 | 3.98004 | +0.00420 | 1.0000 |
| 1-bit message | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.99509 | 3.99509 | +0.00000 | 1.0000 |
| 2-bit message | 0.03125 | 0.2 | 0.9486833 | 0.98691628 | 4.02451 | 3.99456 | +0.02996 | <0.0001 |
| 4-bit message | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 3.98763 | 3.97731 | +0.01032 | 0.0007 |
| 8-bit message | 0.015625 | 0.2 | 0.9486833 | 0.98691628 | 3.98584 | 3.98813 | -0.00228 | 1.0000 |
| 1-bit recurrence | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 4.00752 | 3.98569 | +0.02182 | <0.0001 |
| 2-bit recurrence | 0.03125 | 0.4 | 0.9486833 | 0.98691628 | 4.12582 | 4.09824 | +0.02757 | <0.0001 |
| 4-bit recurrence | 0.03125 | 0.2 | 0.9486833 | 0.9486833 | 3.99521 | 3.98045 | +0.01476 | 0.0019 |
| 8-bit recurrence | 0.015625 | 0.4 | 0.9486833 | 0.98691628 | 3.98332 | 3.98332 | +0.00000 | 1.0000 |


## Why the first screen looked weak

**The FP32 all-worker vote already beat tuned AWC on the screening seed.** At the inherited settings it reached 3.95050 versus 3.96399 on complete and 3.95502 versus 3.98182 on ring. Those gains of 0.01350 and 0.02680 nats/token are consistent with the earlier held-out means, which favored the vote by 0.01874 and 0.02670. The previously reported gain was specific to the estimator and scope. The recurring 2-bit estimate was the weakest arm in that study. [Previous matched-seed comparisons](../results.md)

The table compares the best of 27 initial settings for each voter with the archived tuned baseline evaluated on the same seed. FP32 global voting selected the inherited settings in both columns. The synchronous seed-42 run is shared across columns. A lower value is better. These are selection scores. [Raw endpoints and exact configurations used in this table](data/screen-context.csv)

| Seed 42, full-validation loss | Complete, all eight | Ring, all eight | Ring, neighbors |
|---|---:|---:|---:|
| Synchronous AdamW, local clipping | 3.91360 | 3.91360 | 3.91360 |
| Tuned AWC AdamW | 3.96399 | 3.98182 | 3.98182 |
| FP32 | 3.95050 | 3.95502 | 3.96632 |
| 1-bit message | 3.95225 | 3.96648 | 3.97926 |
| 2-bit message | 3.96898 | 3.98968 | 3.98754 |
| 4-bit message | 3.94055 | 3.95191 | 3.96974 |
| 8-bit message | 3.94887 | 3.95294 | 3.97607 |
| 1-bit recurrence | 4.03374 | 4.03248 | 3.98019 |
| 2-bit recurrence | 4.15303 | 4.25536 | 4.10418 |
| 4-bit recurrence | 3.99855 | 3.98810 | 3.98047 |
| 8-bit recurrence | 3.95073 | 3.95567 | 3.97458 |

Nine of 27 voters found a new initial recipe that beat the **same voter at its inherited settings**. Against ordinary tuned AWC on seed 42, **17 of the 27 voters** had a better screening result. The grid was deliberately broad. For global FP32, only 2 of 27 complete recipes and 1 of 27 ring recipes beat AWC on seed 42. The median of those 27 losses was 4.05855 on complete and 4.08798 on ring. One-bit uses a signed block mean magnitude. Two-bit uses a block maximum and three representable levels, including zero. With recurrent quantization the next update starts from the quantized estimate, so a coordinate rounded to zero loses its stored momentum. This mechanism is consistent with the particularly high two-bit recurrent losses. [Quantizer definitions](../plan.md)

## Search coverage and verification

| Stage | Assigned endpoints | First appearance in campaign | Archived endpoints | Finite | Diverged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen | 729 | 729 | 0 | 726 | 3 |
| Refine | 404 | 388 | 0 | 404 | 0 |
| Finalists | 282 | 188 | 0 | 282 | 0 |
| Confirmation | 720 | 720 | 192 | 720 | 0 |

The search screened 25 joint settings and two anchors per voter. It refined one parameter at a time around the best two seed-42 settings. Across the two stages each voter tested 41–43 distinct recipes on seed 42. The top three plus the inherited setting, deduplicated, yielded 94 finalist recipes. The lowest mean across seeds 42–44 fixed one recipe per voter before confirmation. All selected recipes used an LR of 0.015625 or 0.03125 and a WD of 0.2 or 0.4. The held-out seeds had appeared in the previous fixed-recipe study. Their outcomes played no part in selecting these recipes.

Across the four stages there were 2,025 distinct recipe–seed trials, 1,833 newly executed and 192 identical archived runs. The three screen divergences shared LR 0.03125, WD 0.1, β₁ 0.97400375 and β₂ 0.81. Confirmation produced 720 finite results from 720 assignments. Each full-budget endpoint used 1,606 optimizer updates, 105,250,816 unique training tokens and 205,067,297 validation tokens. All 917 new SLURM array tasks used account `naiss2026-4-1026-gpu`. Training used the same code revision as the prior momentum-vote study, `33a4c4ff525a`.

The independent check rebuilt the search and winner for every voter from raw outcomes, checked the seed-42 comparison table, and recomputed all 720 paired confirmation rows and all 81 contrasts. The four-parameter search identifies the best observed recipe among the tested settings. Changing β₁ affects the optimizer and the vote together, so the experiment cannot attribute a loss difference to either in isolation. Precision rankings across separately tuned voters are descriptive. The evidence covers the packed eight-worker 8,192-vocabulary 10M C4 setup at 20 TPP.

[Trial ledger](data/trials.csv) · [SLURM allocations](data/slurm-jobs.csv) · [Source and manifest hashes](data/inputs.json) · [Artifact checksums](data/sha256.json) · [Independent check output](checks/endpoint-audit/stdout.txt) · [Audit manifest](checks/endpoint-audit/manifest.json)
