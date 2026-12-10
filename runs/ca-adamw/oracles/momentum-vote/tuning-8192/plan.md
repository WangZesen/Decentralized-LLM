# Independent tuning of momentum votes at vocabulary 8,192

Does separate optimizer tuning improve each momentum-vote estimator, and how closely can it approach synchronous AdamW? Use the 10M preset on C4 at 20 TPP, eight workers, complete or alternating-ring mixing, hard sign gate (agreement multiplier 1, mismatch multiplier 0), the original correction onset, and one packed GH200 per run. Each complete run performs 1,606 updates, reads 105,250,816 unique training tokens and scores 205,067,297 full-validation tokens. Use SLURM account `naiss2026-4-1026-gpu`. [Momentum voting and quantization formulas](../plan.md)

## Arms and search

Tune FP32 pooled momentum, quantized messages at 1, 2, 4 and 8 bits, and recurrent momentum at the same four widths. Tune each independently for complete mixing with a global vote, ring mixing with a global vote, and ring mixing with the current neighbor. These are 27 searches. Change the student learning rate, weight decay and Adam betas together with the corresponding estimator decay. Keep the 256-coordinate quantizer, sharing scope, data, optimizer kernel and evaluation fixed.

| Parameter | Five initial levels, in order | Additional edge values available in refinement |
|---|---|---|
| Peak LR | 1/256, 1/128, 1/64, 1/32, 1/16 | 1/512, 1/8 |
| Weight decay | 0.025, 0.1, 0.2, 0.4, 0.8 | 0, 1.6 |
| First-moment beta | 0.5, 0.81, 0.9, 0.9486832981, 0.9740037464 | 0, 0.9869162814 |
| Second-moment beta | 0.81, 0.9486832981, 0.9869162814, 0.9967128983, 0.9991772096 | 0.5, 0.9997942389 |

1. Screen 25 joint recipes at seed 42. For each pair of LR and WD indices $i,j$ from 0 to 4, use beta indices $(i+j)\bmod5$ and $(i+2j)\bmod5$. This covers each pair of levels for every pair of parameters exactly once. Add the inherited CA recipe and the topology’s tuned AWC settings, each with the vote enabled.
2. Take the two lowest finite full-validation losses for each arm. Vary one parameter at a time to the adjacent lower or higher level, including the edge values above. Train unseen combinations at seed 42.
3. Rank all screened and refined recipes independently for each arm. Evaluate the top three and the inherited recipe on seeds 42–44. Choose the lowest three-seed mean among recipes with three finite endpoints. Break exact ties by sorted recipe serialization.
4. Freeze that one recipe per arm. Evaluate it at seeds 53–68 on complete and 53–84 on ring. Reuse an audited run only for an identical recipe, seed, topology and token budget. The three tuning seeds alone determine the selections. The confirmation seeds are shared with the previous fixed-recipe study.

## Comparisons

Report the selected LR, WD and betas, the inherited and tuned absolute losses, independently tuned AWC AdamW, and the eight-worker local-clip synchronous AdamW baseline. Report all four bit widths at both quantization sites. Primary contrasts are each selected recipe against its inherited counterpart, tuned AWC, and synchronous AdamW. Use comparator loss minus selected loss, individual paired two-sided 95% Student intervals, and Holm adjustment over the 81 contrasts. A positive gain favors the selected recipe. Count ties and divergences, give denominators, and reserve adjusted superiority claims for complete seed sets. The search identifies a winner among the tested recipes. The previous fixed-recipe precision thresholds remain a separate experiment.
