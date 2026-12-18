# Four-bit momentum messages on 32K C4

**The 4-bit momentum-message vote beat independently tuned AWC AdamW on every one of the 16 confirmation seeds in each comparison.** Mean gains in full C4 validation loss were **0.01025 nats/token** on complete, **0.01717** on the ring with all-worker voting, and **0.01015** on the ring with neighbor-only voting. All three gains survived adjustment for the nine planned comparisons. Eight-worker synchronous AdamW had the lowest mean loss at **3.86607**.

## Held-out validation loss

All entries use the same 16 confirmation seeds (53–68) on the 10M model preset, the 32,000-token vocabulary and 20 TPP. Lower loss is better. The two ring columns share the same mixing topology and differ in who supplies the vote. The global ring vote consults all eight workers at each step. The neighbor vote consults only the worker and its current mixing partner. The synchronous baseline uses locally clipped gradients on eight workers. FP32 is a descriptive reference from the earlier fixed-recipe study. [Seed-matched trials and losses](data/paired-seeds.csv)

| Final loss, nats/token | Complete · all eight | Ring · all eight | Ring · neighbors |
| --- | ---: | ---: | ---: |
| Synchronous AdamW, local clipping | 3.86607 | 3.86607 | 3.86607 |
| Independently tuned ordinary AWC AdamW | 3.89202 | 3.91838 | 3.91838 |
| Archived FP32 vote, inherited settings | 3.88123 | 3.90718 | 3.91561 |
| 4-bit message, inherited settings | 3.88177 | 3.90728 | 3.91702 |
| 4-bit message, separately tuned | 3.88177 | 3.90121 | 3.90824 |

**Retuning mattered on the ring.** Both ring votes independently selected WD 0.2, double the inherited 0.1, and kept the inherited LR and betas. This reduced held-out loss by **0.00606** for the all-worker vote and **0.00879** for the neighbor vote. Both improvements survived Holm adjustment. The complete search selected its inherited recipe, so its entire gain over AWC was already present before this search.

The two ring votes ended up with identical optimizer settings, which also makes their information scopes directly comparable. Consulting all eight workers lowered mean loss by a further **0.00702** relative to the neighbor vote (individual paired 95% CI **0.00405–0.01000**). The neighbor vote retained **59%** of the ring-wide gain over AWC by point estimate. This scope comparison is descriptive and falls outside the nine planned tests. The reference FP32 rows use the inherited optimizer settings, so comparisons with the separately tuned 4-bit rows also reflect recipe choice.

## Which optimizer settings won?

| Vote | Peak LR | WD | β₁ | β₂ | Three-seed selection mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete · all eight | 0.015625 | 0.1 | 0.9486833 | 0.9967129 | 3.88463 |
| Ring · all eight | 0.015625 | 0.2 | 0.97400375 | 0.9967129 | 3.90296 |
| Ring · neighbors | 0.015625 | 0.2 | 0.97400375 | 0.9967129 | 3.90799 |

Each cell searched peak LR, weight decay and both Adam betas independently. The 4-bit message gate kept aligned local Adam updates and suppressed disagreeing coordinates. It quantized each worker’s current FP32 first moment afresh in blocks of 256 with a per-block FP32 scale. The complete recipe used zero configured correction warmup and the ring recipes used 500 updates. Activation also required a positive previous learning rate. The held-out seeds had appeared in the prior fixed-recipe study. Selection used only seeds 42–44. [Exact settings and three-seed means](data/selections.csv) · [Study protocol](plan.md)

## Paired effects

Positive gain means lower loss with the selected 4-bit vote. Each row gives the comparator’s loss minus the voter’s on the same seed. Intervals are individual two-sided 95% paired Student intervals. The adjusted p-values use Holm across all nine comparisons. A win is strictly lower loss. Identical recipes reuse the exact same endpoint.

| Vote | Comparator | Mean gain | Individual 95% CI | Wins / ties / pairs | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete · all eight | Inherited 4-bit | +0.00000 | [+0.00000, +0.00000] | 0/16/16 | 1 |
| Complete · all eight | Tuned AWC | +0.01025 | [+0.00599, +0.01452] | 16/0/16 | 0.000376 |
| Complete · all eight | Synchronous | -0.01570 | [-0.02059, -0.01081] | 1/0/16 | 2.8e-05 |
| Ring · all eight | Inherited 4-bit | +0.00606 | [+0.00258, +0.00955] | 12/0/16 | 0.00422 |
| Ring · all eight | Tuned AWC | +0.01717 | [+0.01284, +0.02150] | 16/0/16 | 3.04e-06 |
| Ring · all eight | Synchronous | -0.03515 | [-0.04107, -0.02922] | 0/0/16 | 1.71e-08 |
| Ring · neighbors | Inherited 4-bit | +0.00879 | [+0.00654, +0.01103] | 16/0/16 | 3.04e-06 |
| Ring · neighbors | Tuned AWC | +0.01015 | [+0.00680, +0.01350] | 16/0/16 | 4.34e-05 |
| Ring · neighbors | Synchronous | -0.04217 | [-0.04691, -0.03742] | 0/0/16 | 6.26e-11 |

Points in the figure are individual paired seeds. Larger dots and horizontal lines give the mean gain and its individual 95% interval.

![Paired seed gains over inherited 4-bit voting and tuned ordinary AWC](figures/paired-gains.svg)

## What was tested

| Stage | Assignments | New training runs | Finite | Diverged |
| --- | ---: | ---: | ---: | ---: |
| screen | 84 | 84 | 84 | 0 |
| refine | 44 | 42 | 44 | 0 |
| finalists | 27 | 18 | 27 | 0 |
| confirmation | 48 | 32 | 48 | 0 |

The initial screen tested 25 joint settings and three anchors per scope. The anchors used the inherited 32K vote settings, the tuned 32K AWC optimizer settings with the vote enabled, and the matching 8K 4-bit winner. The best two finite seed-42 recipes per scope were refined along one axis at a time. The three lowest seed-42 losses and the inherited recipe advanced, with duplicates removed. The lowest three-seed mean selected the recipe for confirmation. The table below provides same-seed context for the exploratory minima.

| Seed 42 | Tuned AWC | Best initial 4-bit | Best including refinement |
| --- | ---: | ---: | ---: |
| Complete · all eight | 3.89463 | 3.88793 | 3.88568 |
| Ring · all eight | 3.91694 | 3.90476 | 3.90476 |
| Ring · neighbors | 3.91694 | 3.92052 | 3.91025 |

Across the four stages, 176 distinct runs were newly executed and 16 identical archived runs were reused. Confirmation yielded 48/48 finite assignments. Each full endpoint completed 3,001 updates, consumed 196,673,536 unique training tokens and scored 197,411,295 validation tokens. All new allocations used one packed GH200 and SLURM account `naiss2026-4-1026-gpu`. Training used the previously tested source `33a4c4f`. The search controller and analysis are recorded at `cacd3cb`. The finite search covers the tested recipes, model and token budget. The packed backend emulated the message exchange.

The independent audit reconstructed the shortlists and all three winners from raw outcomes, matched archived baseline IDs to seeds, and recomputed all nine paired intervals and adjusted decisions. [Trial ledger](data/trials.csv) · [Scheduler receipts](data/slurm-jobs.csv) · [Search design and hashes](data/inputs.json) · [Independent check output](checks/endpoint-audit/stdout.txt) · [Audit manifest](checks/endpoint-audit/manifest.json)

To regenerate the tables and figure from the campaign, run the following from the repository root. The audit manifest records the independent verification command and its input hashes. [Evidence checksums](data/sha256.json)

```bash
PYTHONPATH=src:scripts .venv-x86_64/bin/python scripts/report_ca_message4_tuning.py \
  runs/ca-momentum/tuning-32000-message4 \
  runs/ca-adamw/oracles/momentum-vote/tuning-32000-message4
```

## How far apart were the worker models?

On the 32K tokenizer, the tuned 4-bit vote reduced mean consensus error by **62% on complete, 74% on the ring with an all-worker vote, and 66% on the ring with a neighbor vote**. At each checkpoint, consensus error is the mean Euclidean distance of the eight workers’ parameter vectors from their average, in absolute parameter units. The table averages this quantity over the same 16 confirmation seeds for each method. The training-wide mean gives each of the 40 epoch-end checkpoints equal weight.

| Topology and voters | AWC, 40-epoch mean | 4-bit, 40-epoch mean | Reduction | AWC, epoch 20 | 4-bit, epoch 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete, all eight | 5.709 | 2.155 | 62.3% | 8.264 | 3.052 |
| Ring, all eight | 13.827 | 3.632 | 73.7% | 20.315 | 4.961 |
| Ring, current pair | 13.827 | 4.732 | 65.8% | 20.315 | 6.732 |

Across all 16 seeds, the vote had lower error at each of the first 39 checkpoints in every comparison. The last update used zero learning rate. Complete mixing then gave exactly zero for both methods. On the ring, the final mean was 0.000220 for AWC, 0.0000453 for the all-worker vote and 0.0000620 for the neighbor vote. With identical tuned ring optimizer settings, the all-worker vote gave 23% lower training-wide disagreement than the neighbor vote.

The tuned 4-bit recipes used half the AWC peak learning rate (0.015625 versus 0.03125). To isolate the vote at one common recipe, the seed-42 screen also ran it at AWC’s own learning rate, weight decay and both betas. The 40-epoch mean then fell from 5.706 to 4.067 on complete (29%), from 13.784 to 10.385 with ring-wide voting (25%), and from 13.784 to 13.154 with ring-neighbor voting (5%). On that single seed, all three votes had slightly higher final validation loss than AWC despite their lower disagreement. This control supports an effect of voting on worker agreement and leaves the contribution of agreement to the held-out loss gains unresolved.

For context, the earlier 8,192-vocabulary confirmation runs gave mean-error reductions of 29% on complete (2.334 to 1.652, 16 seeds), 65% with ring-wide voting (9.768 to 3.466, 32 seeds), and 7% with ring-neighbor voting (9.768 to 9.054, 32 seeds). The evidence table includes paired trial IDs, raw metric-file hashes and per-seed values for both vocabularies and the 32K screening control. [Per-seed consensus errors](data/consensus-by-seed.csv)

## What changes when AWC and the vote use identical hyperparameters?

The earlier momentum-vote study included an ordinary AWC AdamW control, labeled `off`, for each inherited voting recipe. Each comparison below uses the same 16 confirmation seeds (53–68), data, LR schedule, weight decay, betas and gradient clipping within each pair. The comparison measures the effect of enabling the four-bit vote. Consensus error is the average of the 40 epoch-end measurements. Loss is full-validation cross-entropy in nats/token.

| 32K topology and voters | AWC consensus error | 4-bit consensus error | Reduction | AWC loss | 4-bit loss | Paired loss gain, individual 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Complete, all eight | 2.985 | 2.155 | 27.8% | 3.89910 | 3.88177 | 0.01733 [0.01395, 0.02071] |
| Ring, all eight | 4.825 | 3.558 | 26.3% | 3.92027 | 3.90728 | 0.01300 [0.00962, 0.01637] |
| Ring, current pair | 4.825 | 4.652 | 3.6% | 3.92027 | 3.91702 | 0.00325 [0.00097, 0.00553] |

All three voters reduced mean consensus error on 16/16 seeds. Validation loss fell on 16/16 complete seeds and 15/16 seeds for each ring vote. The loss intervals use a paired Student interval across seeds. The all-worker ring vote reduced disagreement substantially more than the neighbor vote even though they used the same optimizer settings and the same alternating-ring parameter mixing.

The common 32K settings were peak LR 0.015625, WD 0.1 and β₂ 0.9967129. β₁ was 0.9486833 on complete and 0.9740037 on the ring. This is the selected four-bit recipe on complete and the inherited four-bit recipe on the ring. The separately tuned ring votes used WD 0.2. The seed-42 comparison above answers a different question by fixing the optimizer at the independently tuned AWC settings, including peak LR 0.03125.

The 8,192-vocabulary study also has matched controls. At its inherited settings, the reduction was 29.1% on complete (16 seeds), 26.4% on the ring with an all-worker vote (32 seeds), and 3.9% on the ring with a neighbor vote (32 seeds). The evidence table includes the settings, paired trial IDs, metric-file hashes and validation losses for both vocabularies. [Matched per-seed measurements](data/matched-recipe-consensus.csv)
