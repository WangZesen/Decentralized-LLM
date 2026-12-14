# Does weak embedding correction add to strong attention and FFN correction?

**We found no clear additional gain on the ring.** Adding weak embedding correction barely changed loss with shared Adam betas. Giving the embedding its own tuned betas yielded the lowest mean loss, 3.56571 versus 3.56659 for attention + FFN alone, but the paired 95% interval includes zero improvement. Both combinations send 11.47% more data per update.

## What we combined

We froze the strengths from the [independent tuning study](../ring-layer-tuning-20m/results.md). The 56 attention and FFN matrices always used α = 1 and η = 1. We added α = 1/32 and η = 1/16 on the tied embedding and LM head, counting that matrix once. All workers still mixed all FP32 weights. RMSNorm moments stayed local.

We tested two ways to combine the selected recipes. With **shared betas**, every parameter used the attention and FFN winner's (0.94868330, 0.99989711). With **split betas**, the embedding alone switched to (0.97400375, 0.99917721) and used its corresponding bias corrections. A matched control kept the split betas and disabled embedding exchange. All settings used peak LR 0.015625 and weight decay 0.05. [Equations and protocol](plan.md)

## Primary comparison on 32 fresh seeds

Mean full-validation loss is in nats/token. Positive gain means lower loss than strong attention and FFN correction alone at its original betas. Intervals are individual paired 95% Student intervals. Holm p-values cover the two primary comparisons.

| Embedding setting | Loss | Gain over strong only [95% CI] | Wins | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Local, shared betas (strong only) | 3.56659 | Reference | — | — |
| Weak correction, shared betas | 3.56665 | −0.00006 [−0.00127, +0.00115] | 14/32 | 0.919 |
| Weak correction, split betas | **3.56571** | +0.00088 [−0.00064, +0.00240] | 17/32 | 0.489 |

The split combination's mean gain was positive in both 16-seed halves (+0.00097 and +0.00079). The uncertainty still allows a slight regression or a gain as large as 0.00240. At this model size, **keep attention + FFN alone** when deciding whether to pay for the extra message.

## What did the embedding message contribute?

With split betas and local embedding moments, mean loss was **3.56649**. Adding weak embedding exchange at those same betas improved loss by **0.00078** [−0.00029, +0.00186] and won 21 of 32 pairs. Changing only the embedding betas with its moments local improved the mean by 0.00010 [−0.00152, +0.00172].

The estimated benefit of embedding exchange was 0.00084 larger with split betas than with shared betas [−0.00044, +0.00213]. This difference is uncertain. None of the four diagnostic comparisons passed Holm correction.

![Individual paired loss changes and 95% intervals](figures/paired-gains.svg)

Each dot shows one seed. Diamonds and bars show means and 95% intervals. The first two rows compare with the strong-only recipe. The last row subtracts the effect of adding weak correction at shared betas from its effect at split betas.

**Agreement and communication.** Mean worker-to-average L2 distance over 40 checkpoints fell from 6.48 to 6.18 with shared betas and from 4.91 to 4.72 with split betas when embedding exchange was enabled. This increased agreement did not translate into a clear validation gain. The weak correction still sends two four-bit streams with FP32 scales. Across eight workers the added payload is 84.48 MB per update, raising the total from 736.72 to 821.20 MB, or 4.588 to 5.114 TB over training. These are emulated payloads in packed mode.

## Check against the previous 16 seeds

On seeds 69–84 we reran strong-only and evaluated both combinations. The archived runs below provide context. We kept these seeds separate from the primary analysis.

| Ring method | Loss | Gain over rerun strong only [95% CI] |
| --- | ---: | ---: |
| Tuned AWC, archived | 3.57518 | — |
| Weak embedding only, archived | 3.57215 | — |
| Strong attention + FFN only, archived | 3.56613 | — |
| Strong attention + FFN only, rerun | 3.56570 | Reference |
| Combined, shared betas | 3.56509 | +0.00061 [−0.00046, +0.00168] |
| Combined, split betas | 3.56504 | +0.00066 [−0.00080, +0.00212] |

Both combinations won 11/16 pairs against the rerun. The split combination beat archived AWC by 0.01014 [0.00722, 0.01306]. Most of this advantage was already present with strong attention and FFN correction alone.

## Verification and evidence

All **176 new runs** completed with finite loss under SLURM account `naiss2026-3-205-gpu`. We trained the 20M preset for 20 TPP on C4 with the TinyLlama 32K tokenizer, eight packed workers and 6,227 updates. Each score covers all 197,411,295 validation tokens. We verified the 128 fresh runs, 48 new runs on earlier seeds and 48 archived controls against the underlying records.

Before training we resolved two rounding differences near four-bit thresholds. The PyTorch reference now divides by a tensor when computing block scales, and the fused kernel uses a correctly rounded square root before encoding RMS. All direct comparisons use the same revised implementation. On the earlier seeds the rerun strong-only mean was 0.00042 lower than the archive [−0.00035, +0.00120]. This check includes run-to-run variation.

[Recipes and source revisions](data/inputs.json) · [Loss, agreement and traffic](data/means.csv) · [Comparisons](data/comparisons.csv) · [Paired gains](data/paired-gains.csv) · [Trial records](data/trials.csv) · [SLURM ledger](data/slurm-jobs.csv) · [Checksums](data/sha256.json)

The campaign used `scripts/ca_ring_combined_20m.py` at commit `4a79e00`. Replay the analysis with `python scripts/report_ca_ring_combined_20m.py runs/ca-adamw/ring-combined-20m`. Add `--root runs/ca-momentum/ring-combined-20m` to recheck the raw training and scheduler records.
