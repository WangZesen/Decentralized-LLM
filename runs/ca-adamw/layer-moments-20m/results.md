# Where should workers share AdamW moments at 20M?

**On complete, sharing the tied embedding and RMSNorm moments recovered 46% of the four-bit full-model gain. On the neighbor-only ring, sharing just the attention and FFN matrices worked best.** The ring's matrix-only correction lowered loss by 0.00739 nats/token versus AWC and by 0.00189 versus full correction while sending 10.3% fewer bytes than full correction.

## What we changed

All workers continued to mix all FP32 model weights. We varied which tensors exchanged both Adam moments, keeping each topology’s tuned optimizer and correction strengths fixed. Workers used and stored corrected momentum and used corrected variance only for the current step. The other tensors used ordinary local AdamW moments.

The input embedding and LM head share one matrix. Together with 17 RMSNorm vectors they account for 50.214% of model parameters. The 56 attention and feed-forward matrices account for 49.786%. Comparing the two groups tests where to spend a nearly equal communication budget. Position information uses fixed RoPE buffers, so there is no position parameter to share. [Protocol and equations](plan.md)

## Validation loss

Each entry is mean full-validation cross-entropy in nats/token on seeds 53–68. Lower is better. The AWC baseline is shared across precisions.

| Tensors sharing moments | Complete 4-bit | Complete FP32 | Ring 4-bit | Ring FP32 |
| --- | ---: | ---: | ---: | ---: |
| None, tuned AWC | 3.56979 | 3.56979 | 3.57535 | 3.57535 |
| RMSNorm | 3.57082 | 3.57018 | 3.57474 | 3.57559 |
| Tied embedding | 3.56328 | 3.56276 | 3.57783 | 3.57731 |
| Embedding + RMSNorm | 3.56435 | 3.56302 | 3.57736 | 3.57701 |
| Attention + FFN | 3.56497 | 3.56462 | **3.56796** | **3.56851** |
| Full model | **3.55801** | **3.55749** | 3.56985 | 3.57179 |

![Paired loss reductions against each topology’s AWC baseline](figures/gains.svg)

**Complete.** Both large groups help individually. Sharing the embedding alone recovered 55.2% of the four-bit gain and 57.2% of the FP32 gain. Adding RMSNorm gave no clear benefit. At similar payload, embedding plus norms versus attention plus FFN gained 0.00062 at four bits and 0.00159 at FP32. Both intervals crossed zero. Full correction beat every subset at both precisions.

**Neighbor-only ring.** Attention and FFN sharing beat embedding plus norms on all 16 seeds at each precision, by 0.00940 [0.00771, 0.01109] at four bits and 0.00850 [0.00674, 0.01026] at FP32. The matrix-only gain over AWC was 0.00759 and 0.00719 in the two four-bit seed halves. Adding the embedding and norms to those matrices reduced the benefit.

| Ring matrix messages | Reference | Gain [95% CI] | Wins | Holm p |
| --- | --- | ---: | ---: | ---: |
| 4-bit | Tuned AWC | 0.00739 [0.00549, 0.00929] | 16/16 | <0.001 |
| 4-bit | Full 4-bit correction | 0.00189 [0.00007, 0.00371] | 11/16 | 0.0424 |
| FP32 | Tuned AWC | 0.00684 [0.00442, 0.00926] | 15/16 | <0.001 |
| FP32 | Full FP32 correction | 0.00329 [0.00130, 0.00527] | 13/16 | 0.00832 |

RMSNorm alone had no supported gain in any setting. None of the ten direct FP32 versus four-bit contrasts passed Holm adjustment. The ring and complete recipes differ in both mixing and optimizer settings, so this experiment does not isolate a cause for their different responses.

## How much does embedding plus RMSNorm recover?

The primary comparison uses AWC loss minus the loss with both groups enabled. Recovery divides that mean gain by the full correction’s mean gain at the same precision and topology. Zero means no improvement over AWC. A value above 100% means the subset had lower mean loss than full correction.

| Scheme | Gain over AWC [95% CI] | Wins | Holm p | Recovery [95% Fieller CI] |
| --- | ---: | ---: | ---: | ---: |
| Complete 4-bit | +0.00544 [0.00339, 0.00750] | 15/16 | 0.000184 | 46.2% [28.4, 65.9] |
| Complete FP32 | +0.00677 [0.00401, 0.00953] | 14/16 | 0.000309 | 55.0% [35.7, 72.5] |
| Ring 4-bit | −0.00201 [−0.00374, −0.00028] | 3/16 | 0.05094 | −36.6% [−109.8, −4.0] |
| Ring FP32 | −0.00166 [−0.00414, 0.00083] | 3/16 | 0.175 | −46.7% [−326.7, 15.4] |

The ring means favor ordinary AWC. The four-bit interval excludes zero individually, but the adjusted p-value just exceeds 0.05. Neither ring result establishes harm after adjustment. The ring’s smaller full-model gains make recovery percentages less precise, especially at FP32. The axes below use different scales.

![Share of the gain retained by each subset, with paired Fieller intervals](figures/recovery.svg)

## Communication across all eight workers

Aggregate decimal MB sent per update, including FP32 weight mixing and both moment messages. The complete graph uses all-gather for four-bit moments and all-reduce for FP32. The ring exchanges messages only with the current partner. Every transfer counts once at the sender. These are modeled payloads from packed execution.

| Scheme | AWC | RMSNorm | Embedding | Embedding + norms | Attention + FFN | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete 4-bit | 1,142.60 | 1,142.92 | 1,733.96 | 1,734.28 | 1,729.23 | 2,320.91 |
| Complete FP32 | 1,142.60 | 1,143.21 | 2,289.48 | 2,290.09 | 2,280.30 | 3,427.79 |
| Ring 4-bit | 652.91 | 652.96 | 737.39 | 737.44 | 736.72 | 821.24 |
| Ring FP32 | 652.91 | 653.26 | 1,308.27 | 1,308.62 | 1,303.03 | 1,958.74 |

On the four-bit ring, selecting the matrices cuts moment traffic by 50.2%. Sending all the weights still accounts for 652.91 MB per step. Total traffic falls from 5.114 to 4.588 TB per run. On complete, selecting the embedding and norms saves 25.3% of total four-bit traffic and costs 0.00634 nats/token versus full correction.

For context, [replicated synchronous AdamW](data/sync.csv) scored 3.55664 with FP32 gradients at 1,142.60 MB per update. Four-bit synchronous gradients with error feedback scored 3.55912 at 589.15 MB. This remains a lower-loss, lower-volume option than the best ring setting at eight workers when global communication is available.

![Full-validation loss against aggregate sent payload per update](figures/traffic.svg)

## Coverage and reproducibility

All 272 new runs completed under SLURM array 6678130 on account `naiss2026-3-205-gpu`, with training source `fafbb29`. We checked 80 archived decentralized and 32 synchronous runs, giving 384 endpoints. All used eight packed workers on one GH200, 20,403,520 parameters, C4 with the 32K tokenizer, 20 TPP, 6,227 updates, 408,092,672 training tokens and 197,411,295 validation tokens. These seeds previously informed the choice of correction strengths.

We used two-sided paired Student intervals and Holm adjustment within the six prespecified comparison families. Intervals are individual. An independent calculation reproduced all losses, traffic totals, 50 comparisons, 100 seed splits and 16 Fieller intervals. The repository README includes replay instructions.

[Means and traffic](data/means.csv) · [Paired comparisons](data/comparisons.csv) · [Recovery and residual gaps](data/recovery.csv) · [Seed halves](data/split-seeds.csv) · [Run ledger](data/trials.csv) · [Inputs](data/inputs.json) · [SLURM records](data/slurm-jobs.csv) · [Local checksums](data/sha256.json)
