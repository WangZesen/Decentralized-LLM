# Which ring layers benefit from independent tuning?

**Attention + FFN remains the better place to share moments.** On 16 fresh seeds it beat tuned ring AWC by 0.00905 nats/token. Much weaker correction made embedding-only sharing useful too, with a gain of 0.00303. Only the embedding showed a clear improvement over its own original recipe.

## What won

We tuned the two four-bit methods separately. Both kept the original peak LR of 0.015625 and weight decay of 0.05. They selected very different amounts of moment exchange with the current ring partner.

| Recipe | β₁ | β₂ | α for momentum | η for variance |
| --- | ---: | ---: | ---: | ---: |
| Original for both groups | 0.97400375 | 0.99979424 | 1/2 | 1 |
| Attention + FFN only | **0.94868330** | **0.99989711** | **1** | **1** |
| Tied embedding only | **0.97400375** | **0.99917721** | **1/32** | **1/16** |

The momentum correction adds α/2 times the difference between decoded peer and self momentum. Variance moves η/2 of the way from local variance to decoded peer variance. Thus the winning embedding recipe multiplies these differences by just 1/64 and 1/32. The attention and FFN recipe uses 1/2 for both. Corrected momentum carries forward, while the variance correction applies only to the current step. All parameters still participate in FP32 weight mixing.

## Fresh confirmation on seeds 69–84

Mean loss on the full C4 validation set is in nats/token. Lower is better. The independently tuned AWC reference scored **3.57518**. Positive gain is the reference loss minus the selected method's loss. Intervals are individual paired 95% Student intervals.

| Method | Original loss | Tuned loss | Gain from tuning [95% CI] | Wins | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention + FFN | 3.56779 | **3.56613** | +0.00166 [−0.00058, +0.00390] | 9/16 | 0.135 |
| Embedding | 3.57673 | **3.57215** | +0.00457 [+0.00312, +0.00603] | 14/16 | 0.000014 |

**Head to head**, attention + FFN beat embedding on every seed by an average of 0.00603 [0.00386, 0.00819]. The two methods send nearly equal payloads, 736.72 and 737.39 MB per update across all eight workers. These are modeled message sizes in packed training, including FP32 weights, both four-bit streams and scales.

| Selected method | AWC reference | AWC loss | Gain over AWC [95% CI] | Wins | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Attention + FFN | Independently tuned | 3.57518 | +0.00905 [0.00659, 0.01152] | 16/16 | 0.0000023 |
| Embedding | Independently tuned | 3.57518 | +0.00303 [0.00161, 0.00444] | 16/16 | 0.00038 |
| Attention + FFN | Same optimizer as selected method | 3.58342 | +0.01729 [0.01544, 0.01913] | 16/16 | <0.000001 |
| Embedding | Same optimizer as selected method | 3.57431 | +0.00216 [0.00066, 0.00366] | 14/16 | 0.0078 |

Ordinary AWC performed poorly with the attention and FFN betas. This explains the large matched comparison. Use the 0.00905 gain against independently tuned AWC when deciding between methods.

## What changed the loss?

We also trained each group at its chosen optimizer with the original correction strengths. This measures the effect of changing betas first and strengths second. The two increments sum to the total tuning gain, subject to rounding. Their sizes can depend on the order.

![Paired gains for each tuning step and against two AWC references](figures/paired-gains.svg)

Each dot is one paired seed. Diamonds and bars show means and 95% intervals. The top row is the total change. The next two rows separate the effects of the two steps.

* **Attention + FFN.** Changing betas alone raised loss by 0.00206, an uncertain change. At the new betas, raising α from 1/2 to 1 lowered loss by 0.00372 [0.00209, 0.00536]. The net gain over the original remains uncertain.
* **Embedding.** Changing β₂ alone improved loss by only 0.00005. Weakening both corrections then lowered it by 0.00452 [0.00271, 0.00634]. The experiment leaves open how much each stream contributed.
* **Worker agreement.** Mean worker-to-average L2 distance over 40 checkpoints increased from 5.05 to 6.48 for attention + FFN and from 5.87 to 6.90 for embedding. Lower disagreement alone would have picked the original settings in both cases.

## Comparison with earlier experiments

These are separate paired means on seeds 53–68, which informed the [original layer study](../layer-moments-20m/results.md). Only the two frozen winners were newly run on this panel. The remaining controls come from the earlier studies.

| Method | Validation loss | Aggregate MB sent per update |
| --- | ---: | ---: |
| Synchronous FP32 | 3.55664 | 1,142.60 |
| Synchronous four-bit gradients with error feedback | 3.55912 | 589.15 |
| Ring AWC | 3.57535 | 652.91 |
| Ring full-model four-bit correction | 3.56985 | 821.24 |
| Ring attention + FFN, original | 3.56796 | 736.72 |
| Ring attention + FFN, tuned | **3.56671** | 736.72 |
| Ring embedding, original | 3.57783 | 737.39 |
| Ring embedding, tuned | 3.57394 | 737.39 |

On this panel the attention and FFN winner beat full-model correction by 0.00314 [0.00097, 0.00532] and trailed four-bit synchronous training by 0.00759. The embedding winner improved on its original by 0.00390 but its gain over AWC was smaller and uncertain at 0.00141 [−0.00031, 0.00313].

## Search and evidence

All **414 new assignments** finished with finite loss under SLURM account `naiss2026-3-205-gpu`. Each trained a 20.40M-parameter model with the 32K tokenizer for 20 TPP, using eight packed workers and 6,227 updates. We scored the averaged model on all 197,411,295 validation tokens.

* Seed 42 covered 54 joint learning-rate, decay and strength settings per group. Beta grids and local refinements added 36 attention and FFN recipes and 38 embedding recipes.
* Seven finalists per group ran on seeds 43–46, including the original. The selected means were 3.56435 and 3.57331. We froze both choices before confirmation. The attention and FFN winner used the largest tested β₂, so the search leaves the upper boundary unresolved.
* Confirmation used 144 fresh runs across nine settings and 32 runs on the earlier seeds. We checked 64 archived ring and 32 synchronous controls. Holm corrections apply separately to the two methods for each comparison family.

[Protocol and equations](plan.md) · [Finalist rankings](data/finalists.csv) · [Exact recipes and provenance](data/inputs.json) · [Loss and traffic](data/means.csv) · [Paired seeds](data/paired-seeds.csv) · [All comparisons](data/comparisons.csv) · [Ring trials](data/trials.csv) · [Synchronous controls](data/sync.csv) · [SLURM ledger](data/slurm-jobs.csv) · [Checksums](data/sha256.json)

The campaign used `scripts/ca_ring_layer_tuning_20m.py` at commit `833fa6a`. From the repository root, replay the paired comparisons and figure with `python scripts/report_ca_ring_layer_tuning_20m.py runs/ca-adamw/ring-layer-tuning-20m`. Add `--root runs/ca-momentum/ring-layer-tuning-20m` to recheck the underlying runs and scheduler records.
