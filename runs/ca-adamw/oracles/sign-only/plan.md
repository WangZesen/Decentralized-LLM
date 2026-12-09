# How much of the zero-floor teacher’s gain survives with sign alone?

Measure the fraction of the full zero-floor projection’s loss gain over correction-off decentralized AdamW that survives when a worker sees one teacher sign per coordinate. Earlier fixed-recipe gains over correction-off were 0.02925, 0.05506, 0.02628 and 0.02627 nats/token on 8,192 complete, 8,192 ring, 32,000 complete and 32,000 ring. [Zero-floor experiment](../shrinkage/results.md)

## Update and controls

For a coordinate on worker $i$, let $d_i$ be the local bias-corrected AdamW direction from clipped gradients. The teacher evaluates the students' current minibatches at their mean weights, clips each worker's gradient, averages the clipped gradients and computes the resulting Adam direction $h$. With $a^+=1$ and $q=a^-$, apply

$$z_i=\begin{cases}d_i & d_i,h\text{ have the same nonzero sign},\\q d_i & \text{otherwise}.\end{cases}$$

Mix worker weights and apply ordinary decoupled weight decay before subtracting $\eta z_i$. A zero local direction stays zero. A zero teacher direction uses the disagreement branch. The sign rule starts at the original CA correction onset when the previous LR is positive. Teacher moments accumulate from the first update.

- **Correction-off.** At $q=1$ the sign rule gives ordinary decentralized AdamW. Use the same result for duplicate mathematical recipes. Instrument the identity rule separately at the fixed recipe to measure disagreement on unattenuated trajectories.
- **Norm-matched.** At the selected sign recipe, evaluate the proposed sign update on the control’s own trajectory. For each worker and layer multiply every local direction by $\lVert z\rVert_2/\lVert d\rVert_2$, using 1 for a zero denominator. This retains the proposed layer update norm and removes coordinate selection. The tied embedding, each transformer block and final norm form separate layers.
- **Capped projection.** Compare with the full teacher using the earlier minimum-variance projection and multiplier bounds $[0,1]$. The original zero-floor teacher has bounds $[0,8^{1/4}]$ at the fixed recipe. This comparison measures the effect of allowing amplification in the projection.

## Design

Run the 10M C4 preset at 20 TPP on both original tokenizers, with eight packed workers on a GH200, complete or alternating ring mixing, context 512 and global batch 65,536 tokens. Reuse the archived initialization, seed-dependent data stream, clipping, betas, decay and onset. The averaged model is evaluated on the complete C4 validation split. All GPU allocations use `naiss2026-4-1026-gpu`.

| Vocabulary | Actual parameters | Updates | Training tokens | Validation tokens |
|---|---:|---:|---:|---:|
| 8,192 | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

Cross $q\in\{0,0.25,0.5,0.75,1\}$ with peak LR 0.0078125, 0.015625 and 0.03125 on seeds 42, 43 and 44. Also tune the capped projection and correction-off over the same LRs. Select by the lowest three-seed mean among fully finite settings per tokenizer and topology. For an exact tie prefer the larger $q$, then the lower LR. The primary selection restricts LR to 0.015625. Freeze the fixed and retuned choices before examining confirmation endpoints.

Confirm all five fixed-LR settings, each selected sign rule, its norm-matched control, the capped projection and correction-off. Use seeds 53–68 in every cell, plus 69–84 on the 8,192 ring. These seeds were held out of this tuning and were used in earlier oracle studies. Reuse audited, identical controls and both prior zero-floor teacher recipes on the same seeds. Preserve failed attempts, retry infrastructure failures and count any numerical divergences. Report paired comparisons only over complete shared seeds.

## Estimates and verification

For each cell calculate $100\,\overline{L_{\rm off}-L_{\rm sign}}/\overline{L_{\rm off}-L_{\rm zero}}$ using the same seeds for all three losses. Give paired 95% Fieller confidence sets. When the denominator cannot be resolved from zero, report the absolute gains and label the ratio uncertainty unbounded. Values below zero and above 100% are meaningful. Use paired two-sided Student intervals and Bonferroni simultaneous 95% intervals over the 16 primary fixed-recipe contrasts, four per cell. Report off minus sign, norm-matched minus sign, sign minus capped projection, and sign minus the original zero-floor teacher. Show the fixed response curve, individual paired intervals and retuned comparisons separately.

Record disagreement among nonzero local coordinates and the fraction of original absolute update magnitude removed over eligible, positive-LR steps. Sum raw observations across seeds, workers and coordinates by layer and LR phase before dividing. Check finite references for signs and exact zeros, norm matching, identity at $q=1$, CPU and CUDA implementations, captured teacher batches and checkpoint continuity. Verify endpoint hashes, configuration, seed, cache, source and SLURM account.

The pinned training source is `efd08cf`. From the project environment, use `PYTHONPATH=src:scripts python scripts/ca_sign_study.py prepare runs/ca-sign/replica --revision efd08cf`, then replace `prepare` with `drive` for submission.
