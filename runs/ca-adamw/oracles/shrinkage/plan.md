# Does shrinking local AdamW updates improve pretraining?

Measure the additional full-validation loss gain from letting each worker attenuate its coordinate-wise AdamW direction. The earlier floor-1 teacher projection beat communication-estimated CA in all four packed C4 setups. The teacher still fell outside its feasible interval on 64–70% of coordinate-steps after LR warmup. This experiment tests how often a lower floor helps match the teacher and whether that translates into lower loss after training. [Earlier results](../results.md) · [Oracle and teacher definitions](../plan.md)

## Multiplier and update

Let $d_i$ be worker $i$'s bias-corrected local AdamW direction after local gradient clipping. The coordinate update is $x_i^+=(1-\eta\lambda)(W_tx)_i-\eta a_i d_i$, with decay on weight matrices. The allowed range is $L\le a_i\le A$, with $A=8^{\gamma/2}$. Compare $L=1$, $L=1/A$, and $L=0$. Each range preserves the sign of a local direction. During correction warmup, after a zero previous learning rate, or with zero strength, the multiplier is 1.

- **Teacher projection.** Compute the teacher AdamW direction $h$ from gradients of the same training minibatches evaluated at the mean student weights. Clip each worker gradient before averaging. For signed bounds $l_i=\min(Ld_i,Ad_i)$ and $u_i=\max(Ld_i,Ad_i)$, the nearest achievable mean update is $\mathrm{clip}(h,\bar l,\bar u)$. Choose the minimum-variance worker assignment attaining that mean using the existing water-level projection. A zero floor allows exact suppression.
- **Worker-denominator oracle.** Let $r_i=(\sqrt{\hat v_i}+\epsilon)/(\sqrt{\hat s}+\epsilon)$, where $v_i$ tracks local squared gradients and $s$ tracks the squared mean gradient at the workers' own weights. Apply $a_i=\mathrm{clip}(r_i^\gamma,L,A)$. The zero floor removes the lower clamp on a positive ratio.

## Paired C4 experiments

Use the 10M model preset, eight packed workers on one GH200, complete and alternating one-peer ring mixing, BF16 model compute, FP32 master parameters and local clipping at norm 1. Context is 512, global batch size is 65,536 tokens, and the cosine LR schedule warms up for 4 tokens per parameter (TPP). Every scientific run trains to 20 TPP and evaluates the averaged model on the complete C4 validation split.

| Vocabulary | Actual parameters | Updates | Unique training tokens | Full-validation tokens |
|---|---:|---:|---:|---:|
| 8,192 | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

**Fixed recipes.** Test both methods at the original CA recipe ($\gamma=0.5$, peak LR 0.015625, $A=1.682$, $1/A=0.595$) and at the previously selected teacher-projection recipe ($\gamma=1$, $A=2.828$, $1/A=0.354$). The latter uses peak LR 0.0078125 on 32,000 complete and 0.015625 elsewhere. Within each method, cell and recipe the multiplier floor is the only intervention. Reuse an archived floor-1 result only when recipe, seed, tokenizer, topology and endpoint match. Run missing floor-1 controls on the new pinned tree.

**Retuning.** Independently for every method, floor and cell, screen LR factors ½, 1, 2 around the original CA LR and strengths 0.25, 0.5, 1 on seed 42. Advance the top three finite settings to seeds 42–44 and freeze the lowest mean loss among settings with three finite outcomes. Ties follow deterministic sorted recipe order. Decay, betas and correction onset follow the original recipe. Publish the selection manifest before examining confirmation losses.

**Confirmation.** Pair all fixed and selected recipes on seeds 53–68, with 69–84 added for the 8,192 ring. These are the earlier study's confirmation seeds. Each curve and interval is conditional on the specified recipes and these seed populations. Identical runs are reused across comparisons. Preserve the terminal status of numerical divergences, retry infrastructure failures separately, and give the number of complete pairs for each effect.

## Outcomes and checks

For each floor below 1, report mean paired gain (floor-1 loss minus candidate loss), wins, perplexity change $100(1-e^{-g})$ and a two-sided paired 95% Student interval. Give Bonferroni simultaneous 95% intervals across 32 primary comparisons (two methods, four cells, two fixed recipes, two candidate floors). Show zero versus reciprocal directly. Report tuned comparisons separately. A gain of 0.01005 nats/token corresponds to approximately 1% lower perplexity.

During eligible updates with a positive current LR, count nonzero local directions, those with smaller applied magnitudes, and those set to exactly zero. Measure removed magnitude as $\sum_{i,j,t} (|d|-|a d|)_+/\sum_{i,j,t}|d|$. On each shrink-enabled teacher trajectory, compare the squared error of the applied mean with the analytic error of the nearest floor-1 mean using the same teacher, directions and upper cap. Sum raw statistics by layer and LR phase before forming ratios. This diagnostic bounds one-step teacher mismatch on the observed trajectory. The controlled training runs measure downstream loss.

Compare the projection with independent box-face enumeration. Check signed and zero directions, disabled correction, numerics across CPU and CUDA, and checkpoint/capture continuity. Verify each reported run's code digest, account, recipe, C4 cache identity, token budget, seed and full-validation endpoint.

## Reproduction

The GPU training code is pinned at `2429d5d` on `feat/ca-oracle-shrinkage`. The control campaign and its audited trial ledger are inputs. From the project environment, use a fresh sibling of `runs/ca-shrinkage/campaign`. The driver submits every array to `naiss2026-4-1026-gpu`.

```bash
PYTHONPATH=src:scripts python scripts/ca_shrinkage_study.py prepare runs/ca-shrinkage/replica --revision 2429d5d
PYTHONPATH=src:scripts python scripts/ca_shrinkage_study.py drive runs/ca-shrinkage/replica
PYTHONPATH=src:scripts python scripts/report_ca_shrinkage.py runs/ca-shrinkage/replica --out runs/ca-shrinkage/replica/report
```
