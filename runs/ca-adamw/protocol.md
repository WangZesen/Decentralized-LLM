# CA-AdamW on packed C4 pretraining

The primary comparison is final full-validation loss of the averaged worker model for tuned CA-AdamW and tuned local-moment AWC, paired by training seed within vocabulary and topology. Report the size and direction of each effect, with a two-sided paired 95% Student t interval across eight fresh seeds. Loss uses natural logarithms. A gain of $g$ nats/token corresponds to $100(1-e^{-g})$ percent lower perplexity. Each reported interval applies to its individual comparison.

## Training and selection

| Vocabulary | C4 cache | Actual parameters | Updates | Training tokens | Full-validation tokens |
|---|---|---:|---:|---:|---:|
| 8,192 | C4 BPE 8,192 | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 | TinyLlama 32K | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

Each trial packs eight logical workers on one GH200 and uses complete or alternating one-peer ring mixing, BF16 model compute, FP32 worker weights and optimizer state, 512-token sequences, 128 sequences per global update, local norm clipping at 1.0, fresh data, and cosine decay after 4 TPP of warmup. The archived 10M preset supplies the same transformer body for both vocabularies. Its tied embedding changes the parameter count and the token budget. The immutable data cache identity, archived recipe hashes, and GPU training revision are in the [input manifest](campaign/inputs.json).

| Stage | Seeds | Selection rule |
|---|---|---|
| Shadow | 42 | Run the archived AWC winner with correction disabled and observation enabled in each cell. |
| LR, decay, strength | 42 | Cross LR factors ¼, ½, 1, 2 and decay factors ½, 1, 2 about each archived winner with correction strengths 0, 0.25, 0.5, 1. Strength zero uses the ordinary AWC implementation for timing. |
| Boundary | 42 | For ordinary AWC and active CA separately, double or halve an LR or decay value if the best observed recipe lies at that boundary. Test the winning combination and the adjoining grid cells once. |
| Adam betas | 42 | Advance the best two recipes in each arm and test their archived study’s beta grids. Each tokenizer’s complete and ring studies provide their own grids. |
| Correction memory and onset | 42 | Advance the top two active CA recipes. Cross beta3 of 0.9, 0.99, 0.999 with a correction warmup of 0, 100, 300, or 500 updates. |
| Finalists | 42–44 | Rank the best three in each arm by mean loss. Include the archived ordinary AWC winner. Freeze the lowest-mean recipe in each arm. |
| Held-out comparison | 45–52 | Run the frozen winners and two ablations at the CA winner’s recipe. Disable correction for one ablation. For the other, apply one multiplier per worker and transformer block with the same update norm as coordinate-wise CA on that trajectory. The tied embedding and final norm each form a separate layer. |

All screening candidates run to the same 20-TPP endpoint as confirmation. The manifests deduplicate identical recipe–seed pairs across stages and ablations. Numerical divergence is an outcome. Infrastructure failures can be retried in separate attempt directories. Ordinary AWC and CA share data ordering and initialization rules. The production BF16 path permits numerical differences between independent runs at the same seed.

After the shadow pilot, add one fresh ordinary AWC run and one uninstrumented zero-strength CA run at seed 42 in each cell. Compare these with the corresponding ordinary screen run and instrumented shadow run to measure run-to-run variability. Exclude these additional runs from recipe selection.

## Estimator diagnostics

The shadow run samples up to 64 fixed coordinates from every parameter tensor, 4,736 coordinates in each model. After each training update it accumulates the bias-corrected beta2 EMAs of the mean squared clipped gradient and of the squared mean clipped gradient. Their Adam denominator ratio is the observed-history oracle. The CA prediction at step $t$ uses the residual at the start of that step and applied-direction energy through $t-1$. The oracle includes the gradients observed at $t$. Raw diagnostic arrays are independent of the model update.

Both the spatial and temporal diagnostic predictions use full correction strength. The temporal control estimates variance from the local direction’s first and second temporal moments with beta3 = 0.99 and the same observation window. For both, report the median within-layer Spearman correlation across workers, steps and layers, mean absolute log-multiplier error on sampled coordinates, upper saturation of the spatial ratio, layer quantiles, and the fraction of oracle values above √8. Constant rank vectors have undefined correlation and are omitted from the median. The sample gives equal representation per tensor up to the sample cap.

Verify the modeled residual energy against the observed residual energy divided by unbiased cross-worker direction variance. Both sums use the same coordinates and steps. Report LR warmup, middle cosine decay, and the final tenth separately since division by the previous LR amplifies finite-precision residuals near the end. Complete mixing has coefficient 7/8. Ring calibration uses the stationary covariance of an independent unit-variance AR(1) update process propagated around the actual two-phase schedule. A separate stochastic simulation checks each phase and worker.

## Using a selected optimizer recipe

The eight YAML files in `results/configs` contain the independently tuned ordinary and CA winners. The CA fields are `optimizer.ca_gamma`, `optimizer.ca_beta3`, `optimizer.ca_warmup_steps`, `optimizer.ca_eps`, and `optimizer.ca_granularity`. Correction warmup is measured in updates, separately from the token-based LR warmup. The replay YAMLs select seed 45 and the normal project environment. From this feature branch, submit an individual recipe with a fresh output directory.

```bash
source scripts/environment.sh
account=naiss2026-4-1026-gpu "$DECENTRALIZED_PYTHON" -m decentralized_llm submit --no-local-config -c runs/ca-adamw/results/configs/8192-cmp-ca_adamw.yaml --set runtime.output_dir=runs/ca-adamw/replays/example
```

## Reproduction

From the repository root, use the project environment and a fresh sibling directory under `runs/ca-adamw`. The paper and the existing archived C4 study paths are inputs. The following commands pin the original GPU training source, create a new campaign, and render its study tables. The controller and reporting scripts come from this feature branch.

```bash
source scripts/environment.sh
replica=runs/ca-adamw/replica
"$DECENTRALIZED_PYTHON" scripts/ca_adamw_study.py prepare "$replica" 6a5ed9c
"$DECENTRALIZED_PYTHON" scripts/ca_adamw_study.py drive "$replica" --group 4 --cap 40
"$DECENTRALIZED_PYTHON" scripts/report_ca_adamw.py "$replica" --output "$replica/results" --slurm-audit
```

All Slurm submissions use `naiss2026-4-1026-gpu`. The manifests record the stages, study recipes, seed IDs, allocation receipts, and individual attempt directories. Each successful attempt retains its resolved config, training and validation logs, and final result. Peak memory is the maximum allocated by PyTorch during the training process, including preparation and evaluation. Training throughput uses the recorded training seconds, excluding validation. Midpoint consensus error is the mean worker L2 distance from the averaged weights at epoch 20 of 40.

The independent ring simulation can be regenerated with `scripts/report_ca_adamw.py "$replica" --output "$replica/results" --calibration-only` in the same project environment. The main renderer verifies every logged training source against the pinned source tree, checks each training and validation token budget, and records the result-file hashes. The Slurm audit requires access to the cluster’s accounting records.

The supplementary equal-training-time analysis uses the same fixed 1,024-block validation subset for each epoch evaluation. Within each held-out seed pair, choose the shorter cumulative training time of the two runs and linearly interpolate each run’s observed subset-loss curve at that time. Both curves follow the original 20-TPP cosine schedule. A schedule redesigned for a shorter wall-clock budget would require another experiment. The primary comparison uses final full-validation loss at equal tokens.
