# Communication-aware AdamW on C4 pretraining

**CA-AdamW produced a modest equal-token gain on the 32K ring. Its broader value depended on the training budget.** In eight fresh C4 training seeds it lowered full-validation loss on the 32K ring by 0.00989 nats/token, equivalent to 0.98% lower perplexity. A smaller gain appeared on 8,192 complete. The other two setups had intervals spanning zero. At equal active training time, ordinary AdamW achieved lower mean validation loss in all four setups.

The two model variants use the same 10M transformer preset with tied embeddings. At 20 tokens per parameter, the 8,192-vocabulary model trained 5.26M parameters on 105.25M tokens and the 32,000-vocabulary model trained 9.83M parameters on 196.67M tokens. Each run packed eight logical workers on one GH200. The results characterize these C4 models and this implementation. Physical multi-node communication and larger-model scaling require separate measurements. [Protocol and reproduction commands](protocol.md)

## Held-out full-validation loss at equal tokens

Both optimizers used adapt-while-combine (AWC) and independently tuned recipes. The table compares the averaged worker model at the same final training step. Positive gain means lower CA loss. Each interval is a paired two-sided 95% Student interval across seeds 45–52, conditional on the frozen recipes. The perplexity column converts the mean paired log-loss gain into a relative reduction.

| Vocabulary | Topology | Tuned ordinary AdamW | CA-AdamW | Gain in nats/token [95% CI] | Lower perplexity | CA wins |
|---|---|---:|---:|---:|---:|---:|
| 8,192 | Complete | 3.96693 | 3.95944 | +0.00750 [+0.00205, +0.01294] | 0.75% | 6/8 |
| 8,192 | Ring | 3.98601 | 3.98297 | +0.00304 [−0.01149, +0.01758] | 0.30% | 5/8 |
| 32,000 | Complete | 3.89372 | 3.89315 | +0.00058 [−0.00348, +0.00463] | 0.06% | 5/8 |
| 32,000 | Ring | 3.92041 | 3.91052 | +0.00989 [+0.00380, +0.01598] | 0.98% | 7/8 |

The 32K ring result also survives a sensitivity check that accounts for all four primary comparisons. Its Bonferroni simultaneous 95% interval is [+0.00130, +0.01848]. On 8,192 complete the adjusted interval widens to [−0.00019, +0.01518]. The 8,192 ring estimate is the least precise. At 32K complete, the upper limit of the individual interval is 0.00463 nats/token, or about 0.46% lower perplexity. [All paired seed results](results/paired-seeds.csv) · [Effects and intervals](results/paired-effects.csv)

## How much came from coordinate-wise correction?

The first control keeps the CA winner’s LR, weight decay and Adam betas and disables the correction. The second computes the same corrected update norm for each worker and layer on its own trajectory, then applies one scalar multiplier to the whole layer. Both comparisons use the same eight fresh seeds. Positive gain favors coordinate-wise CA.

| Vocabulary | Topology | Gain over correction off [95% CI] | Gain over norm-matched layer correction [95% CI] |
|---|---|---:|---:|
| 8,192 | Complete | +0.00933 [+0.00469, +0.01397] | +0.00317 [−0.00222, +0.00856] |
| 8,192 | Ring | +0.01412 [+0.00900, +0.01924] | −0.00527 [−0.01704, +0.00651] |
| 32,000 | Complete | +0.00239 [−0.00341, +0.00819] | −0.00027 [−0.00399, +0.00344] |
| 32,000 | Ring | +0.00627 [+0.00292, +0.00962] | +0.00422 [+0.00138, +0.00705] |

The 32K ring supplies the clearest evidence for using the coordinate information. CA beat both controls in seven of eight seed pairs and beat independently tuned ordinary AWC. On the 8,192 ring it beat the correction-off recipe on all eight seeds, yet its gain over tuned AWC was only 0.00304 and uncertain. Retuning the ordinary optimizer therefore matters when assessing the proposed estimator. On 8,192 complete, the layer comparison leaves the contribution of coordinate detail unresolved. [Ablation estimates and individual intervals](results/paired-effects.csv)

![Paired full-validation loss gains with 95% intervals for tuned ordinary AWC, correction off at the CA recipe, and the layer-wise norm-matched correction.](results/paired-effects.svg)

## Training speed, memory and disagreement

| Vocabulary | Topology | Million training tokens/s, ordinary / CA | Throughput change | Peak GiB, ordinary / CA | Gain at equal training time [95% CI] |
|---|---|---:|---:|---:|---:|
| 8,192 | Complete | 3.882 / 3.569 | −8.06% | 7.52 / 8.15 | −0.00875 [−0.01532, −0.00218] |
| 8,192 | Ring | 4.003 / 3.650 | −8.83% | 7.52 / 8.15 | −0.01602 [−0.02953, −0.00251] |
| 32,000 | Complete | 2.490 / 2.239 | −10.08% | 14.49 / 15.66 | −0.01554 [−0.02110, −0.00997] |
| 32,000 | Ring | 2.560 / 2.260 | −11.73% | 14.49 / 15.66 | −0.01352 [−0.01968, −0.00735] |

At the time ordinary AWC completed 40 virtual epochs, CA had reached 35.3–36.7 epochs on average under the same 20-TPP cosine schedule. We interpolated the two observed curves on the same fixed 524,288-token validation subset at the shorter training time in each seed pair. At equal tokens this subset reproduced the full-validation pattern, with gains of +0.00741, +0.00292, +0.00025 and +0.00929 in table order. At equal time ordinary AWC led in 31 of 32 paired observations. With a fixed token budget, the strongest case for CA is the 32K ring. With a fixed GH200 training-time budget and the tested schedule, ordinary AWC is the better choice across these runs. [Per-seed time comparison](results/equal-training-time.csv) · [Equal-time effects and same-subset endpoint check](results/equal-training-time-summary.csv)

Mid-training disagreement also depended on the selected recipe. On the ring, the mean worker L2 distance from the averaged weights fell from 14.81 to 12.10 at 8,192 and from 20.28 to 10.90 at 32K. On complete it rose from 3.42 to 5.62 at 8,192 and fell from 8.26 to 6.87 at 32K. All complete runs in the primary comparison reported zero final disagreement. On the ring, mean final distances ranged from 0.00011 to 0.00047. These comparisons include the changes in optimizer hyperparameters listed below. [Training throughput, allocated memory and consensus error](results/performance.csv)

## What the communicated parameters reveal

With complete mixing and decay applied to the mixed model, a worker’s local weights minus the mixed weights, divided by the previous LR, recover the mean previous applied direction minus that worker’s direction. Turning this update disagreement into an estimate of *gradient* noise requires stable local denominators and a model of temporal correlation. On the ring, the residual also contains disagreement from earlier steps. [Research note, §§3–6](CA-AdamW_Research_Note.pdf)

The implementation keeps two additional FP32 values per worker and parameter coordinate. They track squared residuals and squared applied directions over matched windows. After warmup, their ratio sets a multiplier on the local Adam direction. The multiplier ranges from 1 to 8<sup>γ/2</sup>, so strengths of 0.25, 0.5 and 1 cap the increase at 1.30×, 1.68× and 2.83×. Weight decay acts on the mixed weights. All optimizer observations use the existing parameter exchange. [PyTorch reference](../../src/decentralized_llm/algorithms/packed_adamw.py) · [Captured CUDA implementation](../../src/decentralized_llm/execution/cuda/packed_optimizer.py)

On the shadow trajectories, the communication statistic contained information about which coordinates needed a larger correction. Its within-layer rank correlations were positive in all four cells and fell as training progressed. Most coordinates received a large inferred multiplier. After the first 100 updates, the median estimate was 2.76–2.81 at full strength, close to the maximum of 2.83. Applying the estimated multiplier brought the log-scale estimate closer to the gradient oracle than either the temporal control or a constant multiplier of √8. Scalar LR tuning matters because much of that gain in scale can also be obtained by increasing every coordinate’s step.

| Vocabulary | Topology | Spatial rank correlation | Temporal rank correlation | Mean absolute log error, spatial / temporal / √8 | Median inferred / oracle | At cap | Oracle above √8 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8,192 | Complete | 0.177 | −0.018 | 0.149 / 0.168 / 0.180 | 2.80 / 2.48 | 31.3% | 10.3% |
| 8,192 | Ring | 0.160 | −0.019 | 0.090 / 0.111 / 0.119 | 2.76 / 2.60 | 29.7% | 15.2% |
| 32,000 | Complete | 0.120 | −0.024 | 0.168 / 0.179 / 0.190 | 2.81 / 2.46 | 36.6% | 4.2% |
| 32,000 | Ring | 0.142 | −0.027 | 0.104 / 0.123 / 0.132 | 2.78 / 2.58 | 33.2% | 6.6% |

Each cell uses one shadow trajectory at its archived AWC winner. The oracle uses the same clipped local gradients that drove training. The estimates shown are at full strength. The experiment sweeps the applied strength separately. Above-cap oracle values occurred on 4–15% of sampled coordinate–time pairs. The population bound therefore excluded some realized values even before estimation error. [Shadow statistics](results/shadow-summary.csv) · [Per-layer correlations, saturation, and quantiles](results/shadow-layers.csv)

![Within-layer rank correlations of the spatial and temporal estimators with the observed-gradient oracle from LR warmup through late decay.](results/shadow-correlations.svg)

**Ring calibration varied over training.** At the shadow recipe’s β₁ of 0.94868, the stationary two-phase model predicts 2.384 units of residual energy per unit of worker-direction variance. An independent AR(1) simulation checked all five β₁ values in the searches, both phases, and all eight workers. Its largest relative error was 0.93%. On real C4 gradients the measured coefficient was 0.74–0.83 in LR warmup and 2.19–2.21 in middle decay. Complete mixing matched its theoretical 0.875 throughout those two intervals. Measurements near the end were sensitive to division by a very small LR. In the 8,192 ring run the final-tenth coefficient was 155.9 including the final observation and 3.80 with it omitted. The corresponding 32K values were 128.4 and 17.8. The multiplier remained bounded throughout. [Calibration simulation by worker and phase](results/ring-calibration.csv) · [Training-window measurements](results/shadow-summary.csv)

## Starting recipes and repeatability

The archived three-seed ordinary AWC means were 3.97098 and 3.99064 for 8,192 complete and ring, and 3.89099 and 3.91147 for 32K complete and ring. Sharing the second moment before the step had lowered those losses by 0.02640, 0.01057, 0.00783, and 0.01564, respectively. It supplied a reason to test whether communication-derived statistics could recover some of that improvement using the existing weight exchange. The archived one-worker synchronous means were 3.95602 and 3.86547. More recent packed, clipping-matched studies reached 3.92216 and 3.86391 at the two vocabularies. Those figures describe historical winners on seeds 42–44. [Archived controls and source studies](results/archived-references.csv)

Two ordinary AWC runs on seed 42, with identical recipes, differed in full-validation loss by 0.00439 and 0.01712 at 8,192 complete and ring, and 0.00959 and 0.00230 at 32K complete and ring. The uninstrumented zero-strength CA and shadow runs differed by 0.00071–0.01945 across the four setups. On identical inputs, the captured zero-strength kernel matched ordinary AdamW weights exactly in the replay test. The training runs used the archived nondeterministic BF16 execution policy, so a single fixed seed does not isolate a small optimizer effect. [All repeatability measurements](results/repeatability.csv)

## Learning-rate and correction-strength screen

On seed 42, with the archived Adam betas held fixed, the lowest 8,192 losses used strength 0.5 on complete and 0.25 on ring, improving on the best ordinary screen results by 0.0122 and 0.0083 nats/token. At 32K, the analogous active recipes trailed by 0.0053 and 0.0014. Full strength shifted the preferred scalar LR downward on both 8,192 topologies. The beta search retained the same seed-42 leader in each arm. The heat map shows the best full-validation loss over weight decay at each LR and strength. White marks the best value in each panel and the darkest blue marks losses at least 0.08 nats above it. [Screen values and selected weight decay](results/lr-strength-screen.csv)

![Seed-42 final validation loss at every peak LR and correction strength, taking the lowest loss across the three screened weight decays in each cell.](results/lr-strength-screen.svg)

## Recipes selected before confirmation

Each tuning candidate ran for the full 20 TPP. There were 192 LR/decay/strength trials, three additional boundary trials, 368 additional Adam beta trials and 88 additional correction-memory/warmup trials. Twenty-five finalist recipes had three-seed means, using 50 new runs and 25 seed-42 results. Selection used seeds 42–44 exclusively. The selected CA recipe led the selected ordinary AWC recipe by 0.01644 and 0.01087 nats/token at 8,192 complete and ring. It trailed by 0.00311 and 0.00162 at 32K complete and ring. These means describe selection on the tuning seeds. [Finalist rankings](results/finalist-rankings.csv) · [Frozen confirmation manifest](campaign/manifests/holdout.json)

| Vocabulary | Topology | Optimizer | Peak LR | Weight decay | β₁ | β₂ | Strength γ | Memory β₃ | Correction warmup in steps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | Complete | Ordinary AWC | 1/64 | 0.20 | 0.948683 | 0.986916 | — | — | — |
| 8,192 | Complete | CA | 1/64 | 0.40 | 0.948683 | 0.986916 | 0.5 | 0.999 | 100 |
| 8,192 | Ring | Ordinary AWC | 1/32 | 0.20 | 0.948683 | 0.986916 | — | — | — |
| 8,192 | Ring | CA | 1/64 | 0.40 | 0.948683 | 0.986916 | 0.5 | 0.999 | 300 |
| 32,000 | Complete | Ordinary AWC | 1/32 | 0.05 | 0.948683 | 0.996713 | — | — | — |
| 32,000 | Complete | CA | 1/64 | 0.10 | 0.948683 | 0.996713 | 0.5 | 0.99 | 0 |
| 32,000 | Ring | Ordinary AWC | 1/32 | 0.10 | 0.948683 | 0.999949 | — | — | — |
| 32,000 | Ring | CA | 1/64 | 0.10 | 0.974004 | 0.996713 | 0.5 | 0.9 | 500 |

The vocabulary change altered both the preferred correction memory and its onset on the ring. All four CA winners used the same peak LR and strength. Full-precision settings and ready-to-run YAMLs are available for both optimizers. [All selected recipes and controls](results/selected-recipes.json) · [Replay configurations](results/configs)

## Implementation checks

The numerical tests compare the reference and fused implementations to the update equations, including zero LR, correction warmup, layer multipliers, resumed optimizer state, and nonfinite gradients. A captured replay with correction disabled matched ordinary AdamW weights bit for bit on identical buffers. A separate CPU test interrupted training and resumed through the regular entry point, reproducing the uninterrupted final state. The targeted suite on GH200 passed 41 tests. Across the four CPU regression shards, 1,491 tests passed and three were skipped. One shard required a fix to packed Muon checkpoint compatibility and its legacy optimizer schema test. The additional end-to-end resume test passed separately. [Optimizer tests](../../tests/test_ca_adamw.py) · [GH200 test output](campaign/slurm/replay-6366158.log) · [Verification allocation records](campaign/check-jobs.json)

The campaign completed 841 unique full-budget trials on their first attempts, including the four shadow runs, eight repeatability controls, and 128 held-out runs. Slurm recorded 24.15 allocated GH200-hours including checks, across 320 allocation records, all on `naiss2026-4-1026-gpu`. Two verification jobs needed reruns. The CPU shard passed after the compatibility fix, and the ring simulation passed after removing an optional reporting dependency. Each trial’s data cache, seed, endpoint and frozen training source were verified. The trial index includes hashes for configs, metrics, outcome receipts, final results and sampled shadow arrays. Raw training artifacts are retained under `campaign/trials/<id>/<attempt>`. [Trial index and artifact hashes](results/trials.csv) · [Slurm account and task outcomes](results/slurm-jobs.csv) · [Source and baseline manifest](campaign/inputs.json)
