# Higher-precision momentum messages and teacher oracles at 20M

**Higher precision made the momentum vote more accurate, but its validation-loss advantage over four bits remained uncertain at 20M. The exact teacher still helped.** With all eight workers voting on the ring, the eight-bit message agreed with the teacher on 95.1% of decisions, up from 88.9% at four bits. Its mean loss improved by 0.00127 nats/token, with a paired 95% interval of −0.00018 to 0.00271. The zero-floor teacher projection beat independently tuned AWC by 0.00907 on complete and 0.00737 on ring, winning all 16 seeds in each comparison.

## How did validation loss change?

These are means on the same 16 seeds (53–68). All methods trained the 20M preset for 20 TPP on 32K-vocabulary C4. Lower full-validation cross-entropy is better. The matched AWC, precision variants and teachers use the optimizer recipe previously selected for the four-bit vote. The independently tuned AWC column uses its own selected recipe. [Seed-level endpoints, settings and hashes](data/trials.csv)

| Topology and voters | Tuned AWC | Matched AWC | 4-bit | 8-bit | FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete, all eight | 3.56979 | 3.57845 | 3.57044 | 3.56988 | 3.56909 |
| Ring, all eight | 3.57535 | 3.57326 | 3.57180 | 3.57053 | 3.57165 |
| Ring, current pair | 3.57535 | 3.57326 | 3.57449 | 3.57316 | 3.57339 |

The archived one-worker synchronous AdamW winner averaged 3.55482 on selection seeds 42–44. Its mean is descriptive because it used different seeds and one worker.

## Does message precision help at fixed settings?

Each gain is the 4-bit loss minus the higher-precision loss on the same seed, in nats/token. Intervals are individual, two-sided paired 95% Student intervals. Holm p-values cover the six precision comparisons.

| Voting scope | Precision | Gain over 4-bit [95% CI] | Wins / pairs | Holm p |
| --- | --- | --- | ---: | ---: |
| Complete, all eight | 8-bit | 0.00056 [-0.00115, 0.00226] | 9/16 | 0.995 |
| Complete, all eight | FP32 | 0.00135 [-0.00035, 0.00304] | 12/16 | 0.516 |
| Ring, all eight | 8-bit | 0.00127 [-0.00018, 0.00271] | 10/16 | 0.485 |
| Ring, all eight | FP32 | 0.00015 [-0.00158, 0.00188] | 9/16 | 0.995 |
| Ring, current pair | 8-bit | 0.00132 [-0.00060, 0.00325] | 11/16 | 0.516 |
| Ring, current pair | FP32 | 0.00110 [-0.00025, 0.00244] | 9/16 | 0.516 |

All six higher-precision means were lower than their four-bit controls. The largest estimated gain was 0.00135 nats/token, and every individual interval included zero. Against independently tuned AWC, both the eight-bit and FP32 all-worker ring votes had lower loss after correction (gains of 0.00481 and 0.00370).

An exploratory recipe-matched comparison also favored the eight-bit all-worker ring vote over ordinary AWC by 0.00273 [0.00150, 0.00396]. The direct comparison with four bits measures the incremental benefit of increasing precision. [Exploratory matched-AWC contrasts](data/exploratory-precision-vs-matched.csv)

![Paired gains from higher precision and exact teacher information](figures/paired-gains.svg)

## Does the common-weight teacher still help?

Both teacher methods can consult all workers at the mean weights. Each ring teacher appears once, including when compared with neighbor-only voting. The sign gate keeps or drops each worker coordinate. The zero-floor projection can also shrink an update continuously or amplify it up to 1.682 times its local magnitude.

| Mixing | Teacher | Loss | Gain over matched AWC [95% CI] | Holm p | Gain over tuned AWC [95% CI] | Holm p |
| --- | --- | ---: | --- | ---: | --- | ---: |
| Complete | Sign gate | 3.56759 | 0.01087 [0.00912, 0.01261] | 4.43e-09 | 0.00220 [-0.00061, 0.00502] | 0.116 |
| Complete | Projection | 3.56072 | 0.01774 [0.01476, 0.02071] | 5.98e-09 | 0.00907 [0.00649, 0.01166] | 3.9e-06 |
| Ring | Sign gate | 3.56783 | 0.00544 [0.00388, 0.00700] | 4.2e-06 | 0.00752 [0.00570, 0.00934] | 1.05e-06 |
| Ring | Projection | 3.56797 | 0.00529 [0.00343, 0.00715] | 2.22e-05 | 0.00737 [0.00548, 0.00927] | 1.65e-06 |

**The benefit of exact direction depends on mixing.** On the ring, the teacher sign gate alone improved loss by 0.00382 over the all-worker FP32 vote (paired 95% CI 0.00189–0.00575). Allowing the teacher to project magnitudes yielded a gain of −0.00015 over its sign gate [−0.00140, 0.00110]. On complete, the projection gained another 0.00687 over the sign gate [0.00432, 0.00942]. The sign gate beat recipe-matched AWC on all 16 complete seeds. Its advantage over the independently tuned complete AWC recipe was uncertain.

The direction-only and magnitude-aware controls also improved on recipe-matched AWC at 10M. On complete, the sign and projection gains were 0.02390 and 0.02628 at 10M, compared with 0.01087 and 0.01774 here. On the ring, the corresponding gains were 0.01757 and 0.02627 at 10M, compared with 0.00544 and 0.00529 here. Each size used its own optimizer recipe, so these are within-size comparisons.

## How much information did quantization discard?

Each agreement rate is averaged over 16 seeds after counting active worker-coordinate decisions within each run. “FP32 vote” uses the same worker moments and voting scope on that run’s trajectory. Teacher agreement uses only nonzero teacher signs. The weighted rate weights each coordinate by the magnitude of the teacher update.

| Voting scope | Precision | Agrees with FP32 vote | Agrees with teacher | Teacher agreement, magnitude-weighted |
| --- | --- | ---: | ---: | ---: |
| Complete, all eight | 4-bit | 90.1% | 89.3% | 97.5% |
| Complete, all eight | 8-bit | 97.9% | 95.7% | 99.6% |
| Complete, all eight | FP32 | 100.0% | 97.5% | 99.7% |
| Ring, all eight | 4-bit | 90.1% | 88.9% | 97.6% |
| Ring, all eight | 8-bit | 98.1% | 95.1% | 99.5% |
| Ring, all eight | FP32 | 100.0% | 96.6% | 99.6% |
| Ring, current pair | 4-bit | 87.4% | 65.3% | 72.9% |
| Ring, current pair | 8-bit | 97.4% | 67.5% | 74.0% |
| Ring, current pair | FP32 | 100.0% | 68.6% | 74.0% |

## Coverage and reproducibility

The study ran 160 new assignments and reused 112 verified 20M endpoints. 272 of 272 endpoints were finite. Each complete model consumed 408,092,672 training tokens and scored 197,411,295 validation tokens. Training used the previously tested source revision `2a3e293` and SLURM account `naiss2026-3-205-gpu`. The finite comparison holds LR, weight decay, betas and gate warmup fixed. [Protocol](plan.md) · [All 25 planned contrasts](data/comparisons.csv) · [Mean endpoints and direction diagnostics](data/means.csv) · [Inputs](data/inputs.json) · [Scheduler receipts](data/slurm-jobs.csv) · [Independent check](checks/endpoint-audit/stdout.txt) · [Audit manifest](checks/endpoint-audit/manifest.json)

Rebuild the numerical results and figure from the repository root with the following commands.

```bash
PYTHONPATH=src:scripts .venv-x86_64/bin/python scripts/report_ca_precision_oracles_20m.py \
  runs/ca-momentum/precision-oracles-20m \
  runs/ca-adamw/oracles/momentum-vote/precision-oracles-20m
.venv-x86_64/bin/python runs/ca-adamw/oracles/momentum-vote/precision-oracles-20m/checks/matched_reference.py
```
