# Four-bit momentum voting on 20M C4

**At 20M, only the all-worker ring vote retained a statistically supported gain over the independently tuned AWC baseline.** It lowered mean held-out loss by 0.00355 nats/token, compared with 0.01717 at 10M. When ordinary AWC used the ring vote’s exact settings, the gain narrowed to 0.00147 and its paired 95% interval included zero.

## Held-out validation loss

Eight logical workers trained the 20,403,520-parameter model on 408,092,672 tokens. Each cell below uses seeds 53–68. Cross-entropy is in nats/token. AWC at the vote’s settings uses the same LR, WD and both betas as the voter. [Per-seed comparisons](data/paired-seeds.csv)

| Topology and voters | Independently tuned AWC | AWC at vote settings | Tuned 4-bit vote |
| --- | ---: | ---: | ---: |
| Complete, all eight | 3.56979 | 3.57845 | 3.57044 |
| Ring, all eight | 3.57535 | 3.57326 | 3.57180 |
| Ring, current pair | 3.57535 | 3.57326 | 3.57449 |

The archived single-worker synchronous AdamW winner averaged 3.55482 on selection seeds 42–44. Its seed set differs from the held-out table.

## Does the gain persist at 20M?

Mean reduction in full-validation loss relative to independently tuned AWC, in nats/token. Each model used its own optimizer search, 20 TPP and the same 16 seed numbers.

| Scope | 10M gain | 20M gain | 20M gain supported after Holm adjustment |
| --- | ---: | ---: | --- |
| Complete, all eight | 0.01025 | -0.00065 | No |
| Ring, all eight | 0.01717 | 0.00355 | Yes |
| Ring, current pair | 0.01015 | 0.00086 | No |

## Paired effects

Positive gain means lower loss with the vote. Each interval is a paired two-sided 95% Student interval. Holm correction covers three scopes within each comparator family.

| Voting scope | AWC comparator | Gain | Individual 95% CI | Vote wins / finite pairs | Holm p |
| --- | --- | ---: | --- | ---: | ---: |
| Complete, all eight | tuned | -0.00065 | [-0.00350, 0.00221] | 7/16 | 0.725 |
| Complete, all eight | matched | 0.00801 | [0.00576, 0.01027] | 16/16 | 4.98e-06 |
| Ring, all eight | tuned | 0.00355 | [0.00129, 0.00581] | 13/16 | 0.0132 |
| Ring, all eight | matched | 0.00147 | [-0.00028, 0.00321] | 11/16 | 0.188 |
| Ring, current pair | tuned | 0.00086 | [-0.00109, 0.00282] | 8/16 | 0.725 |
| Ring, current pair | matched | -0.00122 | [-0.00270, 0.00026] | 8/16 | 0.188 |

![Paired validation gains for the independently tuned and matched AWC controls](figures/paired-gains.svg)

Ordinary AWC on the ring improved from 3.57535 to 3.57326 when it used the vote’s settings. The remaining 0.00147 mean gain from enabling the all-worker vote had a 95% interval of −0.00028 to 0.00321. On complete, enabling the vote at the same settings improved loss on all 16 seeds by 0.00801 on average. The independently tuned complete AWC recipe nevertheless reached a slightly lower mean loss than the tuned vote.

Both ring votes selected identical optimizer settings. Pooling all eight messages improved loss over neighbor-only voting on 14 of 16 seeds. The mean advantage was 0.00269 nats/token (individual paired 95% interval 0.00098 to 0.00439). This descriptive comparison falls outside the two planned Holm families.

## Selection and worker agreement

| Scope | Peak LR | WD | β₁ | β₂ | Three-seed selection loss | Tuned AWC error | Matched AWC error | Vote error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete, all eight | 0.015625 | 0.025 | 0.9486833 | 0.9967129 | 3.56480 | 8.366 | 4.222 | 2.999 |
| Ring, all eight | 0.015625 | 0.05 | 0.9740037 | 0.9991772 | 3.56942 | 7.078 | 7.015 | 4.941 |
| Ring, current pair | 0.015625 | 0.05 | 0.9740037 | 0.9991772 | 3.57185 | 7.078 | 7.015 | 6.763 |

Error is the mean worker-to-average model L2 distance over 40 epoch-end checkpoints, then over seeds. The matched AWC comparison holds optimizer settings fixed and changes whether the four-bit vote is enabled. Under that control, the all-worker vote reduced mean consensus error by 29.0% on complete and 29.6% on the ring. The neighbor vote reduced it by 3.6%.

## Search coverage

| Stage | Assignments | Distinct new runs | Finite | Diverged |
| --- | ---: | ---: | ---: | ---: |
| screen | 83 | 83 | 81 | 2 |
| refine | 46 | 43 | 46 | 0 |
| finalists | 36 | 24 | 36 | 0 |
| confirmation | 112 | 112 | 112 | 0 |

Each finite endpoint completed 6,227 updates and scored 197,411,295 validation tokens. Source revision `2a3e2937b53c`, SLURM account `naiss2026-3-205-gpu`. [Study protocol](plan.md) · [Trial ledger](data/trials.csv) · [Scheduler receipts](data/slurm-jobs.csv) · [Selected recipes](data/selections.csv) · [Paired effects](data/comparisons.csv)

The endpoint audit reconstructed all three selected recipes and verified both paired comparisons from the raw trials. [Independent audit](checks/endpoint-audit/stdout.txt) · [Audit manifest](checks/endpoint-audit/manifest.json) · [GPU regression checks](checks/gpu-check.txt)

The frozen protocol, trial manifests and source hashes are in the [campaign inputs](data/inputs.json). Regenerate the numerical tables and figure from the repository root with the following command.

```bash
PYTHONPATH=src:scripts .venv-x86_64/bin/python scripts/report_ca_message4_20m.py \
  runs/ca-momentum/tuning-20m-32000-message4 \
  runs/ca-adamw/oracles/momentum-vote/tuning-20m-32000-message4
```
