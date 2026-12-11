# Does higher momentum-message precision help at 20M?

Test whether quantizing a worker’s momentum to four bits limits validation quality, and whether access to an exact common-weight teacher still improves 20M C4 pretraining. Freeze each topology’s previously selected four-bit recipe and vary the information that determines the worker update.

## Runs and controls

Use the 20M preset (20,403,520 parameters), the 32,000-token TinyLlama tokenizer, 20 TPP, eight workers and C4. Train for 6,227 updates of 65,536 tokens (408,092,672 tokens), then evaluate the averaged model on 197,411,295 validation tokens. Pair seeds 53–68, model initialization, data order, local gradient clipping, AWC mixing and LR schedule with the earlier four-bit experiment. The packed GH200 backend emulates communication. All new runs use SLURM account `naiss2026-3-205-gpu`.

| Topology | Peak LR | WD | β₁ | β₂ | Gate warmup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete | 0.015625 | 0.025 | 0.9486833 | 0.9967129 | 0 updates |
| Alternating ring | 0.015625 | 0.05 | 0.9740037 | 0.9991772 | 500 updates |

The gate also requires a positive previous learning rate. The primary precision comparison holds these settings fixed, including for the neighbor and all-worker ring votes. In every momentum arm, the local optimizer keeps its FP32 first and second moments.

- **Eight-bit message.** Each step, quantize the current first moment per coordinate in tensor-local blocks of 256. Each block has an FP32 scale equal to its absolute maximum divided by 127. Round each scaled coordinate to the nearest integer, then decode and pool the messages. The four-bit control uses the same procedure with a divisor of 7.
- **FP32 momentum vote.** Pool the uncompressed first moments. Both message and FP32 arms keep a worker’s Adam direction where its sign agrees with the pooled direction and suppress opposing coordinates. Ties in a zero pooled sum use the same seeded tie rule. Complete and ring-wide voting pool eight workers. The neighbor vote pools the worker and its current partner.
- **Exact teacher sign.** At the current mean worker weights, evaluate the same minibatches, clip each worker’s gradient independently, then average the gradients. Track Adam moments of this common gradient. Keep the local Adam direction when its sign agrees with the teacher update direction and otherwise set its multiplier to zero.
- **Zero-floor teacher projection.** Use the full common-weight teacher direction. Per coordinate, choose worker multipliers in the interval from 0 to $8^{1/4}$ to place the average update as close as feasible to the teacher, with the existing minimum-variance projection. Both teacher arms consult all workers, including on the ring.

There are 96 new momentum runs (two precisions, three scopes, 16 seeds) and 64 new oracle runs (two teachers, two topologies, 16 seeds). Use the archived 4-bit and ordinary AWC trials from those same seeds. Ordinary AWC at the four-bit recipe isolates the gate’s effect. The independently tuned AWC winner supplies the practical baseline. Synchronous AdamW supplies a descriptive reference on its archived selection seeds.

## Endpoints and interpretation

The primary endpoint is full-validation cross-entropy in nats/token. Positive paired gain means that the method named as the treatment has lower loss. Report two-sided individual paired Student 95% intervals, wins and Holm-adjusted p-values within each predeclared family. A benefit requires positive mean gain, all 16 finite pairs and adjusted p ≤ 0.05.

| Comparison family | Paired comparisons |
| --- | ---: |
| 8-bit and FP32 versus 4-bit at identical settings, across three scopes | 6 |
| 8-bit and FP32 versus independently tuned AWC, across three scopes | 6 |
| Two teacher oracles versus recipe-matched ordinary AWC, across two topologies | 4 |
| Two teacher oracles versus independently tuned AWC, across two topologies | 4 |
| Teacher sign versus the three FP32 votes, and projection versus teacher sign on both topologies | 5 |

For each vote, record how often its decision agrees with an FP32 vote computed on the same local moments, and how often it agrees with the nonzero sign of the common-weight teacher. Pool counts across active coordinates, workers and updates within each run, then average rates across seeds. The common-weight teacher is used for diagnostics in momentum runs. Only the two oracle arms use it to choose updates. These tests measure precision and teacher effects at the selected settings. Per-precision optimizer optima are outside this comparison.
