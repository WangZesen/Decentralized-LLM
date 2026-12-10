# Can workers recover a useful common direction from low-precision momentum?

The previous sign-count vote had access to every worker and still left much of the exact teacher’s loss gain unrecovered. Each worker’s Adam denominator is positive, so simply taking the majority of first-moment signs reproduces the majority of update signs. We test whether the magnitudes of first moments identify a better direction and how much precision those magnitudes need. [Earlier sign-accuracy results](../sign-accuracy/results.md)

## Update and controls

For worker $i$, let $g_i$ be the current clipped gradient, $m_i=\beta_1m_{i,\mathrm{prev}}+(1-\beta_1)g_i$ its first moment and $d_i$ its bias-corrected Adam direction. In each coordinate choose $s=\operatorname{sign}(\sum_{k\in G}x_k)$ and apply $z_i=d_i\,\mathbf1\{\operatorname{sign}(d_i)=s\}$. This fixes $a^+=1$ and $a^-=0$. Apply the gate at the tuned CA onset and preserve mixing, decoupled weight decay, betas and the student Adam moment recurrences. All gate arms use peak LR 0.015625. Ordinary AdamW uses the archived comparator recipe.

| Vote source | Quantity pooled within the group |
|---|---|
| Sign count | Unit signs of the local update, with zeros abstaining |
| Pooled Adam directions | FP32 $d_i$, including worker-specific normalization |
| Pooled momentum | FP32 $m_i$ |
| Quantized message | Decode $Q_b(m_i)$ afresh at each step |
| Quantized recurrence | Decode the stored shadow $\tilde m_i=Q_b(\beta_1\tilde m_{i,\mathrm{prev}}+(1-\beta_1)g_i)$. Initialize at zero and advance from the first optimizer step, including warmup. |

Global groups use all eight workers. On the ring also test each worker and its current reciprocal mixing partner. Report ring-global as a nonlocal oracle and ring-pair as the neighbor-only alternative. An exactly tied vote uses one seeded fair draw per coordinate, step and group, shared across that group and across its candidate and exact reference. Monitor a separate teacher using the same minibatches at the workers’ mean weights, independently clipped gradients and a common Adam direction $h$. The ordinary and exact-teacher-sign runs anchor achieved loss.

## Quantization and scoring

Quantize separately within each worker and parameter tensor, in contiguous 256-coordinate blocks. At one bit send signed mean absolute magnitude with one FP32 scale per block. A zero input in a nonzero block draws a seeded fair sign. For $b=2,4,8$, set $K=2^{b-1}-1$, $c=\max|x|/K$, and decode to $c\,\mathrm{round}_{\rm even}(x/c)$ clipped to levels $[-K,K]$. A zero scale decodes the whole block to zero. Two bits use three levels. Pool decoded FP32 values. Pack recurrent codes into bytes and store FP32 scales. Count the scale and tensor-tail padding in effective payload. Report message payload as an equivalent encoded representation in this packed experiment. The optimizer first and second moments stay FP32.

Count candidate agreement with (i) the scoped FP32 vote on the candidate's own trajectory and (ii) the common teacher on its nonzero coordinates. Compute both coordinate and $|h|$-weighted rates. Record candidate and FP32 ties, surviving directions, and flips from FP32 in five bins of $|\sum m|/\sum|m|$ with zero-denominator margin zero. The bins are zero, $(0,.05]$, $(.05,.20]$, $(.20,.50]$ and $(.50,1]$. Aggregate additive numerators and denominators by layer and training phase on active positive-LR steps. Each worker-coordinate contributes one gate decision.

## Frozen experiment and inference

Train the 10M preset on C4 at 20 TPP, eight workers packed on one GH200, context 512 and global batch 65,536 tokens. Use complete and alternating-ring mixing with both tokenizers. Use seeds 53–68 everywhere and 69–84 additionally on the 8,192 ring. The primary endpoint is full-validation cross-entropy of the averaged model in nats/token. All allocations use `naiss2026-4-1026-gpu`. Reuse 240 audited ordinary, global-count and perfect-teacher endpoints and run 1,328 new treatments. This yields 80 global and 48 additional ring-pair cell–seed observations per treatment. Fix all arms before examining new endpoints.

| Vocabulary | Actual parameters | Updates | Unique training tokens | Full-validation tokens |
|---|---:|---:|---:|---:|
| 8,192 | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

Let $G_x=L_{\rm ordinary}-L_x$ on a common seed. Within each of six scope–setup combinations, test the nine momentum treatments (FP32 and four bit widths at each of two quantization sites) against ordinary and the scoped sign count. For each of eight compressed arms additionally test $E[G_q-0.90G_{\rm FP32}]>0$. Use one-sided paired Student tests and one Holm family at 0.05 over all $6(2\times9+8)=156$ hypotheses. Report individual two-sided 95% paired Student intervals and 95% paired Fieller confidence sets for gain retained. The lowest supported tested precision at each site must beat both controls, clear 90% retention, and have a demonstrably positive FP32 gain over ordinary. Require all assigned seeds for a support claim. Report partial pairs and divergences explicitly. Pooled Adam directions, the exact teacher, and across-scope comparisons are descriptive controls.

Check block tails, ties, quantizer levels, bit packing, warmup, checkpoint continuation and captured training against the eager reference. Verify every endpoint, token budget, frozen source, scheduler receipt and diagnostics file. Recompute the paired tests, multiple-testing adjustment and precision decisions from raw validation records independently.
