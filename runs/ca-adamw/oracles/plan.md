# How much headroom does CA-AdamW have?

Can better information improve the denominator correction in decentralized AdamW? How closely can a bounded multiplier reproduce the AdamW direction at the average worker weights? We test both questions in closed-loop C4 pretraining. Each oracle changes the update at every eligible step and thereby changes all subsequent gradients. The earlier study found small validation gains and weak rank correlation between the communication estimate and a sampled denominator target. [Earlier experiment](../results.md) · [Research note](../CA-AdamW_Research_Note.pdf)

## Updates and information available

Write $N=8$, $x_i$ for worker $i$'s pre-mix weights, $W_t$ for its doubly stochastic mixing matrix, and $g_i$ for the gradient of its local mean loss, clipped to norm 1. All moment operations below act coordinate by coordinate. Let $m_i=\mathrm{EMA}_{\beta_1}(g_i)$, $v_i=\mathrm{EMA}_{\beta_2}(g_i^2)$ and $s=\mathrm{EMA}_{\beta_2}(\bar g^2)$, where $\bar g=N^{-1}\sum_i g_i$. Hats denote Adam bias correction. Put $D(a)=\sqrt{a}+\epsilon$, $d_i=\hat m_i/D(\hat v_i)$ and $B(r)=\min(\sqrt N,\max(1,r))$. The AWC update is

$$x_i^+=(1-\eta_t\lambda)(W_t x)_i-\eta_t z_i.$$

Weight decay applies to weight matrices. The base direction is $z_i=d_i$. Corrections activate once the correction warmup has elapsed and the preceding learning rate is positive.

| Arm | Applied direction or control |
|---|---|
| AWC, correction off | Use $d_i$ with the original CA winner's LR, decay and betas. Also evaluate the independently tuned ordinary AWC winner. |
| Estimated CA | Let $q_i$ track $[(x_i-(W_tx)_i)/\eta_{t-1}]^2$ and $u_i$ track past applied $z_i^2$, both with $\beta_3$. Set $r_i=\mathrm{clip}(q_i/(C_W u_i+\epsilon_{\rm CA}),0,1)$, $k=(1-\beta_1)/(1+\beta_1)$. Apply $z_i=d_i[(k+(1-k)r_i)/(k+(1/N-k)r_i)]^{\gamma/2}$. The topology calibration $C_W$ and update order follow the original study. |
| Lagged pooled oracle | Apply $z_i=d_i B(D(\overline{\hat v})/D(\hat s))^\gamma$, using the two denominator histories through $t-1$. This gives the estimator an exact target at matched lag. |
| Current pooled oracle | Same pooled multiplier using gradients through the current step $t$. |
| Worker oracle | Apply $z_i=d_i B(D(\hat v_i)/D(\hat s))^\gamma$. The numerator uses each worker's own history. |
| Unrestricted worker oracle | Apply $z_i=d_i [D(\hat v_i)/D(\hat s)]^\gamma$. At $\gamma=1$ the active update simplifies to $\hat m_i/D(\hat s)$. |
| Teacher projection | At every step, a separate model evaluates each worker's current training minibatch at $\bar x$. Clip those gradients locally and average them. Maintain Adam moments of that mean and call its bias-corrected direction $h$. Project $h$ onto the set of feasible mean updates defined below. The teacher follows the current student mean at every step. |
| Synchronous AdamW | Train a separate shared-weight trajectory with the archived locally clipped synchronous winner. Average clipped local gradients before updating Adam moments. Share this reference across the two topologies for each vocabulary and seed. |

For the projection, the allowed applied directions are $z_i=a_i d_i$ with $1\leq a_i\leq A=N^{\gamma/2}$ ($A=1$ during correction warmup). Put $l_i=\min(d_i,A d_i)$, $u_i^*=\max(d_i,A d_i)$. The nearest feasible mean is $h^*=\mathrm{clip}(h,\bar l,\bar u^*)$. Among worker assignments attaining $h^*$ choose the one with minimum variance. It has $z_i=\mathrm{clip}(c,l_i,u_i^*)$ for a common level $c$ chosen to give mean $h^*$. A zero local direction stays zero. This is an exact per-coordinate, one-step bound for this teacher, cap and set of local directions. Final validation loss depends on the entire training trajectory.

## Fixed experiment

| Vocabulary | Actual parameters in 10M preset | Updates | Unique training tokens | Full-validation tokens |
|---|---:|---:|---:|---:|
| 8,192 BPE | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 TinyLlama | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

Cross each tokenizer with complete mixing and the alternating one-peer ring. Hold the C4 caches, initialization, seed-specific data stream, 20 TPP, eight workers, context 512, global batch 65,536 tokens, BF16 model compute, FP32 master weights and 4-TPP cosine-schedule warmup fixed. The teacher reuses the actual student minibatch tensors. Report final full-validation loss of the averaged model in nats/token. Tokenization and parameter counts differ across vocabularies, so all causal contrasts pair runs within a vocabulary and topology.

| Stage | Seeds | Rule |
|---|---|---|
| Pilot | 42 | Run the six active arms and the synchronous control in 8,192 complete and 32,000 ring. Verify the execution path, token budgets, and projection invariants. |
| Screen | 42 | For each active arm in all four cells, cross LR factors ½, 1, 2 around the prior winning CA LR with strengths 0.25, 0.5, 1. Keep decay, Adam betas, correction onset and memory at the prior CA winner. |
| Finalists | 42–44 | Advance the three lowest finite screening losses per cell and arm. Include the prior CA winner among estimated-CA finalists. Freeze the lowest three-seed mean. |
| Confirmation | 53–68, plus 69–84 for 8,192 ring | Evaluate every oracle at the fixed prior CA recipe and its own selected recipe on paired fresh seeds. Run ordinary AWC at both recipes specified above and independent synchronous AdamW on the same seeds. Identical configurations reuse the same outcome. |

The primary family comprises eight fixed-recipe comparisons, lagged pooled versus estimated CA and projection versus estimated CA in each cell. We express improvement as comparator loss minus candidate loss, so a positive value favors the oracle. A gain of 0.01005 nats/token corresponds to approximately 1% lower perplexity. Report the mean paired difference and two-sided 95% Student intervals, and repeat these eight intervals with Bonferroni familywise coverage. Report adjacent oracle contrasts, independently tuned comparisons, and comparisons with AWC and synchronous AdamW separately. Count numerical divergence by arm and stage and disclose any incomplete pairs. Infrastructure retries retain their attempt records.

On the same projection trajectories, accumulate squared mean-update errors for both projected and communication-estimated directions relative to $h$, teacher energy, out-of-range frequency, and mean squared worker weight disagreement. Sum over every coordinate and update. Report by transformer block, tied embedding, final normalization and three phases (LR warmup, middle decay, final tenth). These measurements distinguish an inaccurate multiplier, a restrictive feasible interval, and a teacher match that yields little downstream benefit.

## Reproduction

The GPU training tree is pinned at `6b8e38f` on `feat/ca-adamw-oracles`. From the project Python environment, use a fresh sibling of `runs/ca-oracles/campaign`. The driver uses SLURM account `naiss2026-4-1026-gpu` for every submitted array. Raw manifests and outputs record seed, optimizer settings, source, cache, job, attempt, and terminal status.

```bash
PYTHONPATH=src:scripts python scripts/ca_oracle_study.py prepare runs/ca-oracles/replica --revision 6b8e38f
PYTHONPATH=src:scripts python scripts/ca_oracle_study.py drive runs/ca-oracles/replica --cap 80 --group 3
PYTHONPATH=src:scripts python scripts/report_ca_oracles.py runs/ca-oracles/replica --out runs/ca-oracles/replica/report --slurm
```

Use the follow-up branch for the controller and renderer. The renderer verifies every final validation record against the pinned source, cache and token budget. It regenerates the seed-level data, paired intervals, projection diagnostics and figures. The accounting check reads SLURM job records.
