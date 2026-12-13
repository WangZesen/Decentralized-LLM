# Which moment should a neighbor send, and when should Adam use it?

Test whether a worker can send just its first moment or its second moment, and whether deferring the correction until after the parameter update preserves the gain. Use the alternating one-peer ring and the selected 20M four-bit recipe. Keep the two correction strengths fixed to isolate component and timing effects.

## Protocol

Eight logical workers train the 20,403,520-parameter model on 32K-vocabulary C4 at 20 TPP. Each full run consumes 6,227 updates of 65,536 tokens and scores the mean parameters on 197,411,295 validation tokens. Pair seeds 53–68 across the 16 cells. The baseline uses peak LR 0.015625, WD 0.05, β₁ 0.974003746425297 and β₂ 0.999794238914572. All cells use this same schedule, local clipping and AWC weight mixing. The packed GH200 backend emulates exchanges with the current partner. Use account `naiss2026-3-205-gpu`.

Following local clipping and the usual FP32 Adam moment recurrences, let $m_i,v_i$ be the worker's provisional moments. Worker $i$ and its partner $j$ exchange only the enabled streams. Let $q_i$ be the signed four-bit round trip of $m_i$, and $u_i$ the square of the unsigned four-bit round trip of $\sqrt{v_i}$. Scales are FP32 absmax divided by 7 and 15 respectively, per worker and per tensor-local block of up to 256 coordinates. Each enabled stream costs 4.125 bits per coordinate for a full block in addition to the parameter exchange.

$$m_i^*=m_i+\tfrac14(q_j-q_i),\qquad v_i^*=\tfrac12(v_i+u_j).$$

Cross the following choices independently for each moment, starting at update one. The current AdamW step uses the chosen numerator and variance with ordinary bias correction at the pair-averaged parameters. The stored FP32 values seed the next step's moment recurrences.

| Mode | Transmit | Used by current parameter step | Stored for next step |
| --- | --- | --- | --- |
| Off | No | Local | Local |
| Current | Yes | Corrected | Local |
| Before | Yes | Corrected | Corrected |
| After | Yes | Local | Corrected |

The previous joint method is **Before m, Current v**. The clean timing contrast changes Before to After with identical feedback. Changing Current to After changes persistence as well. After still uses this step's message and current neighbor. No gradients or weights are recomputed.

## Comparisons

Use full-validation cross-entropy in nats/token. Positive paired gain means that the treatment has lower loss. Report means, wins, individual two-sided Student 95% intervals, and Holm p-values separately within each family. Require all assigned pairs and adjusted p ≤ 0.05 for supported effects.

- **Message ablation.** Compare m only, v only and both against AWC under the previous policy and under After. Compare both against each single stream under those policies.
- **Timing.** Compare After against Before for m alone, v alone and both. Also move just m to After in the previous joint method, keeping v temporary.
- **Persistence.** Compare Before against Current for m alone and v alone, and enable v feedback in the previous joint method.
- **Practical replacement.** Compare deferring both streams against the previous joint method. This contrast changes timing and v persistence together.

Recheck the 56 archived outcomes against the prior ledgers and run the other 200 four-bit or baseline cells. Add 16 diagnostic FP32 controls on seeds 53–60 for After v alone and After both. These controls probe whether repeated low-precision feedback affects the result. Retain all nonfinite outcomes and summarize high finite losses explicitly. The earlier component checks used seeds 53–60, so show the previously untested eight seeds separately for those comparisons.
