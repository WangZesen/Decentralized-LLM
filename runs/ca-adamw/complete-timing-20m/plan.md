# Which moments should complete AWC exchange, and when?

Test one or two four-bit moment streams, timing and persistence on the complete graph. Use the same main correction strengths and paired seeds as the one-peer ring study. The earlier complete study selected a temporary quarter-strength correction to v alone, so include this as a second reference alongside tuned AWC. Use the complete graph’s own optimizer settings throughout.

## Training and exchange

Use 20,403,520 parameters, 32K-vocabulary C4, 20 TPP, eight logical workers, batch size 65,536 tokens, 6,227 updates and 197,411,295 validation tokens. Pair model initialization and data order on seeds 53–68. Peak LR is 0.03125, weight decay 0.025, β₁ 0.948683298050514 and β₂ 0.996712898272925. Use the same schedule and local clipping at norm 1 as the complete AWC winner. Packed GH200 execution emulates communication. All new runs use SLURM account `naiss2026-3-205-gpu`.

Workers compute provisional FP32 Adam moments $m_i,v_i$ from locally clipped gradients at their own weights. The AWC step uses the mean model across all eight workers as its starting weights. Each enabled stream emits a code per coordinate, with one FP32 scale for each tensor-local block of up to 256 coordinates. Signed momentum uses absmax divided by 7, and unsigned RMS uses the maximum divided by 15. Round to nearest with ties to even. Zero blocks decode to zero. Let $q_i$ be decoded momentum, $u_i$ the square of decoded RMS and bars denote the eight-worker mean. Each stream adds 4.125 bits per coordinate per worker for full blocks before collective transport overhead.

$$m_i^*=m_i+\alpha(\bar q-q_i),\qquad v_i^*=v_i+\eta\left(\frac{v_i+\sum_{j\ne i}u_j}{8}-v_i\right).$$

Use α = ½ and η = 1 in the main comparison. Each worker uses its exact contribution to the ordinary variance blend. Apply standard Adam bias correction and decoupled weight decay. Choose the following modes independently for each stream.

| Mode | Transmit | Current step | Stored for next step |
| --- | --- | --- | --- |
| Off | No | Local | Local |
| Current | Yes | Corrected | Local |
| Before | Yes | Corrected | Corrected |
| After | Yes | Local | Corrected |

After uses the current step’s messages and commits the corrected state after the parameter step. Before versus After isolates immediate use with identical persistence. Compare all 16 combinations on 16 seeds, including ordinary AWC and the ring study’s joint policy of Before m and Current v.

## Controls

- Repeat After v only and After both with exact FP32 messages on seeds 53–60. This matches the earlier precision control.
- Set η = ¼ for v only in Current, Before and After modes, for Before m with Current v, and for After both. Keep α = ½ whenever enabled.
- At η = ¼ also compare After v only and After both with the sum-preserving rule $v_i^*=v_i+\eta(\bar u-u_i)$. This exchanges the same four-bit RMS codes. The correction sums to zero over the eight workers. Since $u_i\le4v_i$, the proposed strength preserves nonnegativity in exact arithmetic.
- Repeat Before m alone and After m alone at α = 1/16. This smaller weight appeared in the earlier complete screen.

These controls use all 16 seeds except where specified. The design includes 416 assignments. Revalidate 16 archived tuned AWC runs and 16 archived quarter-strength Current v runs, and execute 384 new assignments. Hold LR, WD and betas fixed for every arm.

## Endpoints and tests

Use full-validation cross-entropy in nats/token for the mean parameters. Positive paired gain means that the treatment lowers loss. Report wins, mean, median, range, individual two-sided paired Student 95% intervals, and Holm p-values within each family. Require all assigned pairs and adjusted p ≤ 0.05 for supported effects. Retain all high finite losses, report nonfinite outcomes separately and show both eight-seed splits.

- **Message ablation.** Compare m only, v only and both with AWC under the ring study’s joint policy and under After. Compare both against each single stream under those policies.
- **Timing.** Compare After against Before for m alone, v alone and both, and defer m with v fixed to Current.
- **Persistence.** Compare Before against Current for m alone and v alone. Enable v feedback in the joint policy. Separately compare the two fully deferred streams to the joint policy.
- **Complete settings.** Compare quarter-strength Current v with AWC, full-strength Current v, and full-strength joint correction. Test adding Before m at the same quarter strength, and compare quarter-strength Before v and After v with Current v alone. Compare weak m alone with AWC and with stronger m for both Before and After.
- **Sum preservation.** Compare the ordinary and sum-preserving quarter-strength post-update rules with one and two streams. Compare each sum-preserving variant with AWC and the previous complete winner. Compare the joint sum-preserving variant with each single stream. Treat the two FP32 contrasts as a separate family.
