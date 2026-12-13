# Can four-bit messages correct local Adam moments at 20M?

A sign vote can suppress an opposing local update. Workers also transmit a coarse estimate of its magnitude. Test whether that information improves the numerator or denominator of the Adam step, and whether feeding corrected momentum back into the optimizer helps. Compare complete mixing, ring mixing with all-worker messages, and ring mixing with messages from the current partner. Only the last ring design can use the existing pair exchange.

## Update

Index coordinates within a tensor, and let $S_i$ contain worker $i$ and its message peers, with $K=|S_i|$. Each worker computes its usual FP32 first and second moments $m_i,v_i$ from its locally clipped gradient. Define $q_i=Q_s(m_i)$ and $u_i=Q_u(\sqrt{v_i})^2$. The round-trip quantizers share one FP32 absmax scale over at most 256 consecutive coordinates of each worker tensor. Their divisors are $2^{b-1}-1$ for signed momentum and $2^b-1$ for unsigned RMS. Each coordinate rounds to its own nearest level, with ties to even. Zero blocks decode to zero. FP32 uses the uncompressed moments directly.

$$m_i^*=m_i+\alpha\left(\frac{1}{K}\sum_{j\in S_i}q_j-q_i\right)$$

$$v_i^*=(1-\eta)v_i+\frac{\eta}{K}\left(v_i+\sum_{j\in S_i,\,j\ne i}u_j\right)$$

Use the usual bias-corrected Adam direction built from $m_i^*,v_i^*$ at the mixed weights, with decoupled weight decay. The first-moment correction sums to zero within the message group. The receiver uses its exact contribution to the second moment. The feedback arm stores $m_i^*$ for the next update. Other arms store the local $m_i$, and all arms store the local $v_i$. Correction starts on the first update and uses no common-weight teacher. The packed kernel emulates encoding and decoding in registers. A single four-bit stream costs 4.125 bits per coordinate for a full block including its scale. Using both moments doubles that payload.

## Run design

Use the 20M preset (20,403,520 parameters), 32K TinyLlama tokenizer, C4, eight logical workers, 20 TPP, and account `naiss2026-3-205-gpu`. Each run sees 408,092,672 tokens over 6,227 updates of 65,536 tokens. Evaluate the mean weights on the full 197,411,295 validation tokens. Pair initialization and sampling seeds. Use the existing tuned ordinary AWC peak LR, weight decay and betas separately for complete and ring.

| Stage | Seeds | Settings per topology and message scope |
| --- | --- | --- |
| Four-bit screen | 42 | Cross first weight 1/16 or 1/2 with feedback on/off and second weight 0 or 1. Add second-only weights 1/4 and 1, plus ordinary AWC shared across ring scopes. |
| Refine | 43–45 | Retest the best three finite settings. Also test half the LR or squared β₂ on the screen winner, varying one at a time. Rank by three-seed mean validation loss. |
| Confirm | 53–68 | Freeze one winner per scope and test four-bit, eight-bit and FP32 messages. Include ordinary AWC at every selected recipe and the archived independently tuned AWC on the same seeds. |

The primary comparisons are paired four-bit gains over independently tuned AWC, one per scope. Use individual paired Student 95% intervals and Holm adjustment across the three tests. Also report paired comparisons against matched ordinary AWC and the earlier four-bit sign-only vote, and paired precision effects. The sign-only vote uses its previously selected optimizer recipe. Treat the archived common-weight projection and synchronous results as context. Audit endpoint identity, accounting and failed assignments before interpretation. This study tests a finite set of two moment-correction rules.

## Component check

On seeds 53–60, hold the selected four-bit recipe fixed and toggle first-moment feedback wherever the winner uses momentum. If the winner uses both streams, separately remove the first and the second correction. A second-only winner already has an ordinary AWC control. Report the paired effects as secondary mechanism checks. This addendum was recorded while all 32 initial screen trials were still running and before any full-validation loss was available.
