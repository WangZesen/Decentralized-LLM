# Does the complete graph’s lower second-moment weight help the neighbor-only ring?

The 20M complete graph’s lowest observed loss used α = ½ and η = ¼. Transfer those two weights and the same timing to the one-peer ring. Hold the ring optimizer and communication pattern fixed. The primary comparison changes only η from 1 to ¼. Also measure each method’s gap to a synchronous reference trained on the same seeds.

## Update

Eight logical workers alternate their left and right neighbor on successive steps. Worker i uses only its current partner j for model mixing and moment exchange. From the local clipped gradient compute provisional Adam moments $m_i,v_i$. Encode m and $\sqrt v$ separately with four-bit coordinate codes and one FP32 scale per tensor-local block of up to 256 coordinates. Let $q_i$ denote decoded momentum and $u_i$ the square of decoded RMS. The moments used for the parameter update are

$$m_i^*=m_i+\frac{\alpha}{2}(q_j-q_i),\qquad v_i^*=v_i+\frac{\eta}{2}(u_j-v_i).$$

Use the usual Adam bias corrections and decoupled weight decay from the pair-average model. Store $m_i^*$ and the provisional local $v_i$. The new setting weights the neighbor’s decoded second moment by ⅛, down from ½. The comparison uses the ordinary temporary blend throughout.

## Runs and comparisons

Use the 20,403,520-parameter preset, 32K-vocabulary C4, 20 TPP, 512-token contexts, 65,536 tokens per batch, 6,227 updates and 197,411,295 validation tokens. Use the same initialization and data seeds 53–68. Run 16 new synchronous AdamW baselines and 16 new neighbor-only ring trials under SLURM account `naiss2026-3-205-gpu`. Recheck archived complete AWC and both complete correction settings, plus ring AWC and the original ring correction. The complete results include the data that identified the recipe.

| Scheme | Peak LR | Weight decay | β₁ | β₂ |
| --- | ---: | ---: | ---: | ---: |
| Synchronous, one worker | 0.0078125 | 0.1 | 0.948683298050514 | 0.986916281366002 |
| Complete, eight workers | 0.03125 | 0.025 | 0.948683298050514 | 0.996712898272925 |
| Neighbor-only ring, eight workers | 0.015625 | 0.05 | 0.974003746425297 | 0.999794238914572 |

Use each scheme’s own tuned optimizer without further search. The synchronous winner clips the global batch gradient. Each decentralized worker clips its local gradient before moment formation. All use norm threshold 1, four TPP of warmup and cosine decay. Communication is emulated in packed execution for the decentralized methods.

Evaluate full-validation cross-entropy in nats/token on synchronous parameters or the decentralized mean model. Report paired gains against the prior ring correction and ring AWC, and excess loss above sync for each of the six decentralized methods. Use individual paired Student 95% intervals, two-sided tests and Holm adjustment separately for the two ring contrasts and the six sync comparisons. Require all assigned pairs and adjusted p ≤ 0.05 for supported effects. Retain all finite losses and list any divergence. Show both eight-seed halves descriptively.
