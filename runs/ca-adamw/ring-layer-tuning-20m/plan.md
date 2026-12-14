# Can separate tuning improve selective moment sharing on the ring?

At the original ring AWC settings, four-bit sharing of attention and feed-forward moments improved validation loss, while sharing the tied embedding alone did poorly. The two groups cost almost the same to communicate. Can weaker exchange improve the embedding result, and can either group benefit from its own AdamW settings?

## The two methods

Use a packed eight-worker AWC ring. On every step each worker exchanges all FP32 weights with its alternating reciprocal partner and takes their average. Clip each local gradient at norm 1 and form the usual local Adam candidates $m_i,v_i$ from that worker's stored state. For the selected tensors, encode the momentum with signed levels −7 to 7 and RMS with unsigned levels 0 to 15. Use two FP32 absmax scales per tensor-local block of up to 256 coordinates, one for each stream. Decode rounded values, with zero blocks decoding to zero. Write $q_i$ for decoded momentum and $u_i$ for squared decoded RMS. With partner $j$, the corrected moments are

$$m_i^*=m_i+\frac{\alpha}{2}(q_j-q_i),\qquad v_i^*=v_i+\frac{\eta}{2}(u_j-v_i).$$

Use both in the current bias-corrected AdamW update from the mixed weights. Store $m_i^*$ and the uncorrected $v_i$. All unselected parameters use and store both local moments.

* **Attention + FFN only** exchanges the 56 attention and feed-forward matrices (10,158,080 weights).
* **Embedding only** exchanges the tied token embedding and LM head once (10,240,000 weights).

RMSNorm stays local for both methods. RoPE has no trained position embeddings. Both correction weights stay positive to keep the four-bit communication budget fixed within each method.

## Training and independent selection

Use the 20M preset (20,403,520 parameters), C4 with the TinyLlama 32K tokenizer, 512-token examples and 65,536 tokens per update. Each assignment trains for 20 TPP (6,227 updates, 408,092,672 tokens), including 4 TPP of warmup followed by cosine decay. Rank by averaged-model cross-entropy over all 197,411,295 validation tokens, in nats/token. Run one packed assignment per GH200 on SLURM account `naiss2026-3-205-gpu`.

1. **Screen on seed 42.** Independently cross peak LR {1/128, 1/64, 1/32}, weight decay {0.025, 0.05, 0.1} and the six $(\alpha,\eta)$ pairs below. Use the tuned AWC betas (0.974003746425297, 0.999794238914572). The starting recipe uses LR 1/64, decay 0.05 and $(1/2,1)$. Each group has 54 candidates.
2. **Refine on seed 42.** For each group take its best finite recipe and the best with a different strength pair. At each center cross all four values of each beta. Also move one step up or down along one of the other four axes at a time, staying in bounds. Skip duplicates.
3. **Choose on seeds 43–46.** For each group rescore the six lowest-loss distinct finite recipes across both stages and include the starting recipe if missing. Freeze the lowest four-seed mean among recipes with four finite results. Ties use lexical order of the sorted JSON settings. Seed 42 has no weight in this mean.
4. **Confirm on new seeds 69–84.** Pair each winner with the original version, the independently tuned AWC baseline and AWC with the winner's exact optimizer. Also test the winner's optimizer with the original strengths to separate the two changes. Share identical runs. Compare both winners head to head.
5. **Connect to earlier work on seeds 53–68.** Score both frozen winners next to archived AWC, initial selective, all-tensor four-bit and synchronous controls. Reuse an identical original recipe if selected. These seeds helped identify which groups to study. Keep them separate from primary confirmation and exclude them from selection.

| Axis | Tested levels including possible local steps |
| --- | --- |
| Screen $(\alpha,\eta)$ | (½, 1), (½, ¼), (⅛, 1), (⅛, ¼), (1/32, 1/16), (1, 1) |
| LR | 1/256, 1/128, 1/64, 1/32, 1/16 |
| Weight decay | 0, 0.025, 0.05, 0.1, 0.2 |
| β₁ | 0.9, 0.948683298050514, 0.974003746425297, 0.986916281366002 |
| β₂ | 0.996712898272925, 0.999177209649191, 0.999794238914572, 0.999897114164539 |
| α | 1/128, 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 1 |
| η | 1/64, 1/16, 1/8, 1/4, 1/2, 1 |

## Inference

Positive gain means the comparator's loss minus the tested method's loss is positive. Report paired means, two-sided Student 95% intervals, wins and Holm-adjusted p-values. The primary family contains the two improvements over each group's original recipe. Use separate two-test families for comparisons to independently tuned AWC, to optimizer-matched AWC, for changing only the optimizer at the original strengths and for changing strengths at the chosen optimizer. The head-to-head comparison is a single paired test. Describe historical comparisons separately. Require all 16 finite pairs and adjusted p ≤ 0.05 for a supported effect. Retain all high finite losses and report divergence. Identical configurations count as ties.

The search covers a finite region and refines only two centers per group. It measures the gain from this selection procedure. It cannot establish an optimal setting or rule out useful combinations elsewhere.
