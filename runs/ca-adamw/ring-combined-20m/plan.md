# Can weak embedding correction add to strong attention and FFN correction?

The previous independent searches favored very different correction strengths. We freeze those strengths and test whether adding embedding communication reduces loss beyond the best attention and feed-forward recipe. Since the searches also chose different Adam betas, we separate the effect of exchanging moments from the effect of changing the embedding's betas.

## Fixed corrections

Every step all eight packed workers mix the full FP32 model on the alternating one-peer ring. After local gradient clipping at norm 1, each worker forms the usual local Adam candidates $m_i,v_i$. Encode momentum and RMS separately in tensor-local blocks of at most 256 coordinates, using an FP32 scale per block and four-bit values per coordinate. Momentum uses signed levels −7 to 7, RMS uses levels 0 to 15. Let $q_i$ denote decoded momentum and $u_i$ squared decoded RMS. With partner $j$, the corrected moments are

$$m_i^*=m_i+\frac{\alpha}{2}(q_j-q_i), \qquad
v_i^*=v_i+\frac{\eta}{2}(u_j-v_i).$$

Use both in the current bias-corrected update from the mixed weights. Store $m_i^*$ and the local $v_i$. Apply $(\alpha,\eta)=(1,1)$ to all 56 attention and FFN matrices in every arm. For the tied embedding and LM head, compare local moments with $(1/32,1/16)$. All 17 RMSNorm vectors retain local moments. Position encoding uses fixed RoPE buffers.

## Paired design

Use the 20M preset, C4 with the TinyLlama 32K tokenizer, 512-token contexts and 65,536 tokens per update. Each run trains for 20 TPP (6,227 updates, 408,092,672 tokens), including four TPP of warmup and cosine decay. Use LR 0.015625 and weight decay 0.05 throughout. Score the averaged model on all 197,411,295 validation tokens. Use one GH200 per packed run under SLURM account `naiss2026-3-205-gpu`.

Use the attention and FFN betas $(0.948683298050514,0.999897114164539)$ for all non-embedding parameters. Cross two embedding beta choices with correction off or on. The split setting uses the embedding winner's betas $(0.974003746425297,0.999177209649191)$ for that tensor, including the corresponding bias corrections.

| Arm | Embedding betas | Embedding moments |
| --- | --- | --- |
| Strong only | Shared | Local |
| Combined | Shared | Weak correction |
| Split, local | Embedding winner | Local |
| Split, combined | Embedding winner | Weak correction |

Pair all four arms on 32 new seeds 85–116. Also evaluate the two combined arms and rerun strong-only on the previous 16 seeds 69–84 alongside archived strong-only, embedding-only and tuned AWC runs. Keep these panels separate. No hyperparameters are selected from this experiment.

### Numerical check before pretraining

A CUDA graph test found that evaluating a four-bit message near a half-integer boundary could round differently in PyTorch and Triton, even without the new embedding group. The PyTorch reference now uses tensor division to compute scales and the fused path uses a correctly rounded square root before encoding RMS. We rerun strong-only with the same arithmetic as the combined arms on both panels. Compare the old and new strong-only runs on seeds 69–84 to measure sensitivity to this change. Trial IDs describe parameter settings, so use the source commit with the ID to distinguish these two executions.

## Analysis

Report gain as reference loss minus candidate loss in nats/token, with a paired two-sided Student 95% interval and wins. The two primary comparisons test the combined variants against the previous strong-only winner on the new seeds. Apply Holm correction across these two tests. For diagnosis, also report the change from adding weak correction at split betas, the beta change with and without embedding correction, and the difference between the two correction effects. Adjust these four tests together. Require all 32 finite pairs and adjusted p ≤ 0.05 for supported effects. Treat the older panel as descriptive.

Compare total emulated bytes sent across all eight workers at each update. Include model weights, both message streams and scales. A zero-strength local embedding sends no moment message. Exclude evaluation and protocol overhead.
