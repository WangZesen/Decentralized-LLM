# Which tensors benefit from sharing AdamW moments?

Can we recover the full-model correction gain by exchanging only the tied embedding and RMSNorm statistics? The two groups together contain 50.214% of this model. Attention and feed-forward matrices contain the other 49.786%, making them a useful control at nearly the same message size.

## Intervention

All eight workers mix **all FP32 weights** every step. The complete graph averages eight models. On the one-peer ring, reciprocal partners alternate left and right. Each worker clips its local gradient at norm 1 and forms provisional Adam moments $m_i,v_i$. On the selected tensors let $q_i$ be decoded momentum and $u_i$ the square of decoded RMS. Use $q_i=m_i$ and $u_i=v_i$ for FP32. For four bits, encode each coordinate with signed levels −7 to 7 for m and unsigned levels 0 to 15 for RMS. Each tensor-local block of up to 256 coordinates uses its own FP32 absmax scale per stream. Round to nearest with ties to even and decode zero blocks to zero.

With group $S_i$ including self, $K=|S_i|$, use

$$m_i^*=m_i+\tfrac12\left(\tfrac1K\sum_{j\in S_i}q_j-q_i\right),\qquad
v_i^*=(1-\eta)v_i+\tfrac{\eta}{K}\left(v_i+\sum_{j\in S_i\setminus\{i\}}u_j\right).$$

Use both corrections in the current AdamW step from the mixed weights, with ordinary bias correction and decoupled weight decay. Store corrected momentum and local v. Unselected tensors use and store both local moments and send no moment messages. The complete graph uses $K=8$ and $\eta=1/4$. The ring uses $K=2$ and $\eta=1$. The first-moment weight is ½ in both cases.

| Selection | Tensors | Parameters |
| --- | ---: | ---: |
| Tuned AWC | 0 | 0 |
| RMSNorm | 17 | 5,440 |
| Tied token embedding and LM head | 1 | 10,240,000 |
| Embedding and RMSNorm | 18 | 10,245,440 |
| Attention and FFN matrices | 56 | 10,158,080 |
| Full model | 74 | 20,403,520 |

The two RMSNorm weights in every block and the final RMSNorm all participate in the normalization group. The shared input/output matrix counts once. Position information uses fixed RoPE buffers with no trainable parameters.

## Paired pretraining experiment

Use the 20M preset, C4 with the TinyLlama 32K tokenizer, 512-token contexts, 65,536 tokens per batch, four TPP warmup, cosine decay and 20 TPP total. Each run has 6,227 updates and 408,092,672 training tokens. Evaluate the averaged model on all 197,411,295 validation tokens. Pair initialization and sampling across seeds 53–68. Hold the tuned AWC settings fixed for each topology.

| Scheme | Peak LR | Weight decay | β₁ | β₂ |
| --- | ---: | ---: | ---: | ---: |
| Complete | 0.03125 | 0.025 | 0.948683298050514 | 0.996712898272925 |
| Neighbor-only ring | 0.015625 | 0.05 | 0.974003746425297 | 0.999794238914572 |

Run 256 selective assignments (four selections × two precisions × two topologies × 16 seeds) and 16 full FP32 complete controls on one GH200 per assignment in packed mode under SLURM account `naiss2026-3-205-gpu`. Recheck 80 archived AWC and full correction results and include 32 matched replicated synchronous FP32 and four-bit error-feedback runs for context. The same seeds previously informed the choice of correction strengths.

## Analysis

The primary gain is AWC loss minus embedding-plus-normalization loss for each of the four topology and precision combinations. Report individual paired two-sided Student 95% intervals, wins and Holm p-values across those four tests. Use separate Holm families for the other three selective gains against AWC (12), adding norms to embedding (4), combined versus matrices (4), full versus each subset (16), and FP32 versus four bits (10). Require all 16 finite pairs and adjusted p ≤ 0.05 for supported effects. Keep high finite losses, report any divergence and show the two eight-seed halves descriptively.

For each selection, divide its mean gain by the full-model mean gain at matched precision and topology. Use paired Fieller 95% intervals accounting for their shared AWC baseline. Flag uncertain denominators and avoid ranking by unstable ratios. Show the absolute residual gap to full correction even when the ratio is uncertain.

Report aggregate traffic sent by all eight workers, counting each transfer once. With model size S bytes, full-weight mixing costs 14S on complete and 8S on the ring. For combined moment payload M per worker, add 56M for global four-bit all-gather, 14M for global FP32 all-reduce or 8M for the ring partner. Include both streams and scales. These are emulated payloads excluding headers, diagnostics and evaluation.
