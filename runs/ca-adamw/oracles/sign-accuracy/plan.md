# Does sharing a sign help, and how accurate must it be?

The preceding sign gate kept 67–91% of the full zero-floor projection’s gain at the fixed learning rate. It simultaneously aligned the surviving workers and chose their common direction from the teacher. This experiment separates those interventions. [Previous sign-only study](../sign-only/results.md)

## Update and treatments

Let $d_{ij}$ be worker $i$’s bias-corrected Adam direction on coordinate $j$. The teacher evaluates the students’ current minibatches at their mean weights, clips each worker gradient, averages the gradients and forms the teacher Adam direction $h_j$. Select a sign $s_{ij}$ and apply $z_{ij}=d_{ij}\,\mathbf1\{\operatorname{sign}(d_{ij})=s_{ij}\}$. All hard gates use $a^+=1$ and $a^-=0$. Apply the update after mixing, with the original correction onset, decoupled weight decay and peak learning rate 0.015625. Teacher moments accumulate from the start.

| Sign source | Assignment on each coordinate and active update |
|---|---|
| Shared noisy teacher | Draw one uniform variate. Use the teacher sign with probability $p$ and its opposite otherwise. Give all workers this choice. |
| Independent noisy teacher | Use the same rule with one draw per worker. |
| Worker vote | Use the sign of the sum of the eight local signs. Zero directions abstain. A tie uses a shared fair coin. The gate uses worker directions only. The teacher runs for measurement. |
| Accuracy-matched vote control | On the control’s own trajectory, compute the worker vote, then calculate its accuracy separately for each layer, step and teacher polarity. Draw a shared noisy sign with each stratum’s probability. This matches accuracy in expectation within that stratum while randomizing the locations of errors. |

Use $p\in\{0,0.25,0.50,0.625,0.75,0.875,0.95,1\}$. The noisy arms suppress every direction when the teacher is zero. The matched control copies the vote on those coordinates. A zero local direction always stays zero. Seed a separate counter-based random stream from the training seed, completed step and flat parameter coordinate. The independent stream also uses worker identity. Use common draws across accuracies and a separate stream for vote ties. The eight-worker vote on the ring assumes access to all eight signs.

## Frozen comparisons

$L$ denotes the averaged model’s full C4 validation loss in nats/token. In each cell, report these five paired differences, with positive values favoring the second method.

| First method | Second method | Interpretation |
|---|---|---|
| Ordinary AdamW | Independent signs at 50% | Random thinning |
| Independent signs at 50% | Shared signs at 50% | Value of sharing the choice at chance accuracy |
| Shared signs at 50% | Perfect teacher signs | Additional value of choosing the reference direction |
| Accuracy-matched vote control | Worker vote | Value of which coordinates the vote gets right at matched conditional accuracy |
| Worker vote | Perfect teacher signs | Remaining gap to the exact sign oracle |

The first three differences sum to ordinary AdamW loss minus perfect-sign loss on common seeds. Sharing a sign can change the aggregate update norm. That change is part of the measured coordination effect. Correctness at a given accuracy in the synthetic sweep means random flips across coordinates and steps. For a real vote, error locations and their persistence can also matter.

Compute paired two-sided Student 95% intervals and Bonferroni simultaneous 95% intervals over the 20 primary differences. Plot both loss curves and calculate paired 95% Fieller confidence sets for gain retained relative to the perfect-sign gain. For the shared curve, define $G(p)=L_{\rm off}-L_p$ per seed. Report the lowest tested accuracy with a strictly positive simultaneous lower bound for $\mathbb E[G(p)-f G(1)]$, for each $f\in\{0,0.5,0.9\}$. Use one-sided Student bounds with $\alpha=0.05/(4\times8\times3)$ and require all assigned seeds to finish for a threshold claim. Each threshold refers only to the tested grid. Include paired complete-case sample sizes and divergences. Use all-common seeds for the additive decomposition if failures differ across arms.

## Design and verification

Use both original C4 tokenizers on the 10M preset at 20 TPP, eight workers packed on one GH200, complete or alternating ring mixing, context 512 and global batch 65,536. Seeds are 53–68 in each setup with 69–84 added on the 8,192 ring. These are the earlier confirmation seeds. Freeze all treatments and inference before inspecting new endpoints. Audit and reuse 80 ordinary and 80 perfect-sign endpoints. Run the 15 new treatments per cell–seed pair for 1,200 pretraining runs, plus 24 instrumented off and perfect replays on seeds 53–55. Use the replays for geometry. All allocations use `naiss2026-4-1026-gpu`. Retry infrastructure failures and retain receipts.

| Vocabulary | Actual parameters | Updates | Unique training tokens | Full-validation tokens |
|---|---:|---:|---:|---:|
| 8,192 | 5,262,528 | 1,606 | 105,250,816 | 205,067,297 |
| 32,000 | 9,833,664 | 3,001 | 196,673,536 | 197,411,295 |

On eligible positive-LR steps record sign accuracy over nonzero teacher coordinates, accuracy weighted by $|h|$, tie frequency, surviving worker directions, and coordinates with zero aggregate activity. For each layer and the full model record cancellation as $1-\sum_j|\bar z_j|/\sum_j\overline{|z|}_j$, the norm of the mean worker direction and its cosine with the teacher. Exclude zero norms from mean step cosines and retain the denominators. These diagnostics concern the Adam direction before LR and decay. Use common seeds 53–55 for direct comparisons that include instrumented replays.

Verify endpoint identities, training source, token budgets, full validation and scheduler receipts. Compare CPU and Triton gates, moments and diagnostic sums on known gradients, inspect boundary cases and test checkpoint continuation and captured teacher batches. Recalculate contrasts, threshold bounds and retained gain from raw endpoints with a separate analysis.
