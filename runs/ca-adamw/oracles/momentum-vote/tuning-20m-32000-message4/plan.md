# Does four-bit momentum voting scale to the 20M preset?

Test whether a four-bit message about each worker’s current Adam momentum still improves full C4 validation loss over independently tuned AWC AdamW when the model grows from 9.83M to 20.40M parameters. Also compare both methods at the vote’s selected hyperparameters. The second comparison measures what enabling the vote changes at that recipe.

## Model, data and update

Use the 20M preset (20,403,520 parameters, 8 layers, width 320, 5 heads, FFN width 896), the 32,000-token TinyLlama tokenizer, and the same C4 cache as the archived 20M AWC searches. Train for 20 tokens per parameter, rounded to 6,227 updates of 65,536 tokens (408,092,672 tokens). Use context length 512, eight logical workers, AWC mixing and local gradient clipping at norm 1. Warm up the LR over 4 TPP and decay it to zero with a cosine schedule. Score the averaged model on all 197,411,295 validation tokens. All new runs use the packed GH200 backend and SLURM account `naiss2026-3-205-gpu`.

Each step, encode each worker’s current FP32 first moment with four-bit signed coordinate values and one scale per block of 256. Sum the decoded messages in the voting scope. Keep a worker’s local Adam update on coordinates whose direction agrees with the pooled direction and suppress opposing updates. The worker keeps full-precision Adam moments. Complete mixing uses all eight voters. Alternating-ring mixing uses either all eight voters or only the worker and its current partner. Carry over the 10M gate warmup of zero updates on complete and 500 on the ring.

## Selection and confirmation

1. Screen each voting scope independently at seed 42. The 25 joint settings cover peak LR, weight decay and both betas using the 10M study’s five-level design. Add the transferred 10M winner, that recipe at half LR, and the 20M topology’s tuned AWC recipe with the vote enabled. Deduplication leaves 27 complete, 28 ring-wide and 28 ring-neighbor candidates.
2. Refine the two lowest-loss finite recipes per scope. Vary one optimizer parameter at a time to the adjacent lower and higher value in the campaign’s search grid.
3. Evaluate the top three distinct recipes from screen and refinement plus the transferred 10M winner on seeds 42–44. Choose the lowest finite three-seed mean. Ties use a deterministic recipe ordering.
4. Freeze the winner per scope and evaluate on seeds 53–68. On the same seeds, run ordinary AWC AdamW at its archived, independently tuned 20M settings and at each selected vote’s exact LR, WD and betas. Identical ordinary AWC controls are shared across comparisons.

| Independently tuned 20M AWC reference | Peak LR | WD | β₁ | β₂ |
| --- | ---: | ---: | ---: | ---: |
| Complete | 0.03125 | 0.025 | 0.9486833 | 0.9967129 |
| Ring | 0.015625 | 0.05 | 0.9740037 | 0.9997942 |

The primary comparison uses the independently tuned AWC reference. Report each paired loss difference as AWC minus vote, in nats/token. Use individual paired 95% Student intervals and Holm adjustment over the three topologies and voting scopes for each comparator family. Require all 16 finite pairs and a positive adjusted result to claim a benefit for a scope. Report matched-recipe results, win counts and the mean worker-to-average L2 distance over 40 epoch-end checkpoints. The archived single-worker synchronous winner provides descriptive context on its three selection seeds. The packed runs measure validation quality with emulated communication.
