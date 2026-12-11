# Four-bit momentum messages on 32K C4

Measure whether independently tuning the peak learning rate, weight decay and both Adam betas improves the 4-bit message vote over the inherited recipe and independently tuned ordinary AWC AdamW. Compare with eight-worker synchronous AdamW with local clipping on the same seeds.

Use the 10M preset (9,833,664 parameters), the 32,000-token C4 vocabulary and 20 TPP. Each finite run completes 3,001 updates, reads 196,673,536 unique training tokens and scores 197,411,295 validation tokens. Eight logical workers run on one packed GH200. Use SLURM account `naiss2026-4-1026-gpu` and the archived momentum-vote training source `33a4c4f`.

## Voting scopes

Tune three recipes independently. Complete mixing uses all eight workers. Alternating-ring mixing uses either all eight workers or the current neighbor plus self. The all-worker ring vote assumes access beyond the mixing partner. Each worker quantizes its current FP32 first moment afresh each step, using 256-coordinate tensor blocks with an FP32 scale and 4-bit symmetric levels from −7 to +7. Keep the local Adam direction if its sign agrees with the sign of the sum of decoded values, otherwise suppress it. Preserve FP32 optimizer moments, the original correction onset and weight mixing. The packed runs emulate the message exchange. [Voting equations](../plan.md)

## Search and confirmation

1. Screen 25 joint recipes at seed 42. The five levels are LR {1/256, 1/128, 1/64, 1/32, 1/16}, WD {0.025, 0.1, 0.2, 0.4, 0.8}, β₁ {0.5, 0.81, 0.9, 0.94868, 0.97400}, and β₂ {0.81, 0.94868, 0.98692, 0.99671, 0.99918}. For LR and WD indices i,j ∈ {0,…,4}, the beta indices are (i+j) mod 5 and (i+2j) mod 5. Add the inherited 32K vote, the topology’s tuned 32K AWC optimizer settings with the vote enabled, and the matching 8K four-bit winner. Deduplicate identical recipes.
2. Refine the two lowest finite seed-42 losses per scope, changing one parameter at a time to the adjacent lower and higher value. Use the 8K study’s extended grid, add each anchor’s values, and include the fourth root of the ring AWC β₂ above that high-beta anchor. The campaign design records exact machine values.
3. Rank all unique screened and refined recipes. Evaluate the top three plus the inherited setting on seeds 42–44 and freeze the lowest three-seed mean with all endpoints finite. Break exact ties by sorted recipe serialization.
4. Evaluate the frozen recipe on 16 matched seeds (53–68) per scope. Use previous raw runs only for identical inherited recipe–seed assignments and archived comparators. Those confirmation seeds have appeared in earlier studies. Their losses play no part in selection.

Report final full-validation loss in nats/token, comparator minus selected paired gains, wins, ties, finite counts, individual two-sided 95% Student intervals, and two-sided Holm-adjusted p-values across the nine comparisons (three scopes by three references). Require all assigned seeds for a superiority claim. Archived FP32 message-source momentum may be shown descriptively. This search estimates optimization quality for the specified model and token budget.
