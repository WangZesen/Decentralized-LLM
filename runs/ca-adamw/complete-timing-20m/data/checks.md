# Verification of the 20M complete-graph ablation

## Executed optimizer

The training snapshot is `22c2813c5df6876e2dc7344eba55a9db090ab83e`. GH200 job 6628697 passed 63 tests covering the hand-computed moment and parameter trajectories for every timing combination, the eight-worker sum-preserving rule, CPU and GPU agreement, and checkpoint reload. The CPU configuration, packed execution and moment regression suite passed 414 tests. The extended report reader also reproduced the published ring tables and figure byte for byte in a separate directory.

## Data checks

The report generator in `scripts/report_ca_complete_timing_20m.py` reconstructs assignments from the archived complete AWC optimizer settings. It checks the array manifest, receipt, source digest, recorded seed, cache, all timing flags, precision, correction weights, training budget, packed eight-worker configuration and endpoint. For completed trials it also checks all 40 consensus records. For divergence it requires a logged nonfinite update. Each trial row includes SHA-256 digests of the available raw artifacts and the original source and job identifiers. The 32 historical trials were matched to the published receipt hashes, losses and consensus values.

A separate calculation read the raw configurations and validation files, reconstructed each treatment from the optimizer flags and checked the reported means, medians, ranges and wins. It recomputed paired Student intervals and p-values with SciPy and independently checked each Holm adjustment.

## Reading the comparisons

Gain is the reference loss minus the treatment loss. Confidence intervals are individual paired 95% intervals. The 38 planned contrasts have separate Holm adjustments for message choice (10), timing (4), persistence (3), replacement (1), complete-graph settings (10), sum preservation (8) and precision (2). The 47 additional comparisons against AWC and the prior complete recipe form one exploratory family. Each distinct comparison occurs once within this family.

The finite-pair estimates in an incomplete comparison describe only the surviving pairs. The column `finite_pair_p` gives the unadjusted paired test on these pairs, with 1 as a placeholder for fewer than two observations. For the Holm calculation, incomplete comparisons receive `p` equal to 1 and stay in the family. They cannot count as supported effects. An empty loss field denotes an unavailable endpoint. The eight-seed splits are descriptive and have no multiplicity adjustment.

## Reconciliation

All 384 array tasks in job 6628700 finished under `naiss2026-3-205-gpu` with exit code zero. The training driver records numerical divergence as an outcome and terminates that trial. Of the 384 new assignments, 279 reached full validation and 105 logged a nonfinite update. With 32 revalidated controls the totals are 311 full validations and 105 divergences. The independent calculation verified 416 unique assignments, 27 settings, 38 planned comparisons, 47 exploratory comparisons and the corresponding seed splits.
