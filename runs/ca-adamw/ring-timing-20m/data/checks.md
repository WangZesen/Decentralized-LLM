# Verification of the 20M ring timing experiments

## Optimizer and training

- The main GH200 test job 6625730 passed 41 checks. These include the 16 timing combinations against hand-computed model and moment trajectories with alternating neighbors, and agreement between the PyTorch reference and GPU kernel across checkpoint reload.
- The follow-up GH200 test job 6625867 passed 44 checks, including pair-sum preservation and the added post-update variance rule. The CPU configuration and packed regression suite passed 397 tests.
- The full-budget audit regenerated each assignment from the selected AWC optimizer settings. It checked the source digest, data identity, eight workers, packed GPU capture, clipping and training budget against the logged configuration and events. It rechecked the 56 historical receipt hashes and full-validation endpoints with the previous ledgers.
- The per-seed tables record trial and source identifiers, array jobs and SHA-256 digests of the run artifacts. The main and follow-up job tables cover the new training assignments.

## Independent calculation

A second calculation reconstructed moment timing from each configuration, read full-validation losses from raw result files, and recomputed paired tests and intervals using SciPy’s paired t-test and the reported seed assignments. It also recomputed Holm adjustments in each planned family.

All 320 assignments reached full validation. SLURM recorded 264 new training tasks and two GPU test jobs as completed with exit code zero under the specified account. The independent calculation verified 18 planned comparisons, their two eight-seed splits, two precision comparisons, six exploratory comparisons and five replication contrasts on both the replication seeds and the combined seeds.
