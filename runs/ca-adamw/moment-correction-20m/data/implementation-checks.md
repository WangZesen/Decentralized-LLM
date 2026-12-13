# Numerical implementation checks

The training snapshot is `37024452ef7b0eead0dd0e64e5a0fec8df45939e`. GH200 job 6597658 passed all 11 tests in `tests/test_moment_correction.py`. SLURM recorded `6597658|naiss2026-3-205-gpu|COMPLETED|0:0`.

The three algebraic checks cover conservation of total momentum, a positive local contribution to the variance, zero blocks, a partial 256-coordinate block, and the uncompressed limit. Eight GPU cases compare four consecutive updates with an independently evaluated PyTorch reference, including checkpoint reload after step two. They exercise ring-wide and pair pooling, both ring phases, first-only and second-only corrections, joint correction, feedback on and off, and 4-bit, 8-bit and FP32 messages.

The CPU configuration, packed execution and moment-correction regression suites passed 380 tests. GPU-only tests were excluded from that CPU invocation.
