# Restart replay, DeepSeek-R1-Distill-Qwen-1.5B (exploratory, 480 problems, 5 real samples each)

single sample: accuracy 0.727 at 3413 tokens; any of 5 correct: 0.846

| trigger | reflect acc | reflect tokens | placebo acc | placebo tokens | gain vs placebo [95% CI] | first sample aborted |
|---|---|---|---|---|---|---|
| >= 3 markers / 512 tok | 0.748 | 5981 | 0.726 | 5223 | +0.022 [-0.010, +0.056] | 0.78 |
| >= 4 markers / 512 tok | 0.769 | 6015 | 0.732 | 4692 | +0.037 [+0.009, +0.076] | 0.64 |
| >= 5 markers / 512 tok | 0.785 | 5734 | 0.734 | 4307 | +0.051 [+0.019, +0.083] | 0.49 |
| >= 6 markers / 512 tok | 0.787 | 5183 | 0.733 | 3995 | +0.055 [+0.025, +0.082] | 0.36 |
| >= 8 markers / 512 tok | 0.762 | 4385 | 0.732 | 3676 | +0.030 [+0.007, +0.056] | 0.19 |
| >= 10 markers / 512 tok | 0.746 | 3934 | 0.731 | 3547 | +0.015 [-0.002, +0.035] | 0.10 |
| >= 12 markers / 512 tok | 0.738 | 3793 | 0.730 | 3497 | +0.007 [-0.002, +0.021] | 0.07 |

Signal-free length rule (abort the first sample at L tokens, run the next to the end):

| L | accuracy | mean tokens |
|---|---|---|
| 1024 | 0.735 | 4342 |
| 1536 | 0.738 | 4525 |
| 2048 | 0.742 | 4553 |
| 2560 | 0.744 | 4623 |
| 3072 | 0.752 | 4617 |
| 3584 | 0.754 | 4661 |
| 4096 | 0.769 | 4628 |
| 4608 | 0.781 | 4646 |
| 5120 | 0.785 | 4696 |
| 5632 | 0.792 | 4749 |
| 6144 | 0.727 | 3413 |

Reference only (aborts every sample, so it cannot match reflect's cost):

| cap L | accuracy | mean tokens |
|---|---|---|
| 1024 | 0.719 | 7152 |
| 1536 | 0.731 | 7554 |
| 2048 | 0.740 | 7432 |
| 2560 | 0.750 | 7500 |
| 3072 | 0.767 | 7318 |
| 3584 | 0.787 | 7404 |
| 4096 | 0.796 | 7340 |
| 4608 | 0.810 | 7247 |
| 5120 | 0.815 | 7350 |
| 5632 | 0.823 | 7352 |
| 6144 | 0.727 | 3413 |
