# Restart replay, Qwen3-1.7B (exploratory, 320 problems, 5 real samples each)

single sample: accuracy 0.713 at 3837 tokens; any of 5 correct: 0.784

| trigger | reflect acc | reflect tokens | placebo acc | placebo tokens | gain vs placebo [95% CI] | first sample aborted |
|---|---|---|---|---|---|---|
| >= 3 markers / 512 tok | 0.678 | 7732 | 0.686 | 6862 | -0.008 [-0.038, +0.022] | 0.91 |
| >= 4 markers / 512 tok | 0.691 | 7254 | 0.702 | 5829 | -0.012 [-0.044, +0.027] | 0.72 |
| >= 5 markers / 512 tok | 0.716 | 6359 | 0.709 | 4907 | +0.006 [-0.024, +0.041] | 0.48 |
| >= 6 markers / 512 tok | 0.719 | 5128 | 0.712 | 4337 | +0.007 [-0.019, +0.033] | 0.27 |
| >= 8 markers / 512 tok | 0.706 | 4228 | 0.712 | 3954 | -0.006 [-0.020, +0.008] | 0.07 |
| >= 10 markers / 512 tok | 0.713 | 3898 | 0.712 | 3857 | +0.000 [-0.003, +0.006] | 0.01 |
| >= 12 markers / 512 tok | 0.713 | 3891 | 0.712 | 3846 | +0.000 [-0.003, +0.006] | 0.01 |

Signal-free length rule (abort the first sample at L tokens, run the next to the end):

| L | accuracy | mean tokens |
|---|---|---|
| 1024 | 0.703 | 4856 |
| 1536 | 0.703 | 5246 |
| 2048 | 0.703 | 5429 |
| 2560 | 0.700 | 5499 |
| 3072 | 0.703 | 5524 |
| 3584 | 0.703 | 5519 |
| 4096 | 0.709 | 5527 |
| 4608 | 0.713 | 5482 |
| 5120 | 0.725 | 5516 |
| 5632 | 0.738 | 5509 |
| 6144 | 0.713 | 3837 |

Reference only (aborts every sample, so it cannot match reflect's cost):

| cap L | accuracy | mean tokens |
|---|---|---|
| 1024 | 0.669 | 7964 |
| 1536 | 0.669 | 9403 |
| 2048 | 0.672 | 9888 |
| 2560 | 0.675 | 9858 |
| 3072 | 0.681 | 9944 |
| 3584 | 0.694 | 9893 |
| 4096 | 0.716 | 9853 |
| 4608 | 0.728 | 9731 |
| 5120 | 0.741 | 9707 |
| 5632 | 0.759 | 9630 |
| 6144 | 0.713 | 3837 |
