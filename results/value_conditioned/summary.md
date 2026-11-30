# Value-conditioned acceptance (exploratory)

Coverage = share of questions answered; violation rate = share of 50 splits where wrong-among-delivered > eps (a valid method stays <= delta = 0.1). Gain = CAR+agree minus CAR coverage, paired bootstrap 95% CI.

## math (500 questions)

retry answers that repeat an earlier attempt: 0.49; wrong rate when repeating 0.102 vs not 0.819

| eps | method | violation rate | coverage | coverage gain vs CAR [95% CI] |
|---|---|---|---|---|
| 0.15 | CAR | 0.00 | 0.242 |  |
| 0.15 | CAR+agree | 0.00 | 0.262 | +0.020 [-0.030, +0.071] |
| 0.15 | CAR+agree-s | 0.00 | 0.366 | +0.125 [+0.095, +0.148] |
| 0.2 | CAR | 0.04 | 0.355 |  |
| 0.2 | CAR+agree | 0.04 | 0.407 | +0.052 [+0.037, +0.067] |
| 0.2 | CAR+agree-s | 0.04 | 0.433 | +0.078 [+0.062, +0.094] |
| 0.3 | CAR | 0.02 | 0.524 |  |
| 0.3 | CAR+agree | 0.02 | 0.561 | +0.037 [+0.026, +0.047] |
| 0.3 | CAR+agree-s | 0.02 | 0.567 | +0.043 [+0.033, +0.052] |

## rag (450 questions)

retry answers that repeat an earlier attempt: 0.07; wrong rate when repeating 0.058 vs not 0.429

| eps | method | violation rate | coverage | coverage gain vs CAR [95% CI] |
|---|---|---|---|---|
| 0.15 | CAR | 0.00 | 0.523 |  |
| 0.15 | CAR+agree | 0.00 | 0.367 | -0.155 [-0.200, -0.113] |
| 0.15 | CAR+agree-s | 0.00 | 0.535 | +0.013 [-0.011, +0.040] |
| 0.2 | CAR | 0.00 | 0.777 |  |
| 0.2 | CAR+agree | 0.02 | 0.730 | -0.047 [-0.055, -0.040] |
| 0.2 | CAR+agree-s | 0.00 | 0.777 | -0.001 [-0.002, +0.000] |
| 0.3 | CAR | 0.02 | 0.878 |  |
| 0.3 | CAR+agree | 0.02 | 0.868 | -0.011 [-0.013, -0.008] |
| 0.3 | CAR+agree-s | 0.02 | 0.878 | +0.000 [+0.000, +0.000] |
