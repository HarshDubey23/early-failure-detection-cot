# Choke-Aware Restart: a hallucination budget for a restart chain (exploratory)

RAGTruth human labels, detector LettuceDetect-base, chains of K = 3, delta = 0.1.

## Leave one generator out (held-out generator answers first)

| method       |   eps |   violations_of_6 |   mean_pi |   worst_pi |   coverage |   calls |
|:-------------|------:|------------------:|----------:|-----------:|-----------:|--------:|
| CAR          | 0.100 |                 2 |     0.061 |      0.128 |      0.234 |   2.830 |
| CAR          | 0.150 |                 2 |     0.135 |      0.275 |      0.663 |   1.809 |
| CAR          | 0.200 |                 2 |     0.185 |      0.345 |      0.785 |   1.517 |
| CAR          | 0.300 |                 3 |     0.247 |      0.398 |      0.906 |   1.279 |
| CAR+shift    | 0.100 |                 0 |     0.066 |      0.092 |      0.619 |   2.280 |
| CAR+shift    | 0.150 |                 0 |     0.085 |      0.107 |      0.735 |   1.909 |
| CAR+shift    | 0.200 |                 0 |     0.107 |      0.152 |      0.800 |   1.704 |
| CAR+shift    | 0.300 |                 0 |     0.149 |      0.237 |      0.869 |   1.503 |
| answer-level | 0.100 |                 3 |     0.099 |      0.178 |      0.739 |   1.915 |
| answer-level | 0.150 |                 3 |     0.156 |      0.260 |      0.919 |   1.492 |
| answer-level | 0.200 |                 3 |     0.208 |      0.348 |      0.965 |   1.320 |
| answer-level | 0.300 |                 3 |     0.255 |      0.393 |      0.985 |   1.209 |
| chain-level  | 0.100 |                 1 |     0.071 |      0.131 |      0.665 |   2.052 |
| chain-level  | 0.150 |                 2 |     0.138 |      0.231 |      0.881 |   1.599 |
| chain-level  | 0.200 |                 3 |     0.190 |      0.321 |      0.954 |   1.367 |
| chain-level  | 0.300 |                 3 |     0.255 |      0.393 |      0.984 |   1.213 |

## In distribution (50 random source halves)

| method       |   eps |   violation_rate |   mean_pi |   coverage |   calls |
|:-------------|------:|-----------------:|----------:|-----------:|--------:|
| CAR          | 0.100 |            0.020 |     0.028 |      0.160 |   2.790 |
| CAR          | 0.150 |            0.020 |     0.095 |      0.525 |   2.109 |
| CAR          | 0.200 |            0.020 |     0.144 |      0.718 |   1.642 |
| CAR          | 0.300 |            0.000 |     0.223 |      0.854 |   1.357 |
| answer-level | 0.100 |            0.160 |     0.084 |      0.730 |   1.930 |
| answer-level | 0.150 |            0.280 |     0.144 |      0.920 |   1.498 |
| answer-level | 0.200 |            0.320 |     0.193 |      0.959 |   1.348 |
| answer-level | 0.300 |            0.000 |     0.255 |      0.985 |   1.209 |
| chain-level  | 0.100 |            0.060 |     0.047 |      0.458 |   2.351 |
| chain-level  | 0.150 |            0.100 |     0.113 |      0.833 |   1.702 |
| chain-level  | 0.200 |            0.140 |     0.162 |      0.935 |   1.436 |
| chain-level  | 0.300 |            0.000 |     0.242 |      0.980 |   1.238 |

## Exact population (round 4; computed with the round-4 bound, n = distinct sources with ceiled weighted counts; not rerun with the exact one-chain-per-source bound because this step exceeds the container's memory)

| method       |   eps |   p_violation |   mean_pi |   coverage |   calls |
|:-------------|------:|--------------:|----------:|-----------:|--------:|
| CAR          | 0.100 |         0.000 |     0.026 |      0.249 |   2.619 |
| CAR          | 0.150 |         0.000 |     0.094 |      0.751 |   1.802 |
| CAR          | 0.200 |         0.000 |     0.142 |      0.892 |   1.474 |
| CAR          | 0.300 |         0.000 |     0.219 |      0.962 |   1.269 |
| CAR (folds)  | 0.100 |         0.000 |     0.002 |      0.014 |   2.981 |
| CAR (folds)  | 0.150 |         0.000 |     0.057 |      0.407 |   2.494 |
| CAR (folds)  | 0.200 |         0.000 |     0.100 |      0.733 |   1.883 |
| CAR (folds)  | 0.300 |         0.000 |     0.178 |      0.914 |   1.376 |
| answer-level | 0.100 |         0.125 |     0.078 |      0.693 |   1.981 |
| answer-level | 0.150 |         0.200 |     0.139 |      0.911 |   1.518 |
| answer-level | 0.200 |         0.160 |     0.188 |      0.958 |   1.353 |
| answer-level | 0.300 |         0.000 |     0.252 |      0.985 |   1.209 |
| chain-level  | 0.100 |         0.000 |     0.049 |      0.506 |   2.285 |
| chain-level  | 0.150 |         0.000 |     0.111 |      0.839 |   1.692 |
| chain-level  | 0.200 |         0.005 |     0.158 |      0.939 |   1.430 |
| chain-level  | 0.300 |         0.000 |     0.239 |      0.980 |   1.237 |
