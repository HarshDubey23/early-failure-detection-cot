# Choke-Aware Restart: a hallucination budget for a restart chain (exploratory)

RAGTruth human labels, detector LettuceDetect-base, chains of K = 3, delta = 0.1.

## Leave one generator out (held-out generator answers first)

| method       |   eps |   violations_of_6 |   mean_pi |   worst_pi |   coverage |   calls |
|:-------------|------:|------------------:|----------:|-----------:|-----------:|--------:|
| CAR          | 0.100 |                 0 |     0.009 |      0.032 |      0.178 |   2.682 |
| CAR          | 0.150 |                 2 |     0.130 |      0.253 |      0.589 |   1.967 |
| CAR          | 0.200 |                 2 |     0.174 |      0.346 |      0.704 |   1.758 |
| CAR          | 0.300 |                 2 |     0.241 |      0.409 |      0.802 |   1.502 |
| CAR+shift    | 0.100 |                 1 |     0.058 |      0.187 |      0.357 |   2.286 |
| CAR+shift    | 0.150 |                 1 |     0.099 |      0.195 |      0.668 |   1.985 |
| CAR+shift    | 0.200 |                 1 |     0.124 |      0.254 |      0.710 |   1.897 |
| CAR+shift    | 0.300 |                 1 |     0.168 |      0.342 |      0.779 |   1.769 |
| answer-level | 0.100 |                 3 |     0.099 |      0.192 |      0.626 |   2.083 |
| answer-level | 0.150 |                 3 |     0.165 |      0.294 |      0.738 |   1.817 |
| answer-level | 0.200 |                 3 |     0.207 |      0.348 |      0.796 |   1.671 |
| answer-level | 0.300 |                 3 |     0.278 |      0.419 |      0.898 |   1.412 |
| chain-level  | 0.100 |                 1 |     0.054 |      0.115 |      0.464 |   2.349 |
| chain-level  | 0.150 |                 2 |     0.129 |      0.219 |      0.686 |   1.946 |
| chain-level  | 0.200 |                 2 |     0.171 |      0.294 |      0.749 |   1.796 |
| chain-level  | 0.300 |                 3 |     0.261 |      0.419 |      0.865 |   1.488 |

## In distribution (50 random source halves)

| method       |   eps |   violation_rate |   mean_pi |   coverage |   calls |
|:-------------|------:|-----------------:|----------:|-----------:|--------:|
| CAR          | 0.100 |            0.000 |     0.015 |      0.130 |   2.849 |
| CAR          | 0.150 |            0.000 |     0.088 |      0.524 |   2.127 |
| CAR          | 0.200 |            0.000 |     0.135 |      0.629 |   1.891 |
| CAR          | 0.300 |            0.000 |     0.210 |      0.786 |   1.575 |
| answer-level | 0.100 |            0.340 |     0.082 |      0.563 |   2.185 |
| answer-level | 0.150 |            0.420 |     0.148 |      0.730 |   1.854 |
| answer-level | 0.200 |            0.320 |     0.198 |      0.795 |   1.694 |
| answer-level | 0.300 |            0.040 |     0.277 |      0.898 |   1.412 |
| chain-level  | 0.100 |            0.000 |     0.046 |      0.376 |   2.480 |
| chain-level  | 0.150 |            0.080 |     0.108 |      0.661 |   2.012 |
| chain-level  | 0.200 |            0.040 |     0.153 |      0.737 |   1.836 |
| chain-level  | 0.300 |            0.040 |     0.225 |      0.833 |   1.595 |
