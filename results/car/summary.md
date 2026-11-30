# Choke-Aware Restart: a hallucination budget for a restart chain (exploratory)

RAGTruth human labels, detector LettuceDetect-base, chains of K = 3, delta = 0.1.

## Leave one generator out (held-out generator answers first)

| method       |   eps |   violations_of_6 |   mean_pi |   worst_pi |   coverage |   calls |
|:-------------|------:|------------------:|----------:|-----------:|-----------:|--------:|
| CAR          | 0.100 |                 2 |     0.059 |      0.118 |      0.415 |   2.456 |
| CAR          | 0.150 |                 2 |     0.126 |      0.222 |      0.828 |   1.654 |
| CAR          | 0.200 |                 2 |     0.169 |      0.277 |      0.927 |   1.398 |
| CAR          | 0.300 |                 3 |     0.246 |      0.379 |      0.974 |   1.223 |
| CAR+shift    | 0.100 |                 0 |     0.067 |      0.092 |      0.716 |   2.081 |
| CAR+shift    | 0.150 |                 0 |     0.100 |      0.118 |      0.869 |   1.812 |
| CAR+shift    | 0.200 |                 0 |     0.125 |      0.167 |      0.921 |   1.609 |
| CAR+shift    | 0.300 |                 0 |     0.171 |      0.262 |      0.960 |   1.437 |
| answer-level | 0.100 |                 3 |     0.099 |      0.178 |      0.739 |   1.915 |
| answer-level | 0.150 |                 3 |     0.156 |      0.260 |      0.919 |   1.492 |
| answer-level | 0.200 |                 3 |     0.208 |      0.348 |      0.965 |   1.320 |
| answer-level | 0.300 |                 3 |     0.255 |      0.393 |      0.985 |   1.209 |
| chain-level  | 0.100 |                 2 |     0.079 |      0.132 |      0.688 |   2.015 |
| chain-level  | 0.150 |                 2 |     0.135 |      0.230 |      0.879 |   1.603 |
| chain-level  | 0.200 |                 3 |     0.185 |      0.298 |      0.953 |   1.376 |
| chain-level  | 0.300 |                 3 |     0.254 |      0.393 |      0.984 |   1.211 |

## In distribution (50 random source halves)

| method       |   eps |   violation_rate |   mean_pi |   coverage |   calls |
|:-------------|------:|-----------------:|----------:|-----------:|--------:|
| CAR          | 0.100 |            0.000 |     0.020 |      0.137 |   2.771 |
| CAR          | 0.150 |            0.000 |     0.098 |      0.767 |   1.771 |
| CAR          | 0.200 |            0.000 |     0.146 |      0.899 |   1.461 |
| CAR          | 0.300 |            0.000 |     0.225 |      0.964 |   1.264 |
| answer-level | 0.100 |            0.160 |     0.084 |      0.730 |   1.930 |
| answer-level | 0.150 |            0.280 |     0.144 |      0.920 |   1.498 |
| answer-level | 0.200 |            0.320 |     0.193 |      0.959 |   1.348 |
| answer-level | 0.300 |            0.000 |     0.255 |      0.985 |   1.209 |
| chain-level  | 0.100 |            0.000 |     0.054 |      0.559 |   2.218 |
| chain-level  | 0.150 |            0.040 |     0.117 |      0.856 |   1.659 |
| chain-level  | 0.200 |            0.040 |     0.162 |      0.942 |   1.420 |
| chain-level  | 0.300 |            0.000 |     0.246 |      0.981 |   1.229 |
