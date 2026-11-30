| set | run | H5 | H6 | H7 | H10 | H11 | H12 | H15 | H16* | H17* | H18* | combo-wvote | wvote-vote | wvotek-vote_rt | max P(viol) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | r1_math_qwen7b_prm | fail | pass | pass | pass | fail | pass | fail | pass | fail | pass | -0.014 [-0.100, +0.072] | +0.069 [+0.015, +0.171] | +0.116 [-0.054, +0.895] | 0.070 (0.15/wvote@3) |
| confirmatory | r1_math_qwen7b_judge | fail | fail | fail | pass | fail | pass (expl.) | fail | pass | fail | pass | +0.062 [-0.122, +0.220] | +0.003 [-0.105, +0.170] | +0.129 [-0.107, +0.929] | 0.110 (0.15/check@3) |
| confirmatory | r2_gsm8k_qwen15_prm | fail | pass | fail | pass | pass | pass (expl.) | pass | pass | fail | pass | -0.019 [-0.059, +0.023] | +0.134 [+0.091, +0.157] | +0.213 [+0.024, +1.000] | 0.130 (0.15/check@3) |
| confirmatory | r2_gsm8k_qwen15_judge | fail | pass | fail | pass | pass | pass (expl.) | fail | pass | fail | pass | -0.014 [-0.107, +0.037] | +0.120 [+0.061, +0.156] | +0.199 [+0.005, +0.982] | 0.130 (0.15/check@3) |
| confirmatory | r3_gsm8k_qwenmath15_prm | fail | fail | pass | pass | pass | fail (expl.) | fail | pass | fail | pass | -0.001 [-0.007, +0.000] | +0.000 [+0.000, +0.000] | +0.038 [+0.002, +1.000] | 0.100 (0.1/wvote@4) |
| confirmatory | r3_gsm8k_qwenmath15_judge | fail | fail | fail | pass | fail | fail (expl.) | pass | pass | fail | pass | -0.004 [-0.019, +0.000] | +0.000 [+0.000, +0.000] | +0.036 [-0.014, +0.986] | 0.110 (0.1/check@2) |
| confirmatory | r4_math_dsmath7b_prm | fail | fail | fail | pass | fail | pass | fail | pass | fail | pass | +0.187 [-0.224, +0.533] | -0.161 [-0.387, +0.187] | +0.238 [-0.171, +0.543] | 0.120 (0.3/wvote@2) |
| exploratory | math_qwen15_prm | fail | fail | pass | pass | fail | pass (expl.) | fail | pass | fail | pass | -0.026 [-0.127, +0.066] | +0.103 [-0.019, +0.252] | +0.066 [-0.062, +0.626] | 0.090 (0.3/wvote@2) |
| exploratory | math_judge_qwen15 | pass | fail | pass | pass | fail | pass (expl.) | fail | pass | fail | pass | +0.586 [+0.352, +0.759] | -0.510 [-0.666, -0.358] | +0.032 [-0.122, +0.571] | 0.100 (0.2/check@2) |
| exploratory | math_phi35 | fail | fail | pass | pass | fail | pass (expl.) | fail | pass | fail | pass | -0.024 [-0.214, +0.095] | +0.129 [-0.015, +0.237] | +0.151 [-0.080, +0.525] | 0.085 (0.3/combo@4) |
| exploratory | hotpot_qwen7b | fail | fail | pass | fail | fail | fail (expl.) | fail | - | - | - | +0.061 [-0.677, +0.671] | -0.121 [-0.637, +0.047] | +0.169 [-0.100, +0.682] | 0.080 (0.2/vote@3) |
| exploratory | hotpot_phi35 | fail | fail | pass | fail | fail | fail (expl.) | fail | - | - | - | +0.012 [+0.000, +0.606] | -0.006 [+0.000, +0.000] | +0.026 [-0.087, +0.636] | 0.040 (0.2/combo@4) |

H12 registered only for PRM-checked MATH-500 runs; (expl.) = outside that scope. *H16-H18 (amendment 7) are
confirmatory only on G2-G4; on these runs they are exploratory.
