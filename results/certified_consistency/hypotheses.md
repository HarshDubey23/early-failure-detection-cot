| set | run | H5 | H6 | H7 | H10 | H11 | H12 | H15 | H16* | H17* | H18* | combo-wvote | wvote-vote | wvotek-vote | max P(viol) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | r1_math_qwen7b_prm | fail | pass | pass | pass | fail | pass | fail | pass | fail | pass | -0.014 [-0.100, +0.072] | +0.069 [+0.015, +0.171] | +0.064 [+0.000, +0.169] | 0.070 (0.15/wvote@3) |
| confirmatory | r1_math_qwen7b_judge | fail | fail | fail | pass | fail | pass (expl.) | fail | pass | fail | pass | +0.062 [-0.122, +0.220] | +0.003 [-0.105, +0.170] | +0.077 [-0.063, +0.140] | 0.110 (0.15/check@3) |
| confirmatory | r2_gsm8k_qwen15_prm | fail | pass | fail | pass | pass | pass (expl.) | pass | pass | pass | pass | -0.019 [-0.059, +0.023] | +0.134 [+0.091, +0.157] | +0.137 [+0.102, +0.157] | 0.130 (0.15/check@3) |
| confirmatory | r2_gsm8k_qwen15_judge | fail | pass | fail | pass | pass | pass (expl.) | fail | pass | fail | pass | -0.014 [-0.107, +0.037] | +0.120 [+0.061, +0.156] | +0.123 [+0.098, +0.141] | 0.130 (0.15/check@3) |
| confirmatory | r3_gsm8k_qwenmath15_prm | fail | fail | pass | pass | fail | fail (expl.) | fail | fail | fail | pass | -0.001 [-0.007, +0.000] | +0.000 [+0.000, +0.000] | -0.010 [+0.000, +0.000] | 0.100 (0.1/wvote@4) |
| confirmatory | r3_gsm8k_qwenmath15_judge | fail | fail | fail | pass | fail | fail (expl.) | pass | fail | fail | pass | -0.004 [-0.019, +0.000] | +0.000 [+0.000, +0.000] | -0.012 [-0.017, -0.008] | 0.110 (0.1/check@2) |
| confirmatory | r4_math_dsmath7b_prm | fail | fail | fail | pass | fail | pass | fail | pass | pass | pass | +0.187 [-0.224, +0.533] | -0.161 [-0.387, +0.187] | +0.082 [-0.359, +0.376] | 0.120 (0.3/wvote@2) |
| confirmatory G2-G4 | g2_qwen15_qprm | fail | pass | fail | pass | pass | pass | pass | pass | pass | pass | -0.001 [-0.091, +0.076] | +0.157 [+0.008, +0.324] | +0.186 [+0.036, +0.358] | 0.125 (0.15/wvote@3) |
| confirmatory G2-G4 | g2_phi35_qprm | fail | pass | pass | pass | pass | pass | pass | pass | pass | pass | +0.038 [-0.048, +0.127] | +0.197 [+0.012, +0.295] | +0.256 [+0.040, +0.330] | 0.090 (0.2/check@3) |
| confirmatory G2-G4 | g3_qwen15_qprm | fail | pass | pass | pass | pass | pass | pass | pass | pass | pass | +0.018 [-0.077, +0.098] | +0.203 [+0.028, +0.361] | +0.251 [+0.068, +0.379] | 0.090 (0.2/wvote@4) |
| confirmatory G2-G4 | g3_qwen7b_qprm | fail | pass | pass | pass | pass | pass | pass | pass | pass | pass | -0.018 [-0.087, +0.048] | +0.097 [+0.003, +0.184] | +0.107 [+0.038, +0.168] | 0.085 (0.1/vote@3) |
| confirmatory G2-G4 | g4_qwen7b_qprm | fail | fail | fail | pass | pass | pass (expl.) | fail | pass | pass | pass | +0.342 [+0.000, +0.506] | -0.006 [-0.361, +0.057] | +0.356 [+0.056, +0.494] | 0.105 (0.3/check@2) |
| confirmatory scale-up | s1_code_ut | fail | fail | pass | pass | fail | fail (expl.) | fail | pass | pass | pass | -0.025 [-0.214, +0.066] | +0.114 [-0.001, +0.237] | +0.110 [-0.002, +0.237] | 0.085 (0.1/wvote@4) |
| confirmatory scale-up | s1_code_qprm | fail | fail | pass | pass | fail | pass (expl.) | fail | fail | fail | pass | -0.063 [-0.819, +0.106] | +0.082 [-0.022, +0.207] | -0.043 [-0.901, +0.229] | 0.100 (0.2/wvote@3) |
| confirmatory scale-up | s1_code_sky | fail | fail | pass | pass | fail | fail (expl.) | fail | fail | fail | pass | -0.243 [-0.943, +0.094] | +0.071 [-0.003, +0.191] | -0.361 [-0.907, +0.123] | 0.075 (0.1/wvote@3) |
| confirmatory scale-up | s2_qwen14b_qprm | fail | fail | pass | pass | fail | pass | pass | pass | pass | pass | -0.015 [-0.093, +0.068] | +0.079 [-0.006, +0.158] | +0.088 [-0.009, +0.201] | 0.095 (0.15/check@3) |
| confirmatory scale-up | s2_qwen14b_sky | fail | fail | pass | pass | fail | pass | pass | pass | pass | pass | -0.014 [-0.090, +0.059] | +0.064 [-0.010, +0.162] | +0.051 [-0.043, +0.153] | 0.085 (0.2/wvote@4) |
| confirmatory scale-up | s3_llama8b_qprm | fail | fail | fail | pass | pass | pass | pass | pass | pass | pass | +0.033 [-0.070, +0.134] | +0.201 [-0.019, +0.342] | +0.265 [+0.055, +0.383] | 0.105 (0.3/wvote@3) |
| confirmatory scale-up | s3_llama8b_sky | fail | pass | pass | pass | pass | pass | pass | pass | pass | pass | -0.012 [-0.123, +0.100] | +0.221 [+0.025, +0.332] | +0.239 [+0.013, +0.351] | 0.085 (0.2/wvote@2) |
| confirmatory scale-up | s4_mistral7b_qprm | fail | fail | pass | pass | fail | fail | fail | pass | pass | pass | +0.020 [-0.149, +0.196] | +0.022 [+0.000, +0.167] | +0.113 [+0.000, +0.212] | 0.085 (0.2/wvote@4) |
| confirmatory scale-up | s4_mistral7b_sky | fail | fail | pass | pass | fail | fail | fail | fail | fail | pass | +0.006 [-0.125, +0.183] | +0.014 [+0.000, +0.133] | +0.043 [+0.000, +0.191] | 0.080 (0.3/check@4) |
| exploratory | math_qwen15_prm | fail | fail | pass | pass | fail | pass (expl.) | fail | fail | fail | pass | -0.026 [-0.127, +0.066] | +0.103 [-0.019, +0.252] | +0.093 [-0.034, +0.269] | 0.090 (0.3/wvote@2) |
| exploratory | math_judge_qwen15 | pass | fail | pass | pass | fail | pass (expl.) | fail | fail | fail | pass | +0.586 [+0.352, +0.759] | -0.510 [-0.666, -0.358] | +0.059 [-0.086, +0.193] | 0.100 (0.2/check@2) |
| exploratory | math_phi35 | fail | fail | pass | pass | fail | pass (expl.) | fail | fail | fail | pass | -0.024 [-0.214, +0.095] | +0.129 [-0.015, +0.237] | +0.127 [-0.073, +0.220] | 0.085 (0.3/combo@4) |
| exploratory | hotpot_qwen7b | fail | fail | pass | fail | fail | fail (expl.) | fail | - | - | - | +0.061 [-0.677, +0.671] | -0.121 [-0.637, +0.047] | +0.008 [-0.541, +0.490] | 0.080 (0.2/vote@3) |
| exploratory | hotpot_phi35 | fail | fail | pass | fail | fail | fail (expl.) | fail | - | - | - | +0.012 [+0.000, +0.606] | -0.006 [+0.000, +0.000] | +0.018 [-0.000, +0.596] | 0.040 (0.2/combo@4) |

H12 registered only for PRM-checked MATH-500 runs; (expl.) = outside that scope. *H16-H18 (amendment 7) are
confirmatory only on G2-G4 (stage 85, amendment 7/8 form; also in hypotheses_g.md); on R1-R4 and the
earlier runs they are exploratory.
Gains: mean of the two-level bootstrap replicates [2.5%, 97.5%]; the mean can lie outside the interval when
fewer than 2.5% of replicates differ (r3_gsm8k_qwenmath15_prm wvotek-vote: 2 of 200 replicates, see
r3_gsm8k_qwenmath15_prm/bootstrap_outliers.md, stage 89).
