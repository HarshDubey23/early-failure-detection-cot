| pair | acc. | H16/H17/H18 (am. 7-8) | H16' VC-free (calls) | H17' VC-free (FLOPs) | H18' | H19 hyb-free (FLOPs) | H19 hyb-VC (FLOPs) | H19 | H20 |
|---|---|---|---|---|---|---|---|---|---|
| g2_qwen15_qprm | 0.53 | pass / pass / pass | +0.253 [+0.179, +0.394] | -0.274 [-0.368, -0.163] | pass (0.057) | -0.295 [-0.395, -0.202] | -0.025 [-0.061, -0.002] | fail | pass (0.053) |
| g2_phi35_qprm | 0.46 | pass / pass / pass | +0.316 [+0.203, +0.423] | +0.120 [+0.036, +0.208] | pass (0.040) | +0.075 [-0.006, +0.149] | -0.041 [-0.072, -0.010] | fail | pass (0.073) |
| g3_qwen15_qprm | 0.53 | pass / pass / pass | +0.307 [+0.222, +0.452] | +0.089 [+0.020, +0.182] | pass (0.077) | +0.056 [-0.005, +0.125] | -0.033 [-0.072, -0.009] | fail | pass (0.053) |
| g3_qwen7b_qprm | 0.73 | pass / pass / pass | +0.373 [+0.292, +0.475] | -0.000 [-0.029, +0.040] | pass (0.033) | -0.060 [-0.093, -0.017] | -0.059 [-0.103, -0.034] | fail | pass (0.000) |
| g4_qwen7b_qprm | 0.40 | pass / pass / pass | +0.342 [+0.217, +0.433] | +0.168 [+0.072, +0.271] | pass (0.017) | +0.133 [+0.055, +0.238] | -0.027 [-0.061, -0.001] | fail | pass (0.057) |
| g2_qwen15_sky | 0.53 | pass / pass / pass | +0.213 [+0.150, +0.319] | +0.051 [-0.008, +0.116] | pass (0.057) | +0.017 [-0.041, +0.073] | -0.033 [-0.065, -0.009] | fail | pass (0.037) |
| g2_phi35_sky | 0.46 | pass / pass / pass | +0.234 [+0.100, +0.324] | +0.152 [+0.042, +0.233] | pass (0.040) | +0.104 [+0.015, +0.181] | -0.042 [-0.078, -0.009] | fail | pass (0.070) |
| g3_qwen15_sky | 0.53 | pass / pass / pass | +0.242 [+0.167, +0.365] | +0.071 [+0.016, +0.141] | pass (0.077) | +0.034 [-0.015, +0.094] | -0.037 [-0.066, -0.006] | fail | pass (0.087) |
| g3_qwen7b_sky | 0.73 | pass / pass / pass | +0.305 [+0.201, +0.413] | +0.194 [+0.089, +0.311] | pass (0.033) | +0.021 [-0.015, +0.065] | -0.072 [-0.109, -0.037] | fail | pass (0.000) |
| g4_qwen7b_sky | 0.40 | pass / pass / pass | +0.229 [+0.115, +0.342] | +0.183 [+0.046, +0.316] | pass (0.017) | +0.151 [+0.043, +0.260] | -0.026 [-0.070, +0.006] | fail | pass (0.053) |
| s1_code_ut | 0.74 | pass / pass / pass | +0.403 [+0.182, +0.644] | +0.403 [+0.182, +0.644] | fail (0.117) | +0.223 [+0.046, +0.480] | -0.067 [-0.149, -0.009] | fail | pass (0.000) |
| s1_code_qprm | 0.74 | fail / fail / pass | +0.035 [-0.316, +0.347] | -0.122 [-0.385, +0.015] | fail (0.117) | -0.128 [-0.361, +0.006] | -0.005 [-0.052, +0.081] | fail | pass (0.000) |
| s1_code_sky | 0.74 | fail / fail / pass | -0.342 [-0.594, +0.076] | -0.354 [-0.605, -0.005] | fail (0.117) | -0.362 [-0.605, -0.027] | -0.006 [-0.037, +0.099] | fail | pass (0.007) |
| s2_qwen14b_qprm | 0.74 | pass / pass / pass | +0.375 [+0.299, +0.457] | +0.095 [+0.041, +0.208] | pass (0.000) | -0.007 [-0.040, +0.042] | -0.053 [-0.092, -0.026] | fail | pass (0.000) |
| s2_qwen14b_sky | 0.74 | pass / pass / pass | +0.317 [+0.215, +0.414] | +0.260 [+0.152, +0.362] | pass (0.000) | +0.094 [+0.059, +0.129] | -0.069 [-0.110, -0.036] | fail | pass (0.000) |
| s3_llama8b_qprm | 0.47 | pass / pass / pass | +0.321 [+0.205, +0.442] | +0.160 [+0.057, +0.271] | pass (0.073) | +0.112 [+0.024, +0.212] | -0.049 [-0.079, -0.011] | fail | pass (0.083) |
| s3_llama8b_sky | 0.47 | pass / pass / pass | +0.269 [+0.167, +0.386] | +0.209 [+0.120, +0.320] | pass (0.073) | +0.160 [+0.095, +0.246] | -0.046 [-0.084, -0.003] | fail | pass (0.063) |
| s4_mistral7b_qprm | pending | | | | | | | | | |
| s4_mistral7b_sky | pending | | | | | | | | | |

Decision rule (amendments 7/9/10: H17' on at least two thirds of the registered pairs; missing pairs are reported, not counted as passes):
- scale-up (amendment 10): 5/7 analysed pass (9 registered, 2 pending); rule met among analysed pairs
- pooled: scale-up + G2-G4 registered: 8/12 analysed pass (14 registered, 2 pending); rule met among analysed pairs
- sensitivity: pooled + G2-G4 Skywork (deviation): 12/17 analysed pass (19 registered, 2 pending); rule met among analysed pairs
