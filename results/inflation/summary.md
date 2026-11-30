# Retry inflation (exploratory)

Share of checker-passed outputs that are wrong: first attempt vs a retry after a rejection. 95% CIs from a 1000-sample bootstrap over questions.

| domain | first attempt | retry | questions |
|---|---|---|---|
| document_qa | 0.133 [0.117, 0.150] | 0.159 [0.135, 0.183] | 450 |
| reasoning | 0.121 [0.102, 0.140] | 0.338 [0.305, 0.374] | 796 |
| reasoning, PRM checker (tau 0.3) | 0.427 [0.399, 0.456] | 0.713 [0.658, 0.768] | 500 |
| reasoning, PRM checker (tau 0.5) | 0.313 [0.284, 0.340] | 0.594 [0.550, 0.634] | 500 |
| reasoning, PRM checker (tau 0.7) | 0.146 [0.122, 0.170] | 0.354 [0.308, 0.399] | 500 |

Failure correlation (RAGTruth): {"cross_family": {"p_wrong2_given_wrong1": 0.406, "p_wrong_given_retry_pass": 0.1471, "n_pairs": 10566}, "same_family": {"p_wrong2_given_wrong1": 0.654, "p_wrong_given_retry_pass": 0.2228, "n_pairs": 2692}}
