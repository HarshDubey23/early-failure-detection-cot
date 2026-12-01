# Example 1 (Thm. 1) verification, stage 88

Delivered-risk budget eps = 0.2. Objective = coverage - mu * (expected second samples).

| example | mu | optimum (LP) | optimum (brute) | lambda* | best single bar (randomised) | best deterministic single bar | best per-attempt bars |
|---|---|---|---|---|---|---|---|
| new | 0.0 | 0.6562 | 0.6562 | 2.500 | 0.6000 (tau=0.45, theta=0.4, cov=0.6000) | 0.5000 (tau=0.3, cov=0.5000) | 0.6562 (tau1=0.0, tau2=0.6, cov=0.6562) |
| new | 0.05 | 0.6219 | 0.6219 | 2.750 | 0.5750 (tau=0.45, theta=0.4, cov=0.6000) | 0.4750 (tau=0.3, cov=0.5000) | 0.6062 (tau1=0.0, tau2=0.6, cov=0.6562) |
| old | 0.0 | 0.9000 | 0.9000 | 2.000 | 0.9000 (tau=0.5, theta=0.6, cov=0.9000) | 0.7500 (tau=0.3, cov=0.7500) | 0.9000 (tau1=0.0, tau2=0.7, cov=0.9000) |
