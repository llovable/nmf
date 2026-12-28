**G5_paired_MOCHI_vs_MIMIR.** Paired tests across cohorts, MOCHI (and MOCHI w/o NMF residual) against MIMIR. The unit is the cohort (n = 8): for each mechanism and missing rate the layer-average test z-RMSE, averaged over three training seeds, is paired by cohort and the difference model − MIMIR is tested against zero; negative means the model is lower. 95% CI from the t distribution (7 d.f.); two-sided paired t-test and exact Wilcoxon signed-rank test. With eight cohorts the smallest possible two-sided Wilcoxon p is 2/256 = 0.008, reached when all eight differences have the same sign. Holm adjustment over the 16 conditions of each model; because of that floor no Holm-adjusted Wilcoxon p can fall below 0.125. Source: same files as G1_baseline_seeds.

| Model | Mechanism | Missing rate | Cohorts | Mean difference (model − MIMIR) | 95% CI | Cohorts with model lower | Paired t-test p | Holm-adjusted p (t-test) | Wilcoxon signed-rank p (exact) | Holm-adjusted p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|---|---|
| MOCHI | Block | – | 8 | +0.0093 | +0.0020 to +0.0166 | 1 | 0.020 | 0.079 | 0.016 | 0.125 |
| MOCHI | MCAR | 10% | 8 | −0.0008 | −0.0031 to +0.0014 | 5 | 0.411 | 0.822 | 0.547 | 0.625 |
| MOCHI | MCAR | 30% | 8 | −0.0155 | −0.0178 to −0.0132 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 50% | 8 | −0.0237 | −0.0260 to −0.0213 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 70% | 8 | −0.0215 | −0.0246 to −0.0185 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 90% | 8 | −0.0093 | −0.0120 to −0.0066 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 10% | 8 | +0.0076 | +0.0048 to +0.0104 | 0 | <0.001 | 0.003 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 30% | 8 | −0.0085 | −0.0110 to −0.0060 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 50% | 8 | −0.0102 | −0.0132 to −0.0073 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 70% | 8 | −0.0070 | −0.0101 to −0.0040 | 8 | 0.001 | 0.007 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 90% | 8 | −0.0091 | −0.0114 to −0.0068 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 10% | 8 | −0.0325 | −0.0372 to −0.0277 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 30% | 8 | −0.0024 | −0.0100 to +0.0052 | 6 | 0.477 | 0.822 | 0.312 | 0.625 |
| MOCHI | Detection-limit MNAR | 50% | 8 | +0.0128 | +0.0054 to +0.0202 | 0 | 0.005 | 0.024 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 70% | 8 | +0.0118 | +0.0063 to +0.0172 | 0 | 0.001 | 0.008 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 90% | 8 | −0.0025 | −0.0051 to +0.0001 | 6 | 0.055 | 0.164 | 0.078 | 0.234 |
| MOCHI w/o NMF residual | Block | – | 8 | +0.0025 | −0.0005 to +0.0055 | 2 | 0.089 | 0.316 | 0.109 | 0.328 |
| MOCHI w/o NMF residual | MCAR | 10% | 8 | +0.0004 | −0.0026 to +0.0034 | 5 | 0.737 | 1.000 | 0.945 | 1.000 |
| MOCHI w/o NMF residual | MCAR | 30% | 8 | −0.0153 | −0.0179 to −0.0126 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 50% | 8 | −0.0240 | −0.0260 to −0.0220 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 70% | 8 | −0.0230 | −0.0247 to −0.0214 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 90% | 8 | −0.0116 | −0.0134 to −0.0097 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 10% | 8 | +0.0065 | +0.0036 to +0.0094 | 0 | 0.001 | 0.005 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 30% | 8 | +0.0023 | −0.0004 to +0.0050 | 2 | 0.079 | 0.316 | 0.078 | 0.312 |
| MOCHI w/o NMF residual | Rank-based MNAR | 50% | 8 | +0.0059 | +0.0042 to +0.0077 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 70% | 8 | +0.0082 | +0.0065 to +0.0099 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 90% | 8 | +0.0000 | −0.0015 to +0.0015 | 4 | 0.990 | 1.000 | 0.945 | 1.000 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 10% | 8 | −0.0196 | −0.0243 to −0.0149 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 30% | 8 | +0.0119 | +0.0069 to +0.0170 | 0 | <0.001 | 0.005 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 50% | 8 | +0.0257 | +0.0206 to +0.0307 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 70% | 8 | +0.0258 | +0.0225 to +0.0292 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 90% | 8 | +0.0072 | +0.0054 to +0.0090 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
