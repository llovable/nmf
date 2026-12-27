**G1_best_3seed.** Best method per cohort (lowest layer-average z-RMSE) when stochastic baselines are averaged over three seeds. Compared methods: Mean, KNN, softImpute, softImpute-concat, Ridge 1→1, Ridge 2→1, TOBMI, PIMMS-DAE, OmicsNMF, OmiTrans, MIMIR, MOCHI w/o NMF residual, MOCHI.

| Mechanism | Missing rate | Cohorts | MOCHI best | Best method (cohorts) |
|---|---|---|---|---|
| Block | – | 8 | 0 | Ridge 2→1 8 |
| MCAR | 10% | 8 | 4 | MOCHI 4, MIMIR 3, MOCHI w/o NMF residual 1 |
| MCAR | 30% | 8 | 4 | MOCHI 4, MOCHI w/o NMF residual 4 |
| MCAR | 50% | 8 | 4 | MOCHI w/o NMF residual 4, MOCHI 4 |
| MCAR | 70% | 8 | 0 | softImpute-concat 8 |
| MCAR | 90% | 8 | 0 | softImpute-concat 8 |
| Rank-based MNAR | 10% | 8 | 0 | MIMIR 8 |
| Rank-based MNAR | 30% | 8 | 8 | MOCHI 8 |
| Rank-based MNAR | 50% | 8 | 7 | MOCHI 7, softImpute-concat 1 |
| Rank-based MNAR | 70% | 8 | 7 | MOCHI 7, Ridge 2→1 1 |
| Rank-based MNAR | 90% | 8 | 8 | MOCHI 8 |
| Detection limit: feature-wise, evaluation split (main) | 10% | 8 | 7 | MOCHI 7, softImpute-concat 1 |
| Detection limit: feature-wise, evaluation split (main) | 30% | 8 | 0 | OmicsNMF 7, Ridge 1→1 1 |
| Detection limit: feature-wise, evaluation split (main) | 50% | 8 | 0 | OmicsNMF 6, Ridge 2→1 2 |
| Detection limit: feature-wise, evaluation split (main) | 70% | 8 | 0 | Ridge 2→1 4, OmicsNMF 3, Ridge 1→1 1 |
| Detection limit: feature-wise, evaluation split (main) | 90% | 8 | 6 | MOCHI 6, Ridge 2→1 1, MIMIR 1 |
