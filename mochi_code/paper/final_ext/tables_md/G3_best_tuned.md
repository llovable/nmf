**G3_best_tuned.** Best method per cohort when OmicsNMF and OmiTrans are replaced by their tuned versions (other baselines as in G1_best_3seed).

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
| Detection limit: feature-wise, evaluation split (main) | 30% | 8 | 0 | Ridge 2→1 6, Ridge 1→1 2 |
| Detection limit: feature-wise, evaluation split (main) | 50% | 8 | 0 | Ridge 2→1 6, Ridge 1→1 2 |
| Detection limit: feature-wise, evaluation split (main) | 70% | 8 | 0 | Ridge 2→1 7, Ridge 1→1 1 |
| Detection limit: feature-wise, evaluation split (main) | 90% | 8 | 6 | MOCHI 6, Ridge 2→1 1, MIMIR 1 |
| Detection limit: layer-wide threshold | 10% | 8 | 1 | MIMIR 6, softImpute-concat 1, MOCHI 1 |
| Detection limit: layer-wide threshold | 30% | 8 | 0 | Ridge 2→1 4, OmiTrans (tuned) 3, Ridge 1→1 1 |
| Detection limit: layer-wide threshold | 50% | 8 | 0 | Ridge 2→1 7, Ridge 1→1 1 |
| Detection limit: layer-wide threshold | 70% | 8 | 0 | Ridge 2→1 6, Ridge 1→1 1, MIMIR 1 |
| Detection limit: layer-wide threshold | 90% | 8 | 8 | MOCHI 8 |
| Detection limit: feature-wise, training-split threshold | 10% | 8 | 4 | MOCHI 4, softImpute-concat 4 |
| Detection limit: feature-wise, training-split threshold | 30% | 8 | 0 | Ridge 2→1 6, Ridge 1→1 2 |
| Detection limit: feature-wise, training-split threshold | 50% | 8 | 0 | Ridge 2→1 6, Ridge 1→1 2 |
| Detection limit: feature-wise, training-split threshold | 70% | 8 | 0 | Ridge 2→1 7, Ridge 1→1 1 |
| Detection limit: feature-wise, training-split threshold | 90% | 8 | 5 | MOCHI 5, MIMIR 3 |
| Detection limit: noisy boundary | 10% | 8 | 7 | MOCHI 7, softImpute-concat 1 |
| Detection limit: noisy boundary | 30% | 8 | 4 | MOCHI 4, Ridge 2→1 2, OmicsNMF (tuned) 1, softImpute-concat 1 |
| Detection limit: noisy boundary | 50% | 8 | 0 | Ridge 2→1 7, Ridge 1→1 1 |
| Detection limit: noisy boundary | 70% | 8 | 0 | Ridge 2→1 8 |
| Detection limit: noisy boundary | 90% | 8 | 8 | MOCHI 8 |
