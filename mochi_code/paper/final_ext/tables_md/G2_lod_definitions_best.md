**G2_lod_definitions_best.** Detection-limit MNAR under four definitions: best method per cohort by missing rate. Main: per feature, the lowest fraction r of observed evaluation-split values. Layer-wide threshold: one r-quantile of all observed cells of the layer on the original scale. Training-split threshold: per-feature r-quantile of the training split applied to the evaluation split. Noisy boundary: main rule after adding N(0, 0.5²) noise (z units) to the values before ranking, three mask seeds. Source: results/ext/final_lodvar_<coh>, results/ext/final_lod_<coh>.

| Mechanism | Missing rate | Cohorts | MOCHI best | Best method (cohorts) |
|---|---|---|---|---|
| Detection limit: feature-wise, evaluation split (main) | 10% | 8 | 7 | MOCHI 7, softImpute-concat 1 |
| Detection limit: feature-wise, evaluation split (main) | 30% | 8 | 0 | OmicsNMF 7, Ridge 1→1 1 |
| Detection limit: feature-wise, evaluation split (main) | 50% | 8 | 0 | OmicsNMF 6, Ridge 2→1 2 |
| Detection limit: feature-wise, evaluation split (main) | 70% | 8 | 0 | Ridge 2→1 4, OmicsNMF 3, Ridge 1→1 1 |
| Detection limit: feature-wise, evaluation split (main) | 90% | 8 | 6 | MOCHI 6, Ridge 2→1 1, MIMIR 1 |
| Detection limit: layer-wide threshold | 10% | 8 | 1 | MIMIR 6, softImpute-concat 1, MOCHI 1 |
| Detection limit: layer-wide threshold | 30% | 8 | 0 | OmicsNMF 6, Ridge 2→1 1, OmiTrans 1 |
| Detection limit: layer-wide threshold | 50% | 8 | 0 | OmicsNMF 4, Ridge 2→1 3, Ridge 1→1 1 |
| Detection limit: layer-wide threshold | 70% | 8 | 0 | Ridge 2→1 5, OmicsNMF 1, Ridge 1→1 1, MIMIR 1 |
| Detection limit: layer-wide threshold | 90% | 8 | 8 | MOCHI 8 |
| Detection limit: feature-wise, training-split threshold | 10% | 8 | 3 | softImpute-concat 4, MOCHI 3, OmicsNMF 1 |
| Detection limit: feature-wise, training-split threshold | 30% | 8 | 0 | OmicsNMF 7, Ridge 1→1 1 |
| Detection limit: feature-wise, training-split threshold | 50% | 8 | 0 | OmicsNMF 6, Ridge 2→1 2 |
| Detection limit: feature-wise, training-split threshold | 70% | 8 | 0 | Ridge 2→1 4, OmicsNMF 3, Ridge 1→1 1 |
| Detection limit: feature-wise, training-split threshold | 90% | 8 | 5 | MOCHI 5, MIMIR 3 |
| Detection limit: noisy boundary | 10% | 8 | 7 | MOCHI 7, softImpute-concat 1 |
| Detection limit: noisy boundary | 30% | 8 | 0 | OmicsNMF 7, softImpute-concat 1 |
| Detection limit: noisy boundary | 50% | 8 | 0 | OmicsNMF 5, Ridge 2→1 2, Ridge 1→1 1 |
| Detection limit: noisy boundary | 70% | 8 | 0 | Ridge 2→1 7, OmicsNMF 1 |
| Detection limit: noisy boundary | 90% | 8 | 8 | MOCHI 8 |
