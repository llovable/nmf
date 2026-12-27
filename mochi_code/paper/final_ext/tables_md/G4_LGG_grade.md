**G4_LGG_grade.** LGG histological grade G3 versus G2 (68 positives / 128 evaluated patients), used because LGG has no stage variable. AUROC with one layer imputed; single runs with 95% bootstrap interval (2,000 resamples), MOCHI variants as mean ± SD over three seeds. Source: results/ext/final_down_grade_lgg/downstream_auc.tsv.

| Method | Imputed RNA | Imputed protein | Imputed methylation |
|---|---|---|---|
| Oracle (measured) | 0.745 [0.656, 0.827] | 0.670 [0.573, 0.757] | 0.711 [0.625, 0.799] |
| Mean | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| Ridge 2→1 | 0.714 [0.625, 0.801] | 0.723 [0.631, 0.801] | 0.757 [0.674, 0.836] |
| MIMIR | 0.707 [0.619, 0.794] | 0.696 [0.606, 0.784] | 0.749 [0.664, 0.830] |
| MOCHI | 0.719 ± 0.009 | 0.712 ± 0.005 | 0.739 ± 0.016 |
| MOCHI w/o NMF residual | 0.707 ± 0.000 | 0.700 ± 0.002 | 0.725 ± 0.015 |
| MOCHI w/o content tokens | 0.713 ± 0.009 | 0.699 ± 0.010 | 0.737 ± 0.012 |
| MOCHI w/o NMF prior | 0.703 ± 0.007 | 0.695 ± 0.010 | 0.721 ± 0.011 |
