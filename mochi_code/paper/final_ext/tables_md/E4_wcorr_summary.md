**E4_wcorr_summary.** Coefficient-head readout: Pearson correlation between predicted and true NMF coefficients of a withheld layer, averaged over components; mean ± SD over 3 training seeds, on the training and the test split. Source: results/ext/final_wcorr/<coh>.tsv (eval_wcorr.py).

| Cohort | Method | train Protein | train RNA | train Methylation | test Protein | test RNA | test Methylation |
|---|---|---|---|---|---|---|---|
| BRCA | MOCHI | 0.796 ± 0.008 | 0.832 ± 0.006 | 0.840 ± 0.007 | 0.429 ± 0.040 | 0.724 ± 0.035 | 0.732 ± 0.024 |
| BRCA | MOCHI w/o NMF residual | 0.881 ± 0.059 | 0.891 ± 0.051 | 0.912 ± 0.037 | 0.535 ± 0.009 | 0.766 ± 0.005 | 0.802 ± 0.010 |
| LUAD | MOCHI | 0.828 ± 0.001 | 0.848 ± 0.006 | 0.886 ± 0.001 | 0.407 ± 0.011 | 0.711 ± 0.003 | 0.683 ± 0.007 |
| LUAD | MOCHI w/o NMF residual | 0.920 ± 0.018 | 0.920 ± 0.020 | 0.947 ± 0.010 | 0.538 ± 0.005 | 0.776 ± 0.007 | 0.762 ± 0.008 |
| KIRC | MOCHI | 0.820 ± 0.029 | 0.815 ± 0.074 | 0.851 ± 0.044 | 0.464 ± 0.034 | 0.623 ± 0.035 | 0.668 ± 0.011 |
| KIRC | MOCHI w/o NMF residual | 0.922 ± 0.014 | 0.915 ± 0.023 | 0.929 ± 0.010 | 0.529 ± 0.007 | 0.695 ± 0.007 | 0.711 ± 0.014 |
| LGG | MOCHI | 0.693 ± 0.104 | 0.686 ± 0.093 | 0.591 ± 0.147 | 0.452 ± 0.011 | 0.579 ± 0.045 | 0.612 ± 0.082 |
| LGG | MOCHI w/o NMF residual | 0.859 ± 0.017 | 0.822 ± 0.012 | 0.863 ± 0.007 | 0.483 ± 0.014 | 0.644 ± 0.005 | 0.740 ± 0.003 |
| BLCA | MOCHI | 0.824 ± 0.017 | 0.840 ± 0.034 | 0.848 ± 0.046 | 0.439 ± 0.016 | 0.733 ± 0.021 | 0.692 ± 0.012 |
| BLCA | MOCHI w/o NMF residual | 0.899 ± 0.035 | 0.876 ± 0.033 | 0.920 ± 0.025 | 0.486 ± 0.011 | 0.742 ± 0.020 | 0.763 ± 0.011 |
| HNSC | MOCHI | 0.821 ± 0.027 | 0.824 ± 0.042 | 0.850 ± 0.041 | 0.335 ± 0.025 | 0.639 ± 0.011 | 0.705 ± 0.015 |
| HNSC | MOCHI w/o NMF residual | 0.921 ± 0.004 | 0.910 ± 0.001 | 0.932 ± 0.006 | 0.387 ± 0.012 | 0.700 ± 0.004 | 0.750 ± 0.005 |
| STAD | MOCHI | 0.841 ± 0.010 | 0.853 ± 0.007 | 0.837 ± 0.009 | 0.418 ± 0.016 | 0.663 ± 0.010 | 0.665 ± 0.008 |
| STAD | MOCHI w/o NMF residual | 0.878 ± 0.035 | 0.869 ± 0.032 | 0.908 ± 0.023 | 0.449 ± 0.005 | 0.655 ± 0.007 | 0.689 ± 0.008 |
| THCA | MOCHI | 0.845 ± 0.004 | 0.855 ± 0.003 | 0.839 ± 0.009 | 0.456 ± 0.025 | 0.695 ± 0.016 | 0.740 ± 0.014 |
| THCA | MOCHI w/o NMF residual | 0.869 ± 0.078 | 0.877 ± 0.049 | 0.877 ± 0.042 | 0.524 ± 0.009 | 0.721 ± 0.009 | 0.765 ± 0.020 |
