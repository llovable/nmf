**G2_lod_definitions_mean8.** Layer-average z-RMSE averaged over the eight cohorts, by detection-limit definition, method and missing rate (stochastic baselines: three-seed means).

| Definition | Method | 10% | 30% | 50% | 70% | 90% |
|---|---|---|---|---|---|---|
| Detection limit: feature-wise, evaluation split (main) | Mean | 1.571 | 1.185 | 0.957 | 0.835 | 0.848 |
| Detection limit: feature-wise, evaluation split (main) | KNN | 1.467 | 1.468 | 1.556 | 1.717 | 2.082 |
| Detection limit: feature-wise, evaluation split (main) | softImpute | 1.522 | 1.531 | 1.544 | 1.264 | 0.969 |
| Detection limit: feature-wise, evaluation split (main) | softImpute-concat | 1.114 | 1.132 | 1.26 | 1.466 | 1.555 |
| Detection limit: feature-wise, evaluation split (main) | Ridge 1→1 | 1.285 | 1.007 | 0.828 | 0.741 | 0.784 |
| Detection limit: feature-wise, evaluation split (main) | Ridge 2→1 | 1.269 | 1.001 | 0.825 | 0.737 | 0.781 |
| Detection limit: feature-wise, evaluation split (main) | TOBMI | 1.45 | 1.149 | 0.955 | 0.852 | 0.883 |
| Detection limit: feature-wise, evaluation split (main) | PIMMS-DAE | 1.306 | 1.114 | 0.957 | 0.831 | 0.805 |
| Detection limit: feature-wise, evaluation split (main) | OmicsNMF | 1.188 | 0.934 | 0.8 | 0.765 | 0.891 |
| Detection limit: feature-wise, evaluation split (main) | OmiTrans | 1.329 | 1.042 | 0.855 | 0.764 | 0.813 |
| Detection limit: feature-wise, evaluation split (main) | MIMIR | 1.144 | 1.054 | 0.921 | 0.799 | 0.773 |
| Detection limit: feature-wise, evaluation split (main) | MOCHI w/o NMF residual | 1.124 | 1.066 | 0.947 | 0.825 | 0.78 |
| Detection limit: feature-wise, evaluation split (main) | MOCHI | 1.112 | 1.052 | 0.934 | 0.811 | 0.77 |
| Detection limit: layer-wide threshold | Mean | 1.146 | 1.054 | 0.938 | 0.891 | 0.935 |
| Detection limit: layer-wide threshold | KNN | 1.507 | 1.778 | 1.987 | 2.168 | 2.037 |
| Detection limit: layer-wide threshold | softImpute | 1.585 | 1.509 | 1.365 | 1.173 | 1.017 |
| Detection limit: layer-wide threshold | softImpute-concat | 0.872 | 1.266 | 1.525 | 1.668 | 1.387 |
| Detection limit: layer-wide threshold | Ridge 1→1 | 0.946 | 0.886 | 0.817 | 0.81 | 0.893 |
| Detection limit: layer-wide threshold | Ridge 2→1 | 0.925 | 0.878 | 0.811 | 0.803 | 0.89 |
| Detection limit: layer-wide threshold | TOBMI | 1.048 | 1.0 | 0.928 | 0.913 | 0.985 |
| Detection limit: layer-wide threshold | PIMMS-DAE | 0.956 | 0.986 | 0.924 | 0.859 | 0.895 |
| Detection limit: layer-wide threshold | OmicsNMF | 0.89 | 0.85 | 0.81 | 0.856 | 1.064 |
| Detection limit: layer-wide threshold | OmiTrans | 0.932 | 0.888 | 0.839 | 0.845 | 0.934 |
| Detection limit: layer-wide threshold | MIMIR | 0.832 | 0.917 | 0.871 | 0.815 | 0.867 |
| Detection limit: layer-wide threshold | MOCHI w/o NMF residual | 0.839 | 0.935 | 0.892 | 0.827 | 0.864 |
| Detection limit: layer-wide threshold | MOCHI | 0.839 | 0.919 | 0.876 | 0.815 | 0.857 |
| Detection limit: feature-wise, training-split threshold | Mean | 1.587 | 1.185 | 0.953 | 0.827 | 0.845 |
| Detection limit: feature-wise, training-split threshold | KNN | 1.512 | 1.499 | 1.582 | 1.748 | 2.145 |
| Detection limit: feature-wise, training-split threshold | softImpute | 1.553 | 1.557 | 1.528 | 1.251 | 0.959 |
| Detection limit: feature-wise, training-split threshold | softImpute-concat | 1.132 | 1.145 | 1.278 | 1.487 | 1.532 |
| Detection limit: feature-wise, training-split threshold | Ridge 1→1 | 1.3 | 1.006 | 0.825 | 0.736 | 0.783 |
| Detection limit: feature-wise, training-split threshold | Ridge 2→1 | 1.281 | 1.002 | 0.822 | 0.731 | 0.78 |
| Detection limit: feature-wise, training-split threshold | TOBMI | 1.46 | 1.144 | 0.95 | 0.847 | 0.884 |
| Detection limit: feature-wise, training-split threshold | PIMMS-DAE | 1.323 | 1.117 | 0.956 | 0.824 | 0.8 |
| Detection limit: feature-wise, training-split threshold | OmicsNMF | 1.193 | 0.93 | 0.796 | 0.76 | 0.889 |
| Detection limit: feature-wise, training-split threshold | OmiTrans | 1.347 | 1.044 | 0.852 | 0.757 | 0.811 |
| Detection limit: feature-wise, training-split threshold | MIMIR | 1.173 | 1.061 | 0.922 | 0.793 | 0.769 |
| Detection limit: feature-wise, training-split threshold | MOCHI w/o NMF residual | 1.154 | 1.074 | 0.948 | 0.819 | 0.776 |
| Detection limit: feature-wise, training-split threshold | MOCHI | 1.14 | 1.06 | 0.936 | 0.805 | 0.767 |
| Detection limit: noisy boundary | Mean | 1.448 | 1.129 | 0.951 | 0.861 | 0.874 |
| Detection limit: noisy boundary | KNN | 1.332 | 1.331 | 1.422 | 1.591 | 1.938 |
| Detection limit: noisy boundary | softImpute | 1.377 | 1.428 | 1.49 | 1.262 | 0.986 |
| Detection limit: noisy boundary | softImpute-concat | 1.009 | 0.992 | 1.091 | 1.259 | 1.433 |
| Detection limit: noisy boundary | Ridge 1→1 | 1.187 | 0.959 | 0.827 | 0.767 | 0.812 |
| Detection limit: noisy boundary | Ridge 2→1 | 1.167 | 0.953 | 0.822 | 0.762 | 0.811 |
| Detection limit: noisy boundary | TOBMI | 1.336 | 1.095 | 0.948 | 0.878 | 0.911 |
| Detection limit: noisy boundary | PIMMS-DAE | 1.177 | 1.042 | 0.933 | 0.838 | 0.824 |
| Detection limit: noisy boundary | OmicsNMF | 1.098 | 0.893 | 0.811 | 0.804 | 0.931 |
| Detection limit: noisy boundary | OmiTrans | 1.232 | 0.995 | 0.854 | 0.79 | 0.841 |
| Detection limit: noisy boundary | MIMIR | 1.0 | 0.968 | 0.888 | 0.801 | 0.791 |
| Detection limit: noisy boundary | MOCHI w/o NMF residual | 0.977 | 0.977 | 0.909 | 0.821 | 0.792 |
| Detection limit: noisy boundary | MOCHI | 0.971 | 0.963 | 0.895 | 0.806 | 0.783 |
