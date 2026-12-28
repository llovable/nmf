**E5_official_block.** OmicsNMF and OmiTrans (authors' code, default settings, one-to-one translation; mean over source layers and over 3 training seeds) against Ridge 1→1, block z-RMSE on test. Source: results/ext/seeds3/final_bench_brca, results/ext/seeds3/final_official_<coh>/.

| Cohort | Method | Protein | RNA | Methylation | Average |
|---|---|---|---|---|---|
| BRCA | OmiTrans | 0.911 | 0.877 | 0.824 | 0.871 |
| BRCA | OmicsNMF | 0.973 | 0.892 | 0.839 | 0.901 |
| BRCA | Ridge 1→1 | 0.87 | 0.838 | 0.794 | 0.834 |
| LUAD | OmiTrans | 0.945 | 0.936 | 0.803 | 0.894 |
| LUAD | OmicsNMF | 1.023 | 0.968 | 0.838 | 0.943 |
| LUAD | Ridge 1→1 | 0.895 | 0.901 | 0.765 | 0.853 |
| KIRC | OmiTrans | 0.97 | 0.9 | 0.873 | 0.914 |
| KIRC | OmicsNMF | 1.148 | 0.989 | 0.895 | 1.011 |
| KIRC | Ridge 1→1 | 0.922 | 0.871 | 0.833 | 0.875 |
| LGG | OmiTrans | 0.895 | 0.819 | 0.73 | 0.815 |
| LGG | OmicsNMF | 0.941 | 0.841 | 0.745 | 0.843 |
| LGG | Ridge 1→1 | 0.832 | 0.775 | 0.72 | 0.776 |
| BLCA | OmiTrans | 0.981 | 0.878 | 0.818 | 0.892 |
| BLCA | OmicsNMF | 1.035 | 0.908 | 0.842 | 0.928 |
| BLCA | Ridge 1→1 | 0.938 | 0.837 | 0.775 | 0.85 |
| HNSC | OmiTrans | 1.0 | 0.886 | 0.864 | 0.917 |
| HNSC | OmicsNMF | 1.064 | 0.914 | 0.883 | 0.954 |
| HNSC | Ridge 1→1 | 0.967 | 0.84 | 0.831 | 0.879 |
| STAD | OmiTrans | 1.011 | 0.939 | 0.791 | 0.914 |
| STAD | OmicsNMF | 1.085 | 0.971 | 0.817 | 0.958 |
| STAD | Ridge 1→1 | 0.973 | 0.906 | 0.763 | 0.881 |
| THCA | OmiTrans | 0.883 | 0.822 | 0.879 | 0.862 |
| THCA | OmicsNMF | 0.94 | 0.86 | 0.868 | 0.889 |
| THCA | Ridge 1→1 | 0.838 | 0.78 | 0.846 | 0.821 |
