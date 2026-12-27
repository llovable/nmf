**E5_official_block.** OmicsNMF and OmiTrans (authors' code, default settings, one-to-one translation; mean over source layers) against Ridge 1→1, block z-RMSE on test. BRCA from results/current/final_bench_brca; other cohorts trained in this extension: results/ext/official/<coh>/, results/ext/final_official_<coh>/.

| Cohort | Method | Protein | RNA | Methylation | Average |
|---|---|---|---|---|---|
| BRCA | OmiTrans | 0.913 | 0.876 | 0.819 | 0.869 |
| BRCA | OmicsNMF | 0.981 | 0.892 | 0.846 | 0.907 |
| BRCA | Ridge 1→1 | 0.87 | 0.838 | 0.794 | 0.834 |
| LUAD | OmiTrans | 0.943 | 0.935 | 0.806 | 0.894 |
| LUAD | OmicsNMF | 1.022 | 0.973 | 0.842 | 0.946 |
| LUAD | Ridge 1→1 | 0.895 | 0.901 | 0.765 | 0.853 |
| KIRC | OmiTrans | 0.962 | 0.893 | 0.877 | 0.911 |
| KIRC | OmicsNMF | 1.156 | 0.982 | 0.904 | 1.014 |
| KIRC | Ridge 1→1 | 0.922 | 0.871 | 0.833 | 0.875 |
| LGG | OmiTrans | 0.91 | 0.819 | 0.729 | 0.819 |
| LGG | OmicsNMF | 0.942 | 0.841 | 0.744 | 0.842 |
| LGG | Ridge 1→1 | 0.832 | 0.775 | 0.72 | 0.776 |
| BLCA | OmiTrans | 0.987 | 0.876 | 0.818 | 0.893 |
| BLCA | OmicsNMF | 1.025 | 0.906 | 0.842 | 0.924 |
| BLCA | Ridge 1→1 | 0.938 | 0.837 | 0.775 | 0.85 |
| HNSC | OmiTrans | 1.006 | 0.881 | 0.862 | 0.916 |
| HNSC | OmicsNMF | 1.06 | 0.916 | 0.878 | 0.951 |
| HNSC | Ridge 1→1 | 0.967 | 0.84 | 0.831 | 0.879 |
| STAD | OmiTrans | 1.018 | 0.936 | 0.79 | 0.915 |
| STAD | OmicsNMF | 1.08 | 0.968 | 0.814 | 0.954 |
| STAD | Ridge 1→1 | 0.973 | 0.906 | 0.763 | 0.881 |
| THCA | OmiTrans | 0.886 | 0.82 | 0.886 | 0.864 |
| THCA | OmicsNMF | 0.93 | 0.859 | 0.87 | 0.886 |
| THCA | Ridge 1→1 | 0.838 | 0.78 | 0.846 | 0.821 |
