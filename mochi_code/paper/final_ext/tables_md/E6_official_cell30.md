**E6_official_cell30.** Cell-wise z-RMSE at 30% (layer average) for the two official implementations next to Ridge 2→1, MIMIR and MOCHI, under the three mechanisms.

| Mechanism | Method | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|---|
| MCAR | OmicsNMF | 0.91 | 0.96 | 1.015 | 0.852 | 0.923 | 0.952 | 0.959 | 0.894 |
| MCAR | OmiTrans | 0.886 | 0.906 | 0.919 | 0.835 | 0.905 | 0.924 | 0.918 | 0.873 |
| MCAR | Ridge 2→1 | 0.834 | 0.851 | 0.868 | 0.798 | 0.842 | 0.883 | 0.87 | 0.826 |
| MCAR | MIMIR | 0.68 | 0.698 | 0.721 | 0.627 | 0.7 | 0.706 | 0.687 | 0.68 |
| MCAR | MOCHI w/o NMF residual | 0.665 | 0.686 | 0.71 | 0.608 | 0.686 | 0.692 | 0.667 | 0.665 |
| MCAR | MOCHI | 0.665 | 0.684 | 0.71 | 0.61 | 0.688 | 0.693 | 0.666 | 0.663 |
| Rank-based MNAR | OmicsNMF | 0.794 | 0.774 | 0.855 | 0.77 | 0.796 | 0.809 | 0.795 | 0.792 |
| Rank-based MNAR | OmiTrans | 0.815 | 0.836 | 0.83 | 0.769 | 0.829 | 0.855 | 0.833 | 0.799 |
| Rank-based MNAR | Ridge 2→1 | 0.78 | 0.791 | 0.788 | 0.746 | 0.784 | 0.822 | 0.792 | 0.766 |
| Rank-based MNAR | MIMIR | 0.686 | 0.696 | 0.706 | 0.646 | 0.693 | 0.706 | 0.678 | 0.678 |
| Rank-based MNAR | MOCHI w/o NMF residual | 0.685 | 0.7 | 0.715 | 0.644 | 0.699 | 0.71 | 0.678 | 0.684 |
| Rank-based MNAR | MOCHI | 0.674 | 0.688 | 0.707 | 0.637 | 0.689 | 0.697 | 0.664 | 0.672 |
| Detection-limit MNAR | OmicsNMF | 0.92 | 0.853 | 0.947 | 1.027 | 0.951 | 0.918 | 0.891 | 0.975 |
| Detection-limit MNAR | OmiTrans | 1.039 | 1.064 | 1.068 | 1.009 | 1.052 | 1.076 | 1.021 | 0.996 |
| Detection-limit MNAR | Ridge 2→1 | 1.006 | 1.014 | 1.016 | 0.988 | 1.02 | 1.028 | 0.972 | 0.966 |
| Detection-limit MNAR | MIMIR | 1.074 | 1.048 | 1.058 | 1.069 | 1.041 | 1.071 | 1.028 | 1.037 |
| Detection-limit MNAR | MOCHI w/o NMF residual | 1.072 | 1.059 | 1.07 | 1.09 | 1.056 | 1.086 | 1.038 | 1.056 |
| Detection-limit MNAR | MOCHI | 1.058 | 1.04 | 1.056 | 1.076 | 1.041 | 1.07 | 1.02 | 1.05 |
