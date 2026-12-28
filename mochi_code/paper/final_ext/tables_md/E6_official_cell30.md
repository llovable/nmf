**E6_official_cell30.** Cell-wise z-RMSE at 30% (layer average) for the two official implementations next to Ridge 2→1, MIMIR and MOCHI, under the three mechanisms. Means over 3 training seeds (Ridge 2→1 is deterministic).

| Mechanism | Method | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|---|
| MCAR | OmicsNMF | 0.904 | 0.957 | 1.013 | 0.85 | 0.925 | 0.956 | 0.963 | 0.894 |
| MCAR | OmiTrans | 0.887 | 0.907 | 0.921 | 0.835 | 0.903 | 0.924 | 0.918 | 0.873 |
| MCAR | Ridge 2→1 | 0.834 | 0.851 | 0.868 | 0.798 | 0.842 | 0.883 | 0.87 | 0.826 |
| MCAR | MIMIR | 0.683 | 0.699 | 0.723 | 0.63 | 0.701 | 0.706 | 0.68 | 0.681 |
| MCAR | MOCHI w/o NMF residual | 0.665 | 0.686 | 0.71 | 0.608 | 0.686 | 0.692 | 0.667 | 0.665 |
| MCAR | MOCHI | 0.665 | 0.684 | 0.71 | 0.61 | 0.688 | 0.693 | 0.666 | 0.663 |
| Rank-based MNAR | OmicsNMF | 0.79 | 0.778 | 0.848 | 0.767 | 0.807 | 0.806 | 0.798 | 0.792 |
| Rank-based MNAR | OmiTrans | 0.815 | 0.835 | 0.831 | 0.772 | 0.826 | 0.856 | 0.832 | 0.802 |
| Rank-based MNAR | Ridge 2→1 | 0.78 | 0.791 | 0.788 | 0.746 | 0.784 | 0.822 | 0.792 | 0.766 |
| Rank-based MNAR | MIMIR | 0.686 | 0.696 | 0.71 | 0.648 | 0.694 | 0.709 | 0.673 | 0.679 |
| Rank-based MNAR | MOCHI w/o NMF residual | 0.685 | 0.7 | 0.715 | 0.644 | 0.699 | 0.71 | 0.678 | 0.684 |
| Rank-based MNAR | MOCHI | 0.674 | 0.688 | 0.707 | 0.637 | 0.689 | 0.697 | 0.664 | 0.672 |
| Detection-limit MNAR | OmicsNMF | 0.939 | 0.859 | 0.936 | 1.032 | 0.959 | 0.906 | 0.881 | 0.962 |
| Detection-limit MNAR | OmiTrans | 1.04 | 1.065 | 1.062 | 1.02 | 1.046 | 1.072 | 1.015 | 1.013 |
| Detection-limit MNAR | Ridge 2→1 | 1.006 | 1.014 | 1.016 | 0.988 | 1.02 | 1.028 | 0.972 | 0.966 |
| Detection-limit MNAR | MIMIR | 1.067 | 1.05 | 1.063 | 1.071 | 1.044 | 1.077 | 1.027 | 1.034 |
| Detection-limit MNAR | MOCHI w/o NMF residual | 1.072 | 1.059 | 1.07 | 1.09 | 1.056 | 1.086 | 1.038 | 1.056 |
| Detection-limit MNAR | MOCHI | 1.058 | 1.04 | 1.056 | 1.076 | 1.041 | 1.07 | 1.02 | 1.05 |
