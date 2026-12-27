# MOCHI: Methods and Results

> Manuscript sections prepared for IEEE Journal of Biomedical and Health Informatics. All numbers are read from the final evaluation outputs listed in `paper/final/MOCHI_results_tables.xlsx` (sheet names are given in square brackets after each table title). Test-split numbers throughout unless stated otherwise.

## 2. Methods

### 2.1 Problem setting

We consider a cohort of patients profiled on three omics layers, protein (reverse-phase protein array, RPPA), mRNA expression and DNA methylation. Two missingness regimes occur in practice and are rarely handled by one model:

- **Block missingness** – an entire omics layer is absent for a patient (e.g. no RPPA assay). The task is cross-omics translation: predict the missing block from the two observed ones.
- **Cell-wise missingness** – individual measurements are missing inside an otherwise observed layer, either at random (MCAR) or preferentially at low intensities (MNAR, the dominant mechanism for proteomics and arrays). The task is within-block imputation that may also borrow strength from the other layers.

MOCHI (Multi-Omics Component-aware Hybrid Imputation) is a single network that serves both regimes with two inference paths over one shared representation, and that exposes a non-negative matrix factorisation (NMF) component layer so that imputations can be read as mixtures of data-derived molecular programmes.

### 2.2 Data

Three TCGA cohorts were downloaded from the UCSC Xena GDC hub: breast invasive carcinoma (BRCA), lung adenocarcinoma (LUAD) and kidney renal clear-cell carcinoma (KIRC). For each cohort we used STAR-TPM gene expression (log2(TPM+1)), RPPA protein abundance and Illumina 450k methylation β-values, restricted to primary-tumour samples present in all three assays. Patients were split 70/15/15 into training, validation and test sets with a fixed seed. Feature selection used the training split only: the 2,000 most variable genes, the 5,000 most variable CpG probes, and all 487 RPPA antibodies. Each feature was z-scored with training-split mean and standard deviation; native missing cells (RPPA 6.5–23.2 %, methylation 9.6–11.9 %) were kept as unobserved and excluded from every loss and metric. Cohort sizes are given in Table 0.

**Table 0. Cohorts.**

| Cohort | n total | n train | n val | n test | RNA features | Protein features | Methylation features | Protein NA rate | Methylation NA rate |
|---|---|---|---|---|---|---|---|---|---|
| BRCA | 631 | 441 | 94 | 96 | 2000 | 487 | 5000 | 6.5% | 11.9% |
| LUAD | 319 | 223 | 47 | 49 | 2000 | 487 | 5000 | 6.6% | 9.6% |
| KIRC | 291 | 203 | 43 | 45 | 2000 | 487 | 5000 | 23.2% | 10.1% |


Clinical annotations (ER, HER2, PAM50, pathological stage) and overall survival were taken from the Xena clinical matrices and the TCGA-CDR survival tables; Hallmark gene sets (MSigDB v2023.2) were used for pathway-level evaluation.

### 2.3 Model

**Per-omics autoencoders.** Each layer m ∈ {protein, RNA, methylation} has a linear encoder E_m: ℝ^{p_m} → ℝ^{h_m} and a linear decoder D_m (h = 128 / 512 / 256). The hidden vector is split into a shared half and a private half; only the shared half enters any cross-omics computation, and the private half receives no gradient from cross-omics losses. This prevents the encoder from routing cross-omics signal through coordinates that the fusion module cannot see.

**Shared coordinate and fusion.** Shared halves are projected to a common d = 128 coordinate by P_m. For a target layer t, the fused patient embedding z_t is the softmax-gated mean of the projected shared halves of the observed non-target layers (block path). The cell path uses the same inputs but refines the mean with a two-layer, four-head Transformer encoder (pre-LayerNorm, GELU, feed-forward 4d, dropout 0.1) over a token set consisting of one embedding token per observed layer plus k component tokens per layer, followed by a target-specific query attention and a zero-initialised residual update. The block path deliberately uses the mean (ablations s0–s3 showed no benefit of attention for block translation), whereas the cell path uses attention (Table 4).

**Fixed NMF dictionaries and component tokens.** For each layer a dictionary H_m ∈ ℝ^{k×p_m} (k = 20) is fitted once on the shifted-non-negative training matrix with scikit-learn NMF (NNDSVDa initialisation, 500 iterations) and frozen. Any profile x is mapped to non-negative coefficients W = ReLU((x+shift) H⁺) by a ridge pseudo-inverse. In the full model the j-th component token of layer m is the encoding of that patient's j-th component contribution, E_m(W_j H_j), projected to the shared coordinate ("content tokens"); this gives each token the identity of its programme rather than a scalar coefficient and introduces no new parameters.

**Coefficient head and low-rank NMF residual.** A linear head predicts the target layer's NMF coefficients Ŵ_t from the observed layers' shared halves (one zero-initialised linear map per observed layer, summed; a fixed offset makes the initial output equal to the cohort-mean coefficients W̄_t; softplus output). It is trained with an auxiliary MSE to the true coefficients W_t (weight λ_w = 2) and reads the shared halves through a stop-gradient, so it does not shape the embedding. The decoder output of layer t receives a low-rank residual γ_t (W − W̄_t) H_t, where γ_t ≥ 0 is one learned gate per layer (softplus-parameterised, initial value 0.3). On the block path W = Ŵ_t. On the cell path and in own-layer reconstruction W uses the coefficients W_t^own of the layer's own incomplete profile (see below). The predicted coefficients are therefore part of the prediction and not only a readout: Ŵ_t is the model's component-level explanation of an imputed block. The variant in which the head is trained by the auxiliary loss alone and no residual is added ("MOCHI w/o NMF residual") is reported as an ablation.

**Inference paths.** For a block-missing target t, x̂_t = D_t(T_t(z_t)) + γ_t (Ŵ_t − W̄_t) H_t, where T_t maps the shared coordinate back to the hidden space of t. For cell-wise missingness in layer t, the model mixes the patient's own hidden vector with the cross-omics hidden vector, h = (ω E_t(x_t) + T_t(z_t)) / (ω+1) with ω = 10, mixes the coefficients at the same ratio, W = (ω W_t^own + Ŵ_t) / (ω+1), and outputs D_t(h) + γ_t (W − W̄_t) H_t; observed cells are kept and only masked cells are replaced.

### 2.4 Training

Training proceeds in two phases on the training split only. Phase 1 pre-trains the three autoencoders with masked-cell reconstruction (70 epochs, early stopping on validation loss). Phase 2 trains the full model for up to 150 epochs (Adam, learning rate 3·10⁻⁴, weight decay 10⁻⁵, batch 64, patience 20) with the composite loss

L = L_recon + λ_loo L_block + λ_cell L_cell + λ_con L_align + λ_w L_W,

where L_recon is masked own-layer reconstruction (15 % of observed cells masked per batch; α = 0.5 mix of masked and overall MSE), L_block is leave-one-layer-out translation error with random layer dropout (probability 0.4), L_cell is the cell-path reconstruction error on the masked cells, L_align is a symmetric InfoNCE patient-alignment loss (temperature 0.1) between projected shared halves of layer pairs, and L_W is the coefficient-head loss. Weights were fixed in advance at λ_loo = 1.5, λ_cell = 1, λ_con = 0.2, λ_w = 2; the output-space NMF regulariser and the adversarial term used in earlier prototypes were set to zero after they showed no benefit (Table 5). The residual gates γ_t have their own learning rate (10⁻²) and no weight decay. Model selection used the validation cell-wise error at 30 % MCAR. The low-rank residual was the last component added to the model, after the test-split ablations of Sections 3.3–3.4 had been run; its effect was therefore checked on the validation split as well (Table S7). Every configuration was trained with three seeds (0, 1, 2); the phase-1 autoencoders of seed s were shared across the ablation ladder of that seed so that ladder differences are paired. All training used one NVIDIA RTX A6000 GPU; one run takes 2–6 minutes.

### 2.5 Comparison methods

All methods see identical training/validation/test splits, identical z-scoring and identical masks.

- **Mean** (training mean, z = 0), **KNN** (k = 10, distance-weighted, within layer), **softImpute** (rank-20 iterative SVD within layer, and on the concatenated three-layer matrix anchored with training rows, "softImpute-concat").
- **Ridge 1→1 / 2→1**: multi-output RidgeCV from one or both observed layers (α ∈ {10⁻², …, 10⁴}, 3-fold CV on training).
- **TOBMI**: trans-omics k-nearest-neighbour block imputation (k = 10).
- **PIMMS-DAE** (Webel et al., 2024): denoising autoencoder on the concatenated matrix (hidden 512, latent 50, mask 0.2, early stopping on validation).
- **OmicsNMF** and **OmiTrans** (official code, 1→1 translation): trained for BRCA with the authors' defaults; checkpoints exist for BRCA only.
- **MIMIR** (Noble lab, official code): per-layer denoising autoencoders followed by a shared coordinate with modality dropout; trained with the authors' two-phase schedule (70 + 120 epochs, early stopping on validation).

For the cell-wise regime, 1→1 translators and TOBMI predict a layer from the other layers and ignore the layer's own observed cells; KNN and softImpute use only the layer's own cells; MIMIR, PIMMS-DAE and MOCHI use both.

**MIMIR split handling.** MIMIR's `MultiOmicDataset` sorts sample identifiers, so passing the partition as positional index ranges mixes test patients into the training set after sorting (61 of the 96 BRCA test patients). We pass the partition by identifier and assert that the sets are disjoint. The size of the optimistic bias produced by positional splitting is given in Table S6.

### 2.6 Evaluation protocol

**Masks.** Block missingness removes one entire layer of every test patient (three targets). Cell-wise missingness masks a fraction r ∈ {0.1, 0.3, 0.5, 0.7, 0.9} of the observed cells of every layer, either uniformly (MCAR) or with probability proportional to the rank of low values (MNAR, the MIMIR mechanism), with three mask seeds. Only artificially masked, originally observed cells are scored.

**Accuracy.** The primary metric is z-RMSE, the RMSE on masked cells in the z-scored space normalised so that mean imputation scores ≈ 1.0; RMSE, MAE and R² on the original scale are reported in Table S1. For MOCHI variants, values are mean ± SD over three training seeds (and three mask seeds in the cell-wise regime; SDs are combined in quadrature). For the paired ablation ladder we report per-seed differences.

**Biological preservation.** For the imputed RNA block we compute (i) the Spearman correlation and amplitude ratio of Hallmark pathway scores (mean z of member genes) between true and imputed data, (ii) the adjusted Rand index between k-means partitions (k = 2…5) of true and imputed RNA, (iii) recovery of ER-status differential expression (recall of significant genes/pathways and effect-size ratio; BRCA only), and for protein and methylation blocks the recovery of RNA–protein correlations and of methylation–expression anti-correlations.

**Clinical utility.** Logistic-regression classifiers for ER, HER2, basal-like and luminal A/B status (BRCA) and stage III+ (all cohorts) are trained on true training blocks and applied to validation+test patients whose block was imputed by each method (AUROC, 1,000-sample bootstrap CI). For survival, a Cox model on 15 principal components of the true training data is applied to test patients with one block imputed (Harrell's C).

**Learning curve.** The block-path model was retrained on fixed random subsets of 100/200/300 training patients per cohort (three seeds) and evaluated on the full test split.

## 3. Results

### 3.1 Block-missing translation: MOCHI and MIMIR lie within 0.01, Ridge leads by 0.01–0.02, and sample size dominates

**Table 1. Block-missing translation error (z-RMSE, test).**

| Cohort | Missing block | Mean | softImpute-concat | Ridge 1→1 | Ridge 2→1 | TOBMI | PIMMS-DAE | OmicsNMF | OmiTrans | MIMIR | MOCHI block-only anchor | MOCHI w/o NMF prior | MOCHI w/o cell attention | MOCHI w/o content tokens | MOCHI w/o NMF residual | MOCHI (full) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | Protein (RPPA) | 0.964 | 1.858 | 0.870 | 0.886 | 0.952 | 0.921 | 0.981 | 0.913 | 0.911 | 0.925 ± 0.002 | 0.922 ± 0.007 | 0.906 ± 0.002 | 0.907 ± 0.009 | 0.903 ± 0.009 | 0.907 ± 0.006 |
| BRCA | RNA | 1.007 | 1.063 | 0.838 | 0.772 | 0.909 | 0.890 | 0.892 | 0.876 | 0.781 | 0.811 ± 0.002 | 0.812 ± 0.004 | 0.796 ± 0.004 | 0.794 ± 0.006 | 0.797 ± 0.013 | 0.798 ± 0.003 |
| BRCA | Methylation | 0.986 | 0.889 | 0.793 | 0.797 | 0.864 | 0.924 | 0.846 | 0.819 | 0.798 | 0.808 ± 0.002 | 0.810 ± 0.003 | 0.802 ± 0.005 | 0.802 ± 0.006 | 0.807 ± 0.014 | 0.807 ± 0.005 |
| BRCA | Average | 0.986 | 1.270 | 0.834 | 0.818 | 0.908 | 0.912 | 0.907 | 0.869 | 0.830 | 0.848 ± 0.002 | 0.848 ± 0.005 | 0.835 ± 0.004 | 0.834 ± 0.007 | 0.836 ± 0.012 | 0.837 ± 0.005 |
| LUAD | Protein (RPPA) | 1.008 | 2.079 | 0.895 | 0.911 | 0.982 | 0.998 |  |  | 0.924 | 0.920 ± 0.004 | 0.925 ± 0.003 | 0.914 ± 0.003 | 0.913 ± 0.001 | 0.912 ± 0.004 | 0.914 ± 0.005 |
| LUAD | RNA | 1.046 | 1.182 | 0.901 | 0.822 | 0.969 | 0.937 |  |  | 0.829 | 0.857 ± 0.004 | 0.856 ± 0.002 | 0.836 ± 0.008 | 0.833 ± 0.004 | 0.837 ± 0.008 | 0.832 ± 0.002 |
| LUAD | Methylation | 0.982 | 1.038 | 0.765 | 0.774 | 0.866 | 0.918 |  |  | 0.791 | 0.804 ± 0.007 | 0.799 ± 0.005 | 0.784 ± 0.005 | 0.786 ± 0.002 | 0.785 ± 0.005 | 0.793 ± 0.003 |
| LUAD | Average | 1.012 | 1.433 | 0.854 | 0.836 | 0.939 | 0.951 |  |  | 0.848 | 0.860 ± 0.005 | 0.860 ± 0.003 | 0.845 ± 0.005 | 0.844 ± 0.002 | 0.844 ± 0.006 | 0.846 ± 0.004 |
| KIRC | Protein (RPPA) | 1.022 | 1.830 | 0.921 | 0.929 | 0.971 | 0.981 |  |  | 0.950 | 0.953 ± 0.002 | 0.959 ± 0.010 | 0.952 ± 0.003 | 0.941 ± 0.013 | 0.941 ± 0.002 | 0.946 ± 0.004 |
| KIRC | RNA | 1.023 | 1.482 | 0.871 | 0.803 | 0.951 | 0.916 |  |  | 0.808 | 0.846 ± 0.002 | 0.847 ± 0.004 | 0.823 ± 0.017 | 0.828 ± 0.015 | 0.822 ± 0.006 | 0.831 ± 0.013 |
| KIRC | Methylation | 1.016 | 1.045 | 0.833 | 0.837 | 0.933 | 0.965 |  |  | 0.845 | 0.859 ± 0.006 | 0.865 ± 0.007 | 0.850 ± 0.019 | 0.850 ± 0.016 | 0.841 ± 0.011 | 0.858 ± 0.019 |
| KIRC | Average | 1.020 | 1.453 | 0.875 | 0.856 | 0.952 | 0.954 |  |  | 0.868 | 0.886 ± 0.004 | 0.890 ± 0.007 | 0.875 ± 0.013 | 0.873 ± 0.015 | 0.868 ± 0.006 | 0.878 ± 0.012 |


![Figure 1. Block-missing translation error per cohort and target layer (test z-RMSE; error bars = SD over training seeds). Dashed line: mean imputation.](figures/fig_block_bars.png)

Table 1 and Figure 1 report block-missing translation error for 15 methods on three cohorts. Three observations hold in every cohort.

First, the two shared-coordinate deep models are close: averaged over the three targets, MOCHI reaches 0.837 ± 0.005 (BRCA), 0.846 ± 0.004 (LUAD) and 0.878 ± 0.012 (KIRC) versus 0.830, 0.848 and 0.868 for the corrected MIMIR, a difference of +0.007, −0.002 and +0.010. The two models trade targets: MOCHI is better on the protein block in all three cohorts (0.907 vs 0.911, 0.914 vs 0.924, 0.946 vs 0.950) and MIMIR on the RNA block (0.781 vs 0.798, 0.829 vs 0.832, 0.808 vs 0.831), with methylation within 0.013 (MIMIR lower by 0.009, 0.002 and 0.013). The NMF residual does not help block translation: without it the averages are 0.836 ± 0.012, 0.844 ± 0.006 and 0.868 ± 0.006, i.e. 0.001–0.002 lower in BRCA and LUAD and 0.010 lower in KIRC, inside the KIRC seed SD of 0.012.

Second, at 200–440 training patients a linear ridge matches or beats both deep multi-omics models, and that is a finding about this sample size. Ridge 2→1 has the lowest average block error in every cohort (0.818, 0.836, 0.856). The gap to MOCHI is 0.019 (BRCA), 0.010 (LUAD) and 0.022 (KIRC), against seed SDs of 0.005, 0.004 and 0.012; the gap to MIMIR is 0.012 in every cohort. Ridge 1→1 from RNA alone is the best protein-block translator (0.870, 0.895, 0.921). Whole-omics translation with a few hundred patients and 487–5,000 targets is a problem a shrinkage estimator already solves. The learning curve (Section 3.5) is still falling at the full cohort, so depth has not yet been given the sample size at which it would pull ahead. The deep models earn their parameters on cell-wise imputation (Section 3.2), where a translator such as Ridge cannot use the target layer's own observed cells and trails by 0.16–0.17.

Third, the remaining deep baselines are clearly worse: OmiTrans 0.869 and OmicsNMF 0.907 (BRCA), PIMMS-DAE 0.912–0.954, TOBMI 0.908–0.952, and softImpute-concat fails on protein blocks (1.86–2.08, worse than mean imputation) because a whole missing block leaves no anchor for the low-rank fit. The protein block is hard for every method (best 0.87–0.92): 487 RPPA antibodies predicted from RNA and methylation retain only 10–20 % of their variance, in line with the known weak transcript–protein coupling. Raw-scale RMSE, MAE and R² (Table S1) rank methods identically.

### 3.2 Cell-wise imputation: MOCHI is the most accurate method at 30–50 % MCAR and matches or beats MIMIR under MNAR from 30 %

**Table 2. Cell-wise imputation error at 30% missingness (z-RMSE, test).**

| Cohort | Mechanism | Modality | Mean | KNN | softImpute | softImpute-concat | Ridge 1→1 | Ridge 2→1 | TOBMI | PIMMS-DAE | OmicsNMF | OmiTrans | MIMIR | MOCHI block-only anchor | MOCHI w/o NMF prior | MOCHI w/o cell attention | MOCHI w/o content tokens | MOCHI w/o NMF residual | MOCHI (full) | MOCHI AE-only (no fusion) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | MCAR | Protein (RPPA) | 0.963 | 0.829 | 0.910 | 0.772 | 0.873 | 0.880 | 0.968 | 0.862 | 0.952 | 0.916 | 0.652 | 0.641 ± 0.007 | 0.640 ± 0.007 | 0.633 ± 0.006 | 0.630 ± 0.006 | 0.629 ± 0.005 | 0.629 ± 0.005 | 0.628 ± 0.005 |
| BRCA | MCAR | RNA | 1.006 | 0.849 | 0.852 | 0.737 | 0.869 | 0.801 | 0.961 | 0.814 | 0.915 | 0.903 | 0.678 | 0.670 ± 0.004 | 0.670 ± 0.004 | 0.670 ± 0.005 | 0.665 ± 0.004 | 0.665 ± 0.004 | 0.665 ± 0.005 | 0.673 ± 0.004 |
| BRCA | MCAR | Methylation | 0.986 | 0.838 | 0.993 | 0.723 | 0.820 | 0.821 | 0.873 | 0.774 | 0.863 | 0.838 | 0.709 | 0.708 ± 0.003 | 0.708 ± 0.002 | 0.703 ± 0.002 | 0.701 ± 0.001 | 0.702 ± 0.002 | 0.702 ± 0.002 | 0.706 ± 0.002 |
| BRCA | MCAR | Average | 0.985 | 0.839 | 0.918 | 0.744 | 0.854 | 0.834 | 0.934 | 0.817 | 0.910 | 0.886 | 0.680 | 0.673 ± 0.003 | 0.672 ± 0.003 | 0.669 ± 0.003 | 0.665 ± 0.002 | 0.665 ± 0.002 | 0.665 ± 0.002 | 0.669 ± 0.002 |
| BRCA | MNAR | Protein (RPPA) | 0.889 | 0.857 | 0.914 | 0.732 | 0.830 | 0.839 | 0.902 | 0.811 | 0.825 | 0.848 | 0.622 | 0.623 ± 0.009 | 0.623 ± 0.009 | 0.618 ± 0.009 | 0.617 ± 0.009 | 0.616 ± 0.009 | 0.614 ± 0.009 | 0.614 ± 0.009 |
| BRCA | MNAR | RNA | 0.898 | 0.906 | 0.870 | 0.688 | 0.758 | 0.711 | 0.955 | 0.741 | 0.745 | 0.785 | 0.665 | 0.672 ± 0.002 | 0.673 ± 0.003 | 0.679 ± 0.003 | 0.675 ± 0.003 | 0.675 ± 0.002 | 0.660 ± 0.002 | 0.676 ± 0.002 |
| BRCA | MNAR | Methylation | 0.959 | 0.927 | 1.039 | 0.767 | 0.791 | 0.790 | 0.833 | 0.825 | 0.812 | 0.813 | 0.770 | 0.769 ± 0.001 | 0.772 ± 0.003 | 0.770 ± 0.003 | 0.766 ± 0.002 | 0.765 ± 0.002 | 0.747 ± 0.001 | 0.753 ± 0.005 |
| BRCA | MNAR | Average | 0.915 | 0.896 | 0.941 | 0.729 | 0.793 | 0.780 | 0.897 | 0.792 | 0.794 | 0.815 | 0.686 | 0.688 ± 0.003 | 0.689 ± 0.003 | 0.689 ± 0.003 | 0.686 ± 0.003 | 0.685 ± 0.002 | 0.674 ± 0.003 | 0.681 ± 0.003 |
| LUAD | MCAR | Protein (RPPA) | 0.999 | 0.911 | 1.399 | 0.854 | 0.891 | 0.903 | 0.982 | 0.940 |  |  | 0.695 | 0.691 ± 0.016 | 0.689 ± 0.016 | 0.683 ± 0.012 | 0.679 ± 0.013 | 0.680 ± 0.013 | 0.679 ± 0.013 | 0.682 ± 0.012 |
| LUAD | MCAR | RNA | 1.042 | 0.940 | 1.335 | 0.771 | 0.925 | 0.851 | 0.985 | 0.867 |  |  | 0.719 | 0.718 ± 0.002 | 0.716 ± 0.002 | 0.715 ± 0.002 | 0.710 ± 0.001 | 0.711 ± 0.002 | 0.710 ± 0.002 | 0.719 ± 0.002 |
| LUAD | MCAR | Methylation | 0.983 | 0.863 | 1.411 | 0.680 | 0.794 | 0.798 | 0.886 | 0.738 |  |  | 0.678 | 0.678 ± 0.003 | 0.677 ± 0.004 | 0.669 ± 0.004 | 0.669 ± 0.003 | 0.669 ± 0.003 | 0.665 ± 0.003 | 0.668 ± 0.003 |
| LUAD | MCAR | Average | 1.008 | 0.905 | 1.382 | 0.768 | 0.870 | 0.851 | 0.951 | 0.848 |  |  | 0.698 | 0.696 ± 0.006 | 0.694 ± 0.006 | 0.689 ± 0.005 | 0.686 ± 0.005 | 0.686 ± 0.005 | 0.684 ± 0.005 | 0.690 ± 0.005 |
| LUAD | MNAR | Protein (RPPA) | 0.909 | 0.928 | 1.414 | 0.804 | 0.822 | 0.834 | 0.896 | 0.861 |  |  | 0.635 | 0.641 ± 0.007 | 0.640 ± 0.007 | 0.638 ± 0.007 | 0.636 ± 0.006 | 0.636 ± 0.007 | 0.634 ± 0.006 | 0.638 ± 0.005 |
| LUAD | MNAR | RNA | 0.930 | 0.992 | 1.407 | 0.729 | 0.815 | 0.762 | 0.948 | 0.806 |  |  | 0.711 | 0.725 ± 0.002 | 0.725 ± 0.002 | 0.728 ± 0.004 | 0.724 ± 0.002 | 0.726 ± 0.003 | 0.715 ± 0.003 | 0.732 ± 0.003 |
| LUAD | MNAR | Methylation | 0.991 | 0.985 | 1.465 | 0.713 | 0.774 | 0.777 | 0.902 | 0.780 |  |  | 0.742 | 0.747 ± 0.005 | 0.745 ± 0.006 | 0.745 ± 0.005 | 0.737 ± 0.002 | 0.738 ± 0.004 | 0.714 ± 0.004 | 0.723 ± 0.006 |
| LUAD | MNAR | Average | 0.944 | 0.969 | 1.429 | 0.749 | 0.804 | 0.791 | 0.915 | 0.816 |  |  | 0.696 | 0.705 ± 0.003 | 0.704 ± 0.003 | 0.704 ± 0.003 | 0.699 ± 0.002 | 0.700 ± 0.003 | 0.688 ± 0.003 | 0.698 ± 0.003 |
| KIRC | MCAR | Protein (RPPA) | 0.998 | 0.944 | 1.368 | 0.875 | 0.908 | 0.913 | 0.968 | 0.924 |  |  | 0.725 | 0.712 ± 0.010 | 0.712 ± 0.009 | 0.707 ± 0.009 | 0.703 ± 0.011 | 0.702 ± 0.009 | 0.703 ± 0.012 | 0.706 ± 0.010 |
| KIRC | MCAR | RNA | 1.026 | 0.906 | 1.346 | 0.725 | 0.901 | 0.837 | 0.979 | 0.816 |  |  | 0.680 | 0.674 ± 0.006 | 0.674 ± 0.006 | 0.672 ± 0.005 | 0.669 ± 0.005 | 0.668 ± 0.006 | 0.669 ± 0.005 | 0.675 ± 0.005 |
| KIRC | MCAR | Methylation | 1.016 | 0.894 | 1.555 | 0.750 | 0.852 | 0.855 | 0.945 | 0.807 |  |  | 0.758 | 0.766 ± 0.005 | 0.770 ± 0.007 | 0.761 ± 0.003 | 0.761 ± 0.004 | 0.759 ± 0.006 | 0.758 ± 0.001 | 0.763 ± 0.001 |
| KIRC | MCAR | Average | 1.013 | 0.915 | 1.423 | 0.784 | 0.887 | 0.868 | 0.964 | 0.849 |  |  | 0.721 | 0.718 ± 0.005 | 0.719 ± 0.006 | 0.713 ± 0.005 | 0.711 ± 0.006 | 0.710 ± 0.005 | 0.710 ± 0.005 | 0.715 ± 0.005 |
| KIRC | MNAR | Protein (RPPA) | 0.870 | 0.918 | 1.377 | 0.786 | 0.782 | 0.786 | 0.845 | 0.810 |  |  | 0.638 | 0.644 ± 0.008 | 0.646 ± 0.008 | 0.643 ± 0.008 | 0.641 ± 0.008 | 0.639 ± 0.009 | 0.645 ± 0.008 | 0.653 ± 0.009 |
| KIRC | MNAR | RNA | 0.931 | 0.983 | 1.451 | 0.714 | 0.814 | 0.760 | 0.972 | 0.799 |  |  | 0.689 | 0.702 ± 0.008 | 0.699 ± 0.008 | 0.702 ± 0.009 | 0.699 ± 0.009 | 0.700 ± 0.009 | 0.682 ± 0.011 | 0.691 ± 0.009 |
| KIRC | MNAR | Methylation | 0.964 | 0.963 | 1.589 | 0.788 | 0.812 | 0.817 | 0.862 | 0.849 |  |  | 0.792 | 0.811 ± 0.004 | 0.816 ± 0.006 | 0.811 ± 0.004 | 0.811 ± 0.003 | 0.808 ± 0.004 | 0.792 ± 0.008 | 0.795 ± 0.004 |
| KIRC | MNAR | Average | 0.922 | 0.955 | 1.472 | 0.763 | 0.803 | 0.788 | 0.893 | 0.820 |  |  | 0.706 | 0.719 ± 0.005 | 0.720 ± 0.006 | 0.719 ± 0.006 | 0.717 ± 0.005 | 0.715 ± 0.006 | 0.707 ± 0.007 | 0.713 ± 0.006 |


**Table 3. Cell-wise error across missing rates (z-RMSE averaged over modalities, test).**

| Cohort | Mechanism | Missing rate | Mean | KNN | softImpute | softImpute-concat | Ridge 1→1 | Ridge 2→1 | TOBMI | PIMMS-DAE | OmicsNMF | OmiTrans | MIMIR | MOCHI block-only anchor | MOCHI w/o NMF prior | MOCHI w/o cell attention | MOCHI w/o content tokens | MOCHI w/o NMF residual | MOCHI (full) | MOCHI AE-only (no fusion) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | MCAR | 0.100 | 0.988 | 0.826 | 0.826 | 0.743 | 0.841 | 0.823 | 0.917 | 0.818 | 0.912 | 0.875 | 0.652 | 0.649 ± 0.004 | 0.652 ± 0.005 | 0.650 ± 0.003 | 0.651 ± 0.002 | 0.651 ± 0.002 | 0.651 ± 0.003 | 0.658 ± 0.003 |
| BRCA | MCAR | 0.300 | 0.985 | 0.839 | 0.918 | 0.744 | 0.854 | 0.834 | 0.934 | 0.817 | 0.910 | 0.886 | 0.680 | 0.673 ± 0.003 | 0.672 ± 0.003 | 0.669 ± 0.003 | 0.665 ± 0.002 | 0.665 ± 0.002 | 0.665 ± 0.002 | 0.669 ± 0.002 |
| BRCA | MCAR | 0.500 | 0.986 | 0.863 | 1.094 | 0.748 | 0.882 | 0.864 | 0.976 | 0.845 | 0.919 | 0.912 | 0.742 | 0.730 ± 0.002 | 0.728 ± 0.001 | 0.729 ± 0.002 | 0.718 ± 0.002 | 0.719 ± 0.001 | 0.720 ± 0.002 | 0.725 ± 0.002 |
| BRCA | MCAR | 0.700 | 0.985 | 0.903 | 1.301 | 0.751 | 0.917 | 0.903 | 1.016 | 0.888 | 0.983 | 0.948 | 0.825 | 0.808 ± 0.001 | 0.807 ± 0.001 | 0.814 ± 0.001 | 0.800 ± 0.002 | 0.800 ± 0.003 | 0.804 ± 0.002 | 0.811 ± 0.001 |
| BRCA | MCAR | 0.900 | 0.986 | 1.024 | 1.084 | 0.765 | 0.962 | 0.957 | 1.045 | 0.951 | 1.280 | 0.998 | 0.930 | 0.919 ± 0.003 | 0.918 ± 0.003 | 0.926 ± 0.001 | 0.917 ± 0.003 | 0.915 ± 0.004 | 0.921 ± 0.003 | 0.926 ± 0.001 |
| BRCA | MNAR | 0.100 | 0.932 | 0.813 | 0.805 | 0.707 | 0.794 | 0.780 | 0.883 | 0.780 | 0.801 | 0.819 | 0.627 | 0.628 ± 0.003 | 0.631 ± 0.005 | 0.631 ± 0.003 | 0.632 ± 0.002 | 0.632 ± 0.002 | 0.633 ± 0.003 | 0.639 ± 0.003 |
| BRCA | MNAR | 0.300 | 0.915 | 0.896 | 0.941 | 0.729 | 0.793 | 0.780 | 0.897 | 0.792 | 0.794 | 0.815 | 0.686 | 0.688 ± 0.003 | 0.689 ± 0.003 | 0.689 ± 0.003 | 0.686 ± 0.003 | 0.685 ± 0.002 | 0.674 ± 0.003 | 0.681 ± 0.003 |
| BRCA | MNAR | 0.500 | 0.894 | 1.035 | 1.175 | 0.780 | 0.792 | 0.783 | 0.915 | 0.813 | 0.799 | 0.813 | 0.747 | 0.750 ± 0.001 | 0.751 ± 0.002 | 0.755 ± 0.004 | 0.748 ± 0.002 | 0.747 ± 0.001 | 0.730 ± 0.003 | 0.743 ± 0.001 |
| BRCA | MNAR | 0.700 | 0.870 | 1.307 | 1.375 | 0.954 | 0.790 | 0.785 | 0.918 | 0.821 | 0.820 | 0.811 | 0.780 | 0.783 ± 0.002 | 0.785 ± 0.001 | 0.793 ± 0.003 | 0.784 ± 0.002 | 0.783 ± 0.001 | 0.767 ± 0.004 | 0.784 ± 0.000 |
| BRCA | MNAR | 0.900 | 0.870 | 1.900 | 1.096 | 1.432 | 0.816 | 0.814 | 0.923 | 0.822 | 0.907 | 0.842 | 0.792 | 0.789 ± 0.001 | 0.790 ± 0.001 | 0.799 ± 0.002 | 0.789 ± 0.002 | 0.789 ± 0.003 | 0.781 ± 0.003 | 0.792 ± 0.001 |
| KIRC | MCAR | 0.100 | 1.041 | 0.923 | 1.345 | 0.799 | 0.897 | 0.875 | 0.975 | 0.873 |  |  | 0.719 | 0.724 ± 0.029 | 0.727 ± 0.029 | 0.724 ± 0.029 | 0.726 ± 0.030 | 0.725 ± 0.030 | 0.725 ± 0.029 | 0.734 ± 0.029 |
| KIRC | MCAR | 0.300 | 1.013 | 0.915 | 1.423 | 0.784 | 0.887 | 0.868 | 0.964 | 0.849 |  |  | 0.721 | 0.718 ± 0.005 | 0.719 ± 0.006 | 0.713 ± 0.005 | 0.711 ± 0.006 | 0.710 ± 0.005 | 0.710 ± 0.005 | 0.715 ± 0.005 |
| KIRC | MCAR | 0.500 | 1.020 | 0.956 | 1.464 | 0.794 | 0.920 | 0.903 | 0.993 | 0.881 |  |  | 0.787 | 0.776 ± 0.010 | 0.776 ± 0.010 | 0.773 ± 0.010 | 0.766 ± 0.009 | 0.765 ± 0.010 | 0.767 ± 0.010 | 0.769 ± 0.009 |
| KIRC | MCAR | 0.700 | 1.017 | 1.017 | 1.188 | 0.799 | 0.950 | 0.939 | 1.010 | 0.920 |  |  | 0.864 | 0.848 ± 0.006 | 0.848 ± 0.006 | 0.852 ± 0.006 | 0.841 ± 0.007 | 0.842 ± 0.006 | 0.844 ± 0.006 | 0.847 ± 0.006 |
| KIRC | MCAR | 0.900 | 1.020 | 1.158 | 1.040 | 0.816 | 0.997 | 0.993 | 1.048 | 0.984 |  |  | 0.967 | 0.953 ± 0.002 | 0.954 ± 0.002 | 0.962 ± 0.001 | 0.954 ± 0.005 | 0.955 ± 0.004 | 0.957 ± 0.002 | 0.960 ± 0.001 |
| KIRC | MNAR | 0.100 | 0.943 | 0.873 | 1.346 | 0.746 | 0.817 | 0.800 | 0.898 | 0.817 |  |  | 0.671 | 0.684 ± 0.006 | 0.687 ± 0.008 | 0.685 ± 0.006 | 0.687 ± 0.006 | 0.684 ± 0.005 | 0.688 ± 0.008 | 0.695 ± 0.008 |
| KIRC | MNAR | 0.300 | 0.922 | 0.955 | 1.472 | 0.763 | 0.803 | 0.788 | 0.893 | 0.820 |  |  | 0.706 | 0.719 ± 0.005 | 0.720 ± 0.006 | 0.719 ± 0.006 | 0.717 ± 0.005 | 0.715 ± 0.006 | 0.707 ± 0.007 | 0.713 ± 0.006 |
| KIRC | MNAR | 0.500 | 0.903 | 1.098 | 1.465 | 0.820 | 0.801 | 0.793 | 0.892 | 0.840 |  |  | 0.761 | 0.773 ± 0.001 | 0.774 ± 0.003 | 0.777 ± 0.001 | 0.772 ± 0.001 | 0.771 ± 0.003 | 0.756 ± 0.007 | 0.766 ± 0.003 |
| KIRC | MNAR | 0.700 | 0.879 | 1.385 | 1.133 | 0.965 | 0.798 | 0.794 | 0.882 | 0.840 |  |  | 0.785 | 0.795 ± 0.002 | 0.795 ± 0.003 | 0.803 ± 0.001 | 0.796 ± 0.001 | 0.795 ± 0.002 | 0.780 ± 0.006 | 0.791 ± 0.002 |
| KIRC | MNAR | 0.900 | 0.878 | 2.009 | 0.946 | 1.399 | 0.823 | 0.821 | 0.900 | 0.834 |  |  | 0.799 | 0.800 ± 0.003 | 0.801 ± 0.003 | 0.808 ± 0.001 | 0.799 ± 0.002 | 0.801 ± 0.003 | 0.791 ± 0.004 | 0.800 ± 0.001 |
| LUAD | MCAR | 0.100 | 1.014 | 0.890 | 1.192 | 0.765 | 0.855 | 0.836 | 0.945 | 0.856 |  |  | 0.667 | 0.674 ± 0.006 | 0.674 ± 0.006 | 0.673 ± 0.005 | 0.673 ± 0.005 | 0.674 ± 0.004 | 0.671 ± 0.006 | 0.679 ± 0.005 |
| LUAD | MCAR | 0.300 | 1.008 | 0.905 | 1.382 | 0.768 | 0.870 | 0.851 | 0.951 | 0.848 |  |  | 0.698 | 0.696 ± 0.006 | 0.694 ± 0.006 | 0.689 ± 0.005 | 0.686 ± 0.005 | 0.686 ± 0.005 | 0.684 ± 0.005 | 0.690 ± 0.005 |
| LUAD | MCAR | 0.500 | 1.011 | 0.937 | 1.498 | 0.778 | 0.903 | 0.886 | 0.977 | 0.871 |  |  | 0.761 | 0.752 ± 0.003 | 0.750 ± 0.003 | 0.748 ± 0.003 | 0.739 ± 0.003 | 0.740 ± 0.003 | 0.738 ± 0.003 | 0.744 ± 0.002 |
| LUAD | MCAR | 0.700 | 1.011 | 0.995 | 1.238 | 0.781 | 0.940 | 0.928 | 1.006 | 0.914 |  |  | 0.848 | 0.834 ± 0.004 | 0.832 ± 0.004 | 0.837 ± 0.005 | 0.823 ± 0.005 | 0.825 ± 0.005 | 0.824 ± 0.004 | 0.833 ± 0.004 |
| LUAD | MCAR | 0.900 | 1.012 | 1.125 | 1.035 | 0.798 | 0.987 | 0.983 | 1.044 | 0.978 |  |  | 0.955 | 0.941 ± 0.002 | 0.942 ± 0.002 | 0.950 ± 0.001 | 0.937 ± 0.003 | 0.941 ± 0.002 | 0.941 ± 0.002 | 0.948 ± 0.001 |
| LUAD | MNAR | 0.100 | 0.964 | 0.877 | 1.182 | 0.732 | 0.815 | 0.802 | 0.924 | 0.819 |  |  | 0.647 | 0.654 ± 0.004 | 0.655 ± 0.004 | 0.654 ± 0.004 | 0.655 ± 0.003 | 0.654 ± 0.003 | 0.656 ± 0.005 | 0.664 ± 0.004 |
| LUAD | MNAR | 0.300 | 0.944 | 0.969 | 1.429 | 0.749 | 0.804 | 0.791 | 0.915 | 0.816 |  |  | 0.696 | 0.705 ± 0.003 | 0.704 ± 0.003 | 0.704 ± 0.003 | 0.699 ± 0.002 | 0.700 ± 0.003 | 0.688 ± 0.003 | 0.698 ± 0.003 |
| LUAD | MNAR | 0.500 | 0.919 | 1.111 | 1.542 | 0.796 | 0.798 | 0.789 | 0.908 | 0.830 |  |  | 0.753 | 0.762 ± 0.001 | 0.761 ± 0.001 | 0.768 ± 0.002 | 0.756 ± 0.001 | 0.759 ± 0.002 | 0.739 ± 0.001 | 0.756 ± 0.002 |
| LUAD | MNAR | 0.700 | 0.894 | 1.395 | 1.234 | 0.945 | 0.796 | 0.790 | 0.899 | 0.838 |  |  | 0.789 | 0.798 ± 0.002 | 0.797 ± 0.003 | 0.810 ± 0.002 | 0.793 ± 0.001 | 0.797 ± 0.003 | 0.779 ± 0.002 | 0.799 ± 0.003 |
| LUAD | MNAR | 0.900 | 0.889 | 1.978 | 0.977 | 1.405 | 0.823 | 0.821 | 0.908 | 0.843 |  |  | 0.806 | 0.805 ± 0.002 | 0.805 ± 0.003 | 0.817 ± 0.001 | 0.801 ± 0.001 | 0.805 ± 0.001 | 0.792 ± 0.001 | 0.809 ± 0.002 |


![Figure 2. Cell-wise imputation error versus missing rate under MCAR (top) and MNAR (bottom); average over the three layers.](figures/fig_cell_rate_curves.png)

Table 2 gives the error at 30 % cell-wise missingness for every layer, Table 3 and Figure 2 the full rate curves (average over layers).

Under MCAR, MOCHI is the most accurate method in all three cohorts at 30 % and 50 % missingness: at 30 % it reaches 0.665 ± 0.002 (BRCA), 0.684 ± 0.005 (LUAD) and 0.710 ± 0.005 (KIRC) against 0.680, 0.698 and 0.721 for MIMIR. Against MIMIR the margin grows to 0.020–0.024 at 50–70 % (e.g. BRCA 70 %: 0.804 vs 0.825) and remains 0.010–0.014 at 90 %; at 10 % the two are tied (±0.006). At 30 % the within-layer methods are far behind (softImpute-concat 0.744–0.784, KNN 0.84–0.92), as are the concatenated denoising autoencoder (PIMMS-DAE 0.82–0.85) and all translation-only methods (≥ 0.80), which cannot use the layer's own observed cells. At 70–90 % MCAR, however, softImpute-concat, whose low-rank fit is anchored on the fully observed training rows, degrades least and is lower than both deep models (0.751–0.816 versus 0.804–0.957 for MOCHI and 0.825–0.967 for MIMIR).

Under MNAR, where low values are preferentially missing, MOCHI is below MIMIR at 30 % in BRCA (0.674 ± 0.003 vs 0.686) and LUAD (0.688 ± 0.003 vs 0.696) and tied in KIRC (0.707 ± 0.007 vs 0.706); from 50 % to 90 % it is lower in all three cohorts, by 0.005–0.016. At 10 % MIMIR is lower by 0.006 (BRCA), 0.009 (LUAD) and 0.017 (KIRC). Without the NMF residual the 30 % comparison is a tie in BRCA (0.685) and a deficit of 0.004 and 0.009 in LUAD and KIRC (Section 3.4). Under MNAR the within-layer baselines degrade sharply at high rates (softImpute-concat 0.95–1.43 at 70–90 %, KNN 1.3–2.0), whereas the cross-omics models stay below 0.81 even with 90 % of cells removed, because the other layers still constrain the patient's position.

The per-layer breakdown (Table 2) shows that under MCAR MOCHI's advantage over MIMIR is largest for the protein layer (BRCA 30 %: 0.629 vs 0.652) and smallest for methylation (0.000–0.013). Under MNAR the order reverses: the gain over MIMIR is in methylation (BRCA 0.747 vs 0.770, LUAD 0.714 vs 0.742) and protein is within 0.008.

### 3.3 Where the cell-wise gain comes from: the cell-path ladder and fusion contribution

**Table 4. Cell-path ablation ladder (z-RMSE, test).**

| Cohort | Missing rate | c0: mean fusion, no tokens | c1: + cell attention | c2: + content tokens | Δ(c1−c0) | Δ(c2−c1) | Δ(c2−c0) |
|---|---|---|---|---|---|---|---|
| BRCA | 0.100 | 0.6450 ± 0.0012 | 0.6454 ± 0.0010 | 0.6456 ± 0.0015 | +0.0005 ± 0.0018 (1/3) | +0.0002 ± 0.0006 (1/3) | +0.0007 ± 0.0024 (1/3) |
| BRCA | 0.300 | 0.6667 ± 0.0018 | 0.6625 ± 0.0006 | 0.6626 ± 0.0005 | -0.0043 ± 0.0013 (3/3) | +0.0002 ± 0.0007 (1/3) | -0.0041 ± 0.0019 (3/3) |
| BRCA | 0.500 | 0.7279 ± 0.0007 | 0.7182 ± 0.0009 | 0.7184 ± 0.0007 | -0.0096 ± 0.0005 (3/3) | +0.0002 ± 0.0005 (1/3) | -0.0094 ± 0.0008 (3/3) |
| BRCA | 0.700 | 0.8166 ± 0.0008 | 0.8021 ± 0.0018 | 0.8021 ± 0.0022 | -0.0145 ± 0.0019 (3/3) | -0.0000 ± 0.0010 (2/3) | -0.0145 ± 0.0026 (3/3) |
| BRCA | 0.900 | 0.9250 ± 0.0004 | 0.9151 ± 0.0022 | 0.9136 ± 0.0038 | -0.0100 ± 0.0020 (3/3) | -0.0015 ± 0.0024 (2/3) | -0.0115 ± 0.0039 (3/3) |
| KIRC | 0.100 | 0.7019 ± 0.0019 | 0.7038 ± 0.0054 | 0.7023 ± 0.0055 | +0.0018 ± 0.0036 (1/3) | -0.0014 ± 0.0009 (3/3) | +0.0004 ± 0.0036 (2/3) |
| KIRC | 0.300 | 0.7364 ± 0.0030 | 0.7340 ± 0.0043 | 0.7322 ± 0.0030 | -0.0023 ± 0.0013 (3/3) | -0.0019 ± 0.0034 (2/3) | -0.0042 ± 0.0025 (3/3) |
| KIRC | 0.500 | 0.7815 ± 0.0021 | 0.7736 ± 0.0027 | 0.7737 ± 0.0043 | -0.0078 ± 0.0015 (3/3) | +0.0000 ± 0.0029 (1/3) | -0.0078 ± 0.0043 (3/3) |
| KIRC | 0.700 | 0.8589 ± 0.0020 | 0.8479 ± 0.0038 | 0.8495 ± 0.0043 | -0.0111 ± 0.0034 (3/3) | +0.0017 ± 0.0007 (0/3) | -0.0094 ± 0.0041 (3/3) |
| KIRC | 0.900 | 0.9638 ± 0.0007 | 0.9547 ± 0.0055 | 0.9576 ± 0.0031 | -0.0090 ± 0.0050 (3/3) | +0.0029 ± 0.0031 (1/3) | -0.0061 ± 0.0024 (3/3) |
| LUAD | 0.100 | 0.6883 ± 0.0035 | 0.6877 ± 0.0036 | 0.6879 ± 0.0019 | -0.0006 ± 0.0007 (2/3) | +0.0002 ± 0.0021 (2/3) | -0.0004 ± 0.0017 (2/3) |
| LUAD | 0.300 | 0.6922 ± 0.0020 | 0.6895 ± 0.0015 | 0.6894 ± 0.0016 | -0.0027 ± 0.0004 (3/3) | -0.0001 ± 0.0009 (1/3) | -0.0028 ± 0.0011 (3/3) |
| LUAD | 0.500 | 0.7503 ± 0.0017 | 0.7413 ± 0.0008 | 0.7422 ± 0.0010 | -0.0090 ± 0.0009 (3/3) | +0.0009 ± 0.0003 (0/3) | -0.0081 ± 0.0008 (3/3) |
| LUAD | 0.700 | 0.8373 ± 0.0008 | 0.8219 ± 0.0017 | 0.8246 ± 0.0012 | -0.0154 ± 0.0012 (3/3) | +0.0027 ± 0.0010 (0/3) | -0.0127 ± 0.0013 (3/3) |
| LUAD | 0.900 | 0.9471 ± 0.0003 | 0.9314 ± 0.0033 | 0.9367 ± 0.0007 | -0.0157 ± 0.0036 (3/3) | +0.0054 ± 0.0029 (0/3) | -0.0104 ± 0.0010 (3/3) |


![Figure 3. Paired cell-path ladder (c0 mean fusion → c1 + attention → c2 + content tokens) across missing rates.](figures/fig_cell_ladder.png)

**Table S2. Fusion contribution in the cell-wise regime (z-RMSE, test).**

| Cohort | Mechanism | Missing rate | MIMIR | AE-only of MOCHI w/o NMF residual | MOCHI w/o NMF residual | MOCHI AE-only (no fusion) | MOCHI (full) | Δ fusion (MOCHI − AE-only) | Δ own-layer residual (AE-only, with − without) | Δ vs MIMIR (MOCHI − MIMIR) |
|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | MCAR | 0.100 | 0.652 | 0.658 | 0.651 | 0.658 | 0.651 | -0.007 | -0.000 | -0.001 |
| BRCA | MCAR | 0.300 | 0.680 | 0.669 | 0.665 | 0.669 | 0.665 | -0.004 | 0.001 | -0.014 |
| BRCA | MCAR | 0.500 | 0.742 | 0.724 | 0.719 | 0.725 | 0.720 | -0.005 | 0.001 | -0.022 |
| BRCA | MCAR | 0.700 | 0.825 | 0.810 | 0.800 | 0.811 | 0.804 | -0.007 | 0.001 | -0.021 |
| BRCA | MCAR | 0.900 | 0.930 | 0.924 | 0.915 | 0.926 | 0.921 | -0.006 | 0.002 | -0.010 |
| BRCA | MNAR | 0.100 | 0.627 | 0.640 | 0.632 | 0.639 | 0.633 | -0.006 | -0.001 | 0.006 |
| BRCA | MNAR | 0.300 | 0.686 | 0.696 | 0.685 | 0.681 | 0.674 | -0.008 | -0.015 | -0.012 |
| BRCA | MNAR | 0.500 | 0.747 | 0.764 | 0.747 | 0.743 | 0.730 | -0.013 | -0.021 | -0.016 |
| BRCA | MNAR | 0.700 | 0.780 | 0.804 | 0.783 | 0.784 | 0.767 | -0.016 | -0.020 | -0.013 |
| BRCA | MNAR | 0.900 | 0.792 | 0.805 | 0.789 | 0.792 | 0.781 | -0.011 | -0.012 | -0.012 |
| KIRC | MCAR | 0.100 | 0.719 | 0.733 | 0.725 | 0.734 | 0.725 | -0.009 | 0.001 | 0.006 |
| KIRC | MCAR | 0.300 | 0.721 | 0.714 | 0.710 | 0.715 | 0.710 | -0.004 | 0.001 | -0.011 |
| KIRC | MCAR | 0.500 | 0.787 | 0.769 | 0.765 | 0.769 | 0.767 | -0.003 | 0.000 | -0.021 |
| KIRC | MCAR | 0.700 | 0.864 | 0.847 | 0.842 | 0.847 | 0.844 | -0.003 | -0.000 | -0.020 |
| KIRC | MCAR | 0.900 | 0.967 | 0.960 | 0.955 | 0.960 | 0.957 | -0.003 | 0.001 | -0.010 |
| KIRC | MNAR | 0.100 | 0.671 | 0.695 | 0.684 | 0.695 | 0.688 | -0.007 | -0.001 | 0.016 |
| KIRC | MNAR | 0.300 | 0.706 | 0.727 | 0.715 | 0.713 | 0.707 | -0.007 | -0.014 | 0.000 |
| KIRC | MNAR | 0.500 | 0.761 | 0.787 | 0.771 | 0.766 | 0.756 | -0.010 | -0.022 | -0.005 |
| KIRC | MNAR | 0.700 | 0.785 | 0.814 | 0.795 | 0.791 | 0.780 | -0.011 | -0.022 | -0.005 |
| KIRC | MNAR | 0.900 | 0.799 | 0.814 | 0.801 | 0.800 | 0.791 | -0.008 | -0.014 | -0.007 |
| LUAD | MCAR | 0.100 | 0.667 | 0.683 | 0.674 | 0.679 | 0.671 | -0.008 | -0.003 | 0.004 |
| LUAD | MCAR | 0.300 | 0.698 | 0.691 | 0.686 | 0.690 | 0.684 | -0.005 | -0.001 | -0.013 |
| LUAD | MCAR | 0.500 | 0.761 | 0.746 | 0.740 | 0.744 | 0.738 | -0.006 | -0.002 | -0.023 |
| LUAD | MCAR | 0.700 | 0.848 | 0.834 | 0.825 | 0.833 | 0.824 | -0.009 | -0.001 | -0.024 |
| LUAD | MCAR | 0.900 | 0.955 | 0.949 | 0.941 | 0.948 | 0.941 | -0.007 | -0.000 | -0.014 |
| LUAD | MNAR | 0.100 | 0.647 | 0.664 | 0.654 | 0.664 | 0.656 | -0.009 | 0.000 | 0.009 |
| LUAD | MNAR | 0.300 | 0.696 | 0.712 | 0.700 | 0.698 | 0.688 | -0.010 | -0.014 | -0.008 |
| LUAD | MNAR | 0.500 | 0.753 | 0.778 | 0.759 | 0.756 | 0.739 | -0.016 | -0.022 | -0.014 |
| LUAD | MNAR | 0.700 | 0.789 | 0.821 | 0.797 | 0.799 | 0.779 | -0.020 | -0.021 | -0.010 |
| LUAD | MNAR | 0.900 | 0.806 | 0.824 | 0.805 | 0.809 | 0.792 | -0.016 | -0.015 | -0.014 |


To attribute the cell-wise gain, we trained a paired ladder with a shared phase-1 autoencoder per seed (Table 4, Figure 3). The ladder was trained without the NMF residual, which is the last step of the model and is analysed in Section 3.4. Routing the cell path through the Transformer instead of the plain mean (c1 − c0) lowers error in 40 of 45 paired comparisons and in 3/3 seeds at every rate ≥ 30 % in every cohort; the effect grows with the missing rate, from −0.003 to −0.004 at 30 % to −0.011 to −0.016 at 70–90 %, with per-seed SDs of 0.001–0.005. At 10 % missingness, where the layer's own cells carry almost all the information, the difference is null. Replacing scalar coefficient tokens by content tokens (c2 − c1) has no measurable effect (17/45 comparisons favour c2; |Δ| ≤ 0.005), so the attention path, not the token content, is what the cell regime uses.

Table S2 isolates the contribution of cross-omics fusion by evaluating the same trained model with its own-layer path only (the layer's encoder and decoder plus the residual from its own coefficients, "AE-only"). Fusion contributes −0.003 to −0.009 under MCAR and −0.006 to −0.020 under MNAR, where it is largest at 50–90 % (−0.008 to −0.020); the remainder of the gap to the baselines comes from the own-layer path. Thus MOCHI's cell-wise accuracy is the sum of a strong within-layer denoiser and a modest, mechanism-dependent cross-omics correction that is largest precisely where within-layer methods fail (high-rate MNAR).

### 3.4 The NMF channel is neutral on blocks and under MCAR, lowers MNAR error, and adds a component-level readout

**Table 5. NMF-channel ablation, block-missing error (z-RMSE, test).**

| Cohort | Missing block | ctl_base | w0 | nmf0 | lw0_nmf0 | none | resid | resid_nmf0 |
|---|---|---|---|---|---|---|---|---|
| BRCA | Protein (RPPA) | 0.925 ± 0.002 | 0.925 ± 0.002 | 0.927 ± 0.002 | 0.927 ± 0.002 | 0.922 ± 0.007 | 0.922 ± 0.007 | 0.920 ± 0.007 |
| BRCA | RNA | 0.811 ± 0.002 | 0.811 ± 0.003 | 0.813 ± 0.002 | 0.813 ± 0.002 | 0.812 ± 0.004 | 0.809 ± 0.004 | 0.809 ± 0.004 |
| BRCA | Methylation | 0.808 ± 0.002 | 0.808 ± 0.002 | 0.809 ± 0.002 | 0.809 ± 0.002 | 0.810 ± 0.003 | 0.810 ± 0.005 | 0.812 ± 0.002 |
| BRCA | Average | 0.848 ± 0.002 | 0.848 ± 0.002 | 0.850 ± 0.002 | 0.850 ± 0.002 | 0.848 ± 0.005 | 0.847 ± 0.005 | 0.847 ± 0.004 |
| LUAD | Protein (RPPA) | 0.920 ± 0.004 | 0.920 ± 0.004 | 0.921 ± 0.004 | 0.921 ± 0.004 | 0.925 ± 0.003 | 0.924 ± 0.006 | 0.925 ± 0.007 |
| LUAD | RNA | 0.857 ± 0.004 | 0.857 ± 0.004 | 0.858 ± 0.004 | 0.858 ± 0.004 | 0.856 ± 0.002 | 0.854 ± 0.005 | 0.855 ± 0.005 |
| LUAD | Methylation | 0.804 ± 0.007 | 0.804 ± 0.007 | 0.805 ± 0.007 | 0.805 ± 0.007 | 0.799 ± 0.005 | 0.794 ± 0.011 | 0.800 ± 0.005 |
| LUAD | Average | 0.860 ± 0.005 | 0.860 ± 0.005 | 0.861 ± 0.005 | 0.861 ± 0.005 | 0.860 ± 0.003 | 0.857 ± 0.008 | 0.860 ± 0.006 |
| KIRC | Protein (RPPA) | 0.953 ± 0.002 | 0.953 ± 0.002 | 0.954 ± 0.003 | 0.954 ± 0.003 | 0.959 ± 0.010 | 0.956 ± 0.004 | 0.954 ± 0.005 |
| KIRC | RNA | 0.846 ± 0.002 | 0.846 ± 0.002 | 0.848 ± 0.002 | 0.848 ± 0.002 | 0.847 ± 0.004 | 0.845 ± 0.009 | 0.847 ± 0.009 |
| KIRC | Methylation | 0.859 ± 0.006 | 0.859 ± 0.006 | 0.860 ± 0.007 | 0.860 ± 0.007 | 0.865 ± 0.007 | 0.858 ± 0.010 | 0.859 ± 0.009 |
| KIRC | Average | 0.886 ± 0.004 | 0.886 ± 0.004 | 0.887 ± 0.004 | 0.887 ± 0.004 | 0.890 ± 0.007 | 0.886 ± 0.008 | 0.886 ± 0.007 |


**Table S4. NMF-channel ablation, biology preservation of imputed RNA.**

| Cohort | Arm | pathway_r | pathway_sd_ratio | ari_mean | centroid_acc_mean | gene_recall | gene_effect_ratio | pathway_recall | pathway_effect_ratio | n_seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | ctl_base | 0.684 ± 0.002 | 0.963 ± 0.030 | 0.332 ± 0.120 | 0.787 ± 0.004 | 0.972 ± 0.013 | 1.197 ± 0.047 | 1.000 | 1.269 ± 0.067 | 3 |
| BRCA | w0 | 0.684 ± 0.002 | 0.963 ± 0.029 | 0.332 ± 0.125 | 0.787 ± 0.004 | 0.972 ± 0.012 | 1.198 ± 0.048 | 1.000 | 1.270 ± 0.068 | 3 |
| BRCA | nmf0 | 0.684 ± 0.002 | 0.969 ± 0.029 | 0.331 ± 0.122 | 0.787 ± 0.003 | 0.972 ± 0.010 | 1.200 ± 0.044 | 1.000 | 1.281 ± 0.054 | 3 |
| BRCA | lw0_nmf0 | 0.685 ± 0.002 | 0.969 ± 0.028 | 0.389 ± 0.094 | 0.787 ± 0.002 | 0.972 ± 0.010 | 1.200 ± 0.044 | 1.000 | 1.281 ± 0.054 | 3 |
| BRCA | none | 0.683 ± 0.007 | 0.926 ± 0.019 | 0.384 ± 0.119 | 0.796 ± 0.011 | 0.983 ± 0.002 | 1.258 ± 0.043 | 1.000 | 1.343 ± 0.040 | 3 |
| BRCA | resid | 0.669 ± 0.020 | 0.999 ± 0.018 | 0.268 ± 0.021 | 0.795 ± 0.008 | 0.975 ± 0.006 | 1.191 ± 0.067 | 0.958 ± 0.072 | 1.157 ± 0.053 | 3 |
| BRCA | resid_nmf0 | 0.682 ± 0.010 | 0.983 ± 0.046 | 0.322 ± 0.088 | 0.786 ± 0.020 | 0.980 ± 0.003 | 1.211 ± 0.044 | 1.000 | 1.172 ± 0.065 | 3 |
| KIRC | ctl_base | 0.631 ± 0.029 | 0.817 ± 0.038 | 0.222 ± 0.047 | 0.746 ± 0.037 |  |  |  |  | 3 |
| KIRC | w0 | 0.630 ± 0.029 | 0.817 ± 0.037 | 0.220 ± 0.051 | 0.746 ± 0.037 |  |  |  |  | 3 |
| KIRC | nmf0 | 0.630 ± 0.030 | 0.825 ± 0.037 | 0.214 ± 0.057 | 0.744 ± 0.034 |  |  |  |  | 3 |
| KIRC | lw0_nmf0 | 0.630 ± 0.029 | 0.824 ± 0.037 | 0.219 ± 0.065 | 0.744 ± 0.034 |  |  |  |  | 3 |
| KIRC | none | 0.636 ± 0.021 | 0.758 ± 0.043 | 0.262 ± 0.012 | 0.769 ± 0.008 |  |  |  |  | 3 |
| KIRC | resid | 0.581 ± 0.054 | 0.876 ± 0.036 | 0.219 ± 0.044 | 0.752 ± 0.021 |  |  |  |  | 3 |
| KIRC | resid_nmf0 | 0.578 ± 0.052 | 0.873 ± 0.028 | 0.199 ± 0.054 | 0.750 ± 0.020 |  |  |  |  | 3 |
| LUAD | ctl_base | 0.732 ± 0.007 | 0.783 ± 0.026 | 0.279 ± 0.001 | 0.775 ± 0.010 |  |  |  |  | 3 |
| LUAD | w0 | 0.731 ± 0.007 | 0.783 ± 0.027 | 0.279 ± 0.001 | 0.775 ± 0.013 |  |  |  |  | 3 |
| LUAD | nmf0 | 0.732 ± 0.007 | 0.789 ± 0.026 | 0.285 ± 0.004 | 0.770 ± 0.005 |  |  |  |  | 3 |
| LUAD | lw0_nmf0 | 0.732 ± 0.007 | 0.789 ± 0.027 | 0.284 ± 0.005 | 0.774 ± 0.008 |  |  |  |  | 3 |
| LUAD | none | 0.737 ± 0.002 | 0.798 ± 0.011 | 0.276 ± 0.032 | 0.784 ± 0.028 |  |  |  |  | 3 |
| LUAD | resid | 0.727 ± 0.011 | 0.879 ± 0.038 | 0.269 ± 0.032 | 0.757 ± 0.026 |  |  |  |  | 3 |
| LUAD | resid_nmf0 | 0.724 ± 0.016 | 0.861 ± 0.039 | 0.247 ± 0.026 | 0.728 ± 0.034 |  |  |  |  | 3 |


**Table S7. Validation check of the NMF residual (z-RMSE, 30% cell-wise).**

| Cohort | Mechanism | Modality | MIMIR | MOCHI w/o NMF residual | MOCHI (full) | Δ residual (full − w/o residual) | Δ vs MIMIR |
|---|---|---|---|---|---|---|---|
| BRCA | MCAR | Protein (RPPA) | 0.711 | 0.686 ± 0.011 | 0.685 ± 0.011 | -0.000 | -0.025 |
| BRCA | MCAR | RNA | 0.701 | 0.691 ± 0.003 | 0.691 ± 0.003 | -0.000 | -0.010 |
| BRCA | MCAR | Methylation | 0.749 | 0.740 ± 0.003 | 0.740 ± 0.003 | -0.001 | -0.009 |
| BRCA | MCAR | Average | 0.720 | 0.706 ± 0.005 | 0.705 ± 0.005 | -0.000 | -0.015 |
| BRCA | MNAR | Protein (RPPA) | 0.669 | 0.664 ± 0.001 | 0.665 ± 0.001 | +0.000 | -0.005 |
| BRCA | MNAR | RNA | 0.704 | 0.714 ± 0.002 | 0.701 ± 0.002 | -0.012 | -0.003 |
| BRCA | MNAR | Methylation | 0.813 | 0.810 ± 0.004 | 0.789 ± 0.002 | -0.022 | -0.024 |
| BRCA | MNAR | Average | 0.729 | 0.730 ± 0.002 | 0.718 ± 0.001 | -0.011 | -0.011 |
| LUAD | MCAR | Protein (RPPA) | 0.729 | 0.716 ± 0.010 | 0.715 ± 0.010 | -0.001 | -0.014 |
| LUAD | MCAR | RNA | 0.748 | 0.742 ± 0.004 | 0.741 ± 0.004 | -0.001 | -0.007 |
| LUAD | MCAR | Methylation | 0.772 | 0.762 ± 0.004 | 0.762 ± 0.004 | -0.000 | -0.010 |
| LUAD | MCAR | Average | 0.750 | 0.740 ± 0.002 | 0.739 ± 0.002 | -0.001 | -0.010 |
| LUAD | MNAR | Protein (RPPA) | 0.683 | 0.681 ± 0.008 | 0.677 ± 0.008 | -0.004 | -0.006 |
| LUAD | MNAR | RNA | 0.736 | 0.754 ± 0.006 | 0.743 ± 0.005 | -0.011 | +0.007 |
| LUAD | MNAR | Methylation | 0.825 | 0.832 ± 0.011 | 0.811 ± 0.004 | -0.022 | -0.014 |
| LUAD | MNAR | Average | 0.748 | 0.756 ± 0.005 | 0.744 ± 0.003 | -0.012 | -0.004 |
| KIRC | MCAR | Protein (RPPA) | 0.634 | 0.611 ± 0.009 | 0.613 ± 0.012 | +0.002 | -0.021 |
| KIRC | MCAR | RNA | 0.652 | 0.640 ± 0.003 | 0.643 ± 0.003 | +0.003 | -0.009 |
| KIRC | MCAR | Methylation | 0.725 | 0.727 ± 0.003 | 0.728 ± 0.003 | +0.001 | +0.003 |
| KIRC | MCAR | Average | 0.670 | 0.659 ± 0.004 | 0.661 ± 0.006 | +0.002 | -0.009 |
| KIRC | MNAR | Protein (RPPA) | 0.586 | 0.582 ± 0.007 | 0.581 ± 0.010 | -0.001 | -0.005 |
| KIRC | MNAR | RNA | 0.655 | 0.662 ± 0.007 | 0.649 ± 0.006 | -0.014 | -0.006 |
| KIRC | MNAR | Methylation | 0.752 | 0.767 ± 0.003 | 0.752 ± 0.003 | -0.015 | -0.000 |
| KIRC | MNAR | Average | 0.664 | 0.670 ± 0.004 | 0.660 ± 0.006 | -0.010 | -0.004 |


The seven-arm ablation (Table 5; block path, three seeds) removes the NMF channels one at a time: the coefficient-head loss (w0), the output-space NMF regulariser (nmf0), both (lw0_nmf0), both plus the component tokens (none), or adds the low-rank residual (resid, resid_nmf0). On block translation all seven arms agree to within 0.003 in every cohort (BRCA 0.847–0.850, LUAD 0.857–0.861, KIRC 0.886–0.890), i.e. within one seed SD. The NMF prior therefore has no cost in block accuracy, and no benefit either. In the cell-trained model the variant without any NMF channel (MOCHI w/o NMF prior) is 0.011–0.014 above the full model on the block average, but that arm also lacks the cell-path loss, so the difference cannot be attributed to the NMF channel.

The arms differ in the cell regime (Table S3). Under MNAR at 30 % the two residual arms are better than every aux-only arm by 0.016–0.021 in all cohorts (BRCA 0.672 vs 0.688, LUAD 0.684 vs 0.705, KIRC 0.702 vs 0.719), although these arms were trained without any cell-wise loss; under MCAR all arms are within 0.003.

The full model adds the same residual to the cell-trained model, and "MOCHI w/o NMF residual" in Tables 1–3 is its ablation. The two show the same split. MCAR error is unchanged by the residual (within 0.002 at 30 % and within −0.003 to +0.006 over all rates and cohorts, the largest increase being BRCA at 90 %), while the 30 % MNAR average falls by 0.011 (BRCA), 0.012 (LUAD) and 0.008 (KIRC), which is below MIMIR in two cohorts (0.674 ± 0.003 vs 0.686, 0.688 ± 0.003 vs 0.696) and a tie in KIRC (0.707 ± 0.007 vs 0.706); at 50–90 % MNAR the reduction is 0.008–0.020 and at 10 % the residual costs 0.001–0.004. The reduction is confined to the high-dimensional layers: methylation −0.018 / −0.024 / −0.016, RNA −0.015 / −0.011 / −0.018 (BRCA / LUAD / KIRC), protein (487 features) −0.002 / −0.002 / +0.006. The learned gates agree with this: γ_t converges to 0.22–0.29 for protein, 0.47–0.64 for RNA and 0.57–0.64 for methylation from a common initial value of 0.3. On blocks the residual is neutral in BRCA and LUAD (+0.001, +0.002) and costs 0.010 in KIRC, inside the seed SD (Section 3.1).

Table S2 locates the gain. Evaluated on its own-layer path alone, the model with the residual is lower than the model without it by 0.014–0.015 at 30 % MNAR and by 0.012–0.022 at 50–90 %, and is unchanged under MCAR (−0.003 to +0.002) and at 10 % MNAR. Most of the MNAR gain therefore comes from the coefficients of the layer's own observed cells, i.e. from a within-layer low-rank prior, and not from the cross-omics prediction Ŵ_t; fusion adds a further 0.007–0.010 at 30 % MNAR on top of it.

The validation split shows the same split by mechanism and by layer (Table S7), so the decision to include the residual does not rest on the test split. At 30 % MNAR the residual lowers the average by 0.011 / 0.012 / 0.010, methylation by 0.022 / 0.022 / 0.015 and RNA by 0.013 / 0.011 / 0.014, with protein within 0.004; under MCAR the 30 % average moves by −0.001 / −0.001 / +0.002 and the other rates behave the same. Under MNAR the observed cells are a biased sample of the profile, so a low-rank non-negative structure supplies information the data no longer contain; under MCAR the observed cells are already a fair sample and the prior has nothing to add. Protein is low-dimensional to begin with, and the residual does not move it in either regime.

Table S4 shows what the NMF channel adds beyond accuracy. With the residual, the amplitude of imputed Hallmark pathway scores is preserved (pathway SD ratio 0.999 ± 0.018 in BRCA versus 0.963 for the anchor and 0.926 without any NMF channel), i.e. the component-level reconstruction counteracts the shrinkage toward the mean that regression-type imputers produce, while pathway ordering (Spearman 0.67–0.69) and ER differential-expression recall (0.97–0.98) are unchanged. The coefficient head additionally returns, for every imputed block, 20 non-negative programme weights. Their per-component correlation with the true coefficients on training batches at the selected epoch is 0.67–0.73 in the full model and 0.73–0.83 without the residual, where the head is trained by the auxiliary loss alone.

### 3.5 Training-set size is the dominant bottleneck

**Table 6. Effect of training-set size on block translation (z-RMSE, test).**

| Cohort | Training patients | Protein (RPPA) | RNA | Methylation | Average |
|---|---|---|---|---|---|
| BRCA | 100 | 0.921 ± 0.003 | 0.857 ± 0.004 | 0.866 ± 0.004 | 0.881 ± 0.003 |
| BRCA | 200 | 0.909 ± 0.005 | 0.826 ± 0.005 | 0.830 ± 0.001 | 0.855 ± 0.004 |
| BRCA | 300 | 0.909 ± 0.001 | 0.799 ± 0.001 | 0.811 ± 0.003 | 0.840 ± 0.002 |
| BRCA | 441 | 0.905 ± 0.001 | 0.788 ± 0.003 | 0.799 ± 0.003 | 0.830 ± 0.002 |
| KIRC | 100 | 0.962 ± 0.003 | 0.849 ± 0.005 | 0.874 ± 0.002 | 0.895 ± 0.003 |
| KIRC | 200 | 0.943 ± 0.005 | 0.820 ± 0.003 | 0.839 ± 0.010 | 0.867 ± 0.006 |
| KIRC | 203 | 0.937 ± 0.008 | 0.812 ± 0.006 | 0.838 ± 0.005 | 0.862 ± 0.006 |
| LUAD | 100 | 0.961 ± 0.004 | 0.893 ± 0.002 | 0.832 ± 0.004 | 0.895 ± 0.003 |
| LUAD | 200 | 0.919 ± 0.002 | 0.846 ± 0.004 | 0.791 ± 0.005 | 0.852 ± 0.003 |
| LUAD | 223 | 0.911 ± 0.004 | 0.838 ± 0.004 | 0.785 ± 0.004 | 0.845 ± 0.004 |


![Figure 4. Learning curve of block translation error versus number of training patients.](figures/fig_nsweep.png)

Retraining the block-path model on 100, 200 and 300 patients (Table 6, Figure 4) shows no plateau: in BRCA the average block error falls from 0.881 (n = 100) to 0.855 (200), 0.840 (300) and 0.830 (441), roughly −0.025 per doubling, and LUAD and KIRC follow the same curve (0.895 → 0.845 and 0.895 → 0.862 at their full sizes of 223 and 203). Seed SDs are 0.001–0.006, far smaller than the step between sample sizes. The RNA and methylation blocks gain most (BRCA RNA 0.857 → 0.788), the protein block least (0.921 → 0.905), consistent with the protein block being limited by the weak transcript–protein relationship rather than by sample size. The curve is the evidence for the finding in Section 3.1. At every cohort in this study the block error is still falling at the largest available training set, by about 0.025 per doubling, so a linear ridge matching both deep models is a statement about sample size. The models that stand to gain from a larger multi-omics cohort are the deep ones.

### 3.6 Biological structure of imputed blocks

**Table 7. Biological preservation of imputed RNA.**

| Cohort | Method | pathway_r | pathway_sd_ratio | ari_mean | centroid_acc_mean | gene_recall | gene_effect_ratio | gene_d_ratio | pathway_recall | pathway_effect_ratio | er_silhouette | subtype_silhouette |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | Mean | 0.000 | 0.000 | 0.000 | 0.438 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BRCA | Ridge 2→1 | 0.717 | 0.756 | 0.497 | 0.826 | 0.965 | 1.139 | 1.220 | 1.000 | 1.187 | 0.194 | -0.024 |
| BRCA | MIMIR | 0.710 | 0.801 | 0.479 | 0.815 | 0.974 | 1.160 | 1.298 | 1.000 | 1.213 | 0.218 | -0.022 |
| BRCA | MOCHI w/o NMF prior | 0.683 ± 0.007 | 0.926 ± 0.019 | 0.384 ± 0.119 | 0.796 ± 0.011 | 0.983 ± 0.002 | 1.258 ± 0.043 | 1.349 ± 0.049 | 1.000 | 1.343 ± 0.040 | 0.197 ± 0.008 | -0.041 ± 0.004 |
| BRCA | MOCHI w/o content tokens | 0.691 ± 0.006 | 0.819 ± 0.031 | 0.483 ± 0.016 | 0.806 ± 0.002 | 0.983 ± 0.004 | 1.180 ± 0.006 | 1.348 ± 0.027 | 1.000 | 1.257 ± 0.075 | 0.217 ± 0.015 | -0.037 ± 0.001 |
| BRCA | MOCHI w/o NMF residual | 0.687 ± 0.009 | 0.788 ± 0.059 | 0.470 ± 0.007 | 0.796 ± 0.003 | 0.984 ± 0.003 | 1.202 ± 0.022 | 1.368 ± 0.080 | 1.000 | 1.238 ± 0.034 | 0.222 ± 0.024 | -0.033 ± 0.004 |
| BRCA | MOCHI (full) | 0.676 ± 0.025 | 0.890 ± 0.038 | 0.408 ± 0.131 | 0.789 ± 0.012 | 0.978 ± 0.002 | 1.177 ± 0.028 | 1.329 ± 0.044 | 0.958 ± 0.072 | 1.185 ± 0.016 | 0.196 ± 0.015 | -0.044 ± 0.007 |
| BRCA | Oracle (true block) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.141 | 0.001 |
| KIRC | Mean | 0.000 | 0.000 | 0.000 | 0.433 |  |  |  |  |  |  |  |
| KIRC | Ridge 2→1 | 0.662 | 0.636 | 0.341 | 0.811 |  |  |  |  |  |  |  |
| KIRC | MIMIR | 0.663 | 0.714 | 0.310 | 0.767 |  |  |  |  |  |  |  |
| KIRC | MOCHI w/o NMF prior | 0.636 ± 0.021 | 0.758 ± 0.043 | 0.262 ± 0.012 | 0.769 ± 0.008 |  |  |  |  |  |  |  |
| KIRC | MOCHI w/o content tokens | 0.646 ± 0.011 | 0.700 ± 0.074 | 0.290 ± 0.044 | 0.793 ± 0.028 |  |  |  |  |  |  |  |
| KIRC | MOCHI w/o NMF residual | 0.645 ± 0.022 | 0.720 ± 0.023 | 0.234 ± 0.028 | 0.789 ± 0.034 |  |  |  |  |  |  |  |
| KIRC | MOCHI (full) | 0.626 ± 0.004 | 0.806 ± 0.050 | 0.257 ± 0.012 | 0.737 ± 0.047 |  |  |  |  |  |  |  |
| LUAD | Mean | 0.000 | 0.000 | 0.000 | 0.378 |  |  |  |  |  |  |  |
| LUAD | Ridge 2→1 | 0.725 | 0.605 | 0.255 | 0.719 |  |  |  |  |  |  |  |
| LUAD | MIMIR | 0.728 | 0.704 | 0.318 | 0.796 |  |  |  |  |  |  |  |
| LUAD | MOCHI w/o NMF prior | 0.737 ± 0.002 | 0.798 ± 0.011 | 0.276 ± 0.032 | 0.784 ± 0.028 |  |  |  |  |  |  |  |
| LUAD | MOCHI w/o content tokens | 0.732 ± 0.006 | 0.714 ± 0.021 | 0.270 ± 0.037 | 0.794 ± 0.021 |  |  |  |  |  |  |  |
| LUAD | MOCHI w/o NMF residual | 0.731 ± 0.007 | 0.699 ± 0.019 | 0.290 ± 0.024 | 0.782 ± 0.012 |  |  |  |  |  |  |  |
| LUAD | MOCHI (full) | 0.723 ± 0.011 | 0.782 ± 0.019 | 0.262 ± 0.036 | 0.733 ± 0.046 |  |  |  |  |  |  |  |


Table 7 (and Table S5 for all blocks) asks whether the imputed RNA block preserves biology that an analyst would compute from it. All cross-omics methods recover pathway ordering to a similar degree (Spearman r between true and imputed Hallmark scores 0.68–0.73 in BRCA and LUAD, 0.63–0.66 in KIRC; Ridge 0.717 / MIMIR 0.710 / MOCHI 0.676 ± 0.025 in BRCA), recover 97–98 % of ER-associated differentially expressed genes with inflated effect sizes (ratio 1.14–1.26, a known consequence of imputation shrinking within-group variance), and reproduce unsupervised patient clusters only partially (ARI 0.48–0.50 for Ridge and MIMIR in BRCA and 0.41 ± 0.13 for MOCHI, whose seeds disagree; 0.26–0.34 in LUAD and KIRC). Pathway amplitude is where methods differ: Ridge compresses it to 0.61–0.76 of the true SD, MIMIR to 0.70–0.80, MOCHI to 0.78–0.89 (0.70–0.79 without the NMF residual), and the variant without any NMF channel to 0.76–0.93. The two variants that preserve amplitude best are also the two with unstable BRCA clusters (ARI 0.41 ± 0.13 and 0.38 ± 0.12), so better amplitude is not evidence of better structure. For protein and methylation blocks (Table S5) the recovery of RNA–protein correlations (0.92–1.1 of the true value) and of methylation–expression anti-correlations (sign agreement 0.81–0.91) is comparable across Ridge, MIMIR and MOCHI. No method is uniformly superior on biological preservation: MOCHI preserves amplitude best among the three cross-omics models and is 0.03–0.04 below Ridge and MIMIR on pathway ordering in BRCA and KIRC.

### 3.7 Clinical utility of imputed blocks

**Table 8. Downstream clinical classification from imputed blocks (AUROC).**

| Cohort | Task | Imputed block | n eval | n positive | Oracle (true block) | Mean | Ridge 2→1 | MIMIR | MOCHI w/o NMF prior | MOCHI w/o content tokens | MOCHI w/o NMF residual | MOCHI (full) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | Basal | methyl | 144 | 24 | 1.000 [1.00, 1.00] | 0.500 [0.50, 0.50] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BRCA | Basal | protein | 144 | 24 | 0.995 [0.98, 1.00] | 0.500 [0.50, 0.50] | 1.000 [1.00, 1.00] | 0.999 [1.00, 1.00] | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BRCA | Basal | rna | 144 | 24 | 1.000 [1.00, 1.00] | 0.500 [0.50, 0.50] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BRCA | ER | methyl | 124 | 94 | 0.912 [0.83, 0.98] | 0.500 [0.50, 0.50] | 0.914 [0.84, 0.98] | 0.923 [0.84, 0.99] | 0.929 ± 0.001 | 0.915 ± 0.001 | 0.920 ± 0.006 | 0.914 ± 0.004 |
| BRCA | ER | protein | 124 | 94 | 0.906 [0.81, 0.98] | 0.500 [0.50, 0.50] | 0.922 [0.83, 0.99] | 0.925 [0.84, 0.99] | 0.929 ± 0.009 | 0.929 ± 0.002 | 0.926 ± 0.004 | 0.927 ± 0.005 |
| BRCA | ER | rna | 124 | 94 | 0.897 [0.81, 0.97] | 0.500 [0.50, 0.50] | 0.912 [0.83, 0.98] | 0.916 [0.83, 0.98] | 0.917 ± 0.007 | 0.918 ± 0.005 | 0.918 ± 0.010 | 0.913 ± 0.009 |
| BRCA | HER2 | methyl | 118 | 25 | 0.745 [0.63, 0.85] | 0.500 [0.50, 0.50] | 0.783 [0.68, 0.88] | 0.780 [0.67, 0.88] | 0.782 ± 0.025 | 0.797 ± 0.021 | 0.790 ± 0.016 | 0.790 ± 0.020 |
| BRCA | HER2 | protein | 118 | 25 | 0.773 [0.65, 0.89] | 0.500 [0.50, 0.50] | 0.750 [0.63, 0.87] | 0.741 [0.61, 0.86] | 0.760 ± 0.031 | 0.750 ± 0.005 | 0.753 ± 0.002 | 0.751 ± 0.005 |
| BRCA | HER2 | rna | 118 | 25 | 0.774 [0.67, 0.88] | 0.500 [0.50, 0.50] | 0.760 [0.65, 0.87] | 0.760 [0.64, 0.87] | 0.759 ± 0.011 | 0.757 ± 0.001 | 0.757 ± 0.006 | 0.757 ± 0.009 |
| BRCA | LumAB | methyl | 104 | 45 | 0.800 [0.71, 0.88] | 0.500 [0.50, 0.50] | 0.852 [0.77, 0.92] | 0.859 [0.78, 0.92] | 0.847 ± 0.010 | 0.848 ± 0.006 | 0.846 ± 0.008 | 0.856 ± 0.010 |
| BRCA | LumAB | protein | 104 | 45 | 0.867 [0.79, 0.93] | 0.500 [0.50, 0.50] | 0.890 [0.83, 0.94] | 0.879 [0.81, 0.94] | 0.847 ± 0.002 | 0.855 ± 0.025 | 0.858 ± 0.018 | 0.871 ± 0.005 |
| BRCA | LumAB | rna | 104 | 45 | 0.939 [0.89, 0.98] | 0.500 [0.50, 0.50] | 0.858 [0.79, 0.92] | 0.867 [0.79, 0.93] | 0.841 ± 0.013 | 0.844 ± 0.007 | 0.848 ± 0.012 | 0.851 ± 0.011 |
| BRCA | Stage | methyl | 189 | 60 | 0.647 [0.56, 0.73] | 0.500 [0.50, 0.50] | 0.633 [0.55, 0.71] | 0.653 [0.57, 0.73] | 0.636 ± 0.013 | 0.624 ± 0.006 | 0.612 ± 0.031 | 0.616 ± 0.027 |
| BRCA | Stage | protein | 189 | 60 | 0.626 [0.54, 0.71] | 0.500 [0.50, 0.50] | 0.636 [0.55, 0.71] | 0.644 [0.56, 0.72] | 0.628 ± 0.014 | 0.622 ± 0.005 | 0.630 ± 0.015 | 0.626 ± 0.010 |
| BRCA | Stage | rna | 189 | 60 | 0.646 [0.56, 0.73] | 0.500 [0.50, 0.50] | 0.632 [0.54, 0.71] | 0.654 [0.56, 0.73] | 0.658 ± 0.007 | 0.643 ± 0.003 | 0.646 ± 0.011 | 0.645 ± 0.004 |
| KIRC | Stage | methyl | 88 | 36 | 0.771 [0.67, 0.87] | 0.500 [0.50, 0.50] | 0.748 [0.64, 0.86] | 0.763 [0.66, 0.86] | 0.747 ± 0.011 | 0.757 ± 0.013 | 0.761 ± 0.004 | 0.762 ± 0.027 |
| KIRC | Stage | protein | 88 | 36 | 0.698 [0.59, 0.81] | 0.500 [0.50, 0.50] | 0.733 [0.62, 0.84] | 0.746 [0.64, 0.85] | 0.736 ± 0.009 | 0.744 ± 0.012 | 0.740 ± 0.009 | 0.741 ± 0.009 |
| KIRC | Stage | rna | 88 | 36 | 0.704 [0.60, 0.81] | 0.500 [0.50, 0.50] | 0.767 [0.66, 0.86] | 0.740 [0.63, 0.84] | 0.747 ± 0.012 | 0.732 ± 0.009 | 0.735 ± 0.011 | 0.725 ± 0.005 |
| LUAD | Stage | methyl | 94 | 18 | 0.495 [0.32, 0.67] | 0.500 [0.50, 0.50] | 0.442 [0.29, 0.59] | 0.502 [0.33, 0.67] | 0.473 ± 0.017 | 0.476 ± 0.016 | 0.471 ± 0.007 | 0.462 ± 0.006 |
| LUAD | Stage | protein | 94 | 18 | 0.604 [0.44, 0.75] | 0.500 [0.50, 0.50] | 0.523 [0.35, 0.69] | 0.521 [0.35, 0.69] | 0.565 ± 0.011 | 0.524 ± 0.011 | 0.529 ± 0.011 | 0.527 ± 0.015 |
| LUAD | Stage | rna | 94 | 18 | 0.497 [0.32, 0.67] | 0.500 [0.50, 0.50] | 0.546 [0.36, 0.71] | 0.542 [0.35, 0.71] | 0.546 ± 0.008 | 0.556 ± 0.005 | 0.553 ± 0.009 | 0.549 ± 0.006 |


**Table 9. Survival prognostication from imputed data (C-index).**

| Cohort | Eval set | Missing block | n | events | Observed (true data) | Mean | TOBMI 1→1 | TOBMI | Ridge 1→1 | Ridge 2→1 | OmicsNMF | OmiTrans | MIMIR | MOCHI w/o NMF prior | MOCHI w/o content tokens | MOCHI w/o NMF residual | MOCHI (full) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | heldout | complete | 185 | 25 | 0.677 |  |  |  |  |  |  |  |  |  |  |  |  |
| BRCA | heldout | missing-methyl | 185 | 25 |  | 0.677 | 0.665 | 0.670 | 0.678 | 0.675 | 0.677 | 0.678 | 0.689 | 0.672 ± 0.004 | 0.680 ± 0.013 | 0.679 ± 0.015 | 0.677 ± 0.008 |
| BRCA | heldout | missing-protein | 185 | 25 |  | 0.688 | 0.686 | 0.688 | 0.684 | 0.681 | 0.685 | 0.683 | 0.684 | 0.679 ± 0.001 | 0.683 ± 0.002 | 0.680 ± 0.002 | 0.681 ± 0.002 |
| BRCA | heldout | missing-rna | 185 | 25 |  | 0.632 | 0.651 | 0.629 | 0.657 | 0.643 | 0.636 | 0.621 | 0.657 | 0.651 ± 0.010 | 0.653 ± 0.006 | 0.652 ± 0.007 | 0.645 ± 0.006 |
| BRCA | test | complete | 95 | 15 | 0.689 |  |  |  |  |  |  |  |  |  |  |  |  |
| BRCA | test | missing-methyl | 95 | 15 |  | 0.689 | 0.642 | 0.661 | 0.686 | 0.683 | 0.680 | 0.700 | 0.696 | 0.689 ± 0.006 | 0.698 ± 0.018 | 0.698 ± 0.016 | 0.699 ± 0.008 |
| BRCA | test | missing-protein | 95 | 15 |  | 0.700 | 0.697 | 0.700 | 0.693 | 0.694 | 0.696 | 0.689 | 0.694 | 0.690 ± 0.002 | 0.690 ± 0.003 | 0.689 ± 0.001 | 0.689 ± 0.002 |
| BRCA | test | missing-rna | 95 | 15 |  | 0.691 | 0.714 | 0.697 | 0.718 | 0.683 | 0.696 | 0.672 | 0.703 | 0.682 ± 0.010 | 0.693 ± 0.003 | 0.693 ± 0.006 | 0.678 ± 0.008 |
| KIRC | heldout | complete | 88 | 32 | 0.643 |  |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | heldout | missing-methyl | 88 | 32 |  | 0.682 | 0.657 | 0.657 | 0.651 | 0.647 |  |  | 0.643 | 0.655 ± 0.004 | 0.646 ± 0.012 | 0.642 ± 0.003 | 0.647 ± 0.009 |
| KIRC | heldout | missing-protein | 88 | 32 |  | 0.643 | 0.642 | 0.640 | 0.637 | 0.640 |  |  | 0.639 | 0.636 ± 0.001 | 0.639 ± 0.002 | 0.639 ± 0.001 | 0.639 ± 0.001 |
| KIRC | heldout | missing-rna | 88 | 32 |  | 0.594 | 0.601 | 0.596 | 0.611 | 0.604 |  |  | 0.614 | 0.615 ± 0.005 | 0.611 ± 0.006 | 0.615 ± 0.006 | 0.612 ± 0.002 |
| KIRC | test | complete | 45 | 22 | 0.623 |  |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | test | missing-methyl | 45 | 22 |  | 0.606 | 0.619 | 0.617 | 0.617 | 0.625 |  |  | 0.637 | 0.655 ± 0.001 | 0.648 ± 0.007 | 0.642 ± 0.001 | 0.640 ± 0.005 |
| KIRC | test | missing-protein | 45 | 22 |  | 0.623 | 0.627 | 0.621 | 0.617 | 0.615 |  |  | 0.619 | 0.617 ± 0.004 | 0.619 ± 0.005 | 0.621 ± 0.002 | 0.618 ± 0.005 |
| KIRC | test | missing-rna | 45 | 22 |  | 0.625 | 0.623 | 0.625 | 0.645 | 0.647 |  |  | 0.657 | 0.645 ± 0.005 | 0.644 ± 0.006 | 0.648 ± 0.003 | 0.645 ± 0.004 |
| LUAD | heldout | complete | 91 | 37 | 0.582 |  |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | heldout | missing-methyl | 91 | 37 |  | 0.604 | 0.584 | 0.586 | 0.593 | 0.592 |  |  | 0.572 | 0.574 ± 0.004 | 0.572 ± 0.005 | 0.571 ± 0.003 | 0.571 ± 0.007 |
| LUAD | heldout | missing-protein | 91 | 37 |  | 0.585 | 0.586 | 0.585 | 0.586 | 0.585 |  |  | 0.587 | 0.585 ± 0.001 | 0.587 ± 0.001 | 0.586 ± 0.001 | 0.586 ± 0.001 |
| LUAD | heldout | missing-rna | 91 | 37 |  | 0.524 | 0.538 | 0.532 | 0.555 | 0.579 |  |  | 0.582 | 0.603 ± 0.008 | 0.586 ± 0.003 | 0.584 ± 0.004 | 0.590 ± 0.002 |
| LUAD | test | complete | 46 | 19 | 0.652 |  |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | test | missing-methyl | 46 | 19 |  | 0.670 | 0.632 | 0.650 | 0.654 | 0.656 |  |  | 0.656 | 0.660 ± 0.014 | 0.655 ± 0.003 | 0.653 ± 0.005 | 0.650 ± 0.004 |
| LUAD | test | missing-protein | 46 | 19 |  | 0.654 | 0.662 | 0.662 | 0.662 | 0.664 |  |  | 0.662 | 0.661 ± 0.001 | 0.663 ± 0.001 | 0.662 ± 0.003 | 0.661 ± 0.002 |
| LUAD | test | missing-rna | 46 | 19 |  | 0.557 | 0.569 | 0.599 | 0.611 | 0.646 |  |  | 0.652 | 0.669 ± 0.015 | 0.657 ± 0.004 | 0.652 ± 0.003 | 0.658 ± 0.008 |


Table 8 reports AUROC of classifiers trained on true data and applied to imputed blocks. For every task with adequate positives (BRCA ER, HER2, basal-like, luminal A/B; KIRC stage) all imputation methods lie within each other's bootstrap intervals and within the interval of the oracle (true block): e.g. ER from an imputed protein block, 0.922 (Ridge), 0.925 (MIMIR), 0.927 ± 0.005 (MOCHI) versus 0.906 for the measured block; basal-like status is recovered perfectly (AUROC 1.00) from any imputed layer. Mean imputation gives 0.5 throughout. Imputed blocks occasionally exceed the oracle because imputation removes measurement noise that the classifier was not trained to ignore. LUAD stage (18 positives) is not predictable from any block, measured or imputed (0.44–0.60).

Table 9 gives survival C-indices. With protein or methylation imputed, every method, including mean imputation, matches the model applied to fully observed data (BRCA held-out 185 patients / 25 events: 0.68–0.69), showing that the Cox model draws its signal from the RNA block. When RNA is the imputed block, mean imputation drops the C-index markedly (BRCA 0.632, LUAD 0.524, KIRC 0.594) and all cross-omics imputers restore most of it (BRCA 0.64–0.66, LUAD 0.58–0.60, KIRC 0.60–0.62; MOCHI 0.645 ± 0.006, 0.590 ± 0.002, 0.612 ± 0.002), to within 0.04 of the fully observed data (0.677, 0.582, 0.643). MOCHI, MIMIR and Ridge differ by at most 0.014 on every cohort.

### 3.8 Fair-comparison audit

**Table S6. Effect of the split-leak fix on the MIMIR baseline (z-RMSE, test).**

| Cohort | Model | Block protein | Block RNA | Block methyl | Block avg | MCAR 30% avg |
|---|---|---|---|---|---|---|
| BRCA | MIMIR (leaked split) | 0.729 | 0.697 | 0.720 | 0.715 | 0.638 |
| BRCA | MIMIR (corrected) | 0.911 | 0.781 | 0.798 | 0.830 | 0.682 |
| BRCA | MOCHI-noTok (seed 0) | 0.914 | 0.793 | 0.797 | 0.835 | 0.667 |
| LUAD | MIMIR (leaked split) | 0.740 | 0.710 | 0.707 | 0.719 |  |
| LUAD | MIMIR (corrected) | 0.924 | 0.829 | 0.791 | 0.848 | 0.696 |
| LUAD | MOCHI-noTok (seed 0) | 0.913 | 0.834 | 0.787 | 0.845 | 0.686 |
| KIRC | MIMIR (corrected) | 0.950 | 0.808 | 0.845 | 0.868 | 0.727 |
| KIRC | MOCHI-noTok (seed 0) | 0.930 | 0.822 | 0.846 | 0.866 | 0.718 |


Table S6 quantifies the split leak in the original MIMIR wrapper. With 64 % of BRCA test patients inside MIMIR's training set, its block error appeared to be 0.715 (vs 0.830 corrected) and its 30 % MCAR error 0.638 (vs 0.682), an artefact of 0.04–0.12 z-RMSE that is larger than every genuine difference between methods in this study. The corrected MIMIR is a strong, fair baseline, and all comparisons above use it. We note this because the sorting behaviour of the official data loader makes the error easy to reproduce in any benchmark that uses positional splits.

## Supplementary tables

**Table S1. Block translation on the raw scale.**

| Cohort | Missing block | Method | z-RMSE | RMSE (raw) | MAE (raw) | R² | n cells |
|---|---|---|---|---|---|---|---|
| BRCA | Methylation | MIMIR | 0.798 | 0.218 | 0.173 | 0.498 | 426999.000 |
| BRCA | Protein (RPPA) | MIMIR | 0.911 | 0.434 | 0.304 | 0.340 | 43646.000 |
| BRCA | RNA | MIMIR | 0.781 | 1.332 | 0.989 | 0.730 | 192000.000 |
| BRCA | Methylation | MOCHI w/o NMF residual | 0.807 | 0.220 | 0.176 | 0.486 | 426999.000 |
| BRCA | Protein (RPPA) | MOCHI w/o NMF residual | 0.903 | 0.431 | 0.301 | 0.349 | 43646.000 |
| BRCA | RNA | MOCHI w/o NMF residual | 0.797 | 1.357 | 1.007 | 0.719 | 192000.000 |
| BRCA | Methylation | OmiTrans | 0.819 | 0.224 | 0.174 | 0.469 | 426999.000 |
| BRCA | Protein (RPPA) | OmiTrans | 0.913 | 0.436 | 0.299 | 0.334 | 43646.000 |
| BRCA | RNA | OmiTrans | 0.876 | 1.496 | 1.095 | 0.659 | 192000.000 |
| BRCA | Methylation | OmicsNMF | 0.846 | 0.231 | 0.189 | 0.434 | 426999.000 |
| BRCA | Protein (RPPA) | OmicsNMF | 0.981 | 0.465 | 0.326 | 0.243 | 43646.000 |
| BRCA | RNA | OmicsNMF | 0.892 | 1.522 | 1.136 | 0.647 | 192000.000 |
| BRCA | Methylation | PIMMS-DAE | 0.924 | 0.252 | 0.216 | 0.327 | 426999.000 |
| BRCA | Protein (RPPA) | PIMMS-DAE | 0.921 | 0.445 | 0.305 | 0.306 | 43646.000 |
| BRCA | RNA | PIMMS-DAE | 0.890 | 1.528 | 1.153 | 0.644 | 192000.000 |
| BRCA | Methylation | Ridge 2→1 | 0.797 | 0.217 | 0.174 | 0.498 | 426999.000 |
| BRCA | Protein (RPPA) | Ridge 2→1 | 0.886 | 0.420 | 0.292 | 0.383 | 43646.000 |
| BRCA | RNA | Ridge 2→1 | 0.772 | 1.319 | 0.975 | 0.735 | 192000.000 |
| BRCA | Methylation | TOBMI | 0.864 | 0.236 | 0.192 | 0.411 | 426999.000 |
| BRCA | Protein (RPPA) | TOBMI | 0.952 | 0.461 | 0.319 | 0.256 | 43646.000 |
| BRCA | RNA | TOBMI | 0.909 | 1.561 | 1.175 | 0.629 | 192000.000 |
| BRCA | Methylation | Mean | 0.986 | 0.269 | 0.235 | 0.234 | 426999.000 |
| BRCA | Protein (RPPA) | Mean | 0.964 | 0.480 | 0.327 | 0.195 | 43646.000 |
| BRCA | RNA | Mean | 1.007 | 1.741 | 1.341 | 0.538 | 192000.000 |
| BRCA | Methylation | MOCHI (full) | 0.807 | 0.220 | 0.174 | 0.486 | 426999.000 |
| BRCA | Protein (RPPA) | MOCHI (full) | 0.907 | 0.433 | 0.302 | 0.343 | 43646.000 |
| BRCA | RNA | MOCHI (full) | 0.798 | 1.358 | 1.007 | 0.719 | 192000.000 |
| LUAD | Methylation | MIMIR | 0.791 | 0.192 | 0.151 | 0.568 | 223211.000 |
| LUAD | Protein (RPPA) | MIMIR | 0.924 | 0.439 | 0.292 | 0.510 | 22285.000 |
| LUAD | RNA | MIMIR | 0.829 | 1.354 | 1.013 | 0.734 | 98000.000 |
| LUAD | Methylation | MOCHI w/o NMF residual | 0.785 | 0.191 | 0.151 | 0.575 | 223211.000 |
| LUAD | Protein (RPPA) | MOCHI w/o NMF residual | 0.912 | 0.434 | 0.288 | 0.521 | 22285.000 |
| LUAD | RNA | MOCHI w/o NMF residual | 0.837 | 1.367 | 1.023 | 0.729 | 98000.000 |
| LUAD | Methylation | PIMMS-DAE | 0.918 | 0.223 | 0.189 | 0.418 | 223211.000 |
| LUAD | Protein (RPPA) | PIMMS-DAE | 0.998 | 0.476 | 0.316 | 0.424 | 22285.000 |
| LUAD | RNA | PIMMS-DAE | 0.937 | 1.539 | 1.164 | 0.656 | 98000.000 |
| LUAD | Methylation | Ridge 2→1 | 0.774 | 0.188 | 0.148 | 0.586 | 223211.000 |
| LUAD | Protein (RPPA) | Ridge 2→1 | 0.911 | 0.433 | 0.286 | 0.524 | 22285.000 |
| LUAD | RNA | Ridge 2→1 | 0.822 | 1.347 | 1.008 | 0.737 | 98000.000 |
| LUAD | Methylation | TOBMI | 0.866 | 0.210 | 0.172 | 0.481 | 223211.000 |
| LUAD | Protein (RPPA) | TOBMI | 0.982 | 0.471 | 0.311 | 0.436 | 22285.000 |
| LUAD | RNA | TOBMI | 0.969 | 1.599 | 1.214 | 0.629 | 98000.000 |
| LUAD | Methylation | Mean | 0.982 | 0.238 | 0.205 | 0.336 | 223211.000 |
| LUAD | Protein (RPPA) | Mean | 1.008 | 0.493 | 0.325 | 0.382 | 22285.000 |
| LUAD | RNA | Mean | 1.046 | 1.730 | 1.342 | 0.566 | 98000.000 |
| LUAD | Methylation | MOCHI (full) | 0.793 | 0.192 | 0.151 | 0.566 | 223211.000 |
| LUAD | Protein (RPPA) | MOCHI (full) | 0.914 | 0.435 | 0.289 | 0.519 | 22285.000 |
| LUAD | RNA | MOCHI (full) | 0.832 | 1.359 | 1.016 | 0.732 | 98000.000 |
| KIRC | Methylation | MIMIR | 0.845 | 0.195 | 0.154 | 0.543 | 198965.000 |
| KIRC | Protein (RPPA) | MIMIR | 0.950 | 0.428 | 0.282 | 0.648 | 16283.000 |
| KIRC | RNA | MIMIR | 0.808 | 1.251 | 0.935 | 0.748 | 90000.000 |
| KIRC | Methylation | MOCHI w/o NMF residual | 0.841 | 0.194 | 0.153 | 0.547 | 198965.000 |
| KIRC | Protein (RPPA) | MOCHI w/o NMF residual | 0.941 | 0.424 | 0.280 | 0.655 | 16283.000 |
| KIRC | RNA | MOCHI w/o NMF residual | 0.822 | 1.272 | 0.951 | 0.740 | 90000.000 |
| KIRC | Methylation | PIMMS-DAE | 0.965 | 0.222 | 0.188 | 0.405 | 198965.000 |
| KIRC | Protein (RPPA) | PIMMS-DAE | 0.981 | 0.449 | 0.295 | 0.613 | 16283.000 |
| KIRC | RNA | PIMMS-DAE | 0.916 | 1.414 | 1.070 | 0.678 | 90000.000 |
| KIRC | Methylation | Ridge 2→1 | 0.837 | 0.193 | 0.152 | 0.551 | 198965.000 |
| KIRC | Protein (RPPA) | Ridge 2→1 | 0.929 | 0.416 | 0.272 | 0.667 | 16283.000 |
| KIRC | RNA | Ridge 2→1 | 0.803 | 1.242 | 0.929 | 0.752 | 90000.000 |
| KIRC | Methylation | TOBMI | 0.933 | 0.215 | 0.174 | 0.442 | 198965.000 |
| KIRC | Protein (RPPA) | TOBMI | 0.971 | 0.446 | 0.291 | 0.617 | 16283.000 |
| KIRC | RNA | TOBMI | 0.951 | 1.478 | 1.115 | 0.648 | 90000.000 |
| KIRC | Methylation | Mean | 1.016 | 0.234 | 0.202 | 0.342 | 198965.000 |
| KIRC | Protein (RPPA) | Mean | 1.022 | 0.478 | 0.310 | 0.561 | 16283.000 |
| KIRC | RNA | Mean | 1.023 | 1.587 | 1.211 | 0.595 | 90000.000 |
| KIRC | Methylation | MOCHI (full) | 0.858 | 0.198 | 0.155 | 0.529 | 198965.000 |
| KIRC | Protein (RPPA) | MOCHI (full) | 0.946 | 0.428 | 0.283 | 0.648 | 16283.000 |
| KIRC | RNA | MOCHI (full) | 0.831 | 1.286 | 0.965 | 0.734 | 90000.000 |


**Table S3. NMF-channel ablation, cell-wise 30% error (z-RMSE, test).**

| Cohort | Mechanism | ctl_base | w0 | nmf0 | lw0_nmf0 | none | resid | resid_nmf0 |
|---|---|---|---|---|---|---|---|---|
| BRCA | MCAR | 0.673 ± 0.003 | 0.673 ± 0.003 | 0.672 ± 0.003 | 0.672 ± 0.003 | 0.672 ± 0.003 | 0.675 ± 0.003 | 0.673 ± 0.004 |
| BRCA | MNAR | 0.688 ± 0.003 | 0.688 ± 0.003 | 0.687 ± 0.003 | 0.687 ± 0.003 | 0.689 ± 0.003 | 0.672 ± 0.003 | 0.671 ± 0.003 |
| KIRC | MCAR | 0.718 ± 0.005 | 0.718 ± 0.005 | 0.716 ± 0.005 | 0.716 ± 0.005 | 0.719 ± 0.006 | 0.717 ± 0.005 | 0.716 ± 0.005 |
| KIRC | MNAR | 0.719 ± 0.005 | 0.719 ± 0.005 | 0.719 ± 0.005 | 0.719 ± 0.005 | 0.720 ± 0.006 | 0.702 ± 0.005 | 0.702 ± 0.006 |
| LUAD | MCAR | 0.696 ± 0.006 | 0.696 ± 0.006 | 0.694 ± 0.006 | 0.694 ± 0.006 | 0.694 ± 0.006 | 0.694 ± 0.006 | 0.693 ± 0.006 |
| LUAD | MNAR | 0.705 ± 0.003 | 0.705 ± 0.003 | 0.704 ± 0.003 | 0.704 ± 0.003 | 0.704 ± 0.003 | 0.684 ± 0.003 | 0.684 ± 0.003 |


**Table S5. Extended biology-preservation metrics.**

| Cohort | Imputed block | Method | pathway_r | pathway_sd_ratio | pathway_r_min | patient_sim_r | knn_overlap | de_t_r | de_top100_overlap | rna_prot_r_true | rna_prot_r_imp | rna_prot_recovery | rna_prot_profile_r | me_r_true | me_r_imp | me_profile_r | me_sign_agree | me_neg_recovery |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRCA | methyl | Mean |  |  |  |  | 0.087 |  |  |  |  |  |  | -0.112 | 0.000 |  | 0.000 | 0.000 |
| BRCA | methyl | Ridge 2→1 |  |  |  | 0.845 | 0.546 |  |  |  |  |  |  | -0.112 | -0.092 | 0.949 | 0.906 | 0.967 |
| BRCA | methyl | MIMIR |  |  |  | 0.798 | 0.495 |  |  |  |  |  |  | -0.112 | -0.075 | 0.931 | 0.908 | 0.879 |
| BRCA | methyl | MOCHI w/o NMF prior |  |  |  | 0.806 ± 0.009 | 0.507 ± 0.008 |  |  |  |  |  |  | -0.112 | -0.070 ± 0.008 | 0.904 ± 0.014 | 0.886 ± 0.006 | 0.823 ± 0.008 |
| BRCA | methyl | MOCHI w/o content tokens |  |  |  | 0.798 ± 0.011 | 0.496 ± 0.004 |  |  |  |  |  |  | -0.112 | -0.073 ± 0.003 | 0.913 ± 0.017 | 0.888 ± 0.017 | 0.846 ± 0.019 |
| BRCA | methyl | MOCHI w/o NMF residual |  |  |  | 0.793 ± 0.028 | 0.500 ± 0.018 |  |  |  |  |  |  | -0.112 | -0.072 ± 0.009 | 0.897 ± 0.042 | 0.884 ± 0.024 | 0.828 ± 0.029 |
| BRCA | methyl | MOCHI (full) |  |  |  | 0.805 ± 0.010 | 0.507 ± 0.013 |  |  |  |  |  |  | -0.112 | -0.060 ± 0.004 | 0.914 ± 0.012 | 0.888 ± 0.014 | 0.815 ± 0.026 |
| BRCA | protein | Mean |  |  |  |  | 0.119 |  |  | 0.451 | 0.000 | 0.000 |  |  |  |  |  |  |
| BRCA | protein | Ridge 2→1 |  |  |  | 0.328 | 0.287 |  |  | 0.451 | 0.502 | 1.115 | 0.920 |  |  |  |  |  |
| BRCA | protein | MIMIR |  |  |  | 0.319 | 0.260 |  |  | 0.451 | 0.485 | 1.075 | 0.920 |  |  |  |  |  |
| BRCA | protein | MOCHI w/o NMF prior |  |  |  | 0.307 ± 0.015 | 0.262 ± 0.011 |  |  | 0.451 | 0.464 ± 0.008 | 1.028 ± 0.017 | 0.889 ± 0.025 |  |  |  |  |  |
| BRCA | protein | MOCHI w/o content tokens |  |  |  | 0.295 ± 0.008 | 0.261 ± 0.005 |  |  | 0.451 | 0.468 ± 0.003 | 1.039 ± 0.007 | 0.903 ± 0.011 |  |  |  |  |  |
| BRCA | protein | MOCHI w/o NMF residual |  |  |  | 0.307 ± 0.009 | 0.263 ± 0.018 |  |  | 0.451 | 0.473 ± 0.009 | 1.049 ± 0.019 | 0.895 ± 0.003 |  |  |  |  |  |
| BRCA | protein | MOCHI (full) |  |  |  | 0.306 ± 0.009 | 0.260 ± 0.010 |  |  | 0.451 | 0.483 ± 0.005 | 1.072 ± 0.010 | 0.893 ± 0.011 |  |  |  |  |  |
| BRCA | rna | Mean | 0.000 | 0.000 | 0.000 |  | 0.128 |  | 0.060 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | Ridge 2→1 | 0.717 | 0.756 | 0.375 | 0.859 | 0.602 | 0.904 | 0.390 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | MIMIR | 0.710 | 0.801 | 0.417 | 0.842 | 0.601 | 0.894 | 0.280 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | MOCHI w/o NMF prior | 0.683 ± 0.007 | 0.926 ± 0.019 | 0.352 ± 0.012 | 0.831 ± 0.002 | 0.583 ± 0.008 | 0.881 ± 0.005 | 0.243 ± 0.040 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | MOCHI w/o content tokens | 0.691 ± 0.006 | 0.819 ± 0.031 | 0.329 ± 0.004 | 0.831 ± 0.006 | 0.589 ± 0.015 | 0.880 ± 0.006 | 0.250 ± 0.017 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | MOCHI w/o NMF residual | 0.687 ± 0.009 | 0.788 ± 0.059 | 0.345 ± 0.010 | 0.827 ± 0.014 | 0.583 ± 0.016 | 0.881 ± 0.010 | 0.263 ± 0.040 |  |  |  |  |  |  |  |  |  |
| BRCA | rna | MOCHI (full) | 0.676 ± 0.025 | 0.890 ± 0.038 | 0.337 ± 0.022 | 0.831 ± 0.005 | 0.583 ± 0.016 | 0.885 ± 0.006 | 0.273 ± 0.040 |  |  |  |  |  |  |  |  |  |
| KIRC | methyl | Mean |  |  |  |  | 0.242 |  |  |  |  |  |  | -0.131 | 0.000 |  | 0.000 | 0.000 |
| KIRC | methyl | Ridge 2→1 |  |  |  | 0.764 | 0.649 |  |  |  |  |  |  | -0.131 | -0.138 | 0.803 | 0.830 | 0.971 |
| KIRC | methyl | MIMIR |  |  |  | 0.690 | 0.611 |  |  |  |  |  |  | -0.131 | -0.130 | 0.756 | 0.818 | 0.892 |
| KIRC | methyl | MOCHI w/o NMF prior |  |  |  | 0.712 ± 0.023 | 0.632 ± 0.020 |  |  |  |  |  |  | -0.131 | -0.120 ± 0.006 | 0.700 ± 0.006 | 0.782 ± 0.009 | 0.793 ± 0.017 |
| KIRC | methyl | MOCHI w/o content tokens |  |  |  | 0.706 ± 0.049 | 0.637 ± 0.018 |  |  |  |  |  |  | -0.131 | -0.126 ± 0.010 | 0.725 ± 0.025 | 0.807 ± 0.014 | 0.875 ± 0.030 |
| KIRC | methyl | MOCHI w/o NMF residual |  |  |  | 0.726 ± 0.024 | 0.639 ± 0.015 |  |  |  |  |  |  | -0.131 | -0.131 ± 0.006 | 0.738 ± 0.016 | 0.812 ± 0.008 | 0.892 ± 0.018 |
| KIRC | methyl | MOCHI (full) |  |  |  | 0.722 ± 0.044 | 0.640 ± 0.023 |  |  |  |  |  |  | -0.131 | -0.128 ± 0.001 | 0.724 ± 0.034 | 0.809 ± 0.019 | 0.870 ± 0.026 |
| KIRC | protein | Mean |  |  |  |  | 0.216 |  |  | 0.382 | 0.000 | 0.000 |  |  |  |  |  |  |
| KIRC | protein | Ridge 2→1 |  |  |  | 0.447 | 0.464 |  |  | 0.382 | 0.382 | 0.999 | 0.814 |  |  |  |  |  |
| KIRC | protein | MIMIR |  |  |  | 0.447 | 0.482 |  |  | 0.382 | 0.353 | 0.924 | 0.737 |  |  |  |  |  |
| KIRC | protein | MOCHI w/o NMF prior |  |  |  | 0.424 ± 0.022 | 0.468 ± 0.016 |  |  | 0.382 | 0.333 ± 0.026 | 0.871 ± 0.068 | 0.670 ± 0.029 |  |  |  |  |  |
| KIRC | protein | MOCHI w/o content tokens |  |  |  | 0.413 ± 0.010 | 0.456 ± 0.008 |  |  | 0.382 | 0.371 ± 0.012 | 0.971 ± 0.031 | 0.736 ± 0.085 |  |  |  |  |  |
| KIRC | protein | MOCHI w/o NMF residual |  |  |  | 0.428 ± 0.016 | 0.461 ± 0.010 |  |  | 0.382 | 0.370 ± 0.008 | 0.968 ± 0.021 | 0.745 ± 0.074 |  |  |  |  |  |
| KIRC | protein | MOCHI (full) |  |  |  | 0.421 ± 0.012 | 0.469 ± 0.016 |  |  | 0.382 | 0.369 ± 0.008 | 0.965 ± 0.021 | 0.723 ± 0.054 |  |  |  |  |  |
| KIRC | rna | Mean | 0.000 | 0.000 | 0.000 |  | 0.236 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | Ridge 2→1 | 0.662 | 0.636 | 0.467 | 0.756 | 0.620 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | MIMIR | 0.663 | 0.714 | 0.492 | 0.783 | 0.633 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | MOCHI w/o NMF prior | 0.636 ± 0.021 | 0.758 ± 0.043 | 0.441 ± 0.006 | 0.744 ± 0.013 | 0.610 ± 0.003 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | MOCHI w/o content tokens | 0.646 ± 0.011 | 0.700 ± 0.074 | 0.452 ± 0.008 | 0.751 ± 0.019 | 0.608 ± 0.023 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | MOCHI w/o NMF residual | 0.645 ± 0.022 | 0.720 ± 0.023 | 0.435 ± 0.035 | 0.763 ± 0.008 | 0.623 ± 0.003 |  |  |  |  |  |  |  |  |  |  |  |
| KIRC | rna | MOCHI (full) | 0.626 ± 0.004 | 0.806 ± 0.050 | 0.384 ± 0.030 | 0.751 ± 0.021 | 0.614 ± 0.025 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | methyl | Mean |  |  |  |  | 0.198 |  |  |  |  |  |  | -0.104 | 0.000 |  | 0.000 | 0.000 |
| LUAD | methyl | Ridge 2→1 |  |  |  | 0.717 | 0.635 |  |  |  |  |  |  | -0.104 | -0.095 | 0.865 | 0.863 | 0.864 |
| LUAD | methyl | MIMIR |  |  |  | 0.665 | 0.557 |  |  |  |  |  |  | -0.104 | -0.090 | 0.832 | 0.865 | 0.796 |
| LUAD | methyl | MOCHI w/o NMF prior |  |  |  | 0.669 ± 0.024 | 0.579 ± 0.017 |  |  |  |  |  |  | -0.104 | -0.085 ± 0.002 | 0.792 ± 0.010 | 0.833 ± 0.001 | 0.732 ± 0.009 |
| LUAD | methyl | MOCHI w/o content tokens |  |  |  | 0.684 ± 0.013 | 0.601 ± 0.013 |  |  |  |  |  |  | -0.104 | -0.087 ± 0.004 | 0.814 ± 0.003 | 0.859 ± 0.008 | 0.789 ± 0.008 |
| LUAD | methyl | MOCHI w/o NMF residual |  |  |  | 0.676 ± 0.023 | 0.595 ± 0.032 |  |  |  |  |  |  | -0.104 | -0.091 ± 0.002 | 0.811 ± 0.010 | 0.851 ± 0.008 | 0.796 ± 0.006 |
| LUAD | methyl | MOCHI (full) |  |  |  | 0.712 ± 0.008 | 0.625 ± 0.007 |  |  |  |  |  |  | -0.104 | -0.082 ± 0.005 | 0.824 ± 0.006 | 0.854 ± 0.013 | 0.798 ± 0.009 |
| LUAD | protein | Mean |  |  |  |  | 0.214 |  |  | 0.448 | 0.000 | 0.000 |  |  |  |  |  |  |
| LUAD | protein | Ridge 2→1 |  |  |  | 0.459 | 0.435 |  |  | 0.448 | 0.493 | 1.099 | 0.795 |  |  |  |  |  |
| LUAD | protein | MIMIR |  |  |  | 0.461 | 0.455 |  |  | 0.448 | 0.474 | 1.057 | 0.780 |  |  |  |  |  |
| LUAD | protein | MOCHI w/o NMF prior |  |  |  | 0.452 ± 0.006 | 0.444 ± 0.013 |  |  | 0.448 | 0.450 ± 0.008 | 1.005 ± 0.017 | 0.770 ± 0.015 |  |  |  |  |  |
| LUAD | protein | MOCHI w/o content tokens |  |  |  | 0.469 ± 0.006 | 0.446 ± 0.012 |  |  | 0.448 | 0.460 ± 0.004 | 1.026 ± 0.009 | 0.795 ± 0.012 |  |  |  |  |  |
| LUAD | protein | MOCHI w/o NMF residual |  |  |  | 0.468 ± 0.001 | 0.443 ± 0.004 |  |  | 0.448 | 0.458 ± 0.009 | 1.023 ± 0.019 | 0.789 ± 0.017 |  |  |  |  |  |
| LUAD | protein | MOCHI (full) |  |  |  | 0.467 ± 0.011 | 0.444 ± 0.008 |  |  | 0.448 | 0.483 ± 0.015 | 1.077 ± 0.033 | 0.790 ± 0.013 |  |  |  |  |  |
| LUAD | rna | Mean | 0.000 | 0.000 | 0.000 |  | 0.200 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | Ridge 2→1 | 0.725 | 0.605 | 0.424 | 0.828 | 0.678 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | MIMIR | 0.728 | 0.704 | 0.462 | 0.841 | 0.682 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | MOCHI w/o NMF prior | 0.737 ± 0.002 | 0.798 ± 0.011 | 0.428 ± 0.035 | 0.827 ± 0.003 | 0.690 ± 0.006 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | MOCHI w/o content tokens | 0.732 ± 0.006 | 0.714 ± 0.021 | 0.474 ± 0.015 | 0.836 ± 0.003 | 0.685 ± 0.002 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | MOCHI w/o NMF residual | 0.731 ± 0.007 | 0.699 ± 0.019 | 0.461 ± 0.027 | 0.833 ± 0.013 | 0.690 ± 0.009 |  |  |  |  |  |  |  |  |  |  |  |
| LUAD | rna | MOCHI (full) | 0.723 ± 0.011 | 0.782 ± 0.019 | 0.467 ± 0.018 | 0.841 ± 0.005 | 0.687 ± 0.003 |  |  |  |  |  |  |  |  |  |  |  |

