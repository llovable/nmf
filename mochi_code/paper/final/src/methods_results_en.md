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

{{Data_cohorts}}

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

{{T1_block_zRMSE}}

![Figure 1. Block-missing translation error per cohort and target layer (test z-RMSE; error bars = SD over training seeds). Dashed line: mean imputation.](figures/fig_block_bars.png)

Table 1 and Figure 1 report block-missing translation error for 15 methods on three cohorts. Three observations hold in every cohort.

First, the two shared-coordinate deep models are close: averaged over the three targets, MOCHI reaches 0.837 ± 0.005 (BRCA), 0.846 ± 0.004 (LUAD) and 0.878 ± 0.012 (KIRC) versus 0.830, 0.848 and 0.868 for the corrected MIMIR, a difference of +0.007, −0.002 and +0.010. The two models trade targets: MOCHI is better on the protein block in all three cohorts (0.907 vs 0.911, 0.914 vs 0.924, 0.946 vs 0.950) and MIMIR on the RNA block (0.781 vs 0.798, 0.829 vs 0.832, 0.808 vs 0.831), with methylation within 0.013 (MIMIR lower by 0.009, 0.002 and 0.013). The NMF residual does not help block translation: without it the averages are 0.836 ± 0.012, 0.844 ± 0.006 and 0.868 ± 0.006, i.e. 0.001–0.002 lower in BRCA and LUAD and 0.010 lower in KIRC, inside the KIRC seed SD of 0.012.

Second, at 200–440 training patients a linear ridge matches or beats both deep multi-omics models, and that is a finding about this sample size. Ridge 2→1 has the lowest average block error in every cohort (0.818, 0.836, 0.856). The gap to MOCHI is 0.019 (BRCA), 0.010 (LUAD) and 0.022 (KIRC), against seed SDs of 0.005, 0.004 and 0.012; the gap to MIMIR is 0.012 in every cohort. Ridge 1→1 from RNA alone is the best protein-block translator (0.870, 0.895, 0.921). Whole-omics translation with a few hundred patients and 487–5,000 targets is a problem a shrinkage estimator already solves. The learning curve (Section 3.5) is still falling at the full cohort, so depth has not yet been given the sample size at which it would pull ahead. The deep models earn their parameters on cell-wise imputation (Section 3.2), where a translator such as Ridge cannot use the target layer's own observed cells and trails by 0.16–0.17.

Third, the remaining deep baselines are clearly worse: OmiTrans 0.869 and OmicsNMF 0.907 (BRCA), PIMMS-DAE 0.912–0.954, TOBMI 0.908–0.952, and softImpute-concat fails on protein blocks (1.86–2.08, worse than mean imputation) because a whole missing block leaves no anchor for the low-rank fit. The protein block is hard for every method (best 0.87–0.92): 487 RPPA antibodies predicted from RNA and methylation retain only 10–20 % of their variance, in line with the known weak transcript–protein coupling. Raw-scale RMSE, MAE and R² (Table S1) rank methods identically.

### 3.2 Cell-wise imputation: MOCHI is the most accurate method at 30–50 % MCAR and matches or beats MIMIR under MNAR from 30 %

{{T2_cell30_zRMSE}}

{{T3_cell_rate_curve}}

![Figure 2. Cell-wise imputation error versus missing rate under MCAR (top) and MNAR (bottom); average over the three layers.](figures/fig_cell_rate_curves.png)

Table 2 gives the error at 30 % cell-wise missingness for every layer, Table 3 and Figure 2 the full rate curves (average over layers).

Under MCAR, MOCHI is the most accurate method in all three cohorts at 30 % and 50 % missingness: at 30 % it reaches 0.665 ± 0.002 (BRCA), 0.684 ± 0.005 (LUAD) and 0.710 ± 0.005 (KIRC) against 0.680, 0.698 and 0.721 for MIMIR. Against MIMIR the margin grows to 0.020–0.024 at 50–70 % (e.g. BRCA 70 %: 0.804 vs 0.825) and remains 0.010–0.014 at 90 %; at 10 % the two are tied (±0.006). At 30 % the within-layer methods are far behind (softImpute-concat 0.744–0.784, KNN 0.84–0.92), as are the concatenated denoising autoencoder (PIMMS-DAE 0.82–0.85) and all translation-only methods (≥ 0.80), which cannot use the layer's own observed cells. At 70–90 % MCAR, however, softImpute-concat, whose low-rank fit is anchored on the fully observed training rows, degrades least and is lower than both deep models (0.751–0.816 versus 0.804–0.957 for MOCHI and 0.825–0.967 for MIMIR).

Under MNAR, where low values are preferentially missing, MOCHI is below MIMIR at 30 % in BRCA (0.674 ± 0.003 vs 0.686) and LUAD (0.688 ± 0.003 vs 0.696) and tied in KIRC (0.707 ± 0.007 vs 0.706); from 50 % to 90 % it is lower in all three cohorts, by 0.005–0.016. At 10 % MIMIR is lower by 0.006 (BRCA), 0.009 (LUAD) and 0.017 (KIRC). Without the NMF residual the 30 % comparison is a tie in BRCA (0.685) and a deficit of 0.004 and 0.009 in LUAD and KIRC (Section 3.4). Under MNAR the within-layer baselines degrade sharply at high rates (softImpute-concat 0.95–1.43 at 70–90 %, KNN 1.3–2.0), whereas the cross-omics models stay below 0.81 even with 90 % of cells removed, because the other layers still constrain the patient's position.

The per-layer breakdown (Table 2) shows that under MCAR MOCHI's advantage over MIMIR is largest for the protein layer (BRCA 30 %: 0.629 vs 0.652) and smallest for methylation (0.000–0.013). Under MNAR the order reverses: the gain over MIMIR is in methylation (BRCA 0.747 vs 0.770, LUAD 0.714 vs 0.742) and protein is within 0.008.

### 3.3 Where the cell-wise gain comes from: the cell-path ladder and fusion contribution

{{T6_cell_ladder}}

![Figure 3. Paired cell-path ladder (c0 mean fusion → c1 + attention → c2 + content tokens) across missing rates.](figures/fig_cell_ladder.png)

{{T5_fusion_contribution}}

To attribute the cell-wise gain, we trained a paired ladder with a shared phase-1 autoencoder per seed (Table 4, Figure 3). The ladder was trained without the NMF residual, which is the last step of the model and is analysed in Section 3.4. Routing the cell path through the Transformer instead of the plain mean (c1 − c0) lowers error in 40 of 45 paired comparisons and in 3/3 seeds at every rate ≥ 30 % in every cohort; the effect grows with the missing rate, from −0.003 to −0.004 at 30 % to −0.011 to −0.016 at 70–90 %, with per-seed SDs of 0.001–0.005. At 10 % missingness, where the layer's own cells carry almost all the information, the difference is null. Replacing scalar coefficient tokens by content tokens (c2 − c1) has no measurable effect (17/45 comparisons favour c2; |Δ| ≤ 0.005), so the attention path, not the token content, is what the cell regime uses.

Table S2 isolates the contribution of cross-omics fusion by evaluating the same trained model with its own-layer path only (the layer's encoder and decoder plus the residual from its own coefficients, "AE-only"). Fusion contributes −0.003 to −0.009 under MCAR and −0.006 to −0.020 under MNAR, where it is largest at 50–90 % (−0.008 to −0.020); the remainder of the gap to the baselines comes from the own-layer path. Thus MOCHI's cell-wise accuracy is the sum of a strong within-layer denoiser and a modest, mechanism-dependent cross-omics correction that is largest precisely where within-layer methods fail (high-rate MNAR).

### 3.4 The NMF channel is neutral on blocks and under MCAR, lowers MNAR error, and adds a component-level readout

{{T7_nmf_ablation_block}}

{{T8_nmf_ablation_biology}}

{{T14_val_residual}}

The seven-arm ablation (Table 5; block path, three seeds) removes the NMF channels one at a time: the coefficient-head loss (w0), the output-space NMF regulariser (nmf0), both (lw0_nmf0), both plus the component tokens (none), or adds the low-rank residual (resid, resid_nmf0). On block translation all seven arms agree to within 0.003 in every cohort (BRCA 0.847–0.850, LUAD 0.857–0.861, KIRC 0.886–0.890), i.e. within one seed SD. The NMF prior therefore has no cost in block accuracy, and no benefit either. In the cell-trained model the variant without any NMF channel (MOCHI w/o NMF prior) is 0.011–0.014 above the full model on the block average, but that arm also lacks the cell-path loss, so the difference cannot be attributed to the NMF channel.

The arms differ in the cell regime (Table S3). Under MNAR at 30 % the two residual arms are better than every aux-only arm by 0.016–0.021 in all cohorts (BRCA 0.672 vs 0.688, LUAD 0.684 vs 0.705, KIRC 0.702 vs 0.719), although these arms were trained without any cell-wise loss; under MCAR all arms are within 0.003.

The full model adds the same residual to the cell-trained model, and "MOCHI w/o NMF residual" in Tables 1–3 is its ablation. The two show the same split. MCAR error is unchanged by the residual (within 0.002 at 30 % and within −0.003 to +0.006 over all rates and cohorts, the largest increase being BRCA at 90 %), while the 30 % MNAR average falls by 0.011 (BRCA), 0.012 (LUAD) and 0.008 (KIRC), which is below MIMIR in two cohorts (0.674 ± 0.003 vs 0.686, 0.688 ± 0.003 vs 0.696) and a tie in KIRC (0.707 ± 0.007 vs 0.706); at 50–90 % MNAR the reduction is 0.008–0.020 and at 10 % the residual costs 0.001–0.004. The reduction is confined to the high-dimensional layers: methylation −0.018 / −0.024 / −0.016, RNA −0.015 / −0.011 / −0.018 (BRCA / LUAD / KIRC), protein (487 features) −0.002 / −0.002 / +0.006. The learned gates agree with this: γ_t converges to 0.22–0.29 for protein, 0.47–0.64 for RNA and 0.57–0.64 for methylation from a common initial value of 0.3. On blocks the residual is neutral in BRCA and LUAD (+0.001, +0.002) and costs 0.010 in KIRC, inside the seed SD (Section 3.1).

Table S2 locates the gain. Evaluated on its own-layer path alone, the model with the residual is lower than the model without it by 0.014–0.015 at 30 % MNAR and by 0.012–0.022 at 50–90 %, and is unchanged under MCAR (−0.003 to +0.002) and at 10 % MNAR. Most of the MNAR gain therefore comes from the coefficients of the layer's own observed cells, i.e. from a within-layer low-rank prior, and not from the cross-omics prediction Ŵ_t; fusion adds a further 0.007–0.010 at 30 % MNAR on top of it.

The validation split shows the same split by mechanism and by layer (Table S7), so the decision to include the residual does not rest on the test split. At 30 % MNAR the residual lowers the average by 0.011 / 0.012 / 0.010, methylation by 0.022 / 0.022 / 0.015 and RNA by 0.013 / 0.011 / 0.014, with protein within 0.004; under MCAR the 30 % average moves by −0.001 / −0.001 / +0.002 and the other rates behave the same. Under MNAR the observed cells are a biased sample of the profile, so a low-rank non-negative structure supplies information the data no longer contain; under MCAR the observed cells are already a fair sample and the prior has nothing to add. Protein is low-dimensional to begin with, and the residual does not move it in either regime.

Table S4 shows what the NMF channel adds beyond accuracy. With the residual, the amplitude of imputed Hallmark pathway scores is preserved (pathway SD ratio 0.999 ± 0.018 in BRCA versus 0.963 for the anchor and 0.926 without any NMF channel), i.e. the component-level reconstruction counteracts the shrinkage toward the mean that regression-type imputers produce, while pathway ordering (Spearman 0.67–0.69) and ER differential-expression recall (0.97–0.98) are unchanged. The coefficient head additionally returns, for every imputed block, 20 non-negative programme weights. Their per-component correlation with the true coefficients on training batches at the selected epoch is 0.67–0.73 in the full model and 0.73–0.83 without the residual, where the head is trained by the auxiliary loss alone.

### 3.5 Training-set size is the dominant bottleneck

{{T9_nsweep}}

![Figure 4. Learning curve of block translation error versus number of training patients.](figures/fig_nsweep.png)

Retraining the block-path model on 100, 200 and 300 patients (Table 6, Figure 4) shows no plateau: in BRCA the average block error falls from 0.881 (n = 100) to 0.855 (200), 0.840 (300) and 0.830 (441), roughly −0.025 per doubling, and LUAD and KIRC follow the same curve (0.895 → 0.845 and 0.895 → 0.862 at their full sizes of 223 and 203). Seed SDs are 0.001–0.006, far smaller than the step between sample sizes. The RNA and methylation blocks gain most (BRCA RNA 0.857 → 0.788), the protein block least (0.921 → 0.905), consistent with the protein block being limited by the weak transcript–protein relationship rather than by sample size. The curve is the evidence for the finding in Section 3.1. At every cohort in this study the block error is still falling at the largest available training set, by about 0.025 per doubling, so a linear ridge matching both deep models is a statement about sample size. The models that stand to gain from a larger multi-omics cohort are the deep ones.

### 3.6 Biological structure of imputed blocks

{{T10_biology_amplitude}}

Table 7 (and Table S5 for all blocks) asks whether the imputed RNA block preserves biology that an analyst would compute from it. All cross-omics methods recover pathway ordering to a similar degree (Spearman r between true and imputed Hallmark scores 0.68–0.73 in BRCA and LUAD, 0.63–0.66 in KIRC; Ridge 0.717 / MIMIR 0.710 / MOCHI 0.676 ± 0.025 in BRCA), recover 97–98 % of ER-associated differentially expressed genes with inflated effect sizes (ratio 1.14–1.26, a known consequence of imputation shrinking within-group variance), and reproduce unsupervised patient clusters only partially (ARI 0.48–0.50 for Ridge and MIMIR in BRCA and 0.41 ± 0.13 for MOCHI, whose seeds disagree; 0.26–0.34 in LUAD and KIRC). Pathway amplitude is where methods differ: Ridge compresses it to 0.61–0.76 of the true SD, MIMIR to 0.70–0.80, MOCHI to 0.78–0.89 (0.70–0.79 without the NMF residual), and the variant without any NMF channel to 0.76–0.93. The two variants that preserve amplitude best are also the two with unstable BRCA clusters (ARI 0.41 ± 0.13 and 0.38 ± 0.12), so better amplitude is not evidence of better structure. For protein and methylation blocks (Table S5) the recovery of RNA–protein correlations (0.92–1.1 of the true value) and of methylation–expression anti-correlations (sign agreement 0.81–0.91) is comparable across Ridge, MIMIR and MOCHI. No method is uniformly superior on biological preservation: MOCHI preserves amplitude best among the three cross-omics models and is 0.03–0.04 below Ridge and MIMIR on pathway ordering in BRCA and KIRC.

### 3.7 Clinical utility of imputed blocks

{{T12_downstream_AUROC}}

{{T13_survival_Cindex}}

Table 8 reports AUROC of classifiers trained on true data and applied to imputed blocks. For every task with adequate positives (BRCA ER, HER2, basal-like, luminal A/B; KIRC stage) all imputation methods lie within each other's bootstrap intervals and within the interval of the oracle (true block): e.g. ER from an imputed protein block, 0.922 (Ridge), 0.925 (MIMIR), 0.927 ± 0.005 (MOCHI) versus 0.906 for the measured block; basal-like status is recovered perfectly (AUROC 1.00) from any imputed layer. Mean imputation gives 0.5 throughout. Imputed blocks occasionally exceed the oracle because imputation removes measurement noise that the classifier was not trained to ignore. LUAD stage (18 positives) is not predictable from any block, measured or imputed (0.44–0.60).

Table 9 gives survival C-indices. With protein or methylation imputed, every method, including mean imputation, matches the model applied to fully observed data (BRCA held-out 185 patients / 25 events: 0.68–0.69), showing that the Cox model draws its signal from the RNA block. When RNA is the imputed block, mean imputation drops the C-index markedly (BRCA 0.632, LUAD 0.524, KIRC 0.594) and all cross-omics imputers restore most of it (BRCA 0.64–0.66, LUAD 0.58–0.60, KIRC 0.60–0.62; MOCHI 0.645 ± 0.006, 0.590 ± 0.002, 0.612 ± 0.002), to within 0.04 of the fully observed data (0.677, 0.582, 0.643). MOCHI, MIMIR and Ridge differ by at most 0.014 on every cohort.

### 3.8 Fair-comparison audit

{{S_MIMIR_leak}}

Table S6 quantifies the split leak in the original MIMIR wrapper. With 64 % of BRCA test patients inside MIMIR's training set, its block error appeared to be 0.715 (vs 0.830 corrected) and its 30 % MCAR error 0.638 (vs 0.682), an artefact of 0.04–0.12 z-RMSE that is larger than every genuine difference between methods in this study. The corrected MIMIR is a strong, fair baseline, and all comparisons above use it. We note this because the sorting behaviour of the official data loader makes the error easy to reproduce in any benchmark that uses positional splits.

## Supplementary tables

{{T4_block_raw_metrics}}

{{T7b_nmf_ablation_cell30}}

{{T11_biology_full}}
