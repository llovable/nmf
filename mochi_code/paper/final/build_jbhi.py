#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE JBHI regular-paper draft (EN + KO).

Usage:  python paper/final/build_jbhi.py
Output: paper/final/MOCHI_JBHI_EN.docx, paper/final/MOCHI_JBHI_KO.docx

Format follows JBHI author instructions: IEEE single-spaced double-column
layout, unstructured abstract ≤ 250 words, IEEE numbered references,
figures and tables embedded. This is a Word draft, not an IEEE Xplore PDF.
"""
from __future__ import annotations

from pathlib import Path

from ieee_style import (
    add_abstract_block,
    add_affiliation,
    add_authors,
    add_body,
    add_caption,
    add_continuous_section_twocol,
    add_equation,
    add_figure,
    add_heading_ieee,
    add_keywords,
    add_ref,
    add_table,
    add_title,
    new_document,
)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

REFS = [
    '[1] M. Song et al., "A review of integrative imputation for multi-omics datasets," Front. Genet., vol. 11, 2020, Art. no. 570255.',
    '[2] D. B. Rubin, "Inference and missing data," Biometrika, vol. 63, no. 3, pp. 581–592, 1976.',
    '[3] C. Lazar, L. Gatto, M. Ferro, C. Bruley, and T. Burger, "Accounting for the multiple natures of missing values in label-free quantitative proteomics data sets to compare imputation strategies," J. Proteome Res., vol. 15, no. 4, pp. 1116–1125, 2016.',
    '[4] O. Troyanskaya et al., "Missing value estimation methods for DNA microarrays," Bioinformatics, vol. 17, no. 6, pp. 520–525, 2001.',
    '[5] R. Mazumder, T. Hastie, and R. Tibshirani, "Spectral regularization algorithms for learning large incomplete matrices," J. Mach. Learn. Res., vol. 11, pp. 2287–2322, 2010.',
    '[6] X. Dong et al., "TOBMI: trans-omics block missing data imputation using a k-nearest neighbor weighted approach," Bioinformatics, vol. 35, no. 8, pp. 1278–1283, 2019.',
    '[7] X. Zhang and Y. Guo, "OmiTrans: generative adversarial networks based omics-to-omics translation framework," arXiv:2111.13785, 2021.',
    '[8] M. I. Ansari, K. T. Ahmed, and W. Zhang, "Optimizing multi-omics data imputation with NMF and GAN synergy," Bioinformatics, vol. 40, no. 11, 2024, Art. no. btae674.',
    '[9] A. Nambiar, C. Melendez, and W. S. Noble, "Unified imputation of missing data modalities and features in multi-omic data via shared representation learning," bioRxiv, 2026.02.04.703630, 2026.',
    '[10] D. D. Lee and H. S. Seung, "Learning the parts of objects by non-negative matrix factorization," Nature, vol. 401, no. 6755, pp. 788–791, 1999.',
    '[11] H. Webel et al., "Imputation of label-free quantitative mass spectrometry-based proteomics data using self-supervised deep learning," Nature Commun., vol. 15, 2024, Art. no. 5405.',
    '[12] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, "Extracting and composing robust features with denoising autoencoders," in Proc. ICML, 2008, pp. 1096–1103.',
    '[13] The Cancer Genome Atlas Research Network, "The Cancer Genome Atlas Pan-Cancer analysis project," Nature Genet., vol. 45, no. 10, pp. 1113–1120, 2013.',
    '[14] M. J. Goldman et al., "Visualizing and interpreting cancer genomics data via the Xena platform," Nature Biotechnol., vol. 38, no. 6, pp. 675–678, 2020.',
    '[15] J. Liu et al., "An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics," Cell, vol. 173, no. 2, pp. 400–416.e11, 2018.',
    '[16] A. Liberzon et al., "The Molecular Signatures Database hallmark gene set collection," Cell Syst., vol. 1, no. 6, pp. 417–425, 2015.',
    '[17] A. Vaswani et al., "Attention is all you need," in Adv. Neural Inf. Process. Syst., vol. 30, 2017, pp. 5998–6008.',
    '[18] F. Pedregosa et al., "Scikit-learn: machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.',
    '[19] C. Boutsidis and E. Gallopoulos, "SVD based initialization: a head start for nonnegative matrix factorization," Pattern Recognit., vol. 41, no. 4, pp. 1350–1362, 2008.',
    '[20] A. van den Oord, Y. Li, and O. Vinyals, "Representation learning with contrastive predictive coding," arXiv:1807.03748, 2018.',
    '[21] A. E. Hoerl and R. W. Kennard, "Ridge regression: biased estimation for nonorthogonal problems," Technometrics, vol. 12, no. 1, pp. 55–67, 1970.',
    '[22] L. Hubert and P. Arabie, "Comparing partitions," J. Classification, vol. 2, no. 1, pp. 193–218, 1985.',
    '[23] F. E. Harrell, Jr., R. M. Califf, D. B. Pryor, K. L. Lee, and R. A. Rosati, "Evaluating the yield of medical tests," JAMA, vol. 247, no. 18, pp. 2543–2546, 1982.',
    '[24] Y. Liu, A. Beyer, and R. Aebersold, "On the dependency of cellular protein levels on mRNA abundance," Cell, vol. 165, no. 3, pp. 535–550, 2016.',
    '[25] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, vol. 4, no. 9, 2023, Art. no. 100804.',
    '[26] J. E. Flores et al., "Missing data in multi-omics integration: recent advances through artificial intelligence," Front. Artif. Intell., vol. 6, 2023.',
    '[27] A. M. Smith, J. R. Walsh, J. Long, C. B. Davis, P. Henstock, M. R. Hodge, M. Maciejewski, X. J. Mu, S. Ra, S. Shan, and others, "Standard machine learning approaches outperform deep representation learning on phenotype prediction from transcriptomics data," BMC Bioinformatics, vol. 21, 2020, Art. no. 119.',
    '[28] C. Ahlmann-Eltze, W. Huber, and S. Anders, "Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines," Nature Methods, vol. 22, 2025.',
    '[29] X. Zhou, H. Chai, H. Zhao, C.-H. Luo, and Y. Yang, "Imputing missing RNA-sequencing data from DNA methylation by using a transfer learning-based neural network," GigaScience, vol. 9, no. 7, 2020, Art. no. giaa076.',
    '[30] K. A. Hoadley et al., "Cell-of-origin patterns dominate the molecular classification of 10,000 tumors from 33 types of cancer," Cell, vol. 173, no. 2, pp. 291–304.e6, 2018.',
    '[31] R. Argelaguet et al., "Multi-Omics Factor Analysis—a framework for unsupervised integration of multi-omics data sets," Mol. Syst. Biol., vol. 14, no. 6, 2018, Art. no. e8124.',
    '[32] R. Argelaguet et al., "MOFA+: a statistical framework for comprehensive integration of multi-modal single-cell data," Genome Biol., vol. 21, 2020, Art. no. 111.',
    '[33] D. Kotliar et al., "Identifying gene expression programs of cell-type identity and cellular activity with single-cell RNA-Seq," eLife, vol. 8, 2019, Art. no. e43803.',
    '[34] L. B. Alexandrov et al., "The repertoire of mutational signatures in human cancer," Nature, vol. 578, pp. 94–101, 2020.',
    '[35] L. Cantini et al., "Benchmarking joint multi-omics dimensionality reduction approaches for the study of cancer," Nature Commun., vol. 12, 2021, Art. no. 189.',
    '[36] W. Hou, Z. Ji, H. Ji, and S. C. Hicks, "A systematic evaluation of single-cell RNA-sequencing imputation methods," Genome Biol., vol. 21, 2020, Art. no. 218.',
    '[37] L. Jin et al., "A comparative study of evaluating missing value imputation methods in label-free proteomics," Sci. Rep., vol. 11, 2021, Art. no. 3931.',
    '[38] T. S. Andrews and M. Hemberg, "False signals induced by single-cell imputation," F1000Research, vol. 7, 2018, Art. no. 1740.',
    '[39] J. A. C. Sterne et al., "Multiple imputation for missing data in epidemiological and clinical research: potential and pitfalls," BMJ, vol. 338, 2009, Art. no. b2393.',
    '[40] G. S. Collins et al., "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods," BMJ, vol. 385, 2024, Art. no. e078378.',
    '[41] E. W. Steyerberg and F. E. Harrell, Jr., "Prediction models need appropriate internal, internal–external, and external validation," J. Clin. Epidemiol., vol. 69, pp. 245–247, 2016.',
    '[42] D. J. Clark et al., "Integrated proteogenomic characterization of clear cell renal cell carcinoma," Cell, vol. 179, no. 4, pp. 964–983.e31, 2019.',
    '[43] K. Krug et al., "Proteogenomic landscape of breast cancer tumorigenesis and targeted therapy," Cell, vol. 183, no. 5, pp. 1436–1456.e31, 2020.',
    '[44] M. A. Gillette et al., "Proteogenomic characterization reveals therapeutic vulnerabilities in lung adenocarcinoma," Cell, vol. 182, no. 1, pp. 200–225.e35, 2020.',
    '[45] ICGC/TCGA Pan-Cancer Analysis of Whole Genomes Consortium, "Pan-cancer analysis of whole genomes," Nature, vol. 578, pp. 82–93, 2020.',
    '[46] Y. Zhang, D. Parmigiani, and W. E. Johnson, "ComBat-seq: batch effect adjustment for RNA-seq count data," NAR Genom. Bioinform., vol. 2, no. 3, 2020, Art. no. lqaa078.',
]


def _front(doc, title, authors, affil, abs_label, abstract, kw_label, keywords, east):
    add_title(doc, title, east=east)
    add_authors(doc, authors, east=east)
    add_affiliation(doc, affil, east=east)
    add_abstract_block(doc, abs_label, abstract, east=east)
    add_keywords(doc, kw_label, keywords, east=east)
    add_continuous_section_twocol(doc)


def write_en(doc):
    east = "Times New Roman"
    abstract = (
        " Multi-omics cancer cohorts contain two missing-data regimes rarely treated by one "
        "model: an entire assay can be absent for a patient (block missingness), or individual "
        "measurements can be missing inside an otherwise observed layer (cell-wise missingness), either "
        "completely at random (MCAR) or preferentially at low intensity (MNAR). We present MOCHI, a "
        "single network that serves both regimes. Per-omics linear autoencoders split each hidden vector "
        "into a shared half, which enters cross-omics fusion, and a private half, which does not. Block "
        "translation uses a gated mean over the shared coordinate; cell-wise imputation mixes the "
        "patient's own encoding with a Transformer fusion. A frozen non-negative matrix factorization "
        "(NMF) layer adds a low-rank residual to the output and returns twenty programme weights per "
        "imputed block. On three TCGA cohorts (BRCA, LUAD, KIRC), with training-only feature selection "
        "and three seeds, MOCHI attains the lowest cell-wise z-RMSE at 30–50% MCAR, is below a "
        "leak-corrected MIMIR baseline under MNAR from 50% (from 30% in two cohorts), and matches MIMIR "
        "on block translation to within 0.01. A multi-output ridge is the strongest block translator at "
        "200–440 patients. That reflects sample size: a translator cannot use the target layer's own "
        "observed cells, where the deep model earns its parameters. Cross-omics fusion contributes most "
        "where within-layer methods collapse. The NMF residual lowers MNAR error only in high-dimensional "
        "layers, mostly through the layer's own coefficients. Imputed blocks preserve Hallmark pathway "
        "order, subtype AUROC and survival C-index within bootstrap intervals of the measured data. "
        "Independent proteogenomic evaluation remains future work."
    )
    _front(
        doc,
        "MOCHI: Unified Block-wise and Cell-wise Multi-Omics Imputation with a Component-Aware NMF Layer",
        "Doyeon An, Soyi Kang, and Suehyun Lee",
        "Manuscript draft for IEEE Journal of Biomedical and Health Informatics. Corresponding author: S. Lee.",
        "Abstract—",
        abstract,
        "Index Terms—",
        "multi-omics imputation, missing data, non-negative matrix factorization, transformer, TCGA, biomedical informatics.",
        east,
    )

    add_heading_ieee(doc, "I.  INTRODUCTION", 1, east)
    add_body(
        doc,
        "Integrative analyses of cancer cohorts combine transcriptomic, epigenomic and proteomic profiles of the "
        "same patients, but these profiles are rarely complete [1], [13], [26]. Missing values arise in two forms "
        "that have different information structure. Block missingness removes an entire omics layer for a patient "
        "(no reverse-phase protein array, for example) and is a cross-omics translation problem. Cell-wise "
        "missingness removes individual measurements inside an otherwise observed layer, either completely at "
        "random (MCAR) or preferentially at low intensity (MNAR), the dominant mechanism in proteomics and "
        "arrays [2], [3]. Joint-imputation methods that ignore this distinction can bias downstream analyses [26].",
        east,
    )
    add_body(
        doc,
        "Most methods address one regime. Within-layer imputers such as k-nearest neighbours [4] and "
        "soft-thresholded SVD [5] use only the layer's own cells and cannot recover a missing block. Translation "
        "methods [6]–[8] predict a whole layer from the others and ignore the target layer's remaining cells. "
        "MIMIR [9] is the first shared-representation model designed for both regimes; PIMMS [11] applies a "
        "denoising autoencoder [12] to proteomics. A second, orthogonal gap is interpretability. Deep imputers "
        "return a filled matrix. Factor models such as MOFA/MOFA+ [31], [32] and cNMF [33] instead expose "
        "non-negative programmes that can be named and audited [10], [34], [35]. We ask whether a single network "
        "can serve both missingness regimes and still return such a programme-level readout.",
        east,
    )
    add_body(
        doc,
        "We address both questions with MOCHI (Multi-Omics Component-aware Hybrid Imputation) and a controlled "
        "benchmark on three TCGA cohorts [13], [14]. The contributions are as follows.",
        east,
    )
    add_body(
        doc,
        "(1) One network, two inference paths. A gated-mean block path and a Transformer cell path [17] share "
        "per-omics autoencoders whose hidden vectors are split into shared and private halves. The same weights "
        "handle block translation and cell-wise imputation.",
        east,
        first_indent=True,
    )
    add_body(
        doc,
        "(2) A measurement of when cross-omics fusion helps. Evaluating the trained model with its own-layer "
        "autoencoder only shows that fusion is small under MCAR (−0.003 to −0.009) and largest under high-rate "
        "MNAR (−0.008 to −0.020), precisely where within-layer methods fail.",
        east,
    )
    add_body(
        doc,
        "(3) An NMF channel that is accuracy-neutral on blocks and mechanism-conditional on cells. A "
        "frozen dictionary (k = 20) supplies content tokens, a coefficient head and a gated low-rank "
        "residual on the decoder output. The residual lowers MNAR error by 0.008–0.020 from 30% "
        "missingness, in RNA and methylation only; MCAR and the 487-feature protein layer do not move. "
        "Most of that gain comes from the layer's own coefficients, not from the cross-omics prediction. "
        "The head recovers true programme weights at correlation 0.67–0.73. We do not claim a named "
        "biological atlas of the twenty components.",
        east,
    )
    add_body(
        doc,
        "(4) A fair comparison at the sample size that actually exists. Ridge [21] is the strongest block "
        "translator at 200–440 patients, consistent with linear baselines on transcriptomic prediction [27], [28]. "
        "The learning curve is still falling, so this is a statement about n, not about architecture. All MIMIR "
        "numbers use identifier-based splits; positional splits leak test patients after the official loader "
        "sorts identifiers, an artefact larger than any genuine method gap [25].",
        east,
    )

    add_heading_ieee(doc, "II.  RELATED WORK", 1, east)
    add_heading_ieee(doc, "A.  Imputation for One Regime", 2, east)
    add_body(
        doc,
        "KNN [4] and softImpute [5] remain standard for expression matrices. PIMMS [11] showed that a "
        "self-supervised denoising autoencoder is competitive on mass-spectrometry proteomics. These methods "
        "cannot invent a layer that was never assayed. TOBMI [6] borrows nearest neighbours across omics to "
        "fill a missing block; OmiTrans [7] and OmicsNMF [8] treat translation as generation. Flores et al. [26] "
        "review sixteen incomplete-data integrators and note that joint imputation biases downstream results "
        "unless cross-omics correlation is modelled, and that most methods implicitly require large n.",
        east,
    )
    add_heading_ieee(doc, "B.  Shared Representations for Both Regimes", 2, east)
    add_body(
        doc,
        "MIMIR [9] trains per-layer denoising autoencoders and a shared coordinate with modality dropout, and "
        "is the primary deep baseline in this paper. Our architecture follows the same two-phase schedule and "
        "adds an explicit cell path, a shared/private split, and a frozen NMF layer. We use the official code "
        "and correct a split leak in the public data loader (Section IV-G).",
        east,
    )
    add_heading_ieee(doc, "C.  Linear Baselines and Sample Size", 2, east)
    add_body(
        doc,
        "On GTEx and TCGA phenotype tasks, l2-regularised regression matched or beat unsupervised deep "
        "representations [27]. A 2025 Nature Methods benchmark found that foundation models for perturbation "
        "prediction do not yet beat simple linear baselines [28]. TDimpute [29] is the closest evidence that "
        "depth can pull ahead: a pan-cancer pre-trained network improved RNA imputation from methylation as n "
        "grew, whereas Lasso, SVD and TOBMI stayed flat. Pan-cancer training is not free of design choices: "
        "cell-of-origin dominates molecular class across 10,000 TCGA tumours [30], so a pooled model must "
        "treat tissue as a factor, not as exchangeable noise. We report ridge as a first-class baseline and "
        "leave pan-cancer pre-training as future work rather than as a claim.",
        east,
    )
    add_heading_ieee(doc, "D.  Interpretable Components", 2, east)
    add_body(
        doc,
        "NMF [10] yields parts-based programmes. Mutational signatures [34] and cNMF expression programmes [33] "
        "are the standard for assigning medical meaning to those parts. MOFA and MOFA+ [31], [32] decompose "
        "variance by factor, omics and group and are themselves missing-modality baselines. Cantini et al. [35] "
        "showed that NMF-family methods can cluster well while individual factors remain hard to annotate. "
        "Our coefficient head is a readout in that tradition; a Hallmark enrichment atlas of the twenty "
        "components is not yet in this manuscript.",
        east,
    )
    add_heading_ieee(doc, "E.  When Imputation Distorts Downstream Science", 2, east)
    add_body(
        doc,
        "Hou et al. [36] found that most single-cell imputers improve bulk-like reconstruction yet do not "
        "improve differential expression or clustering. In label-free proteomics the MNAR fraction, not the "
        "missing rate, dominates accuracy, and the imputer changes FDR and pathway hits [37]. Methods that "
        "borrow the data's own structure can invent correlations [38]. In clinical epidemiology, single "
        "imputation understates uncertainty and MNAR imputation can erase a real association [39]. We therefore "
        "evaluate not only z-RMSE but pathway scores, cluster recovery, classifier AUROC and Cox C-index [22], "
        "[23], and we treat those metrics as quality-control checks rather than as proof of clinical safety.",
        east,
    )

    add_heading_ieee(doc, "III.  METHODS", 1, east)
    add_heading_ieee(doc, "A.  Cohorts and Preprocessing", 2, east)
    add_body(
        doc,
        "Three TCGA cohorts [13] were obtained from the UCSC Xena GDC hub [14]: breast invasive carcinoma "
        "(BRCA), lung adenocarcinoma (LUAD) and kidney renal clear-cell carcinoma (KIRC). We used STAR-TPM "
        "expression (log2(TPM+1)), RPPA protein abundance and Illumina 450k methylation β-values, restricted "
        "to primary tumours present in all three assays. Patients were split 70/15/15 with a fixed seed. "
        "Feature selection used the training split only: the 2,000 most variable genes, the 5,000 most variable "
        "CpG probes, and all 487 RPPA antibodies. Features were z-scored with training mean and standard "
        "deviation. Native missing cells (RPPA 6.5–23.2%, methylation 9.6–11.9%) were kept unobserved and "
        "excluded from every loss and metric. Clinical annotations and overall survival came from the Xena "
        "clinical matrices and TCGA-CDR [15]; Hallmark gene sets are MSigDB v2023.2 [16].",
        east,
    )
    add_table(
        doc,
        ["Cohort", "n", "Train/Val/Test", "RNA / Prot. / Meth.", "Prot. NA", "Meth. NA"],
        [
            ["BRCA", "631", "441 / 94 / 96", "2000 / 487 / 5000", "6.5%", "11.9%"],
            ["LUAD", "319", "223 / 47 / 49", "2000 / 487 / 5000", "6.6%", "9.6%"],
            ["KIRC", "291", "203 / 43 / 45", "2000 / 487 / 5000", "23.2%", "10.1%"],
        ],
        east=east,
    )
    add_caption(doc, "TABLE I.  Cohort sizes and native missingness. Feature selection is training-only.", east)

    add_heading_ieee(doc, "B.  Model", 2, east)
    add_body(
        doc,
        "Each layer m ∈ {protein, RNA, methylation} has a linear encoder E_m and decoder D_m (hidden sizes "
        "128 / 512 / 256). The hidden vector is split into a shared half and a private half. Only the shared "
        "half enters cross-omics computation; the private half receives no gradient from cross-omics losses, "
        "so the encoder cannot hide cross-omics signal in coordinates the fusion module cannot see.",
        east,
    )
    add_body(
        doc,
        "Shared halves are projected to a common d = 128 coordinate. For a target layer t the block-path "
        "embedding z_t is the softmax-gated mean of the projected shared halves of the observed non-target "
        "layers. The cell path refines that mean with a two-layer, four-head Transformer encoder [17] "
        "(pre-LayerNorm, GELU, feed-forward 4d, dropout 0.1) over one embedding token per observed layer plus "
        "k component tokens, followed by a target-specific query and a zero-initialised residual update. "
        "Ablations of the block path showed no benefit of attention for whole-layer translation, so the block "
        "path keeps the mean.",
        east,
    )
    add_body(
        doc,
        "For each layer a dictionary H_m ∈ ℝ^{k×p_m} (k = 20) is fitted once on the shifted-non-negative "
        "training matrix with scikit-learn NMF [18] (NNDSVDa initialisation [19], 500 iterations) and "
        "frozen. A profile x maps to W = ReLU((x+shift) H^+). The j-th content token is the encoding of "
        "that patient's j-th component, E_m(W_j H_j), projected to the shared coordinate; this adds no "
        "new parameters. A linear coefficient head predicts Ŵ_t from the observed shared halves (one "
        "zero-initialised linear map per observed layer, a fixed offset so that the initial output is the "
        "cohort-mean coefficients W̄_t, softplus output). It is trained with an auxiliary MSE of weight "
        "λ_w = 2 and reads the shared halves through a stop-gradient. The decoder output receives a "
        "low-rank residual γ_t (W − W̄_t) H_t with one learned non-negative gate γ_t per layer (initial "
        "value 0.3). Ŵ_t is thus part of the prediction as well as the model's programme-level "
        "explanation of an imputed block. The variant without the residual is reported as an ablation.",
        east,
    )
    add_body(
        doc,
        "For a missing block t, x̂_t = D_t(T_t(z_t)) + γ_t (Ŵ_t − W̄_t) H_t. For cell-wise missingness "
        "the model mixes the patient's own hidden vector with the cross-omics hidden vector, h = (ω "
        "E_t(x_t) + T_t(z_t)) / (ω+1), ω = 10, mixes the coefficients of the layer's own profile with the "
        "predicted ones at the same ratio, W = (ω W_t^own + Ŵ_t) / (ω+1), outputs D_t(h) + γ_t (W − W̄_t) "
        "H_t, and replaces only the masked cells.",
        east,
    )

    add_heading_ieee(doc, "C.  Training", 2, east)
    add_body(
        doc,
        "Training uses the training split only. Phase 1 pre-trains the three autoencoders with masked-cell "
        "reconstruction (70 epochs, early stopping on validation loss). Phase 2 trains the full model for up "
        "to 150 epochs (Adam, learning rate 3×10^{−4}, weight decay 10^{−5}, batch 64, patience 20) with",
        east,
    )
    add_equation(doc, "L = L_recon + λ_loo L_block + λ_cell L_cell + λ_con L_align + λ_w L_W", "1", east)
    add_body(
        doc,
        "L_recon is masked own-layer reconstruction (15% of observed cells masked per batch; α = 0.5 mix of "
        "masked and overall MSE). L_block is leave-one-layer-out translation with random layer dropout "
        "(probability 0.4). L_cell is the cell-path error on masked cells. L_align is a symmetric InfoNCE "
        "alignment [20] (temperature 0.1) between projected shared halves. Weights were fixed in advance: "
        "λ_loo = 1.5, λ_cell = 1, λ_con = 0.2, λ_w = 2. An output-space NMF regulariser and an adversarial term "
        "used in prototypes were set to zero after they showed no benefit. The residual gates γ_t use a learning "
        "rate of 10^{−2} and no weight decay. Model selection used validation "
        "cell-wise error at 30% MCAR. Every configuration was trained with seeds 0, 1 and 2; the phase-1 "
        "autoencoders of seed s were shared across that seed's ablation ladder. One run takes 2–6 minutes on "
        "one NVIDIA RTX A6000.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "D.  Baselines and Evaluation", 2, east)
    add_body(
        doc,
        "All methods see identical splits, z-scoring and masks. Baselines are mean imputation; KNN (k = 10) [4]; "
        "softImpute (rank 20) within layer and on the concatenated matrix anchored with training rows [5]; "
        "multi-output RidgeCV 1→1 and 2→1 (α ∈ {10^{−2}, …, 10^4}, 3-fold CV) [21]; TOBMI (k = 10) [6]; "
        "PIMMS-DAE [11]; OmicsNMF and OmiTrans on BRCA with the authors' defaults [7], [8]; and MIMIR with the "
        "authors' 70+120 epoch schedule [9]. We pass MIMIR's partition by identifier and assert disjointness.",
        east,
    )
    add_body(
        doc,
        "Block missingness removes one entire layer of every test patient. Cell-wise missingness masks a "
        "fraction r ∈ {0.1, 0.3, 0.5, 0.7, 0.9} of observed cells, uniformly (MCAR) or with probability "
        "proportional to the rank of low values (MNAR; the MIMIR mechanism), with three mask seeds. Only "
        "artificially masked, originally observed cells are scored. The primary metric is z-RMSE, RMSE in the "
        "z-scored space normalised so that mean imputation scores ≈ 1. MOCHI values are mean ± SD over three "
        "training seeds (and three mask seeds in the cell-wise regime).",
        east,
    )
    add_body(
        doc,
        "Biological preservation on the imputed RNA block: Spearman correlation and SD ratio of Hallmark "
        "pathway scores [16]; adjusted Rand index of k-means partitions (k = 2…5) [22]; recovery of ER "
        "differential expression (BRCA). Clinical utility: logistic regression for ER, HER2, basal-like and "
        "luminal A/B (BRCA) and stage III+ (all cohorts), trained on true training blocks and applied to "
        "imputed validation+test patients (AUROC, 1,000-sample bootstrap CI). Survival: Cox on 15 principal "
        "components of the true training data, applied to test patients with one block imputed (Harrell's C) [23]. "
        "The block-path model was retrained on 100/200/300 training patients (three seeds) and evaluated on "
        "the full test split.",
        east,
    )

    add_heading_ieee(doc, "IV.  RESULTS", 1, east)
    add_heading_ieee(doc, "A.  Block Translation: MOCHI and MIMIR Within 0.01, Ridge Ahead", 2, east)
    add_table(
        doc,
        ["Cohort", "Ridge 2→1", "MIMIR", "MOCHI", "w/o resid.", "Mean"],
        [
            ["BRCA", "0.818", "0.830", "0.837 ± 0.005", "0.836 ± 0.012", "0.986"],
            ["LUAD", "0.836", "0.848", "0.846 ± 0.004", "0.844 ± 0.006", "1.012"],
            ["KIRC", "0.856", "0.868", "0.878 ± 0.012", "0.868 ± 0.006", "1.020"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE II.  Block-missing translation, test z-RMSE averaged over protein, RNA and methylation. "
        "MOCHI is mean ± SD over three seeds; w/o resid. is MOCHI without the NMF residual. Lower is better. "
        "Full per-layer matrix: Supplementary Table S1.",
        east,
    )
    add_figure(doc, FIG / "fig_block_bars.png", 3.35)
    add_caption(
        doc,
        "Fig. 1.  Block-missing error by cohort and target layer (test z-RMSE; bars = seed SD). "
        "Dashed line: mean imputation.",
        east,
    )
    add_body(
        doc,
        "Table II and Fig. 1 summarise block translation. The two shared-coordinate deep models are "
        "close: MOCHI 0.837 ± 0.005 / 0.846 ± 0.004 / 0.878 ± 0.012 versus MIMIR 0.830 / 0.848 / 0.868. "
        "They trade targets: MOCHI is better on protein in every cohort (0.907 vs 0.911, 0.914 vs 0.924, "
        "0.946 vs 0.950) and MIMIR on RNA. The NMF residual does not help blocks: without it MOCHI is "
        "0.001–0.002 lower in BRCA and LUAD and 0.010 lower in KIRC, inside the KIRC seed SD. Ridge 2→1 "
        "has the lowest average in every cohort (0.818, 0.836, 0.856), ahead of MOCHI by 0.019 / 0.010 / "
        "0.022 against seed SDs of 0.005 / 0.004 / 0.012. Ridge 1→1 from RNA alone is the best protein "
        "translator (0.870 / 0.895 / 0.921). Whole-omics translation with a few hundred patients and "
        "487–5,000 targets is a problem a shrinkage estimator already solves [21], [24], [27]. The deep "
        "models earn their parameters on cell-wise imputation (Section IV-B), where a translator cannot "
        "use the target layer's own observed cells and trails by 0.16–0.17. Remaining deep baselines are "
        "worse: OmiTrans 0.869 and OmicsNMF 0.907 (BRCA only), PIMMS-DAE 0.912–0.954, TOBMI 0.908–0.952. "
        "softImpute-concat fails on protein blocks (1.86–2.08) because a missing block leaves no anchor.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "B.  Cell-wise Imputation", 2, east)
    add_table(
        doc,
        ["Setting", "Ridge 2→1", "MIMIR", "MOCHI", "w/o resid.", "AE-only"],
        [
            ["BRCA MCAR 30%", "0.834", "0.680", "0.665 ± 0.002", "0.665", "0.669"],
            ["LUAD MCAR 30%", "0.851", "0.698", "0.684 ± 0.005", "0.686", "0.690"],
            ["KIRC MCAR 30%", "0.868", "0.721", "0.710 ± 0.005", "0.710", "0.715"],
            ["BRCA MNAR 30%", "0.780", "0.686", "0.674 ± 0.003", "0.685", "0.681"],
            ["LUAD MNAR 30%", "0.791", "0.696", "0.688 ± 0.003", "0.700", "0.698"],
            ["KIRC MNAR 30%", "0.788", "0.706", "0.707 ± 0.007", "0.715", "0.713"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE III.  Cell-wise z-RMSE at 30% missingness, average over layers. w/o resid.: MOCHI without the "
        "NMF residual. AE-only: the full model with cross-omics "
        "fusion disabled at inference. Full layer-wise matrix: Supplementary Table S2.",
        east,
    )
    add_figure(doc, FIG / "fig_cell_rate_curves.png", 3.35)
    add_caption(
        doc,
        "Fig. 2.  Cell-wise error versus missing rate under MCAR (top) and MNAR (bottom), average over layers.",
        east,
    )
    add_body(
        doc,
        "Under MCAR, MOCHI is the most accurate method in all three cohorts at 30% and 50% (Table III, "
        "Fig. 2): at 30% it reaches 0.665 ± 0.002, 0.684 ± 0.005 and 0.710 ± 0.005 against MIMIR 0.680, "
        "0.698 and 0.721. Against MIMIR the margin grows to 0.020–0.024 at 50–70% (BRCA 70%: 0.804 vs "
        "0.825) and remains 0.010–0.014 at 90%. At 10% the two are tied. Translation-only methods are "
        "behind at every rate because they ignore the target layer's own cells. Within-layer methods are "
        "behind at 30–50%, but at 70–90% softImpute on the concatenated matrix, anchored on fully "
        "observed training rows, degrades least and is lower than both deep models (0.751–0.816 versus "
        "0.804–0.957 for MOCHI).",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "Under MNAR, MOCHI is below MIMIR at 30% in BRCA (0.674 vs 0.686) and LUAD (0.688 vs 0.696) and "
        "tied in KIRC (0.707 vs 0.706); from 50% to 90% it is lower in all three cohorts by 0.005–0.016. "
        "At 10% MIMIR is lower by 0.006–0.017. Without the NMF residual MOCHI only ties MIMIR in BRCA at "
        "30% and trails by 0.004 and 0.009 in LUAD and KIRC (Section IV-D). Within-layer baselines "
        "degrade sharply at 70–90% (softImpute-concat 0.95–1.43, KNN 1.3–2.0), whereas the cross-omics "
        "models stay below 0.81 with 90% of cells removed. The other layers still constrain the patient's "
        "position.",
        east,
    )

    add_heading_ieee(doc, "C.  Where the Cell-wise Gain Comes From", 2, east)
    add_figure(doc, FIG / "fig_cell_ladder.png", 3.35)
    add_caption(
        doc,
        "Fig. 3.  Paired cell-path ladder (c0 gated mean → c1 + attention → c2 + content tokens) across rates.",
        east,
    )
    add_body(
        doc,
        "A paired ladder with a shared phase-1 autoencoder per seed (Fig. 3) attributes the gain. The ladder was "
        "trained without the NMF residual, the last step of the model (Section IV-D). Replacing "
        "the gated mean by the Transformer (c1 − c0) lowers error in 40 of 45 paired comparisons and in 3/3 "
        "seeds at every rate ≥ 30%; the effect grows from −0.003 to −0.004 at 30% to −0.011 to −0.016 at "
        "70–90%. At 10% the difference is null. Replacing scalar tokens by content tokens (c2 − c1) has no "
        "measurable effect (|Δ| ≤ 0.005). The cell regime uses the attention path, not the token content.",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "Evaluating the same trained model with its own-layer path only isolates fusion (AE-only in Table "
        "III). Fusion contributes −0.003 to −0.009 under MCAR and −0.006 to −0.020 under MNAR, where it "
        "is largest at 50–90%. The remainder of the gap to the baselines is the own-layer denoiser. "
        "MOCHI's cell-wise accuracy is therefore a strong within-layer path plus a modest, "
        "mechanism-dependent cross-omics correction that is largest where within-layer methods fail.",
        east,
    )

    add_heading_ieee(doc, "D.  The NMF Channel", 2, east)
    add_table(
        doc,
        ["Cohort", "Block, 7 arms", "MNAR 30% aux-only", "MNAR 30% residual"],
        [
            ["BRCA", "0.847–0.850", "0.688", "0.672"],
            ["LUAD", "0.857–0.861", "0.705", "0.684"],
            ["KIRC", "0.886–0.890", "0.719", "0.702"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE IV.  NMF-channel ablation of the block-path model (three seeds). Block averages agree to 0.003. "
        "Residual arms were trained without a cell-wise loss.",
        east,
    )
    add_body(
        doc,
        "Removing the coefficient-head loss, the output-space regulariser, the tokens, or adding the residual, "
        "leaves block translation unchanged to within one seed SD (Table IV). The NMF prior has no cost and no "
        "benefit on blocks. In the cell regime the residual arms are better than every auxiliary-only arm by "
        "0.016–0.021 under MNAR 30%, despite being trained without a cell-wise loss; under MCAR all arms agree "
        "to 0.003.",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "The full model adds the same residual to the cell-trained model; the column without it in Tables "
        "II and III is its ablation. The split is the same. MCAR is unchanged (within 0.002 at 30%; "
        "−0.003 to +0.006 over all rates). The 30% MNAR average falls by 0.011 / 0.012 / 0.008 (BRCA / "
        "LUAD / KIRC) and by 0.008–0.020 at 50–90%; at 10% the residual costs 0.001–0.004. The reduction "
        "is confined to methylation (−0.018 / −0.024 / −0.016) and RNA (−0.015 / −0.011 / −0.018); "
        "protein (487 features) moves by −0.002 / −0.002 / +0.006. The learned gates agree: γ_t converges "
        "to 0.22–0.29 for protein, 0.47–0.64 for RNA and 0.57–0.64 for methylation from an initial 0.3. "
        "On blocks the residual is neutral in BRCA and LUAD and costs 0.010 in KIRC, inside seed SD.",
        east,
    )
    add_body(
        doc,
        "Evaluating the own-layer path alone locates the gain (Supplementary Table S2). With the residual "
        "that path is lower by 0.014–0.015 at 30% MNAR and by 0.012–0.022 at 50–90%, and unchanged under "
        "MCAR. Most of the MNAR gain therefore comes from the coefficients of the layer's own observed "
        "cells, a within-layer low-rank prior, and not from the cross-omics prediction Ŵ_t; fusion adds a "
        "further 0.007–0.010 at 30%. The validation split reproduces the split by mechanism and by layer "
        "(Supplementary Table S7). The residual was the last component added, after the test ablations "
        "had been run; early stopping used validation MCAR only, so the validation MNAR comparison is "
        "independent of the selection criterion. Under MNAR the observed cells are a biased sample of the "
        "profile and a low-rank non-negative structure supplies information the data no longer contain; "
        "under MCAR the observed cells are already a fair sample. Protein is low-dimensional to begin "
        "with.",
        east,
    )
    add_body(
        doc,
        "The coefficient head returns twenty non-negative programme weights for every imputed block. "
        "Their per-component correlation with the true coefficients on training batches at the selected "
        "epoch is 0.67–0.73 (0.73–0.83 without the residual, where the head is trained by the auxiliary "
        "loss alone). That is a recoverable readout, not yet a named biological atlas [33]–[35].",
        east,
    )

    add_heading_ieee(doc, "E.  Training-Set Size", 2, east)
    add_figure(doc, FIG / "fig_nsweep.png", 3.35)
    add_caption(
        doc,
        "Fig. 4.  Block translation error versus number of training patients (mean over three targets; "
        "bars = seed SD).",
        east,
    )
    add_body(
        doc,
        "Retraining the block path on 100, 200 and 300 patients (Fig. 4) shows no plateau. In BRCA the average "
        "falls from 0.881 (n = 100) to 0.855, 0.840 and 0.830 (n = 441), about −0.025 per doubling between 100 "
        "and 200 and −0.010 between 300 and 441. LUAD and KIRC follow the same curve at their full sizes of 223 "
        "and 203 (0.895 → 0.845 and 0.895 → 0.862). Seed SDs are 0.001–0.006. RNA and methylation gain most; "
        "protein least (0.921 → 0.905), consistent with a weak transcript–protein map [24] rather than a sample "
        "limit. Ridge matching both deep models is therefore a statement about this n. Whether a pan-cancer "
        "pre-training stage [29], [30] would bend the curve is not answered here.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "F.  Biological and Clinical Quality of Imputed Blocks", 2, east)
    add_table(
        doc,
        ["Cohort", "Method", "Pathway r", "SD ratio", "ARI"],
        [
            ["BRCA", "Ridge 2→1", "0.717", "0.756", "0.497"],
            ["BRCA", "MIMIR", "0.710", "0.801", "0.479"],
            ["BRCA", "MOCHI", "0.676 ± 0.025", "0.890 ± 0.038", "0.408 ± 0.131"],
            ["LUAD", "Ridge 2→1", "0.725", "0.605", "0.255"],
            ["LUAD", "MIMIR", "0.728", "0.704", "0.318"],
            ["LUAD", "MOCHI", "0.723 ± 0.011", "0.782 ± 0.019", "0.262 ± 0.036"],
            ["KIRC", "Ridge 2→1", "0.662", "0.636", "0.341"],
            ["KIRC", "MIMIR", "0.663", "0.714", "0.310"],
            ["KIRC", "MOCHI", "0.626 ± 0.004", "0.806 ± 0.050", "0.257 ± 0.012"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE V.  Biological preservation of the imputed RNA block (test). Pathway r: Spearman correlation of "
        "Hallmark scores; SD ratio: amplitude versus the true block; ARI: mean adjusted Rand index, k = 2–5.",
        east,
    )
    add_body(
        doc,
        "All cross-omics methods recover pathway order to a similar degree (Table V); MOCHI is 0.03–0.04 "
        "below Ridge and MIMIR in BRCA and KIRC. Amplitude is where they differ: Ridge compresses "
        "Hallmark SDs to 0.61–0.76 of the truth, MIMIR to 0.70–0.80 and MOCHI to 0.78–0.89 (0.70–0.79 "
        "without the NMF residual). The variant without any NMF channel preserves amplitude as well "
        "(0.76–0.93), and both it and MOCHI have unstable BRCA clusters (ARI 0.38 ± 0.12 and 0.41 ± "
        "0.13), so better amplitude is not evidence of better structure. Unsupervised clusters are only "
        "partly recovered (ARI 0.48–0.50 for Ridge and MIMIR in BRCA, 0.26–0.34 in LUAD/KIRC). ER "
        "differential-expression recall is 97–98% with inflated effect sizes (ratio 1.14–1.26), the known "
        "consequence of shrinking within-group variance [36], [38]. No method is uniformly superior.",
        east,
        first_indent=False,
    )
    add_table(
        doc,
        ["Task (block)", "Oracle", "Ridge", "MIMIR", "MOCHI"],
        [
            ["BRCA ER (protein)", "0.906", "0.922", "0.925", "0.927 ± 0.005"],
            ["BRCA Basal (any)", "1.00", "1.00", "1.00", "1.00"],
            ["BRCA LumAB (RNA)", "0.939", "0.858", "0.867", "0.851 ± 0.011"],
            ["LUAD Stage (RNA)", "0.497", "0.546", "0.542", "0.549 ± 0.006"],
            ["KIRC Stage (RNA)", "0.704", "0.767", "0.740", "0.725 ± 0.005"],
            ["BRCA OS, RNA missing*", "0.677", "0.643", "0.657", "0.645 ± 0.006"],
            ["LUAD OS, RNA missing*", "0.582", "0.579", "0.582", "0.590 ± 0.002"],
            ["KIRC OS, RNA missing*", "0.643", "0.604", "0.614", "0.612 ± 0.002"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE VI.  Downstream checks. AUROC of classifiers trained on measured training blocks; *held-out "
        "Harrell's C when the RNA block is imputed (mean imputation: 0.632 / 0.524 / 0.594). Oracle = measured block.",
        east,
    )
    add_body(
        doc,
        "Classifiers trained on true data and applied to imputed blocks stay inside the oracle bootstrap "
        "interval for every task with adequate positives (Table VI): ER from an imputed protein block is "
        "0.927 ± 0.005 versus 0.906 measured; basal-like status is recovered at AUROC 1.00 from any imputed "
        "layer. Mean imputation is 0.5. Two tasks do not support a safety claim. Luminal A/B from imputed RNA "
        "drops from 0.939 (oracle) to 0.851 (MOCHI) and 0.858 (Ridge): imputation can blur a fine subtype "
        "boundary even when RMSE is low [36]. LUAD stage (18 positives of 94) is unpredictable from any block, "
        "measured or imputed (0.44–0.60); the failure is in the label, not in the imputer.",
        east,
    )
    add_body(
        doc,
        "When protein or methylation is imputed, every method including the mean matches the Cox model on "
        "fully observed data (BRCA held-out: 0.68–0.69): the survival signal lives in RNA. When RNA is imputed, "
        "the mean drops C-index to 0.632 / 0.524 / 0.594 and every cross-omics imputer restores most of it "
        "(MOCHI 0.645 ± 0.006, 0.590 ± 0.002, 0.612 ± 0.002), within 0.04 of the observed data. MOCHI, MIMIR "
        "and Ridge differ by at most 0.014. These checks ask whether a filled matrix distorts a "
        "pre-specified downstream use [39], [40]. They are not a UMAP atlas and they are not a claim that "
        "imputed values are safe for arbitrary secondary analyses.",
        east,
    )

    add_heading_ieee(doc, "G.  Fair-Comparison Audit", 2, east)
    add_table(
        doc,
        ["Cohort", "MIMIR leaked, block", "MIMIR corrected, block", "MCAR 30% leaked / corr."],
        [
            ["BRCA", "0.715", "0.830", "0.638 / 0.682"],
            ["LUAD", "0.719", "0.848", "— / 0.696"],
            ["KIRC", "—", "0.868", "— / 0.727"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "TABLE VII.  Effect of identifier-based splits on the official MIMIR loader. BRCA leaked split placed "
        "61 of 96 test patients in training.",
        east,
    )
    add_body(
        doc,
        "MIMIR's MultiOmicDataset sorts sample identifiers. Passing the partition as positional index ranges "
        "mixes test patients into training after that sort (61 of 96 BRCA test patients). The resulting "
        "0.04–0.12 z-RMSE artefact is larger than every genuine method gap in this study (Table VII) [25]. "
        "All MIMIR numbers above use the identifier mapping. The official loader makes the error easy to "
        "reproduce in any benchmark that uses positional splits.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "V.  DISCUSSION", 1, east)
    add_heading_ieee(doc, "A.  Why a Deep Model If Ridge Wins on Blocks", 2, east)
    add_body(
        doc,
        "Ridge 2→1 is the strongest block translator on every cohort we can currently train. That result is "
        "not an embarrassment and it is not a licence to invoke a hypothetical larger cohort as the main "
        "justification for the architecture [27], [28]. The justification is the other regime. A ridge "
        "translator never sees the target layer's remaining cells. Under cell-wise MCAR that costs 0.16–0.17 "
        "z-RMSE (Table III). A clinical matrix that is missing 30% of RPPA antibodies is the common case; a "
        "matrix that is missing the entire RPPA assay for a patient is the extreme case. One deployed model "
        "has to do both. MOCHI is that model. Ridge remains the recommended translator when the only task is "
        "a missing block and n is a few hundred.",
        east,
    )
    add_body(
        doc,
        "Fig. 4 shows that block error is still falling at the largest available training set, so the ranking "
        "of deep versus linear translators may change with n. TDimpute [29] is the published existence proof "
        "that a pan-cancer pre-training stage can produce that change for RNA-from-methylation. We have not "
        "run that experiment. Pooling TCGA [30] would also mix tissues whose molecular class is dominated by "
        "cell of origin, and would require an explicit tissue factor. Until that experiment exists, we do not "
        "claim that depth will overtake ridge on blocks.",
        east,
    )

    add_heading_ieee(doc, "B.  What the NMF Layer Is For", 2, east)
    add_body(
        doc,
        "The NMF layer does two things. As a readout it is free on blocks (Table IV) and returns twenty "
        "non-negative programme weights correlated 0.67–0.73 with the data-fit coefficients. As a "
        "residual it is a conditional inductive bias: it lowers error by 0.008–0.020 only when the "
        "observed cells are a biased sample of a high-dimensional layer, and most of that gain comes from "
        "the layer's own coefficients, not from the cross-omics prediction. We keep the residual in the "
        "model because the gain is reproduced on the validation split and its costs are small (0.010 on "
        "KIRC blocks, inside seed SD, and 0.001–0.004 at 10% MNAR). It remains a mechanism, not a "
        "headline accuracy claim: MCAR and the protein layer do not move.",
        east,
    )
    add_body(
        doc,
        "A journal-grade interpretability analysis would name those programmes the way cNMF names expression "
        "programmes [33], mutational-signature NMF names exposures [34], and MOFA names factors by variance "
        "and enrichment [31], [32], and would score them with Cantini-style selectivity [35]. We have not "
        "done that analysis. We therefore do not write that the tokens explain why a particular patient's "
        "missing values were filled the way they were. The coefficient head makes that analysis possible; "
        "it does not replace it.",
        east,
    )

    add_heading_ieee(doc, "C.  Quality Control, Not Just RMSE", 2, east)
    add_body(
        doc,
        "Reconstruction error is not a licence to use the filled matrix [36]–[39]. We therefore report "
        "pathway order and amplitude, cluster recovery, pre-trained classifier AUROC and Cox C-index as "
        "integrative checks. They support a limited statement: for ER, HER2, basal-like and KIRC stage, and "
        "for survival when RNA is the missing block, MOCHI stays with MIMIR and ridge inside the oracle "
        "interval, and mean imputation does not. They also support two negative statements that a QC section "
        "must keep. Imputed RNA blurs luminal A/B (oracle 0.939 → 0.851). LUAD stage is not a molecular "
        "label at this n. We do not have a UMAP/manifold concordance figure and we do not have a "
        "permutation-based false-positive DE assay [38]. Those are the next QC items, not results we report.",
        east,
    )

    add_heading_ieee(doc, "D.  External Evaluation", 2, east)
    add_body(
        doc,
        "Every number in this paper is a TCGA 70/15/15 split. That is internal evaluation [40], [41]. Three "
        "cancer types are a weak form of internal–external check on tissue, not a substitute for an independent "
        "cohort. CPTAC proteogenomic studies of ccRCC, breast cancer and LUAD [42]–[44] are the natural next "
        "test; they differ in protein platform (mass spectrometry versus 487 RPPA antibodies [44]) and will "
        "require batch diagnosis before any zero-shot claim [46]. ICGC/PCAWG [45] overlaps TCGA donors, so "
        "an external RNA evaluation would have to drop those donors. We state this as a limitation, not as a "
        "planned result.",
        east,
    )

    add_heading_ieee(doc, "VI.  CONCLUSION", 1, east)
    add_body(
        doc,
        "MOCHI is a single network for the two missing-data regimes that occur in multi-omics cohorts. On "
        "three TCGA cancers it is the most accurate cell-wise imputer at 30–50% MCAR, is at or below a "
        "leak-corrected MIMIR under MNAR from 30% and within 0.01 of it on blocks, and is beaten by a "
        "ridge on block translation at the sample size that exists. Cross-omics fusion and a low-rank NMF "
        "residual each help only when the observed cells are a biased sample. The NMF head returns a "
        "programme-level readout. Imputed blocks pass a short list of pre-specified biological and "
        "clinical checks and fail a finer subtype boundary. The open experiments are a named component "
        "atlas, a pan-cancer pre-training stage, and an independent CPTAC evaluation.",
        east,
    )

    add_heading_ieee(doc, "REFERENCES", 1, east)
    for ref in REFS:
        add_ref(doc, ref, east=east)


def write_ko(doc):
    east = "Batang"
    abstract = (
        " 다중 오믹스 암 코호트에는 한 모형이 함께 다루는 경우가 드문 두 결측 체제가 있다. 환자 단위로 오믹스 층 "
        "하나가 통째로 없는 블록 결측과, 관측된 층 안에서 개별 측정값이 무작위(MCAR)로 또는 낮은 "
        "값부터(MNAR) 빠지는 칸 결측이다. MOCHI는 두 체제를 하나의 네트워크로 처리한다. 오믹스별 선형 "
        "자기부호화기는 은닉 벡터를 융합에만 들어가는 공유 절반과 들어가지 않는 전용 절반으로 나눈다. 블록 번역은 공유 "
        "좌표의 게이트 평균을 쓰고, 칸 보간은 환자 자신의 인코딩과 Transformer 융합을 섞는다. 고정 NMF "
        "층은 출력에 저랭크 잔차를 더하고 보간된 블록마다 프로그램 가중 20개를 돌려준다. TCGA "
        "BRCA·LUAD·KIRC에서 학습 분할 안 특징 선택과 세 시드로 평가하면, MOCHI는 MCAR "
        "30–50%에서 가장 낮은 칸 z-RMSE를 내고, MNAR 50% 이상(두 코호트에서는 30% 이상)에서 "
        "누수를 고친 MIMIR보다 낮으며, 블록 번역은 MIMIR와 0.01 안에 있다. 학습 환자 200–440명에서 "
        "다출력 능형 회귀가 가장 강한 블록 번역기다. 이는 표본 크기에 대한 발견이지 네트워크를 버릴 이유가 아니다. "
        "번역기는 타깃 층의 관측 칸을 쓰지 못하고, 심층 모형이 매개변수를 값하게 쓰는 곳이 바로 그 칸 체제다. 교차 "
        "오믹스 융합은 층 내 방법이 무너지는 조건에서 가장 크게 기여한다. NMF 잔차는 고차원 층의 MNAR 오차만 "
        "낮추며, 그 이득은 대부분 그 층 자신의 계수에서 온다. 보간된 블록은 Hallmark 경로 순서, 아형 "
        "AUROC, 생존 C-index를 측정 데이터의 부트스트랩 구간 안에서 보존한다. 독립 단백유전체 평가는 남아 "
        "있는 일이다."
    )
    _front(
        doc,
        "MOCHI: 성분 인식 NMF 층을 둔 블록·칸 통합 다중 오믹스 보간",
        "안도연, 강소이, 이수현",
        "IEEE Journal of Biomedical and Health Informatics 투고용 초고. 교신저자: 이수현. "
        "JBHI 본투고본은 영문이며, 이 파일은 동일 내용의 한글 원고다.",
        "초 록—",
        abstract,
        "색인어—",
        "다중 오믹스 보간, 결측 데이터, 비음수 행렬 분해, 트랜스포머, TCGA, 의료정보학.",
        east,
    )

    add_heading_ieee(doc, "I.  서  론", 1, east)
    add_body(
        doc,
        "암 코호트의 통합 분석은 같은 환자의 전사체·후성유전체·단백체 프로필을 묶지만, 그 프로필은 "
        "거의 완전하지 않다 [1], [13], [26]. 결측은 정보 구조가 다른 두 형태로 나타난다. 블록 결측은 "
        "한 환자의 오믹스 층 전체를 제거하고 교차 오믹스 번역 문제가 된다. 칸 결측은 관측된 층 안의 "
        "개별 값을 지우며, 완전 무작위(MCAR)이거나 낮은 값이 우선적으로 빠진다(MNAR). 단백체와 어레이의 "
        "지배적 기전이다 [2], [3]. 이 구분을 무시하는 결합 대체는 하위 분석을 편향시킬 수 있다 [26].",
        east,
    )
    add_body(
        doc,
        "대부분의 방법은 한 체제만 다룬다. k-최근접 이웃 [4]과 soft-threshold SVD [5]는 그 층의 칸만 "
        "쓰고 빠진 블록을 복원하지 못한다. 번역 방법 [6]–[8]은 다른 층에서 한 층을 예측하고 타깃 층의 "
        "남은 칸을 버린다. MIMIR [9]가 두 체제를 위한 첫 공유 표현 모형이고, PIMMS [11]는 단백체에 "
        "잡음 제거 자기부호화기 [12]를 적용한다. 직교하는 두 번째 공백은 해석이다. 심층 보간기는 채워진 "
        "행렬을 돌려준다. MOFA/MOFA+ [31], [32]와 cNMF [33]는 이름을 붙이고 감사할 수 있는 비음수 "
        "프로그램을 드러낸다 [10], [34], [35]. 한 네트워크가 두 결측 체제를 처리하면서 그런 프로그램 "
        "수준 출력을 돌려줄 수 있는지가 질문이다.",
        east,
    )
    add_body(
        doc,
        "우리는 MOCHI(Multi-Omics Component-aware Hybrid Imputation)와 TCGA 세 코호트의 통제된 "
        "벤치마크로 두 질문에 답한다 [13], [14]. 기여는 다음이다.",
        east,
    )
    add_body(
        doc,
        "(1) 한 네트워크, 두 추론 경로. 게이트 평균 블록 경로와 Transformer 칸 경로 [17]가 공유/전용 "
        "절반으로 나뉜 오믹스별 자기부호화기를 공유한다. 같은 가중치가 블록 번역과 칸 보간을 처리한다.",
        east,
    )
    add_body(
        doc,
        "(2) 교차 오믹스 융합이 언제 기여하는지를 측정한다. 학습된 모형을 자기 층 자기부호화기만으로 "
        "평가하면 융합은 MCAR에서 작고(−0.003~−0.009) 고결측률 MNAR에서 가장 크다(−0.008~−0.020). "
        "층 내 방법이 실패하는 바로 그 지점이다.",
        east,
    )
    add_body(
        doc,
        "(3) 블록에서는 정확도 중립이고 칸에서는 기전에 조건부인 NMF 채널. 고정 사전(k = 20)이 내용 토큰, "
        "계수 머리, 디코더 출력의 게이트 달린 저랭크 잔차를 공급한다. 잔차는 결측률 30% 이상의 MNAR 오차를 "
        "0.008–0.020 낮추되 RNA와 메틸화에서만 그렇고, MCAR과 특징 487개의 단백질 층은 움직이지 "
        "않는다. 이 이득의 대부분은 교차 오믹스 예측이 아니라 그 층 자신의 계수에서 온다. 계수 머리는 참 프로그램 "
        "가중과 상관 0.67–0.73이다. 스무 성분의 명명된 생물 지도를 주장하지 않는다.",
        east,
    )
    add_body(
        doc,
        "(4) 실제로 있는 표본 크기에서의 공정 비교. 능형 회귀 [21]는 환자 200–440명에서 가장 강한 "
        "블록 번역기이며, 전사체 예측의 선형 기준선 결과와 같다 [27], [28]. 학습 곡선은 아직 내려가고 "
        "있으므로 이는 n에 대한 진술이지 구조에 대한 진술이 아니다. MIMIR 수치는 모두 식별자 기반 "
        "분할이다. 위치 인덱스 분할은 공식 로더가 식별자를 정렬한 뒤 검사 환자를 학습에 섞으며, 그 "
        "인공물은 이 연구의 어떤 방법 간 차이보다 크다 [25].",
        east,
    )

    add_heading_ieee(doc, "II.  관련 연구", 1, east)
    add_heading_ieee(doc, "A.  한 체제만을 위한 보간", 2, east)
    add_body(
        doc,
        "KNN [4]과 softImpute [5]는 발현 행렬의 표준이다. PIMMS [11]는 자기지도 잡음 제거 자기부호화기가 "
        "질량분석 단백체에서 경쟁력이 있음을 보였다. 이들 방법은 한 번도 측정되지 않은 층을 만들지 "
        "못한다. TOBMI [6]는 오믹스 간 이웃을 빌려 빠진 블록을 채우고, OmiTrans [7]와 OmicsNMF [8]는 "
        "번역을 생성으로 본다. Flores 등 [26]은 불완전 데이터 통합기 16개를 정리하고, 오믹스 간 상관을 "
        "모형화하지 않으면 결합 대체가 하위를 편향시키며 대부분 방법이 암묵적으로 큰 n을 요구한다고 적는다.",
        east,
    )
    add_heading_ieee(doc, "B.  두 체제를 위한 공유 표현", 2, east)
    add_body(
        doc,
        "MIMIR [9]는 층별 잡음 제거 자기부호화기와 모달리티 드롭아웃이 있는 공유 좌표를 학습하며 이 "
        "논문의 주된 심층 기준선이다. 우리 구조는 같은 2단계 일정을 따르고 명시적 칸 경로, 공유/전용 "
        "분리, 고정 NMF 층을 더한다. 공식 코드를 쓰며 공개 데이터 로더의 분할 누수를 고친다(IV-G절).",
        east,
    )
    add_heading_ieee(doc, "C.  선형 기준선과 표본 크기", 2, east)
    add_body(
        doc,
        "GTEx·TCGA 표현형 과제에서 l2 정규화 회귀는 비지도 심층 표현과 같거나 나았다 [27]. 2025년 "
        "Nature Methods 벤치마크는 교란 예측 파운데이션 모델이 아직 단순 선형 기준선을 넘지 못한다고 "
        "보고했다 [28]. 깊이가 앞설 수 있다는 가장 가까운 증거는 TDimpute [29]다. 범암종 사전학습 "
        "네트워크는 n이 커질수록 메틸화→RNA 보간이 좋아졌고 Lasso·SVD·TOBMI는 평평했다. 범암종 학습은 "
        "공짜가 아니다. 1만 개 TCGA 종양의 분자 분류는 기원세포가 지배하므로 [30] 통합 모형은 조직을 "
        "교환 가능한 잡음이 아니라 인자로 다뤄야 한다. 우리는 능형 회귀를 일급 기준선으로 보고하고 "
        "범암종 사전학습은 주장하지 않은 채 남은 일로 둔다.",
        east,
    )
    add_heading_ieee(doc, "D.  해석 가능한 성분", 2, east)
    add_body(
        doc,
        "NMF [10]는 부분 기반 프로그램을 만든다. 돌연변이 시그니처 [34]와 cNMF 발현 프로그램 [33]이 "
        "그 부분에 의학적 의미를 붙이는 표준이다. MOFA와 MOFA+ [31], [32]는 요인·오믹스·집단별 분산을 "
        "분해하며 그 자체로 결측 모달리티 기준선이다. Cantini 등 [35]은 NMF 계열이 군집에는 강해도 "
        "개별 요인의 주석이 어렵다고 보였다. 우리 계수 머리는 그 전통의 출력이다. 스무 성분의 Hallmark "
        "농축 지도는 이 원고에 없다.",
        east,
    )
    add_heading_ieee(doc, "E.  보간이 하위 과학을 왜곡할 때", 2, east)
    add_body(
        doc,
        "Hou 등 [36]은 대부분의 단일세포 보간기가 bulk형 재구성은 개선해도 차등발현과 군집은 개선하지 "
        "못한다고 했다. 레이블-프리 단백체에서는 결측률보다 MNAR 비율이 정확도를 지배하고, 보간기 선택이 "
        "FDR과 경로 히트를 바꾼다 [37]. 데이터 자체 구조를 빌리는 방법은 상관을 만들어 낼 수 있다 [38]. "
        "임상역학에서 단일대체는 불확실성을 과소추정하고 MNAR 대체는 실제 연관을 지울 수 있다 [39]. "
        "따라서 z-RMSE뿐 아니라 경로 점수, 군집 회복, 분류 AUROC, Cox C-index [22], [23]를 품질 관리 "
        "지표로 보고하며, 이를 임상 안전의 증명으로 쓰지 않는다.",
        east,
    )

    add_heading_ieee(doc, "III.  방  법", 1, east)
    add_heading_ieee(doc, "A.  코호트와 전처리", 2, east)
    add_body(
        doc,
        "UCSC Xena GDC 허브 [14]에서 TCGA [13] 유방 침윤암(BRCA), 폐 선암(LUAD), 신장 투명세포암(KIRC)을 "
        "받았다. STAR-TPM 발현(log2(TPM+1)), RPPA 단백질, Illumina 450k 메틸화 β를 쓰되 세 분석이 모두 "
        "있는 원발 종양만 남겼다. 환자를 고정 시드로 70/15/15로 나누고, 특징 선택은 학습 분할만으로 "
        "했다(분산 상위 유전자 2,000, CpG 5,000, RPPA 항체 487 전부). 특징은 학습 평균·표준편차로 "
        "z 점수화했다. 원래 비어 있던 칸(RPPA 6.5–23.2%, 메틸화 9.6–11.9%)은 미관측으로 두어 모든 "
        "손실과 지표에서 제외했다. 임상 정보와 전체 생존은 Xena 임상 행렬과 TCGA-CDR [15], Hallmark "
        "집합은 MSigDB v2023.2 [16]다.",
        east,
    )
    add_table(
        doc,
        ["코호트", "n", "학습/검증/검사", "RNA / 단백질 / 메틸화", "단백질 NA", "메틸화 NA"],
        [
            ["BRCA", "631", "441 / 94 / 96", "2000 / 487 / 5000", "6.5%", "11.9%"],
            ["LUAD", "319", "223 / 47 / 49", "2000 / 487 / 5000", "6.6%", "9.6%"],
            ["KIRC", "291", "203 / 43 / 45", "2000 / 487 / 5000", "23.2%", "10.1%"],
        ],
        east=east,
    )
    add_caption(doc, "표 I.  코호트 규모와 자연 결측. 특징 선택은 학습 분할만 사용.", east)

    add_heading_ieee(doc, "B.  모형", 2, east)
    add_body(
        doc,
        "층 m ∈ {단백질, RNA, 메틸화}마다 선형 인코더 E_m과 디코더 D_m을 둔다(은닉 128 / 512 / 256). "
        "은닉 벡터는 공유 절반과 전용 절반으로 나뉜다. 교차 오믹스 계산에는 공유 절반만 들어가고 전용 "
        "절반은 교차 손실의 기울기를 받지 않는다. 인코더가 융합 모듈이 보지 못하는 좌표에 교차 신호를 "
        "숨기지 못하게 하기 위해서다.",
        east,
    )
    add_body(
        doc,
        "공유 절반은 공통 d = 128 좌표로 사영된다. 타깃 층 t의 블록 경로 임베딩 z_t는 관측된 비타깃 "
        "층의 사영된 공유 절반을 softmax 게이트로 평균한 것이다. 칸 경로는 그 평균을 2층 4헤드 "
        "Transformer 인코더 [17](pre-LayerNorm, GELU, 피드포워드 4d, dropout 0.1)로 다듬는다. 토큰은 "
        "관측 층마다 임베딩 하나와 층당 k개의 성분 토큰이다. 블록 경로 제거실험에서 어텐션 이득이 "
        "없어 블록 경로는 평균을 유지한다.",
        east,
    )
    add_body(
        doc,
        "층마다 사전 H_m ∈ ℝ^{k×p_m} (k = 20)을 비음수로 이동시킨 학습 행렬에 scikit-learn "
        "NMF [18] (NNDSVDa 초기화 [19], 500 반복)로 한 번 적합하고 고정한다. 프로필 x는 W = "
        "ReLU((x+shift) H^+)에 대응된다. j번째 내용 토큰은 그 환자의 j번째 성분 기여 E_m(W_j "
        "H_j)를 공유 좌표에 사영한 것으로 새 매개변수를 만들지 않는다. 선형 계수 머리가 관측된 공유 절반에서 "
        "Ŵ_t를 예측한다(관측 층마다 0으로 초기화한 선형 사상 하나, 초기 출력이 코호트 평균 계수 W̄_t가 되게 "
        "하는 고정 오프셋, softplus 출력). 보조 MSE(가중 λ_w = 2)로 학습하며 공유 절반을 기울기를 "
        "끊고 읽는다. 디코더 출력에는 저랭크 잔차 γ_t (W − W̄_t) H_t를 더하고, γ_t는 층마다 하나씩 "
        "학습되는 비음수 게이트다(초기값 0.3). 따라서 Ŵ_t는 예측의 일부이면서 보간된 블록의 프로그램 수준 "
        "설명이다. 잔차가 없는 변형은 제거실험으로 보고한다.",
        east,
    )
    add_body(
        doc,
        "빠진 블록 t에 대해 x̂_t = D_t(T_t(z_t)) + γ_t (Ŵ_t − W̄_t) H_t다. 칸 "
        "결측에서는 환자 자신의 은닉 벡터와 교차 오믹스 은닉 벡터를 h = (ω E_t(x_t) + T_t(z_t)) "
        "/ (ω+1), ω = 10으로 섞고, 그 층 자신의 프로필에서 구한 계수와 예측 계수도 같은 비율로 W = "
        "(ω W_t^own + Ŵ_t) / (ω+1)로 섞어 D_t(h) + γ_t (W − W̄_t) H_t를 "
        "출력하며, 가린 칸만 바꾼다.",
        east,
    )

    add_heading_ieee(doc, "C.  학습", 2, east)
    add_body(
        doc,
        "학습은 학습 분할만 쓴다. 1단계는 세 자기부호화기를 가린 칸 재구성으로 사전학습한다(70 에폭, "
        "검증 손실 조기 종료). 2단계는 전체 모형을 최대 150 에폭(Adam, 학습률 3×10^{−4}, weight decay "
        "10^{−5}, 배치 64, patience 20) 동안 다음 손실로 학습한다.",
        east,
    )
    add_equation(doc, "L = L_recon + λ_loo L_block + λ_cell L_cell + λ_con L_align + λ_w L_W", "1", east)
    add_body(
        doc,
        "L_recon은 자기 층 가린 칸 재구성(배치마다 관측 칸의 15%를 가림; 가린 칸 MSE와 전체 MSE의 "
        "α = 0.5 혼합)이다. L_block은 층 드롭아웃(확률 0.4)을 둔 한 층 제외 번역 오차, L_cell은 칸 "
        "경로의 가린 칸 오차, L_align은 사영된 공유 절반 사이의 대칭 InfoNCE [20](온도 0.1)다. 가중은 "
        "사전에 λ_loo = 1.5, λ_cell = 1, λ_con = 0.2, λ_w = 2로 고정했다. 시제품의 출력 공간 NMF "
        "정규화와 적대 항은 이득이 없어 0으로 두었다. 잔차 게이트 γ_t는 학습률 10^{−2}를 쓰고 weight "
        "decay를 적용하지 않는다. 모형 선택은 검증 집합 30% MCAR 칸 오차다. 모든 "
        "설정을 시드 0, 1, 2로 학습했고 시드 s의 1단계 자기부호화기를 그 시드 사다리가 공유한다. "
        "NVIDIA RTX A6000 한 장에서 한 번 학습에 2–6분이 걸린다.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "D.  기준선과 평가", 2, east)
    add_body(
        doc,
        "모든 방법은 같은 분할, 같은 z 점수, 같은 마스크를 본다. 기준선은 평균 대치, KNN(k = 10) [4], "
        "층 내 및 연결 행렬 softImpute(rank 20) [5], 다출력 RidgeCV 1→1·2→1 [21], TOBMI(k = 10) [6], "
        "PIMMS-DAE [11], 저자 기본값의 BRCA OmicsNMF·OmiTrans [7], [8], 저자 일정(70+120 에폭)의 "
        "MIMIR [9]다. MIMIR 분할은 식별자로 넘기고 집합 분리를 단언한다.",
        east,
    )
    add_body(
        doc,
        "블록 결측은 모든 검사 환자의 한 층을 통째로 제거한다. 칸 결측은 관측 칸의 비율 "
        "r ∈ {0.1, 0.3, 0.5, 0.7, 0.9}를 균등(MCAR) 또는 낮은 값 순위에 비례(MNAR; MIMIR 기전)하게 "
        "가리며 마스크 시드는 3개다. 인위적으로 가린, 원래 관측된 칸만 채점한다. 주 지표는 평균 대치가 "
        "약 1이 되도록 정규화한 z-RMSE다. MOCHI 값은 세 학습 시드(칸 체제에서는 세 마스크 시드도)의 "
        "평균 ± 표준편차다.",
        east,
    )
    add_body(
        doc,
        "보간된 RNA 블록의 생물 보존: Hallmark 경로 점수의 Spearman 상관과 SD 비 [16], k-means "
        "분할의 adjusted Rand index(k = 2…5) [22], ER 차등발현 회복(BRCA). 임상 유용성: ER, HER2, "
        "basal-like, luminal A/B(BRCA)와 병기 III 이상(전 코호트)의 로지스틱 회귀를 참 학습 블록으로 "
        "학습한 뒤 보간된 검증+검사 환자에 적용한다(AUROC, 1,000회 부트스트랩). 생존: 참 학습 데이터의 "
        "주성분 15개에 Cox를 적합하고 한 블록이 보간된 검사 환자에 적용한다(Harrell's C) [23]. 블록 "
        "경로 모형을 학습 환자 100/200/300명으로 다시 학습하고 전체 검사 분할로 평가했다.",
        east,
    )

    add_heading_ieee(doc, "IV.  결  과", 1, east)
    add_heading_ieee(doc, "A.  블록 번역: MOCHI와 MIMIR는 0.01 안, Ridge가 앞선다", 2, east)
    add_table(
        doc,
        ["코호트", "Ridge 2→1", "MIMIR", "MOCHI", "잔차 없음", "평균 대치"],
        [
            ["BRCA", "0.818", "0.830", "0.837 ± 0.005", "0.836 ± 0.012", "0.986"],
            ["LUAD", "0.836", "0.848", "0.846 ± 0.004", "0.844 ± 0.006", "1.012"],
            ["KIRC", "0.856", "0.868", "0.878 ± 0.012", "0.868 ± 0.006", "1.020"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 II.  블록 결측 번역, 검사 z-RMSE(단백질·RNA·메틸화 평균). MOCHI는 세 시드 평균 ± 표준편차. "
        "잔차 없음은 NMF 잔차를 뺀 MOCHI. "
        "낮을수록 좋다. 층별 전체 행렬은 보충 표 S1.",
        east,
    )
    add_figure(doc, FIG / "fig_block_bars.png", 3.35)
    add_caption(doc, "그림 1.  코호트·타깃 층별 블록 결측 오차(검사 z-RMSE; 막대 = 시드 표준편차). 점선: 평균 대치.", east)
    add_body(
        doc,
        "표 II와 그림 1이 블록 번역을 요약한다. 두 공유 좌표 심층 모형은 가깝다. MOCHI 0.837 ± "
        "0.005 / 0.846 ± 0.004 / 0.878 ± 0.012, MIMIR 0.830 / 0.848 / "
        "0.868. 타깃은 나눈다. MOCHI는 모든 코호트에서 단백질이 낫고(0.907 대 0.911, 0.914 대 "
        "0.924, 0.946 대 0.950) MIMIR는 RNA가 낫다. NMF 잔차는 블록에 도움이 되지 않는다. "
        "잔차가 없으면 MOCHI는 BRCA와 LUAD에서 0.001–0.002, KIRC에서 0.010 낮으며 "
        "KIRC의 차이는 시드 표준편차 안이다. Ridge 2→1이 모든 코호트에서 평균이 가장 낮고(0.818, "
        "0.836, 0.856) MOCHI보다 0.019 / 0.010 / 0.022 앞선다(시드 표준편차 0.005 "
        "/ 0.004 / 0.012). RNA만 쓰는 Ridge 1→1이 단백질 번역의 최저(0.870 / 0.895 "
        "/ 0.921)다. 환자 수백 명, 타깃 487–5,000개의 오믹스 전체 번역은 축소 추정량이 이미 푸는 "
        "문제다 [21], [24], [27]. 심층 모형이 매개변수를 값하게 쓰는 곳은 칸 보간(IV-B절)이다. "
        "번역기는 타깃 층의 관측 칸을 쓰지 못해 0.16–0.17 뒤진다. 나머지 심층 기준선은 더 나쁘다. "
        "OmiTrans 0.869, OmicsNMF 0.907(BRCA만), PIMMS-DAE 0.912–0.954, "
        "TOBMI 0.908–0.952. softImpute-concat은 단백질 블록에서 "
        "실패한다(1.86–2.08). 빠진 블록에는 앵커가 없기 때문이다.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "B.  칸 보간", 2, east)
    add_table(
        doc,
        ["설정", "Ridge 2→1", "MIMIR", "MOCHI", "잔차 없음", "AE만"],
        [
            ["BRCA MCAR 30%", "0.834", "0.680", "0.665 ± 0.002", "0.665", "0.669"],
            ["LUAD MCAR 30%", "0.851", "0.698", "0.684 ± 0.005", "0.686", "0.690"],
            ["KIRC MCAR 30%", "0.868", "0.721", "0.710 ± 0.005", "0.710", "0.715"],
            ["BRCA MNAR 30%", "0.780", "0.686", "0.674 ± 0.003", "0.685", "0.681"],
            ["LUAD MNAR 30%", "0.791", "0.696", "0.688 ± 0.003", "0.700", "0.698"],
            ["KIRC MNAR 30%", "0.788", "0.706", "0.707 ± 0.007", "0.715", "0.713"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 III.  칸 결측 30% z-RMSE, 층 평균. 잔차 없음은 NMF 잔차를 뺀 MOCHI. AE만은 전체 모형에서 "
        "추론 시 교차 오믹스 융합을 끈 것이다. 층별 전체는 보충 표 S2.",
        east,
    )
    add_figure(doc, FIG / "fig_cell_rate_curves.png", 3.35)
    add_caption(doc, "그림 2.  MCAR(위)·MNAR(아래)에서 결측률에 따른 칸 오차, 층 평균.", east)
    add_body(
        doc,
        "MCAR에서 MOCHI는 결측률 30%와 50%에서 세 코호트 모두 가장 정확하다(표 III, 그림 2). "
        "30%에서 0.665 ± 0.002, 0.684 ± 0.005, 0.710 ± 0.005이고 MIMIR는 "
        "0.680, 0.698, 0.721이다. MIMIR와의 격차는 50–70%에서 0.020–0.024로 "
        "커지고(BRCA 70%: 0.804 대 0.825) 90%에서도 0.010–0.014다. 10%에서는 동률이다. "
        "번역 전용 방법은 타깃 층의 칸을 버리므로 모든 결측률에서 뒤진다. 층 내 방법은 30–50%에서 뒤지지만, "
        "70–90%에서는 완전 관측된 학습 행에 고정한 연결 행렬 softImpute가 가장 덜 무너져 두 심층 "
        "모형보다 낮다(0.751–0.816 대 MOCHI 0.804–0.957).",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "MNAR에서 MOCHI는 30%에서 BRCA(0.674 대 0.686)와 LUAD(0.688 대 0.696)에서 "
        "MIMIR보다 낮고 KIRC는 동률이다(0.707 대 0.706). 50–90%에서는 세 코호트 모두 "
        "0.005–0.016 낮다. 10%에서는 MIMIR가 0.006–0.017 낮다. NMF 잔차가 없으면 "
        "MOCHI는 30%에서 BRCA만 MIMIR와 동률이고 LUAD와 KIRC에서 0.004, 0.009 "
        "뒤진다(IV-D절). 층 내 기준선은 70–90%에서 급격히 무너지지만(softImpute-concat "
        "0.95–1.43, KNN 1.3–2.0) 교차 오믹스 모형은 칸의 90%를 지워도 0.81 아래에 머문다. "
        "다른 층이 환자의 위치를 계속 제약한다.",
        east,
    )

    add_heading_ieee(doc, "C.  칸 이득의 출처", 2, east)
    add_figure(doc, FIG / "fig_cell_ladder.png", 3.35)
    add_caption(doc, "그림 3.  짝지은 칸 경로 사다리(c0 게이트 평균 → c1 + 어텐션 → c2 + 내용 토큰).", east)
    add_body(
        doc,
        "시드마다 1단계 자기부호화기를 공유하는 짝지은 사다리(그림 3)가 이득의 출처를 가른다. 사다리는 "
        "모형의 마지막 단계인 NMF 잔차 없이 학습했다(IV-D절). 게이트 "
        "평균을 Transformer로 바꾸면(c1 − c0) 45개 짝 중 40개에서 오차가 줄고, 결측률 30% 이상이면 "
        "3/3 시드에서 준다. 효과는 30%에서 −0.003~−0.004, 70–90%에서 −0.011~−0.016으로 커진다. 10%에서는 "
        "차분이 없다. 스칼라 토큰을 내용 토큰으로 바꾸는 것(c2 − c1)은 측정 가능한 효과가 없다(|Δ| ≤ 0.005). "
        "칸 체제가 쓰는 것은 토큰 내용이 아니라 어텐션 경로다.",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "같은 학습 모형을 자기 층 경로만으로 평가하면 융합이 분리된다(표 III의 AE만). 융합은 MCAR에서 "
        "−0.003~−0.009, MNAR에서 −0.006~−0.020이며 MNAR 50–90%에서 가장 크다. "
        "기준선과의 나머지 격차는 층 내 잡음 제거기다. 따라서 MOCHI의 칸 정확도는 강한 층 내 경로와, 층 내 "
        "방법이 무너지는 지점에서 가장 커지는 작지만 기전 의존적인 교차 오믹스 보정의 합이다.",
        east,
    )

    add_heading_ieee(doc, "D.  NMF 채널", 2, east)
    add_table(
        doc,
        ["코호트", "블록, 7가지", "MNAR 30% 보조만", "MNAR 30% 잔차"],
        [
            ["BRCA", "0.847–0.850", "0.688", "0.672"],
            ["LUAD", "0.857–0.861", "0.705", "0.684"],
            ["KIRC", "0.886–0.890", "0.719", "0.702"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 IV.  블록 경로 모형의 NMF 채널 제거실험(3 시드). 블록 평균은 0.003 안에 모인다. 잔차 가지는 "
        "칸 손실 없이 학습됐다.",
        east,
    )
    add_body(
        doc,
        "계수 머리 손실, 출력 공간 정규화, 토큰을 빼거나 잔차를 더해도 블록 번역은 시드 표준편차 안에서 "
        "같다(표 IV). NMF 사전지식은 블록에서 비용도 이득도 없다. 칸 체제에서 잔차 가지는 MNAR 30%에서 "
        "보조 전용 가지보다 0.016–0.021 낫고, 칸 손실 없이 학습됐는데도 그렇다. MCAR에서는 모든 가지가 "
        "0.003 안이다.",
        east,
        first_indent=False,
    )
    add_body(
        doc,
        "전체 모형은 칸 손실로 학습한 모형에 같은 잔차를 더한 것이고, 표 II와 III의 잔차 없음 열이 그 "
        "제거실험이다. 같은 분할이 나타난다. MCAR은 그대로다(30%에서 0.002 안, 모든 결측률에서 "
        "−0.003~+0.006). MNAR 30% 평균은 0.011 / 0.012 / 0.008(BRCA / LUAD "
        "/ KIRC) 낮아지고 50–90%에서는 0.008–0.020 낮아진다. 10%에서는 잔차가 "
        "0.001–0.004의 비용이 된다. 감소는 메틸화(−0.018 / −0.024 / −0.016)와 "
        "RNA(−0.015 / −0.011 / −0.018)에만 있고 단백질(487 특징)은 −0.002 / "
        "−0.002 / +0.006이다. 학습된 게이트도 같다. γ_t는 초기값 0.3에서 단백질 0.22–0.29, "
        "RNA 0.47–0.64, 메틸화 0.57–0.64로 수렴한다. 블록에서 잔차는 BRCA와 LUAD에서 중립이고 "
        "KIRC에서 0.010의 비용이 있으나 시드 표준편차 안이다.",
        east,
    )
    add_body(
        doc,
        "자기 층 경로만으로 평가하면 이득의 출처가 드러난다(보충 표 S2). 잔차가 있으면 그 경로는 MNAR "
        "30%에서 0.014–0.015, 50–90%에서 0.012–0.022 낮고 MCAR에서는 같다. 따라서 "
        "MNAR 이득의 대부분은 교차 오믹스 예측 Ŵ_t가 아니라 그 층 자신의 관측 칸에서 구한 계수, 즉 층 내 "
        "저랭크 사전지식에서 온다. 융합은 30%에서 0.007–0.010을 더 보탠다. 검증 분할에서도 기전별·층별 "
        "분할이 같다(보충 표 S7). 잔차는 검사 분할 제거실험을 돌린 뒤 마지막으로 더한 구성 요소다. 조기 종료는 "
        "검증 MCAR만 썼으므로 검증 분할의 MNAR 비교는 선택 기준과 독립이다. MNAR에서는 관측 칸이 프로필의 "
        "편향된 표본이라 저랭크 비음수 구조가 빠진 정보를 채우고, MCAR에서는 관측 칸이 이미 공정한 표본이다. "
        "단백질은 처음부터 저차원이다.",
        east,
    )
    add_body(
        doc,
        "계수 머리는 보간된 모든 블록에 비음수 프로그램 가중 20개를 돌려준다. 선택된 에폭의 학습 배치에서 참 "
        "계수와의 성분별 상관은 0.67–0.73이다(머리를 보조 손실로만 학습하는 잔차 없는 변형은 "
        "0.73–0.83). 회복 가능한 출력이지, 아직 명명된 생물 지도는 아니다 [33]–[35].",
        east,
    )

    add_heading_ieee(doc, "E.  학습 표본 수", 2, east)
    add_figure(doc, FIG / "fig_nsweep.png", 3.35)
    add_caption(doc, "그림 4.  학습 환자 수에 따른 블록 번역 오차(세 타깃 평균; 막대 = 시드 표준편차).", east)
    add_body(
        doc,
        "블록 경로를 환자 100, 200, 300명으로 다시 학습하면(그림 4) 정체가 없다. BRCA 평균은 0.881"
        "(n = 100)에서 0.855, 0.840, 0.830(n = 441)으로, 100→200에서 두 배마다 약 −0.025, 300→441에서 "
        "−0.010이다. LUAD와 KIRC도 전체 223·203명에서 같은 곡선이다(0.895 → 0.845, 0.895 → 0.862). "
        "시드 표준편차는 0.001–0.006이다. RNA와 메틸화가 가장 많이 좋아지고 단백질이 가장 적다"
        "(0.921 → 0.905). 표본 한계가 아니라 약한 전사체–단백질 지도 [24]와 맞다. 능형 회귀가 두 심층 "
        "모형과 같다는 것은 이 n에 대한 진술이다. 범암종 사전학습 [29], [30]이 곡선을 꺾는지는 여기서 "
        "답하지 않는다.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "F.  보간된 블록의 생물·임상 품질", 2, east)
    add_table(
        doc,
        ["코호트", "방법", "경로 r", "SD 비", "ARI"],
        [
            ["BRCA", "Ridge 2→1", "0.717", "0.756", "0.497"],
            ["BRCA", "MIMIR", "0.710", "0.801", "0.479"],
            ["BRCA", "MOCHI", "0.676 ± 0.025", "0.890 ± 0.038", "0.408 ± 0.131"],
            ["LUAD", "Ridge 2→1", "0.725", "0.605", "0.255"],
            ["LUAD", "MIMIR", "0.728", "0.704", "0.318"],
            ["LUAD", "MOCHI", "0.723 ± 0.011", "0.782 ± 0.019", "0.262 ± 0.036"],
            ["KIRC", "Ridge 2→1", "0.662", "0.636", "0.341"],
            ["KIRC", "MIMIR", "0.663", "0.714", "0.310"],
            ["KIRC", "MOCHI", "0.626 ± 0.004", "0.806 ± 0.050", "0.257 ± 0.012"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 V.  보간된 RNA 블록의 생물 보존(검사). 경로 r: Hallmark 점수의 Spearman 상관; SD 비: 참 "
        "블록 대비 진폭; ARI: k = 2–5 평균 adjusted Rand index.",
        east,
    )
    add_body(
        doc,
        "모든 교차 오믹스 방법이 경로 순서를 비슷한 정도로 회복한다(표 V). MOCHI는 BRCA와 KIRC에서 "
        "Ridge·MIMIR보다 0.03–0.04 낮다. 갈리는 곳은 진폭이다. Ridge는 Hallmark SD를 "
        "참값의 0.61–0.76으로, MIMIR는 0.70–0.80으로, MOCHI는 0.78–0.89로(NMF 잔차가 "
        "없으면 0.70–0.79) 압축한다. NMF 채널이 전혀 없는 변형도 진폭을 잘 지키며(0.76–0.93), 이 "
        "변형과 MOCHI는 둘 다 BRCA 군집이 불안정하다(ARI 0.38 ± 0.12, 0.41 ± 0.13). "
        "진폭이 좋다는 것이 구조가 좋다는 증거는 아니다. 비지도 군집은 부분적으로만 회복된다(BRCA에서 Ridge와 "
        "MIMIR의 ARI 0.48–0.50, LUAD/KIRC 0.26–0.34). ER 차등발현 재현율은 "
        "97–98%이고 효과 크기는 부풀어 있다(비 1.14–1.26). 군 내 분산 수축의 알려진 결과다 [36], "
        "[38]. 일관되게 우월한 방법은 없다.",
        east,
        first_indent=False,
    )
    add_table(
        doc,
        ["과제 (블록)", "오라클", "Ridge", "MIMIR", "MOCHI"],
        [
            ["BRCA ER (단백질)", "0.906", "0.922", "0.925", "0.927 ± 0.005"],
            ["BRCA Basal (임의)", "1.00", "1.00", "1.00", "1.00"],
            ["BRCA LumAB (RNA)", "0.939", "0.858", "0.867", "0.851 ± 0.011"],
            ["LUAD 병기 (RNA)", "0.497", "0.546", "0.542", "0.549 ± 0.006"],
            ["KIRC 병기 (RNA)", "0.704", "0.767", "0.740", "0.725 ± 0.005"],
            ["BRCA 생존, RNA 결측*", "0.677", "0.643", "0.657", "0.645 ± 0.006"],
            ["LUAD 생존, RNA 결측*", "0.582", "0.579", "0.582", "0.590 ± 0.002"],
            ["KIRC 생존, RNA 결측*", "0.643", "0.604", "0.614", "0.612 ± 0.002"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 VI.  하위 점검. 참 학습 블록으로 학습한 분류기의 AUROC; *RNA 블록을 보간했을 때의 보류 "
        "Harrell's C(평균 대치: 0.632 / 0.524 / 0.594). 오라클 = 측정 블록.",
        east,
    )
    add_body(
        doc,
        "참 데이터로 학습한 분류기를 보간 블록에 적용하면, 양성이 충분한 모든 과제에서 오라클의 "
        "부트스트랩 구간 안에 있다(표 VI). 보간된 단백질의 ER은 0.927 ± 0.005 대 측정 0.906이고, "
        "basal-like는 어느 보간 층에서든 AUROC 1.00이다. 평균 대치는 0.5다. 안전 주장을 지지하지 않는 "
        "과제가 둘이다. 보간된 RNA의 luminal A/B는 오라클 0.939에서 MOCHI 0.851, Ridge 0.858로 떨어진다. "
        "RMSE가 낮아도 가는 아형 경계는 흐려질 수 있다 [36]. LUAD 병기(94명 중 양성 18명)는 측정이든 "
        "보간이든 어느 블록으로도 예측되지 않는다(0.44–0.60). 실패는 보간기가 아니라 라벨에 있다.",
        east,
    )
    add_body(
        doc,
        "단백질이나 메틸화가 보간되면 평균 대치를 포함한 모든 방법이 완전 관측 Cox와 같다(BRCA 보류: "
        "0.68–0.69). 생존 신호는 RNA에 있다. RNA가 보간되면 평균 대치는 C-index를 0.632 / 0.524 / 0.594로 "
        "떨어뜨리고 모든 교차 오믹스 보간기가 대부분을 회복한다(MOCHI 0.645 ± 0.006, 0.590 ± 0.002, "
        "0.612 ± 0.002). 관측 데이터의 0.04 안이다. MOCHI·MIMIR·Ridge의 차이는 0.014 이하다. "
        "이 점검은 채워진 행렬이 미리 정한 하위 쓰임을 왜곡하는지를 묻는다 [39], [40]. UMAP 지도도 "
        "아니고, 보간 값이 임의의 이차 분석에 안전하다는 주장도 아니다.",
        east,
    )

    add_heading_ieee(doc, "G.  공정 비교 감사", 2, east)
    add_table(
        doc,
        ["코호트", "MIMIR 누수, 블록", "MIMIR 수정, 블록", "MCAR 30% 누수 / 수정"],
        [
            ["BRCA", "0.715", "0.830", "0.638 / 0.682"],
            ["LUAD", "0.719", "0.848", "— / 0.696"],
            ["KIRC", "—", "0.868", "— / 0.727"],
        ],
        east=east,
    )
    add_caption(
        doc,
        "표 VII.  공식 MIMIR 로더에서 식별자 기반 분할의 효과. BRCA 누수 분할은 검사 96명 중 61명을 학습에 넣었다.",
        east,
    )
    add_body(
        doc,
        "MIMIR의 MultiOmicDataset은 표본 식별자를 정렬한다. 분할을 위치 인덱스 범위로 넘기면 정렬 뒤 "
        "검사 환자가 학습에 섞인다(BRCA 검사 96명 중 61명). 생기는 0.04–0.12 z-RMSE 인공물은 이 연구의 "
        "어떤 방법 간 차이보다 크다(표 VII) [25]. 위의 MIMIR 수치는 모두 식별자 대응을 쓴다. 공식 로더는 "
        "위치 분할을 쓰는 어떤 벤치마크에서도 같은 오류를 재현하기 쉽게 만든다.",
        east,
        first_indent=False,
    )

    add_heading_ieee(doc, "V.  고  찰", 1, east)
    add_heading_ieee(doc, "A.  블록에서 능형 회귀가 이기면 왜 심층 모형인가", 2, east)
    add_body(
        doc,
        "Ridge 2→1은 우리가 지금 학습할 수 있는 모든 코호트에서 가장 강한 블록 번역기다. 이 결과는 "
        "창피가 아니고, 존재하지 않는 더 큰 코호트를 구조의 주된 정당화로 끌어올 면허도 아니다 "
        "[27], [28]. 정당화는 다른 체제에 있다. 능형 번역기는 타깃 층의 남은 칸을 보지 않는다. 칸 "
        "MCAR에서 그 비용은 z-RMSE 0.16–0.17이다(표 III). RPPA 항체의 30%가 빠진 임상 행렬이 흔한 "
        "경우이고, 한 환자의 RPPA 분석 전체가 없는 행렬이 극단이다. 배포되는 모형 하나는 둘을 해야 "
        "한다. MOCHI가 그 모형이다. 빠진 블록만 있고 n이 수백 명이면 추천 번역기는 여전히 능형 회귀다.",
        east,
    )
    add_body(
        doc,
        "그림 4는 쓸 수 있는 가장 큰 학습 집합에서도 블록 오차가 내려가고 있음을 보여 주므로, 심층 "
        "대 선형 번역기의 순위는 n과 함께 바뀔 수 있다. TDimpute [29]는 범암종 사전학습이 "
        "메틸화→RNA에서 그 변화를 만들 수 있다는 출판된 존재 증명이다. 우리는 그 실험을 하지 않았다. "
        "TCGA를 묶는 것 [30]은 기원세포가 지배하는 조직을 섞으며 명시적 조직 인자가 필요하다. 그 "
        "실험이 있기 전에는 깊이가 블록에서 능형 회귀를 앞선다고 주장하지 않는다.",
        east,
    )

    add_heading_ieee(doc, "B.  NMF 층은 무엇을 위한가", 2, east)
    add_body(
        doc,
        "NMF 층은 두 가지 일을 한다. 출력으로서는 블록에서 공짜이고(표 IV) 데이터 적합 계수와 상관 "
        "0.67–0.73인 비음수 프로그램 가중 20개를 돌려준다. 잔차로서는 조건부 귀납 편향이다. 관측 칸이 고차원 "
        "층의 편향된 표본일 때만 오차를 0.008–0.020 낮추며, 그 이득의 대부분은 교차 오믹스 예측이 아니라 그 "
        "층 자신의 계수에서 온다. 잔차를 모형에 두는 이유는 이득이 검증 분할에서 재현되고 비용이 작기 "
        "때문이다(KIRC 블록에서 시드 표준편차 안의 0.010, MNAR 10%에서 0.001–0.004). 이는 "
        "여전히 기전이지 헤드라인 정확도 주장이 아니다. MCAR과 단백질 층은 움직이지 않는다.",
        east,
    )
    add_body(
        doc,
        "저널급 해석 분석은 cNMF가 발현 프로그램에 [33], 돌연변이 시그니처 NMF가 노출에 [34], "
        "MOFA가 분산과 농축으로 요인에 [31], [32] 이름을 붙이는 방식으로 그 프로그램에 이름을 붙이고, "
        "Cantini식 선택성 [35]으로 점수를 매길 것이다. 우리는 그 분석을 하지 않았다. 따라서 토큰이 "
        "특정 환자의 빠진 값이 그렇게 채워진 의학적 이유를 설명한다고 쓰지 않는다. 계수 머리는 그 "
        "분석을 가능하게 하지, 대체하지 않는다.",
        east,
    )

    add_heading_ieee(doc, "C.  RMSE를 넘어서는 품질 관리", 2, east)
    add_body(
        doc,
        "재구성 오차는 채워진 행렬을 써도 된다는 면허가 아니다 [36]–[39]. 그래서 경로 순서와 진폭, "
        "군집 회복, 미리 학습한 분류기 AUROC, Cox C-index를 통합 점검으로 보고한다. 지지하는 진술은 "
        "제한적이다. ER, HER2, basal-like, KIRC 병기, 그리고 RNA가 빠진 블록일 때의 생존에서 MOCHI는 "
        "MIMIR·능형 회귀와 함께 오라클 구간에 있고 평균 대치는 그렇지 않다. QC 절이 남겨야 하는 부정 "
        "진술도 둘이다. 보간된 RNA는 luminal A/B를 흐린다(오라클 0.939 → 0.851). LUAD 병기는 이 n에서 "
        "분자 라벨이 아니다. UMAP/매니폴드 일치 그림도, 치환 기반 차등발현 위양성 검사 [38]도 없다. "
        "다음 QC 항목이지, 보고하는 결과가 아니다.",
        east,
    )

    add_heading_ieee(doc, "D.  외부 평가", 2, east)
    add_body(
        doc,
        "이 논문의 모든 숫자는 TCGA 70/15/15 분할이다. 내부 평가다 [40], [41]. 암종 셋은 조직에 대한 "
        "약한 내부–외부 점검이지 독립 코호트의 대체물이 아니다. ccRCC·유방암·폐선암의 CPTAC 단백유전체 "
        "연구 [42]–[44]가 다음 검사로 자연스럽다. 단백질 플랫폼이 다르고(질량분석 대 RPPA 항체 487개 "
        "[44]) 제로샷 주장 전에 배치 진단이 필요하다 [46]. ICGC/PCAWG [45]는 TCGA 공여자와 겹치므로 "
        "외부 RNA 평가는 그 공여자를 빼야 한다. 이는 한계로 적으며, 계획된 결과로 적지 않는다.",
        east,
    )

    add_heading_ieee(doc, "VI.  결  론", 1, east)
    add_body(
        doc,
        "MOCHI는 다중 오믹스 코호트에 나타나는 두 결측 체제를 위한 하나의 네트워크다. TCGA 암 세 종에서 "
        "MCAR 30–50% 칸 보간의 가장 정확한 방법이고, MNAR 30% 이상에서 누수를 고친 MIMIR와 같거나 "
        "낮으며 블록에서는 0.01 안에 있고, 있는 표본 크기에서는 블록 번역에서 능형 회귀에 진다. 교차 오믹스 "
        "융합과 저랭크 NMF 잔차는 각각 관측 칸이 편향된 표본일 때만 돕는다. NMF 머리는 프로그램 수준 출력을 "
        "돌려준다. 보간된 블록은 미리 정한 짧은 생물·임상 점검을 통과하고 더 가는 아형 경계에서는 실패한다. 남은 "
        "실험은 명명된 성분 지도, 범암종 사전학습, 독립 CPTAC 평가다.",
        east,
    )

    add_heading_ieee(doc, "참  고  문  헌", 1, east)
    for ref in REFS:
        add_ref(doc, ref, east=east)


def _count_words_approx(doc):
    n = 0
    for p in doc.paragraphs:
        n += len(p.text.split())
    return n


def main():
    out_en = HERE / "MOCHI_JBHI_EN.docx"
    out_ko = HERE / "MOCHI_JBHI_KO.docx"

    doc_en = new_document(east_font="Times New Roman")
    write_en(doc_en)
    doc_en.save(out_en)

    doc_ko = new_document(east_font="Batang")
    write_ko(doc_ko)
    doc_ko.save(out_ko)

    print(f"saved {out_en}  (~{ _count_words_approx(doc_en) } words, {len(doc_en.paragraphs)} paras)")
    print(f"saved {out_ko}  (~{ _count_words_approx(doc_ko) } words, {len(doc_ko.paragraphs)} paras)")
    print("JBHI: regular paper, IEEE single-spaced double-column, abstract ≤ 250 words,")
    print("max 14 pages including supplement; mandatory charges after 8 pages.")
    print("https://www.embs.org/jbhi/prepare-and-submit-your-manuscript/")


if __name__ == "__main__":
    main()
