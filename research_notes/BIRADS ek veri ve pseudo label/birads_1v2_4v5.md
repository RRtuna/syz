# BI-RADS 1 vs 2 and 4 vs 5 discrimination in deep-learning mammography (plus 2024-2026 findings)

Scope: methods that specifically help BI-RADS 1 vs 2 and 4 vs 5 in breast-level classification, the inter-reader ceiling, per-class benchmarks (VinDr, EMBED, TEKNOFEST/MammosighTR), bilateral comparison, and techniques beyond what this project already tried (Mammo-CLIP B2 init, EMA, 1280x640, density aux, EMD, Sinkhorn, ensemble). Research was capped at about 20 tool calls, so several leads stayed unverified. Those are listed under Gaps.

## Q1. What is the inter-reader agreement for BI-RADS 1 vs 2 and 4 vs 5 (the ceiling for any model)?

### Takeaway
No source reported a pairwise kappa for 1 vs 2 or 4 vs 5 on mammography. Agreement on the BI-RADS final assessment is low to moderate (kappa about 0.28-0.56) for general readers and 0.85 for MammosighTR's curated consensus labels. Merging categories 1 and 2 raises agreement only a little, so 1 vs 2 is close to arbitrary between readers. For 4 vs 5, the descriptors that separate the two categories (shape, margin, calcification morphology) have only fair-to-moderate kappa (0.28-0.50).

### Cited Findings
- Berg et al. 2000 (AJR): five mammographers, 103 screening mammograms (30 with cancer). Final-assessment kappa was 0.37. Mass shape kappa was 0.28, microcalcification morphology about 0.36 and distribution 0.47. Management was "highly variable": grouping 0/4/5 against 1-3 gave agreement on only 47 of 86 lesions (55%). — [abstract index](https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/72106585); [synapsesocial](https://synapsesocial.com/papers/W1860760959)
- Lazarus et al. 2006 (Radiology): final-assessment kappa 0.28. Kappa was 0.48 for mass shape, 0.48 for margin and 0.50 for calcification distribution. PPV was 53% for category 4C and 91% for category 5. — [PubMed 16569780](https://pubmed.ncbi.nlm.nih.gov/16569780/)
- Elmore et al. 1998: agreement on the five assessment categories was moderate, with kappa 0.46 in cancer-present cases and 0.56 in cancer-absent cases. — [PubMed 9839520](https://www.pubmed.ncbi.nlm.nih.gov/9839520/)
- Colombian reader study: BI-RADS kappa was 0.21. Merging categories I and II raised agreement to 75.3% but kappa only to 0.26. — [encolombia](https://encolombia.com/medicina/revistas-medicas/academedicina/va121/concordancia-medicos-radiologos/)
- Iranian double-reading study: 30 of 183 discordant breasts (16.4%) were 1-vs-2 disagreements. The authors did not count these as significant because both categories are negative. Positive-vs-negative kappa was 0.78. — [PMC3767012](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3767012/)
- MammosighTR (Koç, Karakaş, Sezer, Radiology: AI 2025, e240841):
  - Labeling: 19 radiologists. Two primary readers, then six senior validators, then a final senior adjudicator. All were blinded to prior BI-RADS and histopathology. The highest-risk finding sets the label.
  - Agreement on a 1,000-case subset: Fleiss' kappa 0.85 for BI-RADS category, 0.74 for density, 0.81 for quadrant. Lower for heterogeneously dense breasts (0.68) and central lesions (0.69).
  - Implants were excluded. 39.4% of cases are BI-RADS 4-5, enriched with biopsy-confirmed cases.
  - — [HealthManagement summary](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms); [acikveri](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- Ultrasound only (not mammography): DIOS study kappa was 0.71 for BI-RADS 4 and 0.84 for BI-RADS 5. A Mexican US study found moderate-to-good agreement in categories 4 and 5, with variability in the subcategories. — [GMS 2009](https://www.egms.de/static/en/meetings/gmds2009/09gmds043.shtml); [UAQ thesis](https://ri-ng.uaq.mx/bitstream/123456789/13067/1/MEESN-329543.pdf)

### Inferences
- The MammosighTR kappa of 0.85 is a multi-category figure on a consensus-curated set. Agreement is probably high for the 0/1-2/4-5 grouping, but nothing published gives a separate figure for 1 vs 2 or for 4 vs 5. The competition test set is probably drawn from the same consensus labels, so its label noise is likely lower than in the general-reader literature. Within-pair confusion is still likely the dominant error.
- Our holdout errors are concentrated in 2→1 (198 of 494 errors) and 4↔5, which matches where readers disagree most. Some of that error is probably label noise, not a lack of model capacity.
- Category 5 has a PPV of 91% against 53% for 4C. Malignancy certainty is therefore the axis that separates 4 from 5. A model that predicts "how malignant does this look" (auxiliary malignancy or biopsy target, if available) should help more on 4 vs 5 than generic features do.

### Gaps
- I found no mammography kappa specifically for 1 vs 2 or for 4 vs 5. A full-text check of Lazarus 2006 and Berg 2000 for their category-confusion tables is still needed.
- MammosighTR does not publish separate agreement figures for 1 vs 2 or 4 vs 5, as far as the summary shows.

## Q2. Which architectures and papers report the best per-class performance on BI-RADS 2 and 4/5 (VinDr, EMBED, KAU-BCMD, TEKNOFEST/MammosighTR)? What did TEKNOFEST winners do?

### Takeaway
Published 5-class breast-level BI-RADS macro F1 on VinDr-Mammo is only about 0.55-0.59. On TEKNOFEST 2023 data, 3-class macro F1 is about 0.70. Our holdout of about 0.68-0.71 on 4 classes is already competitive with the literature. No TEKNOFEST winning method is publicly documented. The only public 2nd-place repo used YOLO-crop plus a YOLO classifier at 512x512.

### Cited Findings
- **DITL (arXiv 2607.26043, 2026)**, VinDr-Mammo test set, BI-RADS 1-5:

  | Method | Acc | Macro F1 | AUC |
  |---|---|---|---|
  | CE | 0.851 | 0.570 | 0.742 |
  | Focal | 0.849 | 0.572 | 0.751 |
  | A-DWCE (per-sample weight from kNN label purity in SSL feature space) | 0.872 | 0.569 | 0.737 |
  | DITL (A-DWCE + adaptive neighbor triplet loss on DINO features) | — | 0.585 | 0.751 |
  | Nguyen et al. multi-view | — | 0.552 | — |

  The gain over CE is about +1.5 pp F1. Per-class F1 is not given in the text. — [arXiv 2607.26043](https://arxiv.org/pdf/2607.26043)
- **VinDr 5-class training imbalance** (from arXiv 2607.06309): 4,842 BI-RADS 1, 1,688 BI-RADS 2, 327 BI-RADS 3, 265 BI-RADS 4, 78 BI-RADS 5. — [arXiv 2607.06309](https://arxiv.org/pdf/2607.06309)
- **MAM-CLIP (arXiv 2605.19359, 2026)**, TEKNOFEST 2023 data:
  - Data: 10,735 patients, 42,940 images. Preprocessed PNGs were released at [HF gulluk/mammosightr-preprocessed](https://huggingface.co/datasets/gulluk/mammosightr-preprocessed).
  - Model: ConvNeXt at 1024x768 with YOLOX breast crop, pretrained vision-language on 2,313 image-caption pairs from mammography atlases (including the ACR BI-RADS Atlas).
  - 3-class macro F1 (4-fold CV): VLM 0.685 vs ImageNet 0.668 at 10K samples; 0.711 vs 0.697 at 30K; 0.706 vs 0.700 at 41K.
  - The gain shrinks to about +0.6 pp with full data. The +14% figure applies only to the 1K-sample regime.
  - The authors say high resolution matters: low-res transformer encoders (BiomedCLIP, Med-Flamingo) and ResNets were worse.
  - No 1-vs-2 or 4-vs-5 analysis, because the 3-class grouping merges those pairs.
  - — [arXiv 2605.19359](https://arxiv.org/html/2605.19359v1)
- **TEKNOFEST 2023 finals (42 teams)**: mean team F1 was 0.255 for BI-RADS 0, 0.417 for 1-2 and 0.537 for 4-5. Team F1s for 1-2 and 4-5 were strongly correlated. The 2023 specification used classes 0, 1-2, 4 and 5. — [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms); [2023 specification](https://cdn.teknofest.org/media/upload/userFormUpload/2023_Teknofest_SYZ_Teknik_Sartname_V1_aKaKc.pdf)
- **TEKNOFEST 2024**: the task covered mass/calcification detection plus BI-RADS prediction, and a report-NER stage. Başkent University's team reports 1st place, but no code was found. — [sbsgm.saglik.gov.tr](https://sbsgm.saglik.gov.tr/TR-105816/teknofest-2024-saglikta-yapay-zeka-yarismalari-tamamlandi.html); [Başkent report page](https://www.teknofest.org/tr/competitions/competition_report_detail/7222)
- **LayerLords (2nd in Türkiye, 2024)**, BI-RADS 1/2/4/5: YOLOv8s breast crop (manually labeled boxes), then a YOLO classification model at 512x512. No image-classifier scores are published. — [GitHub Aakayy7/SYZ-2024](https://github.com/Aakayy7/SYZ-2024)
- **2023 project-report scores** (not methods): Zen Yapay Zeka first with 93.67. — [teknofest.org announcement](https://www.teknofest.org/en/content/announcement/teknofest-2023-artificial-intelligence-in-health-competition-project-presentation-report-results-have-been-announced)
- **Calcification-level BI-RADS (Zhang et al., MICCAI 2021)**: six classes (2, 3, 4A, 4B, 4C, 5) per individual calcification. Two components:
  - attention-ROI generation that highlights calcification features;
  - a malignancy-adjusted MSE loss that penalizes predictions inconsistent with pathology (for example BI-RADS 2 on a malignant lesion) more than consistent ones.
  Evaluated by QWK, with a severity-adjusted metric (MAQWK). Both components improved QWK over competing methods. — [MICCAI21 PDF](http://tangyuxing.github.io/pdfs/miccai21_birads.pdf)
- **Small-data per-class report (Sci Rep 2026)**: a multi-scale ResNet-Transformer with distance-aware loss reports F1 of 0.923 for BI-RADS 4 and 0.969 for BI-RADS 5. The data is tiny (for example 44 BI-RADS 4 images), so the numbers are not comparable. — [Nature Sci Rep](https://www.nature.com/articles/s41598-026-40906-8)

### Inferences
- The published literature lacks strong per-class baselines for BI-RADS 2 vs 1 at breast level. VinDr studies average about 0.57 macro F1 over 5 classes. Our class F1 of about 0.62-0.70 for class 2 is not below the literature.
- Sample-difficulty reweighting (A-DWCE) based on kNN label purity in the feature space is cheap. It can reuse our existing embeddings and is aimed at noisy 1/2 boundaries. The expected gain is small (about +1-1.5 pp F1).
- The public preprocessed MammosighTR set on HF is a third-party copy. Rule 2 prefers the official acikveri source, so treat it as a reference, not a data source. Overlapping test images also remain a leakage issue (rule 1).

### Gaps
- Per-class F1 tables for EMBED or KAU-BCMD breast-level BI-RADS were not found within the search budget.
- The methods of TEKNOFEST 2023/2024 winners (Zen Yapay Zeka, Başkent) are undocumented publicly.

## Q3. Do bilateral comparison models (using the contralateral breast) help BI-RADS 1 vs 2?

### Takeaway
There is evidence that bilateral or asymmetry modeling helps abnormality detection and risk prediction. I found no study showing that it helps 1 vs 2 specifically. Most BI-RADS 2 findings (benign calcifications, intramammary nodes, fat-containing lesions) are often bilateral or symmetric, so contralateral differencing could even suppress them. The expected benefit is larger for 1 vs 4/5 than for 1 vs 2.

### Cited Findings
- **DisAsymNet (MICCAI 2023)**: an asymmetric transformer plus self-adversarial disentanglement, with synthetic asymmetric bilateral pairs. It outperformed baselines on abnormality classification, segmentation and localization across 3 public datasets (including VinDr-Mammo) and 1 in-house dataset.
  A reviewer criticized it for assuming both sides are normal, which is inconsistent with BI-RADS because breasts can be asymmetric without cancer. Code is on GitHub (xinwangxinwang). — [arXiv 2307.02935](https://arxiv.org/abs/2307.02935v1); [MICCAI reviews](https://conferences.miccai.org/2023/papers/208-Paper1291.html)
- **Siamese bilateral risk model (EMBC 2022)**, 271 patients: AUC 0.75 vs 0.70 for a unilateral CNN, specificity 0.69 vs 0.66. — [PubMed 36086431](https://pubmed.ncbi.nlm.nih.gov/36086431)
- **Bilateral Siamese Faster R-CNN with registration**: outperformed single-image mass detection, especially in dense breasts. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169260719314919)
- **Dual-view VinDr study**: deliberately did not use asymmetry annotations, to keep the full 4-view data. — [Sci Rep 2023](https://www.nature.com/articles/s41598-023-50797-8)
- **Bilateral symmetry is only an approximate prior**, because the contralateral breast can be abnormal (MRI paper). — [PRISM-Net arXiv 2607.26799](https://arxiv.org/pdf/2607.26799)
- **Bilateral asymmetry-guided counterfactual network**: earlier evidence for asymmetry-guided classification. — [arXiv 2009.14406](https://arxiv.org/pdf/2009.14406)

### Inferences
- MammosighTR labels at patient level. For 4/5 cases, the contralateral breast is unlabeled in our pipeline. For 1/2, both breasts usually share the case label, which may be noisy at breast level: a "BI-RADS 2" case may have the benign finding in only one breast.
  This is a plausible hidden source of 2→1 confusion. A breast labeled 2 because of a finding in the other breast will look like a 1. A cheap check is the per-breast disagreement rate of our model's predictions on BI-RADS 2 cases.
  If MSR BI-RADS 2 quadrant columns exist for benign findings, use them. If not, consider training 1 vs 2 at case level (max over breasts) or with MIL over the two breasts.
- The competition test unit is a single breast (CC + MLO), so contralateral images are not available at inference. A bilateral model cannot be applied to the test set unless sample pairs can be matched, which is probably not allowed or possible. Bilateral modeling is mostly ruled out for inference here.

### Gaps
- No paper quantified bilateral gains specifically on 1 vs 2.
- DisAsymNet's numeric results were not extracted.

## Q4. What helps beyond what we already tried? Techniques with effect sizes, feasible in a few T4 GPU hours

### Takeaway
The best-documented remaining gains are small (about 1-5 pp):
- ordinal losses (EMD or CDW-CE; we already use EMD in v9);
- difficulty or neighbor-based reweighting (DITL);
- vision-language and atlas pretraining (effect fades with full data);
- higher resolution with breast-ROI crop (consistent message);
- lesion-level attention or MIL for calcifications.

Strong evidence for hierarchical classification or label-distribution learning on BI-RADS was not found.

### Cited Findings
- **Ordinal losses (JCM 2025/26)**: EfficientNet-B3 at 512x512, classes normal (1) / benign (2) / malignant (4-6), trained on VinDr + INbreast + EMBED.
  - VinDr validation macro F1: CE 0.583, EMD 0.593 (+0.9 pp), CDW-CE 0.592, MCE&WK 0.589, CORAL 0.574, CORN 0.575.
  - INbreast macro F1: CE 0.677, MCE&WK 0.722 (+4.6 pp), CDW-CE 0.719, EMD 0.686, CORAL 0.698.
  - CORAL and CORN were not better than CE on VinDr.
  - Final EMD model at 1024x1024: AUROC 0.852 on VinDr. No CE baseline at the same resolution.
  - — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
- **DITL / A-DWCE**: +1.5 pp macro F1 over CE on VinDr BI-RADS. Uses self-supervised DINO features to estimate difficulty, so it adds noise robustness at little training cost. — [arXiv 2607.26043](https://arxiv.org/pdf/2607.26043)
- **Atlas VLM pretraining (MAM-CLIP)**: +0.6 to +1.7 pp 3-class F1 at 10K-41K samples, at 1024x768. — [arXiv 2605.19359](https://arxiv.org/html/2605.19359v1)
- **Ordinal noisy-label correction (Ordinal Adaptive Correction, arXiv 2509.02351)**: a data-centric method that corrects noisy ordinal labels. Relevant to 1/2 and 4/5 boundary noise. Not tested on mammography in the snippet. — [arXiv 2509.02351](https://arxiv.org/pdf/2509.02351)
- **Optimal-transport ordinal loss with unimodal outputs** (related to EMD). — [arXiv 2011.07607](https://arxiv.org/pdf/2011.07607)
- **MIL on high-resolution mammograms**:
  - MIL-PF (MICCAI 2026): frozen foundation encoder plus a global stream and a local-tile stream with an MIL head. Cheap, because features are precomputed.
  - Multi-scale attention MIL (MICCAI 2025): an FPN instance encoder with scale-specific attention.
  - Both target cancer detection, not BI-RADS 1/2/4/5.
  - — [MIL-PF](https://papers.miccai.org/miccai-2026/0657-Paper0943.html); [MS-MIL](https://papers.miccai.org/miccai-2025/0612-Paper1992.html)
- **Calcification attention-ROI plus malignancy-consistent loss**: improved BI-RADS QWK at calcification level. Supports a calcification-specific branch for 2 vs 4/5 calcifications. — [MICCAI21](http://tangyuxing.github.io/pdfs/miccai21_birads.pdf)
- **RSNA 2023 (Kaggle) 1st-place repo (dangnh0611)**: YOLOX-nano breast-ROI crop, then 4-fold ConvNeXt-small. External data included VinDr, CMMD, BMCD, CDD-CESM and MiniDDSM. Resolution, aux losses and gains were not stated in the README.
  RSNA's official listing names different top teams ("mr.robot" first), so the "1st place" label is unverified. — [GitHub](https://github.com/dangnh0611/kaggle_rsna_breast_cancer); [RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/screening-mammography-breast-cancer-detection-ai-challenge)

### Inferences (prioritized for this project; effect sizes are expectations, not measured)

1. **Clean breast-level labels for BI-RADS 2 (highest value, no GPU).** Check whether MSR BI-RADS 2 cases have laterality or quadrant information for the benign finding. If a 2-case's finding is unilateral, the other breast is effectively a 1 and should be relabeled or dropped, mirroring what we already do for 4/5. This directly targets the dominant 2→1 error.
2. **Noise-aware sample weighting (cheap).** Use A-DWCE/DITL-style kNN label purity on existing v6-v8 embeddings, or drop or down-weight the training samples on which the v6+v7+v8 ensemble most strongly disagrees with the label (co-teaching or "confident learning" style). One fine-tune run of about 3-4 h on a T4. Literature gain is about +1-1.5 pp.
3. **Test-time pseudo-labels.** The 800 test images are balanced. Sinkhorn-balanced ensemble pseudo-labels on high-confidence test samples, used for a short fine-tune, are an unpublished-for-BI-RADS but standard trick. Note: it does not violate rule 1, because labels come from the model and not from outside the image.
4. **Lesion/calcification-focused local branch for 4 vs 5 and 2 vs 1.** Use a tile-MIL head over precomputed high-resolution tile features (MIL-PF style, frozen encoder, so a few GPU hours). Alternatively, use a global-local design with top-k patch attention at native about 2000+ px for calcifications. Global 1280x640 did not help a single model, but local tiles at native resolution are a different test.
5. **Pairwise "specialist" heads or two-stage scoring.** Train 1-vs-2 and 4-vs-5 binary heads on the shared backbone and combine them with the 4-class softmax. This is hierarchical (normal/benign vs suspicious first). No source found for an effect size; treat it as an experiment.
6. **Ordinal loss variant.** EMD is already in v9. CDW-CE and MCE+WK did as well or better on INbreast (+4.2-4.6 pp vs CE), while CORAL and CORN were not better than CE on VinDr. Skip CORAL and CORN.
7. **Bilateral modeling: deprioritize.** It is not applicable at test time (single-breast samples), and no evidence was found for 1 vs 2.

### Gaps
- No quantitative source on hierarchical (normal vs finding first) BI-RADS classification.
- No quantitative source on label-distribution learning for BI-RADS.
- No source on auxiliary "finding-type" or "calcification-presence" heads at breast level within the budget.
- No 2024-2026 source on detection-assisted features specifically for BI-RADS 2 (lymph nodes, vascular calcifications, fat-containing lesions).
- Unverified leads not checked:
  - NYU Wu et al. 2019 (BI-RADS 0/1/2 pretraining for a cancer classifier);
  - GMIC (Shen et al. 2021) global-local;
  - EMBED BI-RADS benchmarks;
  - Mammo-CLIP per-class BI-RADS results;
  - RSNA top write-up details (Kaggle discussion 392449 did not render).
