# Architecture components with measured ablation evidence for two-view (CC+MLO) breast-level BI-RADS classification

Scope: components we have not tried yet, with the measured gains from the papers' ablation tables. Our setup: shared EfficientNet-B2 (Mammo-CLIP init), 1024x512 per view, GAP features of CC and MLO concatenated, then MLP, 4 classes {1,2,4,5}, balanced Macro F1. Ensemble about 0.713, single models 0.68-0.70. One breast per test sample, so there is no contralateral breast at test time. Kaggle T4, about 4.5 GPU-h per run, CPU-only final inference. Things already covered in `research_notes/BIRADS skor artırma mimarileri/architectures.md` (MamT4, patch-to-whole, general GMIC description, bilateral studies) are only cross-referenced here.

Reading guide: most published deltas are **malignancy or abnormality AUC**, not BI-RADS Macro F1. Our own seed noise on Macro F1 is about ±0.01: the same v6 recipe gave 0.699 vs 0.681 with a different seed (v10) — [CLAUDE.md](/home/user/syz/CLAUDE.md). Literature gains of +0.01-0.02 AUC are therefore near our detection limit unless we run at least 2 seeds or compare at ensemble level.

## 1. Multi-view fusion beyond late concatenation (cross-view attention, transformer fusion, graphs, feature-map fusion): gains vs late fusion on the same data and backbone

### Takeaway
On the same backbone and data, cross-view attention at the feature-map level beats late joining of pooled features by only about +0.013 to +0.015 AUC. That is van Tulder et al. on CBIS-DDSM: 0.788 to 0.801-0.803, significant for only one of two variants. Fusion location (middle vs late) changes VinDr Macro F1 by at most about 1 point with ResNet-18. Larger reported gains come with confounded or weak baselines, such as different backbones, single-view models trained from scratch, frozen ViTs at 224-448 px, or bilateral four-image input that we do not have at test time. Ipsilateral graph reasoning (BGN) adds about +1.2 to +2.8 recall points for **detection**, but it needs box labels.

### Cited Findings
- **van Tulder et al., MICCAI 2021 (cross-view transformer):**
  - Setup: CBIS-DDSM, 708 breasts from 636 patients, about 46% malignant. Images were downsampled to 305x188. Backbone ResNet-18, with the cross-view module after the 3rd ResNet block, so one block remains before global pooling.
  - ROC-AUC, 3 runs x 5 folds: single CC 0.750±0.007, single MLO 0.763±0.003, **late join (concatenate pooled features) 0.788±0.008**, cross-view transformer with tokens **0.803±0.007 (p=0.061 vs late join)**, cross-view transformer with pixels **0.801±0.003 (p=0.006)**.
  - CheXpert overall AUC: late join 0.829±0.010 vs token cross-view 0.834±0.002.
  - Cost: median training time on CBIS was 36 min for late join and 37 min for cross-view (RTX 2080 Ti, 11 GB). The authors call the extra compute and memory "relatively limited, compared with those of the convolution layers".
  - — [arXiv 2103.11390v2](https://arxiv.org/html/2103.11390v2)
- **Chen et al. 2022, Diagnostics ("Transformers improve breast cancer diagnosis from unregistered multi-view mammograms"):**
  - Setup: 949 patients, 3,796 FFDM images, case-level benign/negative (479) vs malignant (470). DeiT at 224x224, with all **four images (both breasts)** as input.
  - Same-backbone ablation (accuracy, 5-fold CV), local per-view blocks / global cross-view blocks: 0/12 75.4±2.3, **2/10 77.0±1.2**, 4/8 76.3±2.0, 8/4 73.5±0.6, **12/0 72.4±2.7**. In the 12/0 configuration views are combined only at the head, so early cross-view attention beats the late-fused transformer by about 4.6 accuracy points. The table is labelled DeiT-small, but the 2/10 value equals the DeiT-tiny row of Table 2, so the model size may be mislabelled.
  - Cross-model comparison (AUC): four-image DeiT-tiny 0.814±0.026 and DeiT-small 0.818±0.039, vs CNN feature concatenation (four ResNet-18 streams, 44.7M params) 0.784±0.016, vs view-wise CNN (two ResNet-18, prediction averaging) 0.759±0.023. Single-view CC 0.724, MLO 0.769.
  - Cost: training took 19.5 h (four-image DeiT-tiny) on an RTX 2080 Ti.
  - Caveat: the paper is internally inconsistent, citing 0.818 vs 0.814 for the main model.
  - — [PMC9320758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9320758/)
- **Truong et al., MLMI 2023 ("Delving into ipsilateral mammogram assessment"):** fusion location with ResNet-18; images resized "into 800"; VinDr-Mammo binary BI-RADS 2 vs 4-5, and CMMD.
  - VinDr Macro F1 with **concatenation**: PreF 73.28, EF 69.44, **MF 75.34**, LF 74.91, PostF 74.48.
  - VinDr Macro F1 with **average**: 68.71 / 71.49 / 74.00 / 74.09 / 74.08.
  - CMMD Macro F1 with average: MF 81.45, LF 80.67, PostF 81.32.
  - Single runs, no standard deviations, no single-view baseline.
  - — [ar5iv 2309.02197](https://ar5iv.labs.arxiv.org/html/2309.02197)
- **MV-Swin-T, 2024 (omni-attention cross-view Swin, no pretraining, 384 px):**
  - AUC: CBIS mass, single-view Swin-T 60.26 vs MV-Swin-T 71.37. CBIS mass+calc 61.28 vs 66.43. VinDr (BI-RADS 1-3 vs 4-6) 95.88 vs 96.08, with identical accuracy (95.50).
  - Fusion after the 2nd stage was best, and concatenation beat weighted addition.
  - There is no late-fusion CNN baseline, and the single-view baseline is a from-scratch Swin.
  - — [PMC11450559](https://pmc.ncbi.nlm.nih.gov/articles/PMC11450559/)
- **Token-based dual-view fusion, arXiv July 2026:** frozen MedSigLIP at 448x448, VinDr-Mammo **5-class BI-RADS**, Macro F1 / AUC.
  - Main comparison:
    - linear probe, average fusion: 38.95 / 0.7548
    - linear probe, max fusion: 36.47 / 0.7423
    - prompt learning with late concat (stage 1): 47.66 / 0.7887
    - cross-view fusion only: 47.85 / 0.7692
    - full (prompts + multi-depth cross-view fusion tokens): **50.40 / 0.8090**
    - So cross-view fusion adds +2.7 F1 points on top of the prompt-tuned late-concat model.
  - Fusion-design ablation: additive residual cross-attention 45.18 / 0.7569 vs fusion tokens 50.40 / 0.8090.
  - Binary VinDr F1 / AUC:
    - DIVF baseline: 75.98 / 0.7486
    - proposed with 1 / 2 / 4 fusion blocks: 78.86 / 0.8441, 77.88 / 0.8593, 79.57 / 0.8313
  - Fusion-token aggregation (binary F1 / AUC): max 72.13 / 0.8227, attention 69.87 / 0.8475, mean 77.88 / 0.8593.
  - Hardware: a single RTX 4090.
  - — [arXiv 2607.06309](https://arxiv.org/pdf/2607.06309)
- **MIL-PF, 2026 (view aggregation; frozen encoders):**
  - Setup: EMBED, breast-level BI-RADS 1 vs 4-6. The views of one breast form one bag.
  - Global-embedding aggregation across views, AUC with DINOv2-G: mean 0.878, **max 0.897**, attention 0.896. Mean or max applied only at inference was worse (0.871 / 0.865).
  - This agrees with the RSNA "max is better" observations. It contrasts with the token-fusion paper, where max view fusion was worse than average (36.47 vs 38.95 F1).
  - — [arXiv 2603.09374](https://arxiv.org/html/2603.09374)
- **AG-RCNN / BGN, Liu et al., TPAMI 2021 (detection, Mask R-CNN R50-FPN):**
  - Setup: DDSM (2,620 cases) and an in-house set (10k cases, 4 vendors).
  - Recall at 0.5 FPI on DDSM: single view 76.7, + BGN (ipsilateral bipartite graph) 79.5, + IGN (bilateral) 79.1, full AGN 82.0.
  - Recall at 1.0 FPI on DDSM: 83.9 → 86.6 / 86.3 → 89.0.
  - In-house, recall at 0.5 FPI: 84.0 → 86.2 / 85.6 → 87.6.
  - No image-level AUC and no compute overhead reported. The tool reading the paper noted that the column headers of Table IX appear swapped relative to Tables II/III. The numbers above use the corrected mapping.
  - — [ar5iv 2105.10160](https://ar5iv.labs.arxiv.org/html/2105.10160)
- Already in our notes: in MamT4, crop augmentation gave most of the gain (71.1 to 75.5 F1). Multi-view attention then added 75.5 to 76.8, with no concat-vs-attention ablation — [arXiv 2411.01669](https://arxiv.org/html/2411.01669v1)

### Inferences
- Our model is exactly van Tulder's "late join". The best same-backbone estimate of switching to feature-map cross-view attention is about +0.015 AUC on low-resolution CBIS. For BI-RADS Macro F1, expect +0 to +0.01, which is within our seed noise. It is cheap: +3% training time in van Tulder. On B2 at 1024x512, stage-4 is 32x16 = 512 tokens per view, so a 2-layer transformer over 1,024 joint tokens is negligible next to the backbone, on GPU and on CPU. It is a reasonable add-on, but not a primary bet.
- The most promising form is cross-view attention and pooling over the **joint** CC+MLO token set, which merges this with section 2's attention-MIL pooling. One head then picks the evidence tokens from either view. Chen's same-backbone ablation (2/10 best, 12/0 worst) suggests fusing at some depth beats fusing only at the head. That result was at 224 px with four images, though.
- Bilateral components (IGN, Chen's four-image input, MamT4 contralateral tokens) can't be used at test time because test samples are single breasts. Ipsilateral-only gains (BGN +2.8 recall) are the relevant part, but they come from detection with boxes.
- View aggregation by max vs mean is inconsistent across papers (MIL-PF: max better; token-fusion: average better). Concatenation, as we use, keeps both views. A cheap extra is to add an elementwise max of the two view embeddings to the concat.

### Gaps
- No study with a strong fine-tuned CNN at ≥1024 px compares late concat vs cross-view attention on **multi-class BI-RADS**. The token-fusion paper's 5-class results use a frozen ViT at 448 px.
- I did not retrieve the four-variant comparison in Wu et al. (view-wise vs image-wise vs breast-wise vs joint); it is not in the arXiv HTML version.
- The CVPR 2020 BGN paper's own tables, and the MICCAI 2022 "Transformer based multi-view network" numbers (DDSM; it claims to beat concatenation and CNN cross-view attention), were not retrieved — [MICCAI 2022 page](https://conferences.miccai.org/2022/papers/523-Paper1238.html)

## 2. Local-global and lesion-aware high-resolution components (GMIC, MIL, top-k/GeM/attention pooling, two-stage ROI + global): deltas vs global-only

### Takeaway
1. **Pooling.** Replacing global average pooling with selective spatial pooling, such as top-t% (GMIC), max or attention, is the best-quantified cheap change.
   - GMIC: GAP 0.903 vs top-2% 0.916 malignant AUC.
   - MIL-PF: mean 0.878 vs max 0.897 vs attention 0.896.
   - RSNA 2023 1st place: max pooling best.
2. **Global + local branches.** Adding a local branch on top of a global one adds about +0.02 malignant AUC (GMIC 0.892 to 0.913) and +0.015 benign AUC.
3. **Small findings.** A multi-scale attention-MIL on frozen Mammo-CLIP B2 features beat a global B2 on VinDr: calcification AUC 92.0 to 94.2, mass AUC 73.0 to 79.2. Small-lesion localization improved sharply.
4. **Benign gains are smaller.** Benign-type gains (closest to our BI-RADS 2 problem) are consistently smaller, about +0.007 to +0.016 AUC.

### Cited Findings
- **GMIC, Shen et al. (NYU screening test set, crops 2944x1920, saliency 46x30, 256x256 patches):**
  - Global vs local vs fusion, malignant / benign AUC:
    - global only: 0.892±0.009 / 0.776±0.004
    - local only: 0.897 / 0.778
    - average of global and local: 0.905 / 0.785
    - **fusion: 0.913±0.007 / 0.791±0.005**
  - Aggregation of the saliency maps (top-t%), malignant / benign AUC:
    - GMP: 0.890 / 0.785
    - t=1%: 0.906 / 0.784
    - **t=2%: 0.916 / 0.790**
    - t=3%: 0.913 / 0.791
    - t=5%: 0.912 / 0.790
    - t=10%: 0.914 / 0.791
    - t=20%: 0.907 / 0.785
    - **GAP: 0.903 / 0.783**
  - ROI retrieval matters a lot: random patches give 0.629 malignant AUC vs 0.898 for saliency-retrieved patches (local module only). Gated attention beats uniform attention (0.898 vs 0.874).
  - The number of patches K saturates for K > 3 (figure only).
  - — [ar5iv 2002.07613](https://ar5iv.labs.arxiv.org/html/2002.07613)
- **GMIC baseline table (same test set), malignant / benign AUC, memory, forward/backward time:**
  - ResNet-34 + fc: **0.736** / 0.684, 13.95 GB
  - ResNet-34 + 1x1 conv: **0.889** / 0.772, 12.58 GB
  - DMV-CNN without heatmaps: 0.827 / 0.731
  - DMV-CNN with heatmaps: 0.886 / 0.747
  - Faster R-CNN: 0.908 / 0.761, 25.75 GB
  - **GMIC-ResNet-18: 0.913 / 0.791, 3.01 GB, 46/82 ms**
  - GMIC-ResNet-50: 0.915 / 0.797, 5.05 GB
  - The text reports 78.4% less memory and 5.6x faster training than ResNet-34. Elsewhere it says 76.1% and 4.3x, so the paper is inconsistent.
  - — [ar5iv 2002.07613](https://ar5iv.labs.arxiv.org/html/2002.07613)
- **Wu et al. 2019, two-stage patch + whole breast (NYU, crops 2677x1942 CC / 2974x1748 MLO):**
  - Breast-level image-only model: 0.827±0.008 malignant / 0.731±0.004 benign.
  - Image-and-heatmaps model, where heatmaps come from a 256x256 patch classifier trained on pixel-level labels: **0.886±0.003 / 0.747±0.002**. That is +0.059 malignant and +0.016 benign.
  - 5-model ensembles: 0.840/0.743 → 0.895/0.756.
  - — [ar5iv 1903.08297](https://ar5iv.labs.arxiv.org/html/1903.08297)
- **FPN-MIL, Mourão et al., MICCAI 2025:**
  - Setup: VinDr-Mammo, frozen **Mammo-CLIP EfficientNet-B2** features, 512x512 patches. Labels: presence of calcification or mass. Detection is measured post hoc with mAP@0.25.
  - Calcification AUC:
    - global EN-B2 linear probe: 92.0
    - single-scale AbMIL on 256 px patches: 90.5
    - SetTrans: 88.9
    - FPN-AbMIL: 93.5
    - **FPN-SetTrans: 94.2**
  - Mass AUC: 73.0 / 75.8 / 73.2 / **79.2** / 77.4.
  - Small-calcification mAP: 0.0-0.1 (single-scale MIL) → **18.8** (FPN-SetTrans). Overall calcification mAP 37.4 vs 17.0 for RetinaNet and 20.0 for Mammo-FActOR.
  - Ablation, calcification / mass AUC:
    - multi-scale patches + attention: 91.3 / 77.1
    - FPN without multi-scale aggregator: 93.8 / 78.8
    - FPN + concat: 92.2 / 76.9
    - FPN + attention aggregator: 94.2 / 79.2
  - Transformer-style set aggregation (SetTrans) was better for calcification clusters, and attention-MIL better for masses.
  - — [MICCAI 2025 paper](https://papers.miccai.org/miccai-2025/paper/1992_paper.pdf); code at github.com/marianamourao-37/Multi-scale-Attention-based-MIL
- **MIL-PF, 2026 (EMBED, breast-level, frozen DINOv2-G / MedSigLIP, 448-518 px tiles):**
  - AUC / Spec@Sens0.9 with DINOv2:
    - global attention only: 0.896 / 0.668
    - local tile attention only: 0.892 / 0.662
    - **global max + local attention: 0.916 / 0.762**
    - global max + local max: 0.905 / 0.703
    - global max + local mean: 0.901 / 0.705
  - Training the head takes 5-7 min on an A100, because the features are precomputed.
  - — [arXiv 2603.09374](https://arxiv.org/html/2603.09374)
- **RSNA 2023 Kaggle top solutions:**
  - 1st place: ConvNeXt-Small, 4 folds, with a YOLOX-nano breast ROI crop at 416. Training took about 2 days per fold on one A100 40 GB (8 days total) — [GitHub](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
  - 1st place writeup: "Maxpooling worked the best, while average pooling tended to wash away the required signals". A soft positive label trick gave no clear gain over standard label smoothing — [Kaggle writeup](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution). This comes from search snippets only, because the page did not render for verification.
  - 4th place lists higher-resolution images as "worse performance, longer inference times" — [Kaggle writeup](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/cdi-4th-place-solution). Snippet only.
  - 10th place used 1536x960 EfficientNet inputs — [Kaggle writeup](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/slow-start-10th-place-solution). Snippet only.
- **Resolution vs small findings, controlled study (VinDr mass detection, 18 detector/backbone models, 416x512 to 1280x1600, Nov 2026):**
  - Median mAP50 rose from 0.626 to 0.660. **Small masses went from 0.367 to 0.441 (+0.074)**, medium +0.007, large +0.032.
  - Median training time went from 0.45 to 1.40 h, and inference from 23.6 to 113.7 ms per image (RTX 3090).
  - — [arXiv 2611.04200](https://arxiv.org/html/2611.04200)

### Inferences
- **Cheapest bet (head-only change, no extra GPU cost): selective pooling per view.** Replace or augment GAP with top-t% (t≈2-5%), GeM or gated attention-MIL over the stage-4 map of each view (32x16 cells at 1024x512).
  - A GMIC-style variant uses a 1x1-conv class-evidence map per class and pools it with top-t%. In GMIC this "1x1 conv" head took ResNet-34 from 0.736 to 0.889 at full resolution, compared with "fc", which we read as GAP+fc; the paper does not spell this out.
  - At our 1024x512 the dilution from averaging is smaller than at 2944x1920, so expect less: about +0.005 to +0.015 Macro F1.
  - Keep the GAP feature concatenated so that global density and parenchyma context (useful for 1 vs 2) is not lost.
- **GMIC or FPN-MIL local branch: limited by our data pipeline.**
  - Our training PNGs are capped at a 1536 px long side ([CLAUDE.md](/home/user/syz/CLAUDE.md)). A local branch at 1536 is only a 1.5x zoom over the 1024 global view.
  - GMIC's gains came from native 2944x1920 crops, and the originals here are about 2964x2364.
  - v8 (1280x640) gave no single-model gain, which suggests extra resolution alone is not where our errors are.
  - A GMIC-like branch is worth it only if MSR is re-exported at native resolution (CPU Kaggle kernels plus several times more storage) and the competition test PNGs are also full resolution. Otherwise, skip it.
  - On a T4, GMIC-ResNet-18 used only about 3 GB at 2944x1920, so memory is not the blocker; data I/O and the 4.5 h budget are.
- **For calcifications (BI-RADS 2 benign calcs, 4 vs 5 morphology),** the evidence favours multi-scale features with set or transformer aggregation (FPN-SetTrans).
  - A light version for us is attention-MIL over stage-3 and stage-4 tokens of B2. Stage 3 is a 64x32 map at 1024x512, at stride 16 (the stride is our inference).
  - The FPN-MIL result shows the Mammo-CLIP B2 features already contain the information. What is missing is an aggregation that does not average it away.
- **Benign gains are about half or less of malignant gains** in every NYU and GMIC ablation: +0.007 to +0.016 benign vs +0.013 to +0.059 malignant. So we expect these components to help 4↔5 more than 2→1.

### Gaps
- No ablation of GeM specifically against GAP in mammography, and no direct ablation of top-k vs attention-MIL with a fine-tuned EfficientNet at about 1024 px on BI-RADS.
- The RSNA writeup pooling claims could not be verified from the pages, and no numeric deltas were obtained.
- GLAM classification ablations were not retrieved.
- The effect of K patches (GMIC) is only in a figure.

## 3. Weak spatial supervision: quadrant and side labels, attention/CAM guidance, auxiliary localization or segmentation heads

### Takeaway
Spatial labels help classification most when they are fine-grained and enter through a localization pathway: NYU pixel-labelled heatmaps gave +0.059 malignant and +0.016 benign AUC. Coarse spatial guidance of attention (radiologist gaze in chest X-ray) gives +0.013 to +0.078 AUC in published ablations. Some studies report **no** classification gain from attention or localization losses. **No mammography paper uses quadrant-level labels as supervision**, so a quadrant-guided head would be novel and its gain is unquantified. The MSR quadrant labels are reliable: Fleiss' kappa 0.81. Our code currently uses `quad_R`/`quad_L` only to decide the side.

### Cited Findings
- **Fine spatial labels via a two-stage pathway (mammography):** NYU image-and-heatmaps vs image-only, single model, 0.827 → 0.886 malignant and 0.731 → 0.747 benign AUC (screening). Biopsied subpopulation: 0.781 → 0.843 and 0.673 → 0.690 — [ar5iv 1903.08297](https://ar5iv.labs.arxiv.org/html/1903.08297)
- **Weakly supervised localization can match it without pixel labels:** GMIC-ResNet-18, trained with image labels only, scored 0.913/0.791 vs DMV-CNN with pixel-label heatmaps at 0.886/0.747. GMIC's local branch collapses with random patches (0.629), so localization quality drives the gain — [ar5iv 2002.07613](https://ar5iv.labs.arxiv.org/html/2002.07613)
- **Gaze as coarse spatial supervision (chest X-ray):**
  - Saab et al., MICCAI 2021: gaze-based auxiliary supervision improved performance by 2.4 AUROC points (4 precision points) over several baselines — [Springer/ACM DL](https://dl.acm.org/doi/10.1007/978-3-030-87196-3_56)
  - GG-CAM: gaze-regularized CAM attention raised ResNet-50 median AUC from 0.723 to 0.801 — [arXiv 2202.07107](https://arxiv.org/pdf/2202.07107)
  - "Eyes on the Image" (MIMIC-Eye): images + labels + boxes 0.821, + raw fixations 0.834, fixation-supervised attention 0.857 AUC — [arXiv 2508.13068](https://arxiv.org/abs/2508.13068)
  - These came from search summaries. I did not re-check the tables.
- **Null results:**
  - Label-specific eye-tracking localization supervision on chest X-ray improved interpretability without affecting image-level classification — [PMC10365091](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10365091/)
  - Local Extremum Mapping (mammography, 2025): the sparse localization loss "does not have a positive effect on the classification performance" but improves localization — [PMC12024162](https://pmc.ncbi.nlm.nih.gov/articles/PMC12024162/)
- **Auxiliary tasks (mammography, Frontiers in Radiology 2021):** in an ablation, an auxiliary reconstruction task gave the largest gain (AUC 78.09, about +7.4%) and ACR density classification was second (77.60). This is a search snippet; I did not verify the dataset or the baseline value — [Frontiers 2021](https://www.frontiersin.org/journals/radiology/articles/10.3389/fradi.2021.796078/full). Our own v9 run with a density auxiliary head + EMD did not help (0.672 vs v7 0.684) — [CLAUDE.md](/home/user/syz/CLAUDE.md)
- **Auxiliary detection head (2026 preprint):** a lightweight detection head is added to a contrastive mammography classifier "to preserve lesion-localized features". The snippet gave no numbers — [arXiv 2607.15615](https://arxiv.org/html/2607.15615)
- **Multi-task DETR (classification + boxes, 2026):** it reports no classification-only baseline, so the contribution of the localization task can't be isolated — [arXiv 2608.09801](https://arxiv.org/html/2608.09801)
- **MammosighTR quadrant labels:**
  - On a 1,000-case subset, agreement (Fleiss' kappa) was 0.81 for quadrant, 0.85 for BI-RADS and 0.74 for density. It is lower for central lesions (0.69) — [HealthManagement summary](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms); dataset at [acikveri.saglik.gov.tr](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
  - In TEKNOFEST 2023 the quadrant was 15% of the score — earlier note `research_notes/BIRADS skor artırma mimarileri/competition_tricks.md`
- **Our code:** `breast_rows` uses `quad_R`/`quad_L` only as presence flags (side), so the quadrant values themselves are unused — [train_v12/train.py](/home/user/syz/kaggle_notebooks/train_v12/train.py)
  - The earlier architecture report proposed a quadrant head for 4/5 inside an auxiliary-supervision bundle — [reports/BIRADS skor artırma mimarileri.md](/home/user/syz/reports/BIRADS%20skor%20art%C4%B1rma%20mimarileri.md)
  - Only the density + EMD part was run (v9) — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
- **How to turn quadrant labels into spatial supervision.** A quadrant constrains one axis in each view:
  - CC separates outer (lateral) from inner (medial), roughly the two image halves across the chest-wall-to-nipple axis. Which half is lateral depends on laterality and orientation; verify on images with markers.
  - MLO separates upper from lower, roughly the image halves tilted with the pectoral line.
  - UO maps to CC-lateral ∧ MLO-upper, UI to CC-medial ∧ MLO-upper, LO to CC-lateral ∧ MLO-lower, LI to CC-medial ∧ MLO-lower. Central/retroareolar is near the nipple in both views.
- **Three cheap ways to use it, all training-only, so inference cost is zero:**
  - (a) An **auxiliary location head**: a 1x1-conv evidence map on stage 4 (32x16). Compute a soft "evidence mass in half A vs half B" per view and train it with BCE against the half label. Only breasts with a quadrant label contribute: 4/5, plus the BI-RADS 2 cases that have side information, if their quadrant is filled.
  - (b) A **soft saliency prior**: a small penalty (weight ~0.1) on top-t% evidence that falls outside the allowed half. Keep it soft, because half-plane masks are coarse and MLO is oblique.
  - (c) **Tie it to the section 2 pooling head.** Use the same evidence map for top-t% / attention pooling, so the location signal directly shapes the evidence the classifier uses, as in GMIC.
- **Expected effect.** The analogs suggest +0.01 to +0.06 AUC when localization feeds the classifier, and roughly zero when it is only a regularizer (LEM, eye-tracking). The most likely benefit is on 4↔5, where the finding exists and morphology matters, and on BI-RADS 2 cases with a localized benign finding. Our realistic estimate is +0 to +0.02 Macro F1. It is low cost, at one run, but uncertain.
- **Risk.** Wrong or coarse masks can pull attention away from true findings. Quadrant kappa is 0.69 for central lesions, so mask central lesions loosely or drop them.

### Gaps
- No mammography (or other medical imaging) study with **quadrant-level** location supervision was found.
- The exact format of the MSR quadrant columns was not inspected (multiple quadrants? retroareolar or axillary codes? filled for BI-RADS 2?). The data is not in the repo.
- No controlled no-box vs box-supervision classification ablation in mammography was found. BiLoG-Net (segmentation-guided, CBIS AUC 97.1) has an ablation table that was not retrieved — [arXiv 2607.10188](https://arxiv.org/pdf/2607.10188)

## 4. Newer backbones (2023-2026) vs EfficientNet at high resolution; T4 memory/time and CPU inference

### Takeaway
No 2023-2026 study compares EfficientNetV2, ConvNeXt V2, MaxViT, Swin V2, VMamba/MambaVision or fine-tuned DINOv2/v3 against EfficientNet at ≥1024 px for whole-breast classification. At 512 px, ConvNeXtV2-T beat ResNet-50 by +0.6 AUC points on the large OPTIMAM set and +3.8 on the small SGM1k set. DINOv3 ViT-B tied with ResNet-50 on OPTIMAM and was +4.4 on SGM1k. MambaVision-T was the weakest. At high resolution, ConvNeXt-S is the strongest detection backbone (DINO detector, 1280x1600). Swin variants trail EfficientNet when pretraining is weak. ViT and Mamba models get expensive at 1024 px token counts, for training and for CPU inference.

### Cited Findings
- **Multi-task DETR, MIDL 2026 short paper:**
  - Setup: 512x512 inputs, malignancy and boxes. OPTIMAM has 24,643 images; SGM1k has 3,525.
  - Image-level AUC, OPTIMAM: ResNet-50 97.36, **ConvNeXtV2-T 97.96**, MambaVision-T 96.92, DINOv3 ViT-B/16 97.35.
  - Image-level AUC, SGM1k: 86.62, 90.44, 84.74, **90.97**.
  - F1, OPTIMAM: 89.54 / 90.15 / 91.83 / 92.02. F1, SGM1k: 75.45 / 83.79 / 77.96 / 84.25.
  - Localization mAP@0.5, OPTIMAM: ConvNeXtV2 25.08 vs DINOv3 18.05. SGM1k: DINOv3 27.04 vs ConvNeXtV2 23.79.
  - Hardware: 2x L40 48 GB, batch 32, up to 400 epochs.
  - — [arXiv 2608.09801](https://arxiv.org/html/2608.09801)
- **Resolution study (VinDr mass detection):**
  - Backbones: ResNet-50, Swin-T, HRNet-W32 and ConvNeXt-S, combined with several detectors.
  - Best mAP50 was 0.709 with DINO + ConvNeXt-S at 1280x1600, vs 0.580 for a Mammo-CLIP/FM baseline.
  - Median training time went from 0.45 to 1.40 h on an RTX 3090.
  - Per-backbone x resolution numbers are not tabulated.
  - — [arXiv 2611.04200](https://arxiv.org/html/2611.04200)
- **ConvNeXt-small vs EfficientNetV2-S on RSNA screening:** ConvNeXt was ahead by about 0.02 AUC. A reviewer summary says this is small relative to 4-fold CV variability. Secondary source only — [Pith summary of arXiv 2505.18725](https://pith.science/paper/2505.18725)
- **EfficientNetV2-M + Vision Mamba hybrid:** AUC 0.875 vs 0.850 for EfficientNetV2-M alone, on **ROI** CBIS-DDSM, not whole breast — [arXiv 2604.12437](https://arxiv.org/html/2604.12437)
- **LUMINA benchmark** (one of our training sources):
  - EfficientNet-B0 AUC improved from 90.66% at 224² to 92.13% at 512².
  - EfficientNet-B0 led BI-RADS classification, while Swin-T led density and was slightly better at 224².
  - Search snippets only.
  - — [arXiv 2603.14644](https://arxiv.org/pdf/2603.14644)
- **Frozen foundation encoders:** MIL-PF reaches 0.916 AUC on EMBED (binary) with a frozen DINOv2-G plus tiles. It also compared MammoCLIP, BiomedCLIP, RAD-DINO and DINOv3-H+, but those numbers were not retrieved — [arXiv 2603.09374](https://arxiv.org/html/2603.09374). A frozen MedSigLIP at 448 px reaches only 50.4 Macro F1 on VinDr 5-class BI-RADS — [arXiv 2607.06309](https://arxiv.org/pdf/2607.06309)
- Already in our notes (`architectures.md` §3):
  - patch-to-whole at 1152x896: ConvNeXt-B-22k best on VinDr (0.851), EfficientNet-B3 best on CBIS (0.833) — [arXiv 2503.19945](https://arxiv.org/html/2503.19945v3)
  - MamT4 at 512 px: EfficientNet-B3 79.2 vs Swin-V2-T 69.5 AUC — [arXiv 2411.01669](https://arxiv.org/html/2411.01669v1)
  - our own frozen probe found ImageNet B2 ≈ Mammo-CLIP B2 ≈ Mammo-CLIP B5 (0.536-0.539) — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
- **Compute estimate.** This uses standard published FLOPs at base resolution, scaled by pixel count; it was not measured here.
  - EfficientNet-B2: about 1.0 GMAC at 260² ≈ 8 GMAC per 1024x512 view.
  - ConvNeXt-T: 4.5 G at 224² ≈ 47 G per view, about 6x B2. ConvNeXt-S: about 91 G, about 12x.
  - ViT-B/16 at 1024x512 (2,048 tokens): about 250 G per view, about 30x B2.
  - CPU inference for 1,600 images would be about 6x / 12x / 30x our current per-model time.
  - On a T4, ConvNeXt's pointwise GEMMs use tensor cores well, so the wall-clock gap vs depthwise-heavy EfficientNet is likely about 2-3x for ConvNeXt-T. That would put 10 epochs at 1024x512 above the 4.5 h budget. Use about 6 epochs or 896x448.
  - Note that our runs are data-loading bound on 4 CPUs ([CLAUDE.md](/home/user/syz/CLAUDE.md)), which partly hides backbone cost.
- **Single-model accuracy.** No evidence suggests a backbone swap alone would beat Mammo-CLIP B2 on our task. The strongest evidence for ConvNeXt is on digital VinDr and on detection.
- **Where a new backbone helps.** The realistic value of a ConvNeXt(-V2)-T/S member is **ensemble diversity**. v8 (different resolution) raised the ensemble from 0.701 to 0.713 without single-model gain.
- **Not worth trying under our budget:** MambaVision/VMamba, Swin(-V2) and DINOv2/v3 ViTs. Reasons: weaker or no-better results at 512 px, quadratic cost at 1024 px, and no mammography-specific initialization in the families we may use (Mammo-CLIP covers only B2/B5).

### Gaps
- There are no measured T4 throughput or memory numbers for these backbones at 1024x512 in the literature. The figures above are estimates.
- No EfficientNetV2-S/M vs EfficientNet-B2/B3 comparison at ≥1024 px for BI-RADS.
- No fine-tuned DINOv2 mammography classification result at high resolution was found.
- The 2505.18725 numbers come from a secondary summary.

## 5. Synthesis: which architecture changes are most likely to raise our breast-level BI-RADS {1,2,4,5} Macro F1

### Takeaway
1. **First run:** a selective pooling head (top-t% or attention-MIL over the stage-3/4 tokens of both views, keeping GAP). It costs nothing at inference, and its pooling effect has the best quantified evidence: +0.01 to +0.02 AUC.
2. **Second run:** add quadrant-guided weak localization through that same evidence map. It is novel, cheap, and aimed at 4↔5, but unquantified.
3. **Optional add-on, not a main bet:** light cross-view attention, about +0.015 AUC vs late join in the only clean same-backbone ablation.
4. **Ensemble diversity, not single-model gain:** a ConvNeXt-T/S member.
5. **Only if native-resolution data is available:** a GMIC-style local branch.

### Cited Findings
- Pooling: GMIC GAP 0.903 vs top-2% 0.916 malignant AUC; ResNet-34 + fc 0.736 vs 1x1-conv head 0.889 — [ar5iv 2002.07613](https://ar5iv.labs.arxiv.org/html/2002.07613). MIL-PF mean 0.878 vs max 0.897 vs attention 0.896 — [arXiv 2603.09374](https://arxiv.org/html/2603.09374). RSNA 1st place: max best (snippet) — [Kaggle](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- Multi-scale attention-MIL on Mammo-CLIP B2 features: calcification 92.0 → 94.2, mass 73.0 → 79.2 AUC — [MICCAI 2025](https://papers.miccai.org/miccai-2025/paper/1992_paper.pdf)
- Cross-view attention vs late join: 0.788 → 0.801-0.803 AUC — [arXiv 2103.11390v2](https://arxiv.org/html/2103.11390v2). Fusion location: within about 1 F1 point on VinDr — [ar5iv 2309.02197](https://ar5iv.labs.arxiv.org/html/2309.02197)
- Spatial supervision through a localization pathway: +0.059 / +0.016 AUC — [ar5iv 1903.08297](https://ar5iv.labs.arxiv.org/html/1903.08297). Gaze supervision: +0.024 AUROC — [MICCAI 2021](https://dl.acm.org/doi/10.1007/978-3-030-87196-3_56). Null result for localization losses — [PMC12024162](https://pmc.ncbi.nlm.nih.gov/articles/PMC12024162/)
- Seed noise of about ±0.01 Macro F1, and ensemble gain from diversity (v6+v7 0.701 → +v8 0.713) — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
Ranked shortlist (our judgement, not measured):

| # | Change | Literature delta (closest analog) | Expected Macro F1 (ours) | T4 cost per run | CPU inference | Risk |
|---|---|---|---|---|---|---|
| 1 | Per-view top-t% (t≈2-5%) or gated attention-MIL pooling over stage-4 (optionally + stage-3) tokens, concatenated with GAP; optionally a joint CC+MLO attention pool | +0.013 malignant AUC (GMIC top-t vs GAP); +0.019 (MIL-PF max vs mean); +2.2 calcification / +6.2 mass AUC (FPN-MIL vs global B2, frozen) | +0.005 to +0.015 | ≈ v6 (≤4.5 h, 10 epochs) | ≈0 extra | Low |
| 2 | Quadrant-guided weak localization: per-view half-plane auxiliary head + soft saliency prior on the same evidence map | +0.016 to +0.059 AUC (pixel-label heatmaps); +0.024 (gaze aux); 0 in null studies | +0 to +0.02, mostly 4↔5 | ≈ v6 | 0 (training-only) | Medium (mask mapping, label format unknown) |
| 3 | 1-2 transformer layers of cross-view attention on stage-4 tokens, before pooling | +0.013 to +0.015 AUC vs late join (CBIS); ≤1 F1 point fusion-location effect (VinDr) | +0 to +0.01 | +~3% | negligible | Low, but likely within noise |
| 4 | ConvNeXt(-V2)-T at 1024x512 (ImageNet-22k init) as an extra ensemble member | ConvNeXt best on VinDr full-res (0.851) and best detection backbone at 1280x1600; ConvNeXtV2-T > ResNet-50 at 512 by 0.6-3.8 AUC | single ≈ B2; ensemble +0.005 to +0.01 | ~2-3x B2 → 6 epochs or 896x448 | ~6x B2 FLOPs | Medium (budget) |
| 5 | GMIC-style global + local branch on native-resolution crops | +0.021 malignant / +0.015 benign AUC (GMIC global vs fusion) | +0.01 to +0.02 only with native resolution | high (re-export + 2-stage) | ~1.5-2x | High (our PNGs are capped at 1536) |

- **Experiment design.** Use the v6/v10 recipe at 1024x512 with the holdout hash fixed and the same `train_seed`, and change one component per run. Accept a change only if the balanced Sinkhorn F1 gain is at least 0.015 on 1 seed, or holds over 2 seeds or in ensemble-level evaluation. Rows 1 and 2 share the evidence map, so run #1 first and then #1+#2.
- **Deprioritise:**
  - bilateral modules (no contralateral breast at test)
  - ViT/Swin/Mamba backbones
  - frozen foundation-model MIL (our probe: frozen ≈0.54 vs fine-tuned 0.68-0.70)
  - higher resolution alone (v8 null result)
  - additional auxiliary heads of the density/EMD type (v9 null result)

### Gaps
- All literature deltas are for malignancy or abnormality AUC (or detection recall). None measures breast-level 4-class BI-RADS Macro F1, so the conversion to our metric is a judgement call.
- Whether the competition test PNGs are at native resolution (about 2964x2364) or downsampled was not checked here. This determines whether row 5 is viable.
