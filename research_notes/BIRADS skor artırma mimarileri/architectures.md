# SOTA architectures for breast-level, two-view (CC+MLO) BI-RADS classification

Context: the team's model is an EfficientNet-B2 initialized from Mammo-CLIP, 1024x512 per view, shared encoder with concatenated features, about 15k breasts, BI-RADS {1,2,4,5}, balanced-holdout Macro F1 of about 0.70. The main errors are 2 predicted as 1, and 4 vs 5. Compute is a Kaggle T4 (16 GB), about 20 GPU h/week.

## 1. High-resolution approaches (GMIC/GLAM, NYU, patch-to-whole, MIL) and which resolution matters

### Takeaway
Higher resolution helps consistently, mostly on digital mammograms. In one study, halving the resolution cut AUC by about 0.04 (0.906 to 0.868). Patch-based pretraining followed by whole-image fine-tuning at about 1152x896 helped significantly on VinDr-Mammo, which is digital. Memory-efficient global-local models such as GMIC let you work at native resolution. All of these results are for malignancy detection, not multi-class BI-RADS.

### Cited Findings
- GMIC uses a low-capacity global module over the whole image to produce saliency maps, then a local module on the selected patches. This lets it run at the original mammogram resolution. It reaches AUC 0.93 for malignant breasts on the NYU screening dataset and 0.858 on CBIS-DDSM. Compared with ResNet-34 it has 28.8% fewer parameters, uses 78.4% less GPU memory, and trains 5.6x faster — [Shen et al., GMIC (PMC7828643)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7828643); [search summary (emergentmind 2002.07613)](https://api.emergentmind.com/papers/2002.07613)
- 3D-GMIC uses 78-90% less GPU memory than off-the-shelf CNNs and reaches AUC 0.831 on NYU and 0.848 on Duke DBT — [3D-GMIC, arXiv 2210.08645](https://arxiv.org/pdf/2210.08645.pdf)
- NYU (Wu et al. 2019/2020, IEEE TMI): a custom ResNet-22 tuned for depth/width at high resolution, trained on more than 1M images. A high-capacity patch-level network learns from pixel-level labels next to a breast-level network. Breast-level malignancy AUC is 0.895 and benign AUC is 0.756. Code is in nyukat/breast_cancer_classifier — [arXiv 1903.08297](https://arxiv.org/pdf/1903.08297.pdf); [PMC7427471](https://pmc.ncbi.nlm.nih.gov/articles/7427471)
- Patch-to-whole-image transfer (2025 study on CBIS-DDSM and VinDr-Mammo):
  - On VinDr, a full-resolution (1152x892) patch-pretrained classifier with ConvNeXt-Base-22k gets AUC 0.851. Fixed resizing to 576x448 gets 0.812 (best, ResNet-50).
  - On CBIS, EfficientNet-B3 at 1152x896 gets 0.833. At 576x448 the best is 0.817.
  - Patch pretraining significantly improved VinDr (p=0.0013) but not CBIS.
  - "Learn-to-resize" was worse than plain resizing.
  - Training used an A100 40 GB, about 24 h for ConvNeXt-B.
  - [arXiv 2503.19945v3](https://arxiv.org/html/2503.19945v3)
- SCREENet, synthetic 2D from DBT: AUC 0.906 at full resolution, 0.868 at 1/2 downsampling, 0.817 with more aggressive downsampling — [arXiv 2009.08563](https://arxiv.org/pdf/2009.08563)
- The RSNA 2023 Kaggle 1st place was a YOLOX-nano breast ROI crop followed by ConvNeXt-Small (4 folds). Training took about 8 days on a single A100. The classifier input size is not given in the README (it is in Kaggle discussion 392449) — [github dangnh0611/kaggle_rsna_breast_cancer](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
- In Nguyen et al. (VinDr subset), going from ResNet-34 at 512x512 to EfficientNet-B2 at 1024x768 raised study-level BI-RADS Macro F1 from 0.506 to 0.576 in the multi-view setting. Backbone and resolution change together, so the two effects can't be separated — [arXiv 2112.04490](https://ar5iv.arxiv.org/html/2112.04490)

### Inferences
- The team's 1024x512 sits below the "full resolution" used in the patch-to-whole work (1152x896, after cropping). The v8 plan of 1280x640 is the cheap direction. 1536x768 with EfficientNet-B2 on a T4 is probably feasible with AMP, gradient checkpointing and a batch of 4-8, but expect about 2.25x the time per epoch of 1024x512.
- GMIC-style or MIL patch heads mainly add localization of small findings, such as calcifications in BI-RADS 4. They could help the 4-vs-5 confusion, but no BI-RADS-specific evidence exists. A cheaper proxy is attention-MIL pooling over the CNN feature map instead of global average pooling.
- Patch pretraining needs lesion ROIs (MSR has quadrant info only; INbreast and CBIS have ROIs). Mammo-CLIP initialization may already provide much of that benefit.

### Gaps
- No GLAM numbers found (only the repo github.com/nyukat/GLAM).
- No study measured resolution vs **BI-RADS multi-class** F1 at 1024 vs 1536 vs 2048+.
- RSNA top-solution input sizes were not verified (the Kaggle writeups were not fetched).

## 2. Multi-view fusion: late concat vs cross-view attention / transformers; bilateral

### Takeaway
Multi-view beats single-view consistently: about +0.02 to +0.06 Macro F1 / AUC. There is little clean evidence that cross-view attention beats a well-tuned late fusion. Most papers compare against single-view, not against concatenation. Bilateral (contralateral) input adds about 0.03-0.045 AUC in older studies.

### Cited Findings
- Nguyen et al. averaged CC+MLO features per breast and fed them to LightGBM, on a VinDr private set of about 8.5k four-view studies.
  - Study-level BI-RADS Macro F1 rose from 0.558 to 0.576 with EfficientNet-B2 at 1024x768, and from 0.447 to 0.506 with ResNet-34.
  - Density Macro F1 rose from 0.553 to 0.617.
  - [arXiv 2112.04490](https://ar5iv.arxiv.org/html/2112.04490)
- MamT4 (2024) uses an EfficientNet-B3 at 512x512 per view. Each view's feature is split into 8 tokens. One transformer (12 layers) runs over 4 views: primary, ipsilateral, contralateral, and contralateral-ipsilateral.
  - On VinDr binary (BI-RADS 1-2 vs 4-5), Macro F1 is 76.8 against 75.5 for single-view with crop augmentation, and AUC is 84.0 against 83.8.
  - Crop augmentation alone gave most of the gain over the plain baseline (71.1 to 75.5).
  - There is no ablation of concat vs attention.
  - Backbone AUC: EfficientNet-B3 79.2, ResNet-18 78.1, Swin-V2-T 69.5, Swin-T 58.5.
  - [arXiv 2411.01669](https://arxiv.org/html/2411.01669v1)
- Two-view vs single-view averaging (2025 study): CBIS AUC 0.864 vs 0.842 (p=0.028). VinDr ConvNeXt two-view AUC 0.851 vs 0.802 with mean of single-view outputs (p=0.003). This is about +0.049 AUC on VinDr — [arXiv 2503.19945v3](https://arxiv.org/html/2503.19945v3)
- MV-Swin-T (2024) uses an "omni-attention" block with in-view self-attention plus cross-view attention for unregistered CC/MLO pairs, trained without pretraining — [arXiv 2402.16298](https://arxiv.org/html/2402.16298v1)
- An earlier hybrid CNN-transformer fused intermediate CC/MLO feature maps with global cross-view transformer blocks — [PMC9320758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9320758)
- The hybrid CNN-VSSM (2025, 4 views, CMMD-derived, 512x512) uses gated-attention view weighting, but the paper gives no quantitative comparison with plain concatenation — [arXiv 2507.16955](https://arxiv.org/html/2507.16955v1)
- Bilateral evidence:
  - Bi-ResNet with contralateral input: AUC +0.033 on average and up to +0.045 over single-view ResNets — [ICANN 2019 poster](https://e-nns.org/icann2019/online_posters/278.pdf)
  - Symmetry patches raised lesion AUC from 0.87 to 0.895 — [PMC5633751](https://pmc.ncbi.nlm.nih.gov/articles/PMC5633751)
  - One paper warns that healthy breasts are only roughly symmetric, not pixel-to-pixel — [arXiv 2009.14406](https://arxiv.org/pdf/2009.14406)

### Inferences
- The team already has a shared encoder with concatenated CC+MLO. The cheapest likely gain is to feed the **contralateral breast** as context: the same encoder runs over 4 images, and the head takes [ipsi CC, ipsi MLO, contra CC, contra MLO], or a difference feature. Each competition sample is a single breast (CC.png + MLO.png only), so this works **only if test samples can be paired with their contralateral breast**. Otherwise it is training-only and not usable. Check before building it.
- A light cross-view attention on the spatial feature maps (e.g. 2 transformer layers over the B2 last-stage tokens, about 32x16 per view at 1024x512) adds little memory on a T4. The evidence that it beats concat is weak, so treat it as an ablation, not a sure win.
- BI-RADS 2 vs 1 depends on detecting benign findings (calcifications, lymph nodes, cysts) that are often visible in only one view. Max-pooling or attention over views, rather than only concatenation, may help.

### Gaps
- No paper isolates concat vs cross-attention on BI-RADS multi-class with a strong CNN.
- "MaMVT" was not found under that name.
- No published bilateral ablation for BI-RADS 4 vs 5.

## 3. Backbones (EfficientNet, EfficientNetV2, ConvNeXt, ViT/Swin) at high resolution; T4 fit

### Takeaway
At high resolution on mammograms, CNNs (EfficientNet-B3/B2, ConvNeXt) beat or match ViT/Swin. ConvNeXt-Base-22k was best on digital VinDr in one study, and EfficientNet-B3 best on CBIS. Plain Swin/ViT perform poorly unless heavily pretrained.

### Cited Findings
- Full-resolution patch-to-whole results:
  - VinDr: ConvNeXt-Base-22k 0.851 AUC (best). CBIS: EfficientNet-B3 0.833 (best).
  - The study compared ResNet, DenseNet, EfficientNet B0-B4, EfficientNetV2-S/M and ConvNeXt T/S/B.
  - ImageNet accuracy correlated with mammography performance only when patch pretraining was used (r=0.73 on VinDr).
  - [arXiv 2503.19945v3](https://arxiv.org/html/2503.19945v3)
- MamT4 encoder comparison (VinDr, 512 px, AUC): EfficientNet-B3 79.2, ResNet-18 78.1, MobileNet-V3 76.6, Swin-V2-T 69.5, SegFormer-B1 61.6, Swin-T 58.5 — [arXiv 2411.01669](https://arxiv.org/html/2411.01669v1)
- The RSNA 2023 1st place used ConvNeXt-Small — [github](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
- MAM-CLIP (2026) uses a ConvNeXt vision encoder at 1024x768 — [arXiv 2605.19359](https://arxiv.org/html/2605.19359)
- Mammo-CLIP offers EfficientNet-B2/B5 image encoders pretrained on UPMC (+VinDr) at 1520x912. It reports mass, calcification and density fine-tuning on VinDr, not BI-RADS — [Mammo-CLIP project page](https://shantanu-ai.github.io/projects/MICCAI-2024-Mammo-CLIP); the resolution comes from [Mammo-CLIP Dissect, arXiv 2509.21102](https://arxiv.org/pdf/2509.21102)

### Inferences
- On a T4 in fp16, EfficientNet-B2/B3 at 1280-1536 long side and ConvNeXt-Tiny/Small at about 1152-1280 should fit at batch 4-8 with gradient checkpointing. ConvNeXt-Base at full resolution is likely too slow for a 20 h/week budget, given that it took about 24 h on an A100 in the 2025 study.
- Mammo-CLIP B5 (pretrained at 1520x912) is the most natural upgrade, because its domain pretraining matches. Its compute cost is about 2-3x B2.
- The ViT/Swin evidence at mammography resolution is negative or weak for this data size (about 15k breasts). Not recommended.
- The team's earlier finding that data loading is the bottleneck (about 4 CPU cores) matters more than the choice of backbone FLOPs on Kaggle. Pre-resized caches and GPU-side augmentation help.

### Gaps
- No head-to-head of EfficientNetV2 vs EfficientNet at about 1536 px on BI-RADS.
- No measured T4 throughput numbers in the literature. The inferences above are estimates.

## 4. Published BI-RADS multi-class results (datasets, metrics, architectures)

### Takeaway
Reported BI-RADS multi-class Macro F1 is low in general: about 0.46-0.58 for 5 classes, and about 0.70-0.78 for 3-class or merged setups. The most relevant result is **MAM-CLIP on the Turkish TEKNOFEST 2023 dataset** (Ministry of Health, 42,940 images from 10,735 patients), which is likely related to the MammosighTR source. It reaches 3-class Macro F1 of about 0.70-0.71 with a ConvNeXt at 1024x768.

### Cited Findings
- **MAM-CLIP (arXiv 2605.19359, 2026):**
  - Data: TEKNOFEST 2023 (Turkish MoH competition), 42,940 images from 10,735 patients, plus EMBED.
  - Classes: BI-RADS 6 merged into 5, BI-RADS 3 dropped. The 3-class setup is {1,2}, {0}, {4,5}. 5-class results appear only in figures.
  - Model: ConvNeXt (ImageNet), 1024x768, YOLOX breast crop, 4-fold CV, A100. Contrastive and MLM pretraining used 2,313 atlas image-caption pairs.
  - 3-class Macro F1 with VLM pretraining: 0.685 (10K samples), 0.701 (20K), 0.711 (30K), 0.706 (41K). The ImageNet baseline with all 43K samples: 0.700.
  - Gain is +14% at 1K labels and about +1% at 40K.
  - No Mammo-CLIP baseline.
  - [arXiv 2605.19359](https://arxiv.org/html/2605.19359); [abstract](https://arxiv.org/abs/2605.19359)
- **Nguyen et al.** (VinDr private set, BI-RADS 1-5 at study level): best Macro F1 0.576 with EfficientNet-B2 at 1024x768, CC/MLO feature averaging and LightGBM — [arXiv 2112.04490](https://ar5iv.arxiv.org/html/2112.04490)
- **Hybrid CNN-VSSM** (TOMPEI-CMMD, 1,360 patients, 4 views, 512x512, ResNet-18 + Mamba-VSSM) — [arXiv 2507.16955](https://arxiv.org/html/2507.16955v1):
  - BI-RADS {1,5}: Macro F1 0.983
  - BI-RADS {1,3,5}: 0.779 (ResNet-18 0.776, ResNet-50 0.762)
  - BI-RADS 1-5: 0.460 multi-task, 0.490 single-task
- **Ordinal-loss study (2026):** EfficientNet-B3, normal (1) / benign (2) / malignant (4-6), trained on VinDr + INbreast + EMBED.
  - VinDr validation Macro F1 is about 0.57-0.59 at 512 px.
  - INbreast test Macro F1 is 0.68-0.72.
  - The final EMD model at 1024x1024 reaches INbreast Macro F1 0.733 and accuracy 0.752.
  - [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
- **MamT4:** VinDr binary BI-RADS (1-2 vs 4-5), Macro F1 76.8 — [arXiv 2411.01669](https://arxiv.org/html/2411.01669v1)

### Inferences
- The team's 4-class {1,2,4,5} balanced Macro F1 of about 0.70 is already in line with or above published numbers. Separating BI-RADS 1 from 2 is the hardest part across all papers (normal vs benign is the weak pair in the 3-class ordinal study too). Big jumps from architecture alone are unlikely. Expect +0.01 to +0.03 from resolution, ensembles or bilateral context.
- TEKNOFEST 2023 overlaps in source with MammosighTR. MAM-CLIP's code (github.com/igulluk/MAM-CLIP) and its released preprocessed TEKNOFEST set are worth checking. The team's leak rules apply: competition images may overlap.

### Gaps
- No EMBED or CBIS-DDSM BI-RADS 4-class {1,2,4,5} results found.
- MAM-CLIP 5-class numbers are only in figures, not extracted.
- Chinese-dataset BI-RADS work beyond CMMD was not covered.

## 5. Ordinal-aware losses (CORAL, CORN, EMD, CDW-CE, label smoothing)

### Takeaway
Ordinal losses give small, mostly not significant Macro F1 gains over CE: about +0.01 on VinDr, and up to +0.045 on the small INbreast test. EMD and CDW-CE, or CE combined with a weighted-kappa loss, are the best options. CORAL and CORN are not better than CE on Macro F1. Label smoothing gave no significant gain. Dataset-level balancing mattered more than any loss.

### Cited Findings
- Macro F1 by loss, VinDr validation (5 seeds, EfficientNet-B3, 512 px) — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/):
  - CE 0.583
  - EMD 0.593
  - CDW-CE 0.592
  - CE + weighted kappa 0.589
  - CORAL 0.574
  - CORN 0.575
  - weighted kappa alone 0.561
- Macro F1 by loss, INbreast test, same study:
  - CE 0.677
  - CE + weighted kappa 0.722
  - CDW-CE 0.719
  - CORAL 0.698
  - CORN 0.690
  - EMD 0.686
- The authors say the gains are within seed variability. Only AUROC improvements reached significance (EMD p≈0.03 on validation; CE+WK p≈0.01 and CDW-CE p≈0.04 on test). Dataset-level balancing beat label-level balancing or loss weighting. Label smoothing was not significant. — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
- An earlier ordinal approach (OHPL loss) on BI-RADS 1-5 — [EasyChair preprint](https://easychair.org/publications/preprint/qzlj)

### Inferences
- For the team, 4 vs 5 is an adjacent-class confusion, and so is 1 vs 2. Ordinal losses mostly reduce far-off errors (such as 1 vs 5), which the team rarely makes, so the expected Macro F1 gain is small. A cheap try is CE + 0.1-0.3 × EMD or CDW-CE as an auxiliary loss. Keep the CE argmax and Sinkhorn balancing at inference.
- The 1-vs-2 problem is more likely a label-noise and finding-detection issue (BI-RADS 2 means a benign finding is present). Auxiliary supervision can help here, for example multi-task density, findings, or calcification/mass heads where labels exist, such as Mammo-CLIP concepts or VinDr-like finding labels.

### Gaps
- No ordinal-loss study with the {1,2,4,5} label set or at more than 1024 px.
- Severe-error-distance analyses were claimed but not shown.
