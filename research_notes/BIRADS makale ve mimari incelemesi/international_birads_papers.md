# International BI-RADS assessment-category classification on full-field mammograms (2017 to Nov 2026): catalog, per-class results, design choices

Scope: multi-class BI-RADS *assessment* categories (not density A-D). Works on Turkish TEKNOFEST/MammosighTR data (e.g. MAM-CLIP, arXiv 2605.19359) are excluded; they are covered by another researcher. Items already in `BIRADS skor artırma mimarileri/architectures.md` §4 and `foundation_models.md` are only cross-referenced or corrected here. Research date: 5 Nov 2026. Most numbers below were read from the original tables, using full texts fetched from arXiv, ar5iv, Europe PMC and medRxiv. Abstract-only items are marked.

Team context, used when judging relevance: breast-level BI-RADS {1,2,4,5}, CC+MLO, balanced test, Macro F1. The current model is a shared EfficientNet-B2 (Mammo-CLIP init) at 1024x512 with concatenated CC/MLO features. The ensemble's balanced holdout Macro F1 is about 0.715.

## 1. Paper catalog: dataset, class setup and unit, size, backbone, resolution, views and fusion, init, loss, imbalance, metrics, per-class results, ablations

### Takeaway
The catalog below has 20 primary papers, plus 4 cross-referenced from earlier notes. Credible multi-class BI-RADS results are modest:
- 5-class macro-F1 is about 0.50-0.68: VinDr image level, VinDr's Hanoi private part, and fine-tuned or probed foundation models.
- 7-class EMBED balanced accuracy is about 0.40.
- The very high numbers come from protocols that are not comparable or are probably leaky:
  - Tsai 2022: 94% accuracy, but it is a 224-px block-level classifier with no described patient split.
  - KAU-BCMD (Sci Rep 2026): 99%, with 6 BI-RADS-5 patients.
  - MammoWise: 0.74, using a rebalanced 4-view composite and a QLoRA VLM.

Per-class results are reported only by a few papers: Tsai 2022, Nguyen 2022, Tran 2023 and DB-ATRG. In the three image- or breast-level ones (Nguyen, Tran, DB-ATRG), BI-RADS 4 (and 3) is usually the weakest class. BI-RADS 2 sits at F1 about 0.59-0.66. BI-RADS 1 is strongest in the imbalanced CNN tests (F1 0.80-0.89), but DB-ATRG's recall for it is only 0.47. Tsai's block-level classifier is the exception: BI-RADS 1 is its weakest class.

### Cited Findings

#### Summary table (details per paper follow)
| # | Paper | Data / origin | Classes, unit | Model, input | Headline result (split) | Source |
|---|---|---|---|---|---|---|
| 1 | Geras et al. 2017 (arXiv) | NYU; 129,208 patients / 201,698 exams / 886,437 images | BI-RADS 0/1/2, exam (4 views) | 4-column MV-DCN from scratch, 2600x2000 per view | test macAUC 0.733 (1-vs-rest 0.794, 2-vs-rest 0.787) | [arXiv 1703.07047](https://arxiv.org/abs/1703.07047) |
| 2 | Wu et al. 2019/2020 (IEEE TMI) | NYU | BI-RADS 0/1/2 as pretraining, exam | 4-column ResNet-22 | val averaged AUC 0.748; image-only cancer AUC 0.687 → 0.827 with BI-RADS pretraining | [arXiv 1903.08297](https://arxiv.org/abs/1903.08297) |
| 3 | Tsai et al. 2022 (Sensors) | E-Da Hospital, Taiwan; 5,733 images / 1,490 patients | 0,1,2,3,4A,4B,4C,5; 224-px **block** | EfficientNet-B0-style, 224x224x1 | block-level acc 94.22%, mean F1 95.11% | [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/) |
| 4 | Nguyen et al. 2022 (IEEE EMBC) | Hanoi Medical Univ. Hospital (VinDr private part); 8,509 four-view studies | BI-RADS 1-5; breast and study | per-view EfficientNet-B2 1024x768 → CC/MLO feature average → LightGBM | study macro-F1 0.5759 (single-view 0.5577) | [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490) |
| 5 | Tran et al. 2023 (IEEE SSP; arXiv 2022) | H108 + HMUH 36,614 images; VinDr 20k; MIAS | BI-RADS 1-5, image | EfficientNet-B2 1024x768, full FT | VinDr macro-F1 0.607 → 0.676 with lesion "transparency" augmentation | [arXiv 2203.10609](https://arxiv.org/abs/2203.10609) |
| 6 | Truong et al. 2023 (arXiv) | VinDr subset; CMMD | BI-RADS 2 vs 4+5, ipsilateral CC+MLO | ResNet-18, 800 px, 5 fusion points | macro-F1 75.34 (middle fusion, concat) | [arXiv 2309.02197](https://arxiv.org/abs/2309.02197) |
| 7 | MaMA, Du et al. (IPMI 2025) | EMBED (364,564 images for pretraining) | 7 BI-RADS classes, image | DINOv2 ViT-B + text, 518x518 | FT bACC 40.31 / AUC 77.36 | [arXiv 2409.18119](https://arxiv.org/html/2409.18119) |
| 8 | GLAM, Du et al. (MICCAI 2025) | EMBED; VinDr | EMBED 3-class; VinDr 5-class | ViT-B multi-view VLP, 518x518 | VinDr FT bACC 41.87 (Mammo-CLIP-B5 42.78) | [arXiv 2509.10344](https://arxiv.org/html/2509.10344) |
| 9 | VersaMammo (arXiv 2025/26) | 679,911 images from 21 datasets | BI-RADS 0-5 (dataset-dependent) | EfficientNet-B5 student, 512x512, linear head | VinDr macro-F1 54.25 / BACC 50.70 | [arXiv 2509.20271](https://arxiv.org/html/2509.20271) |
| 10 | MammoDINO, Zhou et al. (GE, arXiv 2025) | 1,400,323 2D images | "BIRADS score" multiclass, 5 datasets | ViT-B/14 518x518, FT with MLP head | VinDr F1 0.566 (MammoCLIP 0.518); CMMD 0.762 | [arXiv 2510.11883](https://arxiv.org/abs/2510.11883) |
| 11 | Token-based dual-view fusion (arXiv 2607.06309, 2026) | VinDr; CMMD | VinDr 5-class | frozen MedSigLIP 448 + prompt tokens + cross-view fusion | macro-F1 50.40, AUC 0.809 | [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1) |
| 12 | MammoWise (arXiv 2602.22462, 2026) | VinDr | BI-RADS 1-5, patient (4-view composite) | MedGemma-4B QLoRA, 512 px per view | macro-F1 0.7404 (see caveats) | [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1) |
| 13 | DB-ATRG, Phan et al. (medRxiv Jul 2026) | VinDr + DMID | BI-RADS 1-5 (4a-c) | MedGemma 1.5 QLoRA, long side ≤512 | accuracy 0.41; recall: 1 0.47, 2 0.48, 4 0.29, 5 0.50 | [medRxiv](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf) |
| 14 | "Clinically Aware Learning" ordinal study (J Clin Med 2026) | VinDr + INbreast + EMBED | normal (1) / benign (2) / malignant (4-6) | EfficientNet-B3, 512 → 1024 | INbreast test macro-F1 0.733 (final EMD model) | [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/) |
| 15 | Mammo-FM (arXiv 2512.00198) | 821k mammograms | VinDr BI-RADS 1-2 vs 4-5, patient | EfficientNet-B5 1520x912, FT | AUROC 0.93 | [arXiv 2512.00198](https://arxiv.org/html/2512.00198) |
| 16 | Tan et al. 2025 (Insights into Imaging) | Henan, China; 24,866 breasts / 12,433 women | malignancy score used to restratify BI-RADS 3/4/0 | patch segmentation maps + EfficientNet-B0 1100x600 | in BI-RADS 3-4: AUC 0.892-0.988 vs lexicon 0.828-0.873 | [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/) |
| 17 | BI-RADS 4 biopsy reduction (Front. Oncol. 2025) | Shenzhen, 557 BI-RADS 4 lesions | benign or high-risk vs malignant within 4A/4B/4C | DL model | AUC 0.790, accuracy 78.8% | [PMC12170291](https://pmc.ncbi.nlm.nih.gov/articles/PMC12170291/) |
| 18 | Sabani et al. 2022 (Diagnostics) | Zurich; 1,744 mammograms / 438 patients → 7,242 patches | BI-RADS 1 / 2-3 / 4-5, patch | dCNN | test accuracy 73.8-89.8% (abstract-level) | [PMC9318280](https://pmc.ncbi.nlm.nih.gov/articles/PMC9318280/) |
| 19 | MobileNetV1+ViT on KAUBC (Sci Rep 2026) | KAU-BCMD (Saudi) | BI-RADS 1/3/4/5, image | MobileNetV1+ViT 224 → PCA → bagging LR | about 99% accuracy (implausible) | [PMC12920763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920763/) |
| 20 | Mam-Incept-Net (PeerJ CS 2025) | 2 hospitals in Adana, Turkey (private, **not** TEKNOFEST); 802 patients / 2,566 images | BI-RADS 0 / 1 / benign / malignant | Inception + ConvNeXt modules, 224 | accuracy 82.08-86.27% | [PMC12453803](https://pmc.ncbi.nlm.nih.gov/articles/PMC12453803/) |

Cross-referenced (in earlier notes): MamT4 (VinDr BI-RADS 1-2 vs 4-5, EfficientNet-B3 512, macro-F1 76.8), hybrid CNN-VSSM (TOMPEI-CMMD BI-RADS 1-5 macro-F1 0.46-0.49), patch-to-whole (VinDr BI-RADS-derived binary), and the 2026 OOD linear-probe benchmark (arXiv 2607.10358). See `architectures.md` §2/§4 and `foundation_models.md`.

#### 1. Geras et al. 2017, "High-resolution breast cancer screening with multi-view deep convolutional neural networks"
- Data and labels:
  - NYU screening data: 129,208 patients, 201,698 exams, 886,437 images. Exam-level labels BI-RADS 0 (incomplete), 1 (normal) and 2 (benign). The split is by patient, in order: the first 80% of patients are used for training.
  - Exam counts for BI-RADS 0/1/2: train 21,946 / 74,832 / 67,446; validation 2,634 / 11,542 / 10,376; test 1,341 / 5,986 / 5,595.
  - The authors used the full data without artificial class balancing.
  - [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Architecture (MV-DCN):
  - One DCN column per view (L-CC, R-CC, L-MLO, R-MLO). The CC columns share weights, as do the MLO columns.
  - Input is 2600x2000 per view, "without any downscaling". Aggressive strided convolutions are used early.
  - Each column ends in global average pooling to 256-d. The four 256-d vectors are concatenated, then pass through an FC layer of 1024 units and a softmax.
  - Right views are flipped horizontally. Images get per-image mean/std normalization, random-crop augmentation, input noise and dropout.
  - [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Test results (metric: macAUC, the mean of one-vs-rest AUCs): 0-vs-others 0.618, 1-vs-others 0.794, 2-vs-others 0.787, macAUC 0.733 — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Resolution ablation (Table IV, full training set, bicubic downscaling):

  | Scale | macAUC | 1-vs-others | 2-vs-others | 0-vs-others |
  |---|---|---|---|---|
  | ×1/8 | 0.678 | 0.718 | 0.729 | 0.587 |
  | ×1/4 | 0.692 | 0.742 | 0.750 | 0.585 |
  | ×1/2 | 0.722 | 0.779 | 0.777 | 0.611 |
  | ×1 | 0.733 | 0.794 | 0.787 | 0.618 |

  [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Training-set-size ablation (Table III, random subsets), macAUC: 1% 0.537, 2% 0.603, 5% 0.660, 10% 0.681, 20% 0.690, 50% 0.716, 100% 0.733. Over the same fractions, 1-vs-others goes 0.738 (10%) → 0.774 (50%) → 0.794 (100%), and 2-vs-others goes 0.742 → 0.771 → 0.787. The authors say performance "has not saturated and is expected to improve with more data". — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Confidence: macAUC is 0.865 on the 10% most confident test predictions and 0.811 on the top 30% ("HC-macAUC") — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Reader study (500 random test exams), macAUC:
  - Committee of radiologists 0.704, MV-DCN 0.688, committee + MV-DCN ensemble 0.735.
  - Per class (radiologists / model / ensemble): 0-vs-others 0.650 / 0.547 / 0.653; 1-vs-others 0.765 / 0.757 / 0.792; 2-vs-others 0.699 / 0.759 / 0.759.
  - In the authors' words, the model is "clearly worse than the committee of the radiologists in recognizing BI-RADS 0 and clearly better in recognizing BI-RADS 2".
  - [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- Agreement (Cohen's kappa): dataset labels vs readers R1-R4 were 0.29, 0.24, 0.24 and 0.26; reader pairs were 0.29-0.50. The authors conclude that "predicting BI-RADS without prior exams and information about the patient is very difficult even for well-trained human experts". — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)

#### 2. Wu et al. 2019/2020 (NYU, IEEE TMI): BI-RADS as the pretraining task
- The same NYU BI-RADS 0/1/2 task was used to pretrain a 4-column ResNet-22 (weights shared within the CC and MLO branches). It ran 111 epochs, 326 h on 4 V100s, and reached a validation averaged AUC of 0.748. The motivation was more than 99,528 training exams with BI-RADS 0/2 labels against 4,844 biopsy-proven cancer exams. The authors note the BI-RADS labels are "potentially much noisier than biopsy outcomes". — [arXiv 1903.08297](https://arxiv.org/abs/1903.08297)
- Effect of BI-RADS pretraining on cancer classification (Table S6, screening population, single model):

  | Model | Malignant AUC (pretrained vs random init) | Benign AUC (pretrained vs random init) |
  |---|---|---|
  | Image-only | 0.827 vs 0.687 | 0.731 vs 0.657 |
  | Image + heatmaps | 0.886 vs 0.856 | 0.747 vs 0.701 |

  [arXiv 1903.08297](https://arxiv.org/abs/1903.08297)

#### 3. Tsai et al. 2022 (Sensors 22(3):1160), E-Da Hospital, Taiwan
- Data and annotations:
  - 5,733 mammograms of 1,490 patients (1,434 LCC, 1,436 RCC, 1,433 LMLO, 1,430 RMLO), from 2004-2010.
  - Six radiologists annotated lesions, 4,557 in total. By category: 0: 520, 1: 0, 2: 2,125, 3: 847, 4A: 367, 4B: 277, 4C: 217, 5: 204.
  - [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)
- Unit of classification: overlapping 224x224 blocks (stride 36 px), kept only if breast tissue covers at least 90% of the block.
  - A block takes its lesion's category if at least 50% of the block, or at least 50% of the lesion, overlaps.
  - With several lesions, the order of precedence is 5 > 4C > 4B > 4A > 0 > 3 > 2. A block with no lesion is "BI-RADS 1".
  - That gives 327,523 training and 85,683 test blocks. The split is described only as "All the block images were divided into two parts". No patient-level split is described.
  - [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)
- Model: EfficientNet-style (stem, 16 MBConv blocks with SE and Swish), 224x224x1 input, categorical CE, batch 128, 350 epochs, Ranger optimizer, RTX 3090 — [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)
- Block-level results:
  - Overall accuracy 94.22%; mean sensitivity 95.31%, specificity 99.15%, precision 94.93%, F1 95.11%, AUC 0.9723.
  - Per-class F1 (%): 0: 97.55, **1: 83.50**, 2: 92.72, 3: 93.88, 4A: 97.85, 4B: 98.25, 4C: 98.62, 5: 98.50. BI-RADS 1 has the lowest sensitivity (81.22%); BI-RADS 2's is 92.65%.
  - [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)

#### 4. Nguyen et al. 2022 (EMBC; arXiv 2112.04490), Hanoi Medical University Hospital (the private part of VinDr)
- Data and labels: 36,138 images from 9,911 studies; 8,509 are four-view studies. Three radiologists assigned BI-RADS 1-5 and density. The multilabel-stratified split is 5,792 / 1,266 / 1,271 studies. — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
- Model:
  - Breast crop with YOLOv5.
  - Four view-specific backbones, each trained separately: ResNet-34 at 512x512, or EfficientNet-B2 at 1024x768 (feature map 32x24x1408).
  - Feature fusion: global average pooling, then L-CC+L-MLO and R-CC+R-MLO features are averaged, then LightGBM.
  - Training: CE loss, SGD with momentum and cosine learning rate.
  - [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
- Per-class F1, EfficientNet-B2, study level:

  | Setting | BI-RADS 1 | 2 | 3 | 4 | 5 | Macro |
  |---|---|---|---|---|---|---|
  | Single-view | 0.80 | 0.63 | 0.35 | 0.28 | 0.72 | 0.5577 |
  | Multi-view | 0.82 | 0.66 | 0.43 | **0.28** | 0.70 | 0.5759 |

  At breast level with multi-view, the left breast scores 0.88/0.63/0.37/0.19/0.83 (macro 0.5802) and the right breast 0.89/0.62/0.35/0.29/0.55 (macro 0.5393). — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
- ResNet-34 at 512, study level: single-view 0.65/0.53/0.23/0.18/0.64 (macro 0.4473), multi-view 0.78/0.56/0.27/0.20/0.72 (macro 0.5063). On DDSM pathology (normal/benign/malignant), study-level macro-F1 is 0.5733 single-view and 0.6702 multi-view. — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)

#### 5. Tran et al., "A Novel Transparency Strategy-based Data Augmentation Approach for BI-RADS Classification of Mammograms" (IEEE SSP 2023; arXiv 2203.10609)
- Data:
  - Private: 36,614 screening images from Hospital 108 and HMUH (2018-2020), with three radiologists. The image split is 25,373 / 5,398 / 5,393 (train/val/test).
  - Training-set counts for BI-RADS 1-5: 16,203 / 5,435 / 1,699 / 1,514 / 522. Test counts: 3,376 / 1,191 / 369 / 338 / 119.
  - 2,503 images have mass boxes.
  - VinDr uses its official split: 16,000 training and 4,000 test images.
  - [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- Model: breast-detector crop and flip, EfficientNet-B2 at 1024x768, CE loss, SGD with cosine learning rate, 50 epochs with early stopping after 15. Evaluation is image-level 5-class macro-F1. — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- Method: lesion bounding boxes from BI-RADS 3/4/5 images are alpha-blended ("transparency") into other images. This generates extra high-risk samples. — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- Per-class F1 (BI-RADS 1 / 2 / 3 / 4 / 5 → macro):

  | Dataset | Baseline | CutMix | Transparency |
  |---|---|---|---|
  | VinDr | 0.89 / 0.59 / 0.55 / 0.51 / 0.50 → **0.607** | 0.89 / 0.59 / 0.53 / 0.48 / 0.56 → 0.611 | 0.89 / 0.61 / 0.68 / 0.50 / 0.69 → **0.676** |
  | Private | 0.85 / 0.59 / 0.21 / 0.52 / 0.60 → 0.552 | 0.85 / 0.59 / 0.25 / 0.57 / 0.68 → 0.589 | 0.86 / 0.61 / 0.31 / 0.57 / 0.63 → 0.595 |

  On MIAS (normal/benign/malignant), macro-F1 goes from 0.428 to 0.455. — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)

#### 6. Truong et al. 2023, "Delving into Ipsilateral Mammogram Assessment under Multi-View Network" (arXiv 2309.02197)
- Task: VinDr subset with BI-RADS 2 as "benign" and 4+5 as "suspicious". BI-RADS 1 was dropped "due to the heavy imbalance", and BI-RADS 3 for "inconsistent annotation". The split is 4,532 train/val and 1,132 test images (4,676 benign, 988 suspicious). Inference uses both ipsilateral views. — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
- Model: ResNet-18, 800 px, SGD for 200 epochs. — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
- Macro-F1 by fusion point (Table 1):

  | Fusion point | Concat | Average |
  |---|---|---|
  | Pre | 73.28 | 68.71 |
  | Early | 69.44 | 71.49 |
  | Middle | **75.34** | 74.00 |
  | Late | 74.91 | 74.09 |
  | Post | 74.48 | 74.08 |

  [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)

#### 7. MaMA (Du et al., IPMI 2025)
- Setup:
  - Pretraining on 364,564 EMBED 2D images, with a DINOv2 ViT-B image encoder and a BioMedLM text encoder (LoRA). Input is 518x518, padded with aspect ratio kept.
  - BI-RADS task: 7 classes, image-level, patient-level 70/10/20 split. The test subset is 7,666 images sampled to follow the data distribution. All BI-RADS 5 and 6 images were kept in test.
  - Metrics: bACC and AUC.
  - [arXiv 2409.18119](https://arxiv.org/html/2409.18119)
- Results, bACC/AUC %:

  | Model | Full FT 100% | Other settings |
  |---|---|---|
  | MaMA | 40.31 / 77.36 | LP 100% 39.75 / 77.50; zero-shot 31.04 / 74.83 |
  | ConVIRT | 34.54 / 74.05 | |
  | CLIP | 34.25 / 71.61 | |
  | MGCA | 34.15 / 73.89 | |
  | MM-MIL | 33.05 / 71.26 | |
  | DINOv2-ViT | 30.83 / 71.73 | |
  | Mammo-CLIP-B2 (official weights) | 25.04 / 69.01 | |
  | Mammo-CLIP-B5 (official weights) | 25.03 / 70.26 | |
  | Random-ViT | 22.87 / 62.59 | |

  [arXiv 2409.18119](https://arxiv.org/html/2409.18119)

#### 8. GLAM (Du et al., MICCAI 2025)
- Setup: geometry-guided CC↔MLO local alignment VLP, ViT-B at 518x518, about 200k-257k EMBED pretraining images. Metrics are bACC and AUC. — [arXiv 2509.10344](https://arxiv.org/html/2509.10344)
- EMBED 3-class BI-RADS, bACC/AUC %:

  | Model | Full FT | Other settings |
  |---|---|---|
  | GLAM | 51.81 / 67.34 | LP 100% 50.07 / 66.59; zero-shot 47.24 / 64.86 |
  | MGCA | 50.37 / 65.70 | |
  | MaMA | 49.95 / 66.06 | |
  | ConVIRT | 49.41 / 65.41 | |
  | CLIP | 45.77 / 61.79 | |
  | DINOv2 | 43.46 / 60.33 | |
  | Mammo-CLIP-B2 | 43.03 / 60.75 | |
  | Mammo-CLIP-B5 | 38.58 / 61.46 | |

  [arXiv 2509.10344](https://arxiv.org/html/2509.10344)
- VinDr 5-class BI-RADS: see Section 2.
- Ablation: removing geometry-guided local alignment "greatly harms performance, especially under full fine-tuning". Same-position negatives add about 2% in zero-shot and LP. — [arXiv 2509.10344](https://arxiv.org/html/2509.10344)

#### 9. VersaMammo ("A Versatile Foundation Model for AI-enabled Mammogram Interpretation", arXiv 2509.20271)
- Data and training:
  - 679,911 mammograms from 21 datasets.
  - Stage 1: a ViT teacher with SSL (MIM + contrastive) on 389,100 unlabeled images.
  - Stage 2: an **EfficientNet-B5** student trained with KD from the teacher, dual-head CE (BI-RADS + composition) and a contrastive loss, on 365,428 labeled images.
  - [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- Classification protocol: 512x512 (518 for MAMA ViT-B). The supplement says features from each FM were "fed into a linear classifier", while the main text says the FMs were "fine-tuned". So the protocol is ambiguous, most likely a frozen backbone with a linear head. BI-RADS categories are 0-5; BI-RADS 4 subclassification (4A-4C) is a separate task. — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- Internal BI-RADS (Table 12), BACC / macro-F1 / macro-AUC %:

  | Dataset | VersaMammo | MAMA | Mammo-CLIP-B5 | Mammo-CLIP-B2 |
  |---|---|---|---|---|
  | VinDr | 50.70 / 54.25 / 84.69 | 47.70 / 46.40 / 79.42 | 37.66 / 41.30 / 77.79 | 35.77 / 39.26 / 76.69 |
  | EMBED | 37.53 / 32.37 / 78.79 | 30.58 / 28.84 / 76.67 | 29.21 / 26.64 / 74.22 | 30.28 / 26.93 / 73.48 |
  | INbreast | 67.07 / 46.00 / 87.55 | 60.98 / 37.27 / 79.20 | 54.88 / 35.18 / 84.23 | 54.88 / 33.12 / 69.71 |
  | KAU-BCMD | 85.00 / 58.13 / 93.78 | 85.42 / 60.82 / 93.40 | 83.33 / 59.34 / 93.50 | 82.71 / 54.24 / 93.91 |
  | CBIS-DDSM | 64.25 / 57.05 / 84.76 | 63.53 / 57.68 / 83.35 | 62.23 / 56.27 / 83.37 | 64.83 / 61.20 / 84.64 |
  | CDD-CESM | 62.00 / 48.20 / 85.81 | 58.00 / 39.58 / 83.20 | 56.00 / 51.09 / 79.80 | 49.00 / 40.78 / 78.45 |
  | RSNA | 57.03 / 59.91 / 79.92 | 56.56 / 56.87 / 78.10 | 51.65 / 54.36 / 76.61 | 52.72 / 55.37 / 76.28 |

  Average internal BI-RADS macro-AUC: VersaMammo 82.95%, MAMA 80.07%, Mammo-CLIP B2 78.46%. — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- External BI-RADS (head trained on the pretraining data), CDD-CESM: VersaMammo 41.84 / 40.95 / 74.54, MAMA 38.16 / 37.59 / 67.94, Mammo-CLIP-B5 32.93 / 31.87 / 63.42 — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- Reader study: 500 mammograms (1:1 internal:external), six radiologists, BI-RADS assessment.
  - Standalone AI macro-F1 is 52.94%. Unassisted readers: senior 51.10%, mid-level 46.07%, junior 36.47%.
  - With AI: senior 54.97%, mid-level 56.43%, junior 52.51%. Junior BACC rose from 35.48% to 50.55%.
  - [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- Ablation: replacing EfficientNet-B5 with ViT-B lowers classification AUC to 77.91% (RSNA) and 69.56% (PDS1). The authors write that "convolutional inductive biases benefit local texture extraction". More pretraining samples steadily raise AUC. — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)

#### 10. MammoDINO (Zhou et al., GE HealthCare, arXiv 2510.11883)
- Setup:
  - ViT-B/14 at 518x518, DINOv2/iBOT pretraining with breast-tissue-aware crops and masking plus a 3D DBT adjacent-slice loss. 1,400,323 2D images, 300k steps on 8 L40S GPUs.
  - Downstream: every backbone gets the same 3-layer MLP head and is **fine-tuned**. Multiclass tasks report "F1"; the averaging is not specified.
  - [arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)
- BI-RADS F1 by dataset:

  | Model | VinDr | DDSM | CDD-CESM | CMMD | RSNA |
  |---|---|---|---|---|---|
  | ResNet50 | 0.518 | 0.664 | 0.165 | 0.633 | 0.600 |
  | ConvNeXt | 0.534 | 0.667 | 0.426 | 0.695 | **0.631** |
  | DINOv2 | 0.533 | 0.666 | 0.433 | 0.704 | 0.617 |
  | RadDINO | 0.522 | 0.591 | 0.424 | 0.680 | 0.608 |
  | BiomedCLIP | 0.518 | 0.561 | 0.165 | 0.605 | 0.586 |
  | MammoCLIP | 0.518 | 0.635 | 0.373 | 0.688 | 0.626 |
  | MammoDINO | **0.566** | **0.686** | **0.535** | **0.762** | 0.621 |

  On RSNA, ConvNeXt is best. — [arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)

#### 11. Token-based dual-view fusion of a frozen large vision model (arXiv 2607.06309)
- Setup:
  - VinDr 5-class BI-RADS on the official test split, with 400 training cases held out for validation. Patient-level.
  - Preprocessing: breast crop, CLAHE, 448x448.
  - Model: **frozen MedSigLIP** encoder. Stage 1 adds shared deep prompt tokens for CC and MLO. Stage 2 adds cross-view fusion blocks (4-head bidirectional cross-attention, mean-pooled fusion tokens).
  - Training: CE with an imbalanced sampling strategy; AdamW 1e-3, 15 epochs, batch 8.
  - [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
- VinDr-5 macro-F1 / AUC:

  | Configuration | Macro-F1 | AUC |
  |---|---|---|
  | Linear probe, average fusion | 38.95 | 0.7548 |
  | Linear probe, max fusion | 36.47 | 0.7423 |
  | Stage 1 only | 47.66 | 0.7887 |
  | Stage 2 only | 47.85 | 0.7692 |
  | Full model | **50.40** | 0.8090 |
  | Residual fusion instead of fusion tokens | 45.18 | 0.7569 |

  Ordinal MAE falls from 0.5575 (linear probe) to 0.3820. — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
- Binary task (BI-RADS 2 vs 4/5): F1 78.86 / 77.88 / 79.57 with 1 / 2 / 4 fusion blocks, against DIVF 75.98. Mean pooling of tokens beats max and attention pooling (F1 77.88 vs 72.13 vs 69.87). — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)

#### 12. MammoWise (arXiv 2602.22462)
- Setup:
  - VinDr, one composite image per patient (four views of 512x512 merged). The patient label is the highest BI-RADS across the views. 80:20 patient-level split.
  - The fine-tuning set was rebalanced to 2,200 images: BI-RADS 1 and 2 downsampled to 500 each, 3 and 4 augmented to 500 each, and 5 raised from 55 to 200.
  - [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1)
- MedGemma-4B results, accuracy / macro-F1:

  | Setting | Accuracy | Macro-F1 |
  |---|---|---|
  | QLoRA single-task, 10 epochs | 0.7545 | 0.7404 |
  | QLoRA multi-task, 10 epochs | 0.6355 | 0.6261 |
  | QLoRA multi-task, 15 epochs | 0.5139 | 0.4911 |
  | Zero-shot | 0.2218 | 0.1237 |
  | RAG few-shot | 0.3190 | 0.2698 |

  No per-class BI-RADS results are reported. — [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1)

#### 13. DB-ATRG (Phan et al., medRxiv 23 Jul 2026)
- Setup:
  - MedGemma 1.5 with QLoRA and a MedSigLIP encoder.
  - Data: VinDr (20,000 images, using the crops pre-released by Mammo-CLIP) plus 510 DMID images. Long side resized to at most 512 px.
  - Imbalance handling: BI-RADS 1 downsampled; rare classes duplicated with light augmentation (4a 27→150, 4b 26→150, 4c 39→200, 5 171→500). 3,670 training images.
  - [medRxiv 2026.07.22.26358655](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf)
- Results:
  - BI-RADS accuracy 0.4100, against 0.3529 for the MedGemma 1.0 baseline.
  - Per-class recall: BI-RADS 1 0.47, 2 0.48, 4 **0.29**, 5 0.50. Of BI-RADS 5 cases, **0.33 were predicted as BI-RADS 4**.
  - Density accuracy 0.792.
  - [medRxiv 2026.07.22.26358655](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf)

#### 14. "Clinically Aware Learning: Ordinal Loss Improves Medical Image Classifiers" (J Clin Med 2026). Correction and addition to the earlier notes.
- Classes are normal = BI-RADS 1, benign = BI-RADS 2, malignant = BI-RADS 4 (4a-c), 5 and 6; BI-RADS 0 and 3 were excluded. The model is EfficientNet-B3 trained on VinDr + INbreast + EMBED, with ablations at 512x512 over 5 seeds. — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
- Final model: dataset-level balancing, EMD loss and 1024x1024. The authors report that raising resolution from 512 to 1024 gave "an approximate AUROC gain of +0.08 on VinDr validation and +0.03 on INBreast test". Label smoothing gave no meaningful improvement. — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)

#### 15. Mammo-FM (arXiv 2512.00198). Clarification to `foundation_models.md`.
- Its VinDr "cancer" task is a **BI-RADS grouping**: "BI-RADS 1-2 are considered normal and BI-RADS 4-5 are considered malignant", at patient level, because VinDr lacks malignancy labels. Full FT AUROC is 0.93 for Mammo-FM, 0.79 for MedSigLIP and 0.69 for the UPMC-only variant. The EMBED cohort is likewise BI-RADS-derived: screening exams before a diagnostic BI-RADS 4/5/6, against BI-RADS 1/2. — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)
- Input is 1520x912, with an EfficientNet-B5 encoder. No multi-class BI-RADS task is reported. — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)

#### 16. Tan et al. 2025 (Insights into Imaging), Henan Provincial People's Hospital, China
- Data: 24,866 breasts from 12,433 Asian women at two clinics, all Hologic, screening and diagnostic. Labels are pathology, or more than 2 years of follow-up for normals. — [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)
- AIS model:
  - Step 1: patch-level segmentation produces "malignant maps".
  - Step 2: EfficientNet-B0 (ImageNet init) at **1100x600**, with [image, map 1, map 2] as three channels.
  - The CC and MLO predictions are averaged to give a breast-level score.
  - [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)
- Results:
  - Malignancy AUC 0.995 / 0.933 / 0.947 (validation / test 1 / test 2).
  - Within BI-RADS 3-4 breasts, AIS AUC vs the BI-RADS lexicon was 0.988 vs 0.828, 0.892 vs 0.843 and 0.934 vs 0.873. AIS downgraded 83.1% of false positives and upgraded 54.1% of false negatives.
  - Reader ICC rose from 0.629 to 0.672 with AIS.
  - Limitation: only 2.7-8.3% of the sets were BI-RADS 1/2, because the data came from symptomatic patients.
  - [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)

#### 17. Reducing unnecessary biopsies of BI-RADS 4 lesions (Frontiers in Oncology 2025), Shenzhen
- Data: 557 BI-RADS 4 lesions: 381 4A, 106 4B and 70 4C. By outcome, 304 benign, 195 malignant and 58 high-risk. The benign share was 70.9% of 4A, 27.4% of 4B and 7.1% of 4C. — [PMC12170291](https://pmc.ncbi.nlm.nih.gov/articles/PMC12170291/)
- DL results: sensitivity 81.0%, specificity 76.9%, accuracy 78.8%, AUC 0.790. The model would avoid 40.6% of unnecessary biopsies: 55.1% in 4A, 18.9% in 4B and 4.29% in 4C. — [PMC12170291](https://pmc.ncbi.nlm.nih.gov/articles/PMC12170291/)
- A related Shenzhen study (abstract only) separated BI-RADS 3 from 4A in 846 lesions with AUC 0.74 — [PubMed 40384713](https://pubmed.ncbi.nlm.nih.gov/40384713/)

#### 18. Sabani et al. 2022 (Diagnostics 12(7):1564), University Hospital Zurich group (abstract-level)
- 1,744 mammograms from 438 patients were turned into 7,242 manually labeled "icons" (patches). Classes: no opacity (BI-RADS 1), probably benign (2/3) and suspicious (4/5). Split 70/20/10.
- Test accuracy was 73.8-89.8%. Against two radiologists, the network had higher specificity (100%) but lower sensitivity (84.0% vs 88.0%).
- [PMC9318280](https://pmc.ncbi.nlm.nih.gov/articles/PMC9318280/)

#### 19. MobileNetV1 + ViT + bagging on KAUBC (Scientific Reports 2026)
- KAU-BCMD composition, images / cases by BI-RADS: 0: 440 / 110; 1: 1,884 / 471; 2: 3,250 / 812; 3: 387 / 90; 4: 102 / 26; 5: **24 / 6**. — [PMC12920763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920763/)
- Setup: only BI-RADS 1/3/4/5 used (no BI-RADS 2); 224x224; stratified 5-fold CV with a claimed patient-level split; heavier augmentation for minority classes and class-weighted learning. — [PMC12920763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920763/)
- Reported per-class F1: malignant 100, normal 98, probably benign 100, suspicious 98. Accuracy is about 99%. — [PMC12920763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920763/)

#### 20. Mam-Incept-Net (PeerJ Computer Science 2025), two hospitals in Adana, Turkey (private data, not TEKNOFEST/MammosighTR)
- 802 patients, 2,566 images, four classes: BI-RADS 0, BI-RADS 1, benign and malignant. ROIs were resized to 512 and then to 224. The split is a random 70/10/20 at image level.
- Accuracy across three test scenarios was 82.08-86.27%.
- [PMC12453803](https://pmc.ncbi.nlm.nih.gov/articles/PMC12453803/)

### Inferences
- **Tsai 2022 is not evidence of 94% BI-RADS accuracy on mammograms.**
  - Its unit is a 224-px block, and blocks with no lesion become "BI-RADS 1" even inside BI-RADS 4/5 breasts.
  - Overlapping blocks (stride 36 px) appear to be split at random with no patient grouping, which would put near-identical blocks from the same image in both train and test.
  - Treat it as a lesion-patch classifier with likely leakage.
- **The KAUBC 99% result (Sci Rep 2026) is implausible.** BI-RADS 5 has 6 patients, and VersaMammo's KAU-BCMD BI-RADS macro-F1 is 54-61% for every model. Duplicate or augmented copies across folds are the likely explanation. Do not use it as a benchmark.
- **MammoWise's 0.74 macro-F1 is doubtful.** In most rows, recall equals accuracy exactly, which suggests weighted averaging. The test-set class distribution is not stated. A 15-epoch run is far worse than the 10-epoch run (0.49 vs 0.74). DB-ATRG, with a similar MedGemma QLoRA recipe on VinDr, got 0.41 accuracy.
- The credible ceiling for 5-class breast or image BI-RADS from full mammograms is therefore macro-F1 of about 0.58 (Nguyen, study level, HMUH) to 0.68 (Tran, image level, VinDr with lesion-aware augmentation).
- The team's balanced 4-class {1,2,4,5} macro-F1 of about 0.70-0.715 is in the upper range of everything credible. That is with the caveats that BI-RADS 3 and 0 are absent and the team's test set is balanced.

### Gaps
- No non-Turkish paper uses the exact {1,2,4,5} breast-level setup with a balanced test set.
- I found no credible Korean, Iranian or Saudi full-field multi-class BI-RADS paper with per-class tables beyond those listed. The Iranian literature was not searched in depth.
- Not read: MDPI Mathematics 2026, "Density-Aware Multi-Dataset Evaluation of Deep Learning for Mammographic Mass Detection and BI-RADS Classification" (MDPI returned 403), and "Deep BI-RADS Network" (arXiv 2411.10894, which uses BI-RADS for cancer detection).
- The Bayesian mass-ROI BI-RADS paper (arXiv 2503.13999) was out of scope (ROI level) and not read.

## 2. VinDr-Mammo BI-RADS 1-5 benchmark: which papers report it, and the best fine-tuned macro-F1 / balanced accuracy

### Takeaway
VinDr 5-class BI-RADS is reported by:
- Tran 2023 (full FT CNN, image level)
- GLAM (ZS, LP and FT; includes MaMA and Mammo-CLIP as baselines)
- VersaMammo (linear head)
- MammoDINO (FT with MLP head)
- the frozen-MedSigLIP dual-view paper
- the VLM papers MammoWise and DB-ATRG

The Mammo-CLIP paper reports none (earlier notes). MaMA's own paper uses only EMBED. Mammo-FM reports only the binary 1-2 vs 4-5 grouping.

The best credible fine-tuned VinDr 5-class macro-F1 is **0.676**: EfficientNet-B2 at 1024x768, image-level, with ROI-based transparency augmentation; the plain baseline is 0.607. Every 448-518 px foundation-model setup reaches only about 0.50-0.57 macro-F1, or about 0.36-0.51 bACC. The best fine-tuned bACC in GLAM's table is Mammo-CLIP-B5 at 42.78.

### Cited Findings
- **Full fine-tuned CNN at high resolution:** EfficientNet-B2, 1024x768, image-level, official split (16k/4k). Macro-F1 is 0.607 for the baseline, 0.611 with CutMix and 0.676 with transparency. Per-class F1 (baseline → transparency): BI-RADS 1 0.89 → 0.89, 2 0.59 → 0.61, 3 0.55 → 0.68, 4 0.51 → 0.50, 5 0.50 → 0.69. — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- **GLAM Table 3, VinDr 5-class, bACC / AUC (LP | FT), ViT-B or EfficientNet at 518x518:**

  | Model | LP | FT |
  |---|---|---|
  | GLAM | 41.41 / 73.81 | 41.87 / **74.82** |
  | Mammo-CLIP-B5 (official weights) | 39.68 / 67.58 | **42.78** / 71.83 |
  | CLIP | 41.26 / 68.92 | 41.11 / 72.36 |
  | MGCA | 38.85 / 72.72 | 40.85 / 73.27 |
  | ConVIRT | 39.11 / 71.64 | 39.95 / 72.18 |
  | DINOv2 | 35.47 / 63.51 | 37.99 / 64.36 |
  | Mammo-CLIP-B2 (official weights) | 34.68 / 64.76 | 36.23 / 65.92 |
  | MaMA | 41.35 / 68.36 | 35.94 / 61.78 |

  [arXiv 2509.10344](https://arxiv.org/html/2509.10344)
- **VersaMammo Table 12, VinDr BI-RADS, frozen features with linear head, 512x512, BACC / macro-F1 / macro-AUC:**

  | Model | BACC | Macro-F1 | Macro-AUC |
  |---|---|---|---|
  | VersaMammo (EfficientNet-B5 student) | 50.70 | 54.25 | 84.69 |
  | MAMA (ViT-B) | 47.70 | 46.40 | 79.42 |
  | Mammo-CLIP-B5 | 37.66 | 41.30 | 77.79 |
  | Mammo-CLIP-B2 | 35.77 | 39.26 | 76.69 |
  | LVM-Med (ViT-B) | 30.04 | 26.74 | 68.87 |
  | MedSAM (ViT-B) | 29.88 | 30.43 | 69.01 |

  [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- **MammoDINO Table 1, VinDr "BIRADS score prediction", FT with 3-layer MLP head, ViT-B 518x518, F1 (averaging unspecified):** MammoDINO 0.566, ConvNeXt 0.534, DINOv2 0.533, RadDINO 0.522, ResNet50 0.518, MammoCLIP 0.518, BiomedCLIP 0.518 — [arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)
- **Frozen MedSigLIP with prompt tokens and cross-view fusion tokens, 448x448, official test split:** macro-F1 50.40, AUC 0.809. A linear probe with average fusion gets 38.95 / 0.7548. — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
- **VLMs:**
  - MedGemma-4B QLoRA on a 4-view composite at patient level: macro-F1 0.7404 (single-task, 10 epochs), with the caveats in Section 1 — [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1)
  - MedGemma 1.5 QLoRA (DB-ATRG): accuracy 0.41; recall for BI-RADS 1/2/4/5 of 0.47 / 0.48 / 0.29 / 0.50 — [medRxiv](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf)
- **VinDr's Hanoi private part (not the public split):** per-view EfficientNet-B2 at 1024x768 with LightGBM over averaged CC/MLO features. Study-level macro-F1 0.5759; per class 0.82 / 0.66 / 0.43 / 0.28 / 0.70. — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
- **Binary groupings on VinDr:**
  - BI-RADS 2 vs 4+5: ResNet-18 at 800 px with middle fusion, macro-F1 75.34 — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
  - BI-RADS 2 vs 4/5: frozen MedSigLIP with 4 fusion blocks, F1 79.57 — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
  - BI-RADS 1-2 vs 4-5 at patient level: Mammo-FM full FT AUROC 0.93 — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)

### Inferences
- **On Mammo-CLIP:** third-party evaluations of Mammo-CLIP run at 512-518 px square inputs (VersaMammo, GLAM, MaMA, MammoDINO), not at its native 1520x912.
  - Under those conditions Mammo-CLIP is roughly equal to ImageNet ResNet50 under fine-tuning (MammoDINO: 0.518 vs 0.518), or the best fine-tuned model by bACC (GLAM: B5 42.78).
  - That supports the team's own finding of "no difference between ImageNet, Mammo-CLIP B2 and Mammo-CLIP B5" in frozen probes.
  - Foundation-model initialization has not produced reliable BI-RADS gains under fine-tuning.
- **Resolution and lesion-aware augmentation:** the largest VinDr number comes from a plain CNN at 1024x768 with lesion-aware augmentation, not from any foundation model. In that study the augmentation raised the minority high-risk classes 3 and 5, but not 4.
- **Comparability:** bACC and macro-F1 across papers are not comparable. VinDr's test set is about two-thirds BI-RADS 1, so macro-F1 rewards the large class-1 F1 of about 0.89. The team's balanced test removes that advantage.

### Gaps
- No paper reports fine-tuned VinDr 5-class results at ≥1024 px with Mammo-CLIP or Mammo-FM initialization. No VinDr result uses the {1,2,4,5} subset.
- Per-class numbers for GLAM, VersaMammo and MammoDINO were not reported, or not extracted.
- GLAM's unit (image vs breast) for VinDr was not stated in the extracted text.

## 3. EMBED BI-RADS papers; Geras 2017; Tsai 2022; papers that analyze BI-RADS 1 vs 2 or 4 vs 5

### Takeaway
EMBED BI-RADS results exist only from the Yale VLP models (MaMA: 7-class, image, FT bACC 40.31; GLAM: 3-class, FT bACC 51.81) and VersaMammo's linear head (EMBED macro-F1 32.37). All run at 512-518 px. I found no supervised high-resolution CNN paper for EMBED BI-RADS.

Geras 2017 remains the key evidence on resolution and data size:
- Halving resolution cost 0.011 macAUC; ×1/8 cost 0.055.
- 10× more data (10% → 100%) gained 0.052.
- Label-to-reader kappa was only 0.24-0.29.

Tsai 2022 is a block-level 8-class classifier (see Section 1).

Explicit per-class analyses consistently show:
- BI-RADS 2 at F1 about 0.59-0.66.
- BI-RADS 4 as usually the weakest of {1,2,4,5} (F1 0.19-0.57, recall 0.29; on the VinDr baseline, 4 and 5 are about equal at 0.51 vs 0.50).
- Many BI-RADS 5 errors going to 4: DB-ATRG reports 33% of BI-RADS 5 predicted as 4.

### Cited Findings
- **EMBED, MaMA:** 7-class, image-level; test 7,666 images following the data distribution; 518x518 ViT-B. FT bACC/AUC: MaMA 40.31 / 77.36; Mammo-CLIP-B2 25.04 / 69.01; Mammo-CLIP-B5 25.03 / 70.26; DINOv2 30.83 / 71.73. — [arXiv 2409.18119](https://arxiv.org/html/2409.18119)
- **EMBED, GLAM:** 3-class, 70/10/20 split. FT bACC/AUC: GLAM 51.81 / 67.34; MaMA 49.95 / 66.06; MGCA 50.37 / 65.70; Mammo-CLIP-B2 43.03 / 60.75. — [arXiv 2509.10344](https://arxiv.org/html/2509.10344)
- **EMBED, VersaMammo (linear head, 512):** BACC / macro-F1 / macro-AUC is 37.53 / 32.37 / 78.79 for VersaMammo, 30.58 / 28.84 / 76.67 for MAMA and 29.21 / 26.64 / 74.22 for Mammo-CLIP-B5. In the EMBED subgroup analysis, VersaMammo's BI-RADS AUC is 74.46%, 2.44 above second-best, and it ranked first in 17 of 18 subgroups. — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- **EMBED in other work:** EMBED is a training source in the 3-class ordinal study ([PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)). Mammo-FM uses it only for a BI-RADS-derived cancer cohort ([arXiv 2512.00198](https://arxiv.org/html/2512.00198)).
- **Geras 2017, resolution:** macAUC 0.733 at ×1, 0.722 at ×1/2, 0.692 at ×1/4, 0.678 at ×1/8. 2-vs-others AUC is 0.787 / 0.777 / 0.750 / 0.729. — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- **Geras 2017, data size:** macAUC 0.681 at 10% (about 16.4k training exams), 0.716 at 50%, 0.733 at 100% (164,224 exams) — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- **Geras 2017, 1 vs 2 vs 0:**
  - The model beat the radiologist committee on 2-vs-others (0.759 vs 0.699), was similar on 1-vs-others (0.757 vs 0.765), and was much worse on BI-RADS 0 (0.547 vs 0.650).
  - The model + committee ensemble reached 0.792 on 1-vs-others.
  - Kappa between labels and readers was 0.24-0.29.
  - [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
- **Tsai 2022:** block-level per-class F1 is lowest for BI-RADS 1 (83.50; sensitivity 81.22%). BI-RADS 2 is 92.72, and 4A/4B/4C/5 are 97.85 / 98.25 / 98.62 / 98.50 — [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)
- **Nguyen 2022 (HMUH, EfficientNet-B2 at 1024x768, study level, multi-view):** BI-RADS 1 F1 0.82, 2 0.66, 4 **0.28**, 5 0.70. At breast level, BI-RADS 4 F1 is 0.19 (left) and 0.29 (right), and BI-RADS 5 is 0.83 (left) and 0.55 (right). — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
- **Tran 2023:** on VinDr, BI-RADS 4 F1 is 0.51 / 0.48 / 0.50 (baseline / CutMix / transparency), against BI-RADS 5 at 0.50 / 0.56 / 0.69. BI-RADS 2 stays at 0.59-0.61 on both datasets whatever the augmentation. — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- **DB-ATRG:** BI-RADS 4 recall 0.29. BI-RADS 5 recall 0.50, with 0.33 of BI-RADS 5 predicted as 4. BI-RADS 1 and 2 recall are 0.47 and 0.48. — [medRxiv](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf)
- **Truong 2023:** removed BI-RADS 3 for "inconsistent annotation" and BI-RADS 1 for imbalance — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
- **4A/4B/4C heterogeneity:**
  - In Shenzhen, 70.9% of 4A, 27.4% of 4B and 7.1% of 4C lesions were benign. A DL model separated malignant from benign or high-risk lesions within BI-RADS 4 with AUC 0.790 — [PMC12170291](https://pmc.ncbi.nlm.nih.gov/articles/PMC12170291/)
  - In Henan, a malignancy-probability model beat the radiologists' BI-RADS lexicon inside BI-RADS 3-4 (AUC 0.892-0.988 vs 0.828-0.873) — [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)

### Inferences
- **BI-RADS 1 vs 2:**
  - In Geras's NYU data, BI-RADS 2 was learnable: the model outperformed radiologists on 2-vs-rest. The 2-vs-rest AUC lost only 0.010 at half resolution, and gained about 0.045 from 10% to 100% data.
  - That points to **data volume and label consistency** as the main levers for 1 vs 2, more than resolution.
  - The team's ~16k breasts sit around Geras's 10% regime, where gains from more data were steep: 1-vs-rest 0.738 → 0.794.
  - Pseudo-labelled or extra BI-RADS 1/2 breasts are a better bet than architecture changes for 2 → 1 errors.
- **BI-RADS 4 vs 5:**
  - BI-RADS 4 spans a 2-95% malignancy risk and is internally heterogeneous: 4A is about 71% benign, 4C about 7% benign.
  - Across papers it is the worst-recognized suspicious class. Models get "5" right when lesions are conspicuous (spiculated masses) and confuse 4 with 5, and also 4 with 2 or 3.
  - Pathology-anchored supervision may help, since a malignancy-probability score beat lexicon BI-RADS inside 3/4 in Tan 2025. Examples: an auxiliary malignant/benign head where biopsy labels exist, or 4A/4B/4C subtypes as soft targets.
  - No paper measured the effect of such an auxiliary head on 4-vs-5 BI-RADS F1.
- **The 2 → 1 error:** in Tsai's block-level labels, "BI-RADS 1" means "no lesion inside this block", and BI-RADS 1 was still the least-recognized class. That supports the view that 1-vs-2 confusion is driven by small or subtle benign findings (and label noise), not by global appearance.

### Gaps
- No EMBED paper reports per-class BI-RADS results or uses a supervised CNN at ≥1024 px.
- Geras 2017 has no per-class F1, and its task (0/1/2) has no 4/5 classes.
- No paper reports a 4-vs-5 confusion analysis with an intervention ablation, such as a lesion crop, detector or auxiliary loss, measured on 4/5 F1.

## 4. Across the catalog: design choices linked to the best per-class results, best macro-F1 for 4-5 class tasks, and stated limits

### Takeaway
No single architecture dominates. The interventions with **measured** gains on multi-class BI-RADS are:
1. **Lesion-aware augmentation.** Transparency on VinDr gave +0.069 macro-F1, with BI-RADS 5 F1 +0.19 and BI-RADS 3 +0.13, but BI-RADS 4 was unchanged.
2. **Multi-view fusion.** Gains of +0.018 to +0.059 macro-F1 in Nguyen. Middle fusion beat input-level fusion by 2-5 F1 (Truong). Cross-view fusion tokens added +5.2 F1 over residual fusion with a frozen encoder.
3. **Resolution and data scale.** Geras: +0.011 macAUC from ½ to full resolution, +0.052 from 10% to 100% data. The ordinal study: +0.08 AUROC from 512 to 1024 px on VinDr validation.
4. **Domain pretraining.** Big gains appear only in frozen or linear-probe regimes, such as VersaMammo vs Mammo-CLIP at +13 macro-F1 points on VinDr. Under fine-tuning the spread between inits is about 0.05-0.07 or less (MammoDINO VinDr F1 0.518-0.566; GLAM VinDr bACC 36-43), with no consistent winner.
5. **CNN over ViT** at mammography resolution (VersaMammo ablation).

Ordinal losses gave only small gains (earlier notes). Credible best 5-class macro-F1 is about 0.58-0.68. Authors blame label noise and reader variability (κ 0.24-0.46), imbalance, missing priors and clinical information, and the inconsistency of BI-RADS 3/4.

### Cited Findings
- **Lesion-aware augmentation:**
  - VinDr macro-F1 went from 0.607 to 0.676 (+0.069) and private data from 0.552 to 0.595 (+0.043); CutMix gave only +0.004 and +0.037.
  - On VinDr, BI-RADS 3 F1 rose 0.55 → 0.68 and BI-RADS 5 0.50 → 0.69, while BI-RADS 4 went 0.51 → 0.50.
  - [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
- **Multi-view fusion:**
  - Study-level macro-F1 rose from 0.4473 to 0.5063 for ResNet-34 at 512, and from 0.5577 to 0.5759 for EfficientNet-B2 at 1024x768 — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
  - Middle-concat fusion scored 75.34 vs pre-fusion 73.28 and early 69.44 (BI-RADS 2 vs 4/5) — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
  - Fusion tokens scored 50.40 vs residual fusion 45.18 and linear-probe average fusion 38.95 (VinDr 5-class) — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
- **Resolution:**
  - Geras macAUC: ×1 0.733, ×1/2 0.722, ×1/4 0.692, ×1/8 0.678 — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
  - Ordinal study: 512 → 1024 gave about +0.08 AUROC on VinDr validation and +0.03 on INbreast test (3-class) — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
  - Henan AIS used 1100x600 EfficientNet-B0 with patch-level segmentation maps as extra channels (no ablation reported) — [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)
- **Data scale:**
  - Geras: macAUC 0.681 → 0.733 from 10% to 100% of 164k exams, "not saturated" — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
  - VersaMammo: "Increasing pre-training sample size steadily improves AUC" — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- **Pretraining or initialization:**
  - Fine-tuned: VinDr BI-RADS F1 is MammoDINO 0.566, ConvNeXt 0.534, ImageNet ResNet50 0.518, MammoCLIP 0.518. CMMD: 0.762 / 0.695 / 0.633 / 0.688. — [arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)
  - Fine-tuned, GLAM: VinDr bACC ranges from 35.94 (MaMA) to 42.78 (Mammo-CLIP-B5) — [arXiv 2509.10344](https://arxiv.org/html/2509.10344)
  - Linear head: VinDr macro-F1 is VersaMammo 54.25, MAMA 46.40, Mammo-CLIP-B5 41.30 — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
  - Supervised BI-RADS pretraining helps cancer classification: image-only malignant AUC 0.687 → 0.827 — [arXiv 1903.08297](https://arxiv.org/abs/1903.08297)
- **CNN vs ViT:** in VersaMammo's ablation, swapping the EfficientNet-B5 student for ViT-B dropped classification AUC to 77.91% (RSNA) and 69.56% (PDS1) — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
- **Losses and imbalance:**
  - The ordinal study's best was dataset-level balancing + EMD; label smoothing gave no meaningful gain — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
  - Every other paper used CE plus resampling or augmentation of rare classes:
    - imbalanced sampling — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
    - rebalanced fine-tuning sets — [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1)
    - rare-class duplication — [medRxiv](https://www.medrxiv.org/content/10.64898/2026.07.22.26358655v1.full.pdf)
    - no balancing at all — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
  - With a stronger model, the ordinal MAE fell from 0.5575 to 0.3820 under CE. — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
- **Best reported macro-F1, multi-class:**
  - 5-class:
    - VinDr image level 0.676 (Tran) — [arXiv 2203.10609](https://arxiv.org/abs/2203.10609)
    - HMUH study level 0.5759 — [ar5iv 2112.04490](https://ar5iv.labs.arxiv.org/html/2112.04490)
    - VinDr linear head 0.5425 — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
    - VinDr fine-tuned ViT-B 0.566 (F1 averaging unspecified) — [arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)
    - VinDr frozen MedSigLIP 0.504 — [arXiv 2607.06309](https://arxiv.org/html/2607.06309v1)
    - VinDr QLoRA VLM 0.7404 (doubtful) — [arXiv 2602.22462](https://arxiv.org/html/2602.22462v1)
  - 8-class block level: 95.11 (not comparable) — [PMC8838754](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838754/)
  - 4-class {1,3,4,5} on KAUBC: about 98-100 per class (implausible) — [PMC12920763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920763/)
  - 3-class normal/benign/malignant: INbreast macro-F1 0.733 — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)
- **Stated limits:**
  - Geras: low agreement (labels vs readers κ 0.24-0.29; reader pairs 0.29-0.50); prior exams and patient information missing; BI-RADS 0 is hardest — [arXiv 1703.07047](https://arxiv.org/abs/1703.07047)
  - Wu: BI-RADS labels are "potentially much noisier than biopsy outcomes" — [arXiv 1903.08297](https://arxiv.org/abs/1903.08297)
  - VersaMammo cites κ = 0.46 for BI-RADS assessment when cancer is present (Kerlikowske 1998). Its own readers reached only 36-51% macro-F1 unassisted. — [arXiv 2509.20271](https://arxiv.org/html/2509.20271)
  - Truong: BI-RADS 3 annotation is inconsistent — [arXiv 2309.02197](https://arxiv.org/abs/2309.02197)
  - Tan: a symptomatic cohort has few BI-RADS 1/2 cases — [PMC12095762](https://pmc.ncbi.nlm.nih.gov/articles/PMC12095762/)
  - The ordinal study's loss gains were within seed variability (earlier notes) — [PMC12787087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12787087/)

### Inferences
- **Most promising untested lever for the team's 4-vs-5 problem: lesion-aware augmentation.** Copy-paste or alpha-blend of lesion ROIs into other breasts is the only intervention with a measured large per-class gain on a high-risk class (BI-RADS 5 F1 +0.19 on VinDr).
  - It needs lesion boxes or masks. MSR has only quadrants; INbreast and CBIS-DDSM have ROIs, but the INbreast copy in use is flagged as unofficial (rule 2).
  - In Tran it did *not* help BI-RADS 4, so expect it to help 5 more than 4.
- **Mid-level cross-view fusion:** the evidence favors fusing CC/MLO at an intermediate feature level over late pooled concatenation, by about +0.02 to +0.05 F1 in weak or frozen settings. The gain shrank to +0.018 for a strong EfficientNet-B2 at 1024 (Nguyen). It is a moderate-confidence ablation for the team (e.g. 1-2 cross-attention layers on stage-5 maps), not a sure win.
- **Resolution:** the null result at 1280x640 fits Geras (only -0.011 macAUC at half resolution) and the small gains elsewhere. Further resolution increases are low priority. Per Geras, the 1-vs-2 split depends more on data volume and label consistency.
- **Foundation-model swaps:** VersaMammo's large linear-probe gains do not carry over to fine-tuning in any study. Under FT, inits differ by about 0.05-0.07 or less, with no consistent winner (MammoDINO, GLAM). That matches the team's probe results. Swapping inits is low priority unless an FM is fine-tuned at ≥1024 px, and no paper has done that for BI-RADS.
- **Realistic ceiling:** with κ of about 0.24-0.46 and senior-reader macro-F1 of about 51% on BI-RADS assessment (VersaMammo; class set of its reader study not extracted), the team's balanced 4-class macro-F1 of about 0.70-0.715 is already high. That supports the earlier estimate of a ceiling around 0.73-0.75.

### Gaps
- No paper isolates lesion-crop, detector-first or attention-MIL heads on multi-class BI-RADS per-class F1.
- No paper tests ordinal losses at ≥1024 px for {1,2,4,5}.
- No paper fine-tunes Mammo-FM or VersaMammo for BI-RADS at native resolution. VersaMammo weight availability was not checked.
- **Conflicting MamT4 result, unverified:** the earlier notes report macro-F1 76.8 on VinDr BI-RADS 1-2 vs 4-5, but a search summary claimed an F1 of 56.0 ± 1.3 on a VinDr cancer task. The paper was not re-read to settle this.
- **Corrections to `foundation_models.md`:**
  - VersaMammo: the current arXiv HTML says 679,911 images (not 706,239), and the final model is an EfficientNet-B5 student ([arXiv 2509.20271](https://arxiv.org/html/2509.20271)).
  - MammoDINO: its numbers come from the arXiv paper with a stated FT protocol (ViT-B/14 at 518, 3-layer MLP head), not only from a blog ([arXiv 2510.11883](https://arxiv.org/pdf/2510.11883)).
  - Mammo-FM: "VinDr cancer AUROC 0.93" is a BI-RADS 1-2 vs 4-5 proxy ([arXiv 2512.00198](https://arxiv.org/html/2512.00198)).
  - MaMA: the paper's model input is 518x518, padded ([arXiv 2409.18119](https://arxiv.org/html/2409.18119)). The "long side 1024" in the earlier notes probably refers to repo preprocessing (not re-checked).
