# Pretrained mammography encoders for BI-RADS initialization

Context: the team currently initializes from Mammo-CLIP EfficientNet-B2 (HF `shawn24/Mammo-CLIP`, CC BY-NC-SA 4.0). The task is single-breast BI-RADS 1/2/4/5 from CC+MLO, scored by Macro F1, with about 15k training breasts and a Kaggle T4 budget of about 20 h/week. Research date: 2026-11-04.

## Mammo-CLIP B2 vs B5: reported results, and is B5 notably better?

### Takeaway
B5 is only slightly better than B2. On fine-tuning (the regime the team uses) the gap is 0–0.03 AUC; it is larger only for linear probe/localization and weakly-supervised localization. Both were pretrained at 1520×912. The B5 checkpoint has an extra variant trained on UPMC+VinDr. BI-RADS itself is not a task in the paper.

### Cited Findings
- Released checkpoints: `b5-model-best-epoch-7.tar` ("Best performance") and `b2-model-best-epoch-10.tar` ("Lightweight"), plus B5 downstream fold-0 checkpoints (linear probe and finetune) for VinDr/RSNA. License: CC BY-NC-SA 4.0 (non-commercial, share-alike). — [GitHub batmanlab/Mammo-CLIP](https://github.com/batmanlab/Mammo-CLIP)
- Pretraining data: UPMC, 13,829 patients / 25,355 screening exams (BI-RADS 0–2 only). A second B5 variant adds VinDr (5,000 exams, about 20k images) with pseudo-reports built from its attribute labels. Input is 1520×912. — [Mammo-CLIP paper, arXiv 2405.12255 (MICCAI 2024)](https://arxiv.org/html/2405.12255)
- VinDr calcification AUC: B2 gets LP100 0.92 / FT 0.98; B5 (UPMC) LP100 0.94 / FT 0.98; B5 (UPMC+VinDr) LP100 0.96 / FT 0.98. The CLIP EN-B5 baseline gets LP100 0.65 / FT 0.90. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- VinDr mass AUC: B2 LP100 0.84 / FT 0.85; B5 LP100 0.85 / FT 0.88; B5+VinDr LP100 0.86 / FT 0.88. CLIP EN-B5 baseline: 0.78 / 0.83. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- RSNA cancer AUC, FT at 10/50/100% of data: B2 0.82/0.86/0.89; B5 0.85/0.89/0.90; B5+VinDr 0.85/0.90/0.91. CLIP EN-B5: 0.80/0.84/0.86. LP100: B2 0.72, B5 0.75, B5+VinDr 0.79. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- VinDr density accuracy (B5+VinDr): LP 0.83–0.86, FT 0.88. The B2 density rows were not cleanly recoverable from the HTML extraction. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- VinDr localization mAP, FT 100%: mass B2 0.55 vs B5 0.58; calcification B2 0.32 vs B5 0.35. Weakly supervised (Mammo-FActOR) mass IoU@0.5: B2 0.22 vs B5 0.37. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- Caveat: the paper has no ImageNet-initialized EfficientNet at matching resolution as a baseline. Its "CLIP EN-B5" baseline is CLIP-style training on the same UPMC data. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- A 2026 frozen linear-probe OOD benchmark gives Mammo-CLIP BI-RADS AUROC 0.628, density 0.852, cancer 0.638. The variant used is not stated in the extracted text. — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)

### Inferences
- With full fine-tuning on about 15k breasts, expect B5 to gain on the order of 0.01–0.03 AUC over B2. The likely Macro F1 gain is modest, and B5 costs roughly 2–3× the compute at 1520×912. On a T4 budget, B5 at the team's 1024×512 or 1280×640 is feasible but would cut the number of experiments.
- The B5 UPMC+VinDr variant saw VinDr BI-RADS-related attribute labels. That is not a leak for the competition, which uses MSR/Turkish data, but it is relevant if VinDr is ever used for validation.

### Gaps
- No direct BI-RADS-category result appears in the Mammo-CLIP paper.
- I could not determine which released file corresponds to "B5 UPMC" vs "B5 UPMC+VinDr". The README names only `b5-model-best-epoch-7.tar`.

## Other models: weights, license, architecture, resolution, results

### Takeaway
Two strong models are downloadable today: Mammo-CLIP and Mammo-FM (Dec 2025, same lab, EfficientNet-B5 at 1520×912, about 821k images, custom academic non-commercial license). Mammo-FM is the best on a 2026 BI-RADS linear-probe benchmark. MaMA and GLAM (EMBED-trained) have had their weights withdrawn under EMBED policy. MammoDINO (GE) and VersaMammo have no confirmed public weights. General models such as DINOv3, MedSigLIP and BiomedCLIP are downloadable but are weaker or only comparable on BI-RADS.

### Cited Findings
**Mammo-FM (batmanLab, arXiv 2512.00198, Nov/Dec 2025): downloadable**
- Weights are on HF `batmanLab/Mammo-FM`: `Mammo-FM_BatmanlabTrained_CLIP.tar` (BU+UPMC+EMBED) and `Mammo-FM_ASU_Trained_CLIP.tar` (Mayo). Code is Apache-2.0. Weights fall under the "Custom Academic License for Model Weights". Downstream scripts use arch names like `breast_clip_det_b5` (same codebase as Mammo-CLIP). — [GitHub batmanlab/Mammo-FM](https://github.com/batmanlab/Mammo-FM)
- License terms: non-commercial academic research by academic/non-profit institutions only. It prohibits commercial use, clinical or diagnostic use, redistribution of the weights, and API hosting. Derivatives must keep the same license, and citation is required. — [HF batmanLab/Mammo-FM](https://huggingface.co/batmanLab/Mammo-FM)
- Architecture: EfficientNet-B5 image encoder (ImageNet init, about 30M params) plus a ModernBERT text encoder, trained with symmetric InfoNCE and multi-view supervision. Images are cropped and resized to 1520×912. Data: 140,677 patients / 821,326 screening mammograms (Mayo 465k, EMBED 255k, BU 55k, UPMC 46k), 6 epochs, site-alternating. — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)
- Results: VinDr cancer FT AUROC 0.93 (MedSigLIP 0.79; UPMC-only variant 0.69); VinDr calcification LP 0.94 (MedSigLIP 0.74; UPMC variant 0.88); zero-shot cancer 0.75 on RSNA and 0.83 on VinDr; mass detection mAP 0.58. With 25% of the training data it beat MedSigLIP trained on 80%. BI-RADS is not a reported benchmark task. — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)
- 2026 OOD linear-probe benchmark: Mammo-FM has the best BI-RADS AUROC (0.688 ± 0.016) of 15 backbones. Its density score is 0.846 and cancer 0.714. — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)

**MaMA (Yale, IPMI 2025, arXiv 2409.18119): weights withdrawn**
- A CLIP-style model with multi-view and multi-scale alignment, trained on EMBED and evaluated on EMBED and RSNA-Mammo. The authors report that it beats baselines at 52% of the largest baseline's size. — [arXiv 2409.18119](https://arxiv.org/html/2409.18119v2)
- April 2025 README: "can not share the pre-trained model any more" due to EMBED policy. The repo is Apache-2.0 and links a DINOv2 ViT-B/14 checkpoint. Preprocessing resizes the long side to 1024. — [GitHub XYPB/MaMA](https://github.com/XYPB/MaMA)
- Benchmark OOD linear probe: BI-RADS 0.646, density 0.865 (best), cancer 0.718 (best). — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)

**GLAM (Yale, MICCAI 2025, arXiv 2509.10344): weights not shared**
- A multi-view VLP model with geometry-guided CC↔MLO local alignment, trained on about 200k EMBED mammograms. — [MICCAI 2025 page](https://papers.miccai.org/miccai-2025/0374-Paper2415.html)
- "we are not allowed to share the pre-trained model weight due to the EMBED dataset policy". — [GitHub XYPB/GLAM](https://github.com/XYPB/GLAM)
- Benchmark OOD LP: BI-RADS 0.581, density 0.857, cancer 0.610. — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)

**MammoDINO (GE HealthCare, arXiv 2510.11883): no public weights found**
- A DINOv2/iBOT-based ViT pretrained on 1.4M mammographic images, with breast-tissue-aware crops and a DBT adjacent-slice loss. — [arXiv 2510.11883](https://www.arxiv.org/abs/2510.11883)
- Reported: CMMD BI-RADS F1 0.762 vs DINOv2 0.704 vs ResNet50 0.633; VinDr cancer AUC 0.918 vs MammoCLIP 0.809; RSNA density 0.759 vs MammoCLIP 0.748. GE describes it as technology in development that "may never become a product". — [GE HealthCare research blog](https://research.gehealthcare.com/patient-care-pathways/unveiling-mammodino-an-anatomically-aware-vision-foundation-model-for-mammography/)

**VersaMammo (arXiv 2509.20271): no weights link found**
- Trained on 706,239 images from 21 sources, with ViT SSL followed by supervised distillation. The authors say it ranked first on 50/68 internal and 20/24 external tasks. The abstract gives no code or weights link. — [arXiv 2509.20271](https://arxiv.org/abs/2509.20271)
- Benchmark OOD LP: BI-RADS 0.559 (low), density 0.853, cancer 0.581. The benchmark authors evidently had access, since they list it as a "Stage-1 DINOv2-framework backbone". — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)

**MamaDino (Human Technopole, arXiv 2602.13930)**
- A different project: frozen DINOv3 ViT-S plus a trainable CNN at 512×512, built for 3-year risk prediction on OPTIMAM. Weights are not stated. — [arXiv 2602.13930](https://www.arxiv.org/abs/2602.13930)

**General models (2026 benchmark, OOD linear-probe BI-RADS / density / cancer AUROC)** — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)
- DINOv3 0.635 / 0.848 / 0.677; DINOv2 0.614 / 0.840 / 0.618; RAD-DINO 0.588 / 0.845 / 0.565; RayDINO 0.609 / 0.842 / 0.597; BiomedCLIP 0.609 / 0.833 / 0.625; UniMedCLIP 0.612 / 0.845 / 0.594; MedSigLIP 0.604 / 0.853 / 0.659.
- Group means for BI-RADS: mammography-specific VLM 0.636, natural-image SSL 0.625, general medical VLM 0.608, general radiology SSL 0.599, mammography-adapted SSL 0.574. Conclusion: "mammography language alignment is more important than visual mammography exposure alone". Limitation: linear probe only, no full fine-tuning, and all images resized to 1024×768. The benchmark code is at [GitHub biomedia-mira/mammo-ood](https://github.com/biomedia-mira/mammo-ood).

**Community models**
- `PranayPalem/BYOL_Mammogram`: a ResNet50 with BYOL on breast tissue tiles, uploaded by an individual. It is not an institutional release. — [HF](https://huggingface.co/PranayPalem/BYOL_Mammogram)

### Inferences
- **The most actionable candidate is Mammo-FM.** It uses the same EfficientNet-B5 architecture and codebase family as Mammo-CLIP, so the team's existing efficientnet_pytorch→timm `tf_efficientnet_b5` key-mapping approach should transfer. That is an assumption to verify on the `.tar` contents. It was trained on about 30× more images than Mammo-CLIP (821k vs about 25k exams) and from multiple sites, which should help OOD transfer to Turkish (MSR) data. It also leads the BI-RADS linear-probe benchmark (0.688 vs Mammo-CLIP 0.628).
- License: Mammo-FM's terms (academic institutions only, no redistribution of weights) are stricter than Mammo-CLIP's CC BY-NC-SA. The team should confirm that a TeknoLig competition entry qualifies as "non-commercial academic research". Fine-tuned derivatives must keep the license, and the weights must not be re-uploaded publicly (for example, as a public Kaggle dataset).
- Mammo-FM is a B5 at native 1520×912. Cost at the team's 1024×512 / 1280×640 is roughly 2–3× B2, which is still tractable on a T4 at batch 4–8 with AMP and gradient checkpointing, but only about 1–2 runs per week.
- DINOv3 ViT-B is the best general-purpose fallback (BI-RADS LP 0.635), but ViTs at high mammography resolution cost a lot of tokens. CNNs (EfficientNet) remain the practical choice on a T4.

### Gaps
- No public weights exist for MammoDINO, VersaMammo, MaMA or GLAM as of the pages checked. VersaMammo's code status was not verified on GitHub.
- I did not verify MedSigLIP, EVA-X, RadImageNet or BiomedCLIP weight pages and licenses individually. MedSigLIP and BiomedCLIP are known to be on HF (Google HAI-DEF terms and MIT respectively, from prior knowledge, unverified here). None is mammography-specific. EVA-X and RadImageNet were not found in any mammography benchmark searched.
- Commercial systems (Lunit INSIGHT MMG, iCAD ProFound, ScreenPoint Transpara, Google's mammography model) have no public weights. I did not search them in depth.
- Mammo-FM's density and BI-RADS-like numbers are only in supplementary figures and were not extracted. The exact Mammo-FM file sizes and key format are unverified.

## How much does domain-specific pretraining help vs ImageNet at high resolution?

### Takeaway
The evidence is mixed. Mammography-specific vision-language pretraining (Mammo-FM, MaMA, Mammo-CLIP) gives the most robust frozen features for BI-RADS, but by small margins over DINOv3 (about 0.05 AUROC at best). Image-only domain SSL often does not beat natural-image models. Under full fine-tuning with about 15k labeled breasts, the advantage likely shrinks, while still helping for small lesions (calcifications) and data efficiency.

### Cited Findings
- Mammography-adapted SSL (DINOv2/v3/MAE further pretrained on EMBED, VersaMammo) had the *lowest* OOD BI-RADS mean (0.574), below natural-image DINOv2/v3 (0.625). DINOv3 beat several mammography-specific models. — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)
- Across the benchmark, VLMs averaged above vision-only models: BI-RADS 0.624 vs 0.593, cancer 0.651 vs 0.601. — [arXiv 2607.10358](https://arxiv.org/html/2607.10358)
- Mammo-CLIP vs a CLIP-style EN-B5 trained on the same data: calcification FT AUC 0.98 vs 0.90; RSNA cancer FT 0.89–0.91 vs 0.86. The pretraining objective (image–report alignment with augmentation) matters even with the same backbone and data. — [arXiv 2405.12255](https://arxiv.org/html/2405.12255)
- Mammo-FM's multi-site version beats its UPMC-only version substantially (VinDr cancer FT 0.93 vs 0.69; zero-shot OOD +13–15%), so the scale and diversity of pretraining data matter a lot. — [arXiv 2512.00198](https://arxiv.org/html/2512.00198)
- ImageNet BiT transfer: fine-tuning at higher resolution than pretraining helped mammography most, and larger models gained more at higher resolution. — [arXiv 2101.05913](https://arxiv.org/pdf/2101.05913)
- In DBT (tomosynthesis), domain-specific DINO pretraining gave variable benefits, and the ImageNet DINOv2 baseline beat it on general lesion detection. — [arXiv 2512.13608](https://arxiv.org/html/2512.13608v1)
- MammoDINO (1.4M images) reports large gains over ImageNet ResNet50 and DINOv2 on CMMD BI-RADS (F1 0.762 vs 0.704 vs 0.633). These numbers are self-reported in a vendor blog with an unknown protocol. — [GE HealthCare](https://research.gehealthcare.com/patient-care-pathways/unveiling-mammodino-an-anatomically-aware-vision-foundation-model-for-mammography/)

### Inferences
- For this team, the likely ranking of downloadable inits for BI-RADS fine-tuning is: Mammo-FM B5 ≥ Mammo-CLIP B5 > Mammo-CLIP B2 (current) ≈ ImageNet/DINOv3 at matched resolution. The expected gain from switching B2→Mammo-FM B5 is probably a few points of Macro F1. That is not measured on BI-RADS fine-tuning anywhere, so it must be checked on the holdout.
- A cheap test before committing GPU hours: a frozen-feature linear probe on the MSR holdout (Mammo-CLIP B2 vs B5 vs Mammo-FM), using the CPU/T4 inference pass only.
- Ensembling differently-pretrained encoders (Mammo-CLIP B2 + Mammo-FM B5) may help more than either alone, given the benchmark's heterogeneous per-task rankings.

### Gaps
- I found no study that fine-tunes (rather than linear-probes) mammography foundation models vs an ImageNet init at ≥1024 px for BI-RADS categories.
- No results exist on Turkish/MammosighTR data for any of these encoders.
