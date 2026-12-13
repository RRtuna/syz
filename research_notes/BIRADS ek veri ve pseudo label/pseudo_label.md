# Pseudo-labeling, semi-supervised and transductive learning for the 800-sample BI-RADS test set

Context: about 15k labeled external breasts (MSR, Mammo-MX, LUMINA, INbreast); 800 unlabeled competition breasts, balanced at 200 per class for BI-RADS 1/2/4/5; Macro F1; EfficientNet-B2 1024x512 two-view; ensemble v6+v7+v8 has balanced-holdout Sinkhorn F1 of about 0.71; Kaggle T4.

Project-specific facts these notes rely on (from repo `baslangic.md` / `CLAUDE.md`, not from the web):
- The rules allow "external open data, pretrained models, ensemble, augmentation, TTA, any software, manually looking at test images". They forbid "leaked labels, taking test classes from information outside the image". Pseudo-labels from our own model come from the image itself. They are not obviously forbidden, but the rules do not mention them explicitly (see Q5).
- Leak report: 545 of 800 test samples have a near-copy in MSR (cos>=0.97). Those MSR images were removed from training.
- Final day: offline CPU inference on a final dataset (`infer.py --images <folder>`). It is unclear whether this is the same 800 images or new ones. This matters a great deal for whether test pseudo-labeling helps the final score (see Q5).

## Q1. What did winning Kaggle solutions do with pseudo-labels, and what gains were reported?

### Takeaway
In medical and imaging Kaggle competitions, pseudo-labeling is a common late-stage trick. The variants that hold up best are: (a) soft labels from the best ensemble over the whole unlabeled set, (b) labels generated per fold so validation does not leak, and (c) gradual or confidence-ordered addition of test samples. Reported private-LB gains are modest and sometimes zero; public-LB gains can be illusory. For RSNA Screening Mammography 2023, I could not confirm that the 1st-place solution used pseudo-labels.

### Cited Findings
- RSNA Screening Mammography 2023, 1st place (dangnh0611): the public repo lists external datasets (BMCD, CDD-CESM, CMMD, MiniDDSM, VinDr) and ConvNeXt + YOLOX ROI. The README does not mention pseudo-labeling. Training details are deferred to the Kaggle write-up, which I could not retrieve. — [GitHub dangnh0611/kaggle_rsna_breast_cancer](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
- RANZCR CLiP (chest X-ray catheters), 1st place: pseudo-labeled external data rather than test data. They ran a segmentation model over 112k NIH images to filter, de-duplicated against train with imagehash, and linked patient IDs so each patient stayed in one fold. Then they trained on train plus pseudo-labeled external data. — [search snippet of RANZCR 1st place write-up](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/writeups/all-data-are-ext-1st-place-solution) (page body not retrievable; detail from search snippet)
- Recursion Cellular (microscopy), 1st place: pseudo-labeled about 40% of the test set at the start and added about 1.5% more each epoch, most confident first. The author says the final ensemble "didn't give me any boost on the private test set (0.99763), but helped on the public test set". — [Recursion 1st place write-up (snippet)](https://www.kaggle.com/competitions/recursion-cellular-image-classification/writeups/maciej-sypetkowski-1st-place-solution-write-up-cod)
- Google QUEST, 1st place: generated 5 separate pseudo-label sets, one per CV split, each using only models trained on that split's train portion, "so the labels would not leak target information". — [QUEST 1st place write-up (snippet)](https://www.kaggle.com/competitions/google-quest-challenge/writeups/bibimorph-1st-place-solution-with-code)
- TReNDS Neuroimaging: per a secondary summary, a write-up reported that using all test predictions as soft labels worked better than hard labels or confidence-thresholded pseudo-labels. — [search summary, zenn/ithome aggregation](https://zenn.dev/yuto_mo/articles/85eee84a753159) (secondary; primary write-up not fetched)
- Plant Pathology 2020, 1st place: used "knowledge distillation and soft labels". No gain figure given. — [hamonk blog](https://hamonk.github.io/2020/12/05/plant_pathology.html)
- BirdCLEF 2024: test-domain pseudo-labels from the best public-LB ensemble, repeated in cycles, credited with moving the team into the top 10. — [secondary summary](https://ithelp.ithome.com.tw/articles/10354513)
- Caution raised in community discussion: pseudo-labeling the test set can overfit to test, and some regard it as gaming. — [fast.ai forum](https://forums.fast.ai/t/pseudo-labeling-in-keras/461/13)

### Inferences
- The pattern most relevant to us is distillation from the ensemble: train a fresh student on labeled data plus all 800 test breasts with soft ensemble targets. The ensemble (0.71) beats single models (about 0.68–0.70), so a student that matches the ensemble on test is the realistic ceiling. A plausible single-model gain is +0.01 to +0.02, but this is not established. Beating the ensemble itself would need the student's added noise and augmentation to generalise better (the Noisy Student effect).
- 800 test breasts is only about 5% of 15k labeled breasts. The pseudo-label signal is small unless it is upweighted. Its main value is domain adaptation to the competition's scanner and preprocessing, plus balanced coverage of 4/5.

### Gaps
- I could not read the full Kaggle write-ups (JS-rendered pages), including RSNA 2023 top-5. Whether any of them pseudo-labeled the RSNA test set is unverified. I do not recall that they did, and the RSNA hidden test set was not downloadable, which makes test pseudo-labeling infeasible there.
- I found no quantified CV-vs-LB pseudo-label gain for a medical classification competition.

## Q2. Papers on pseudo-labels, FixMatch, Noisy Student and Mean Teacher in mammography and BI-RADS: what gains?

### Takeaway
Evidence for mammography specifically is thin. Most studies use MixMatch with scarce labels, DBT slice-level knowledge distillation, or ultrasound. I found no BI-RADS 1/2/4/5 pseudo-label paper. General SSL literature (Noisy Student, Arazo et al.) gives the strongest practical rules: noise the student, use soft labels, filter by confidence, balance classes, and use mixup with a minimum share of labeled samples to fight confirmation bias.

### Cited Findings
- Noisy Student (Xie et al., CVPR 2020): reached 88.4% top-1 on ImageNet, 2.0% better than the previous SOTA. Soft and hard pseudo-labels both work; soft is slightly better for out-of-domain unlabeled data. Low-confidence images are filtered. Classes are balanced by duplicating images in rare classes and keeping the top-confidence images in frequent classes. The benefit of balancing is "significant for small models". The student must be noised (RandAugment, dropout, stochastic depth). — [arXiv 1911.04252](https://arxiv.org/pdf/1911.04252)
- Secondary: the confidence threshold was 0.3 with at most 130k images per class on JFT. — [summary blog](https://yoonniverse.github.io/dataplayground/papers/9) (not verified in the primary text)
- Arazo et al. 2020: naive pseudo-labeling overfits its own errors (confirmation bias). Mixup plus a minimum number of labeled samples per mini-batch fixes this, and soft pseudo-labeling then matches or beats consistency methods (CIFAR-10 with 4k labels: 6.28% error). — [arXiv 1908.02983](https://arxiv.org/abs/1908.02983v5)
- MixMatch for mammograms in a Costa Rica clinic (target-clinic unlabeled data): SSL plus transfer learning plus augmentation "can provide a meaningful advantage when using scarce labelled observations". The setting has few labels, unlike our 15k. — [PubMed 35239108](https://pubmed.ncbi.nlm.nih.gov/35239108/); [Springer MBEC 2022](https://link.springer.com/article/10.1007/s11517-021-02497-6)
- SelectiveKD (DBT): a teacher pseudo-labels unannotated slices, PL screens which slices enter training, and AUC and generalization improve significantly (no exact numbers in the snippet). — [arXiv 2409.16581](https://www.arxiv.org/pdf/2409.16581)
- VersaMammo: a ViT teacher pre-trained on 389k unlabeled mammograms distills into an EfficientNet-B5 student. — [arXiv 2509.20271](https://arxiv.org/pdf/2509.20271)
- Ultrasound BI-RADS features: SVM pseudo-labels gave +2.65% accuracy for a decision tree (500 cases). — [NWPU](https://pure.nwpu.edu.cn/en/publications/the-pseudo-label-scheme-in-breast-tumor-classification-based-on-b/)

### Inferences
- SSL gains shrink as labeled data grows. With 15k labeled breasts and only 800 unlabeled ones, the expected benefit is mainly domain adaptation and distillation, not label efficiency. Expect small gains. A full FixMatch or Mean Teacher setup on 1024x512 two-view inputs with B2 on a T4 also costs GPU time (two forward passes per unlabeled sample), and GPU quota is the binding constraint. Offline soft-label distillation, with pseudo-labels generated once by the ensemble, is far cheaper.
- Our holdout errors are mostly 2→1 (198 of 494) and 4↔5. These are exactly the class pairs where pseudo-labels will be noisiest. Confidence filtering will preferentially keep the easy class 1 and class 5 samples unless selection is class-balanced (see Q3).

### Gaps
- No quantified FixMatch, Mean Teacher or Noisy Student result on INbreast, CBIS-DDSM, VinDr or RSNA mammography classification was found.

## Q3. Test-time adaptation and label-shift correction when the test prior is known to be uniform; does balanced assignment help Macro F1?

### Takeaway
With a known uniform test prior, no EM or BBSE estimation is needed. The prior correction is a closed-form reweighting, and calibration is the real issue. Balanced optimal-transport assignment (Sinkhorn or Hungarian) is a strong, cheap transductive bias when the balance assumption is exactly true, as it is here. It is already our best post-processing: balanced Sinkhorn F1 0.685 vs argmax 0.677 on v3 in `src/balance_eval.py`. TENT and entropy minimization are risky under label shift and can collapse. BN-statistic adaptation is the safer TTA lever but is untested on our setup.

### Cited Findings
- Saerens EM re-estimates test priors iteratively and assumes calibrated posteriors; miscalibration hurts it. BBSL and RLLS use a held-out confusion matrix. EM with bias-corrected calibration (BCTS) "outperforms both BBSL and RLLS". — [Alexandari et al., arXiv 1901.06852](https://arxiv.org/pdf/1901.06852)
- Label-shift TTA for medical classification (Ma et al., MICCAI 2022): their method "clearly outperforms" TENT. Calibration alone or TTA alone does not beat the baseline; the two are needed together. — [arXiv 2207.00769](https://arxiv.org/pdf/2207.00769)
- Test-time BN recomputes normalization statistics on test batches and works well under covariate shift. It was designed for covariate shift only, while medical data often has label shift. A proposed fix adapts only the BN channels that do not correlate with labels. — [Vianna et al., arXiv 2402.04958](https://arxiv.org/html/2402.04958v2)
- TENT minimizes entropy over BN affine parameters. Under the subtler shifts typical of medical imaging, model collapse is a reported failure mode. — [arXiv 2606.02339](https://arxiv.org/html/2606.02339)
- For single-image medical segmentation TTA, optimizing BN scale and shift barely changes performance; BN statistics matter most. — [Dong et al., CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/DEF-AI-MIA/papers/Dong_Medical_Image_Segmentation_with_InTEnt_Integrated_Entropy_Weighting_for_Single_CVPRW_2024_paper.pdf)
- PT-MAP (transductive few-shot) enforces hard class-balance marginals with Sinkhorn. This is a "strong inductive bias" that helps when queries are truly balanced and hurts when they are not. Soft KL-to-uniform penalties are a gentler alternative. — [Realistic Evaluation of Transductive FSL, arXiv 2204.11181](https://arxiv.org/pdf/2204.11181); [arXiv 2308.03047](https://arxiv.org/pdf/2308.03047)
- Recursion Cellular (2019) is the well-known Kaggle precedent for exploiting known per-plate class balance with linear assignment. The details are in the write-up I could not fetch. — [Recursion 1st place](https://www.kaggle.com/competitions/recursion-cellular-image-classification/writeups/maciej-sypetkowski-1st-place-solution-write-up-cod)

### Inferences
- Our test balance (exactly 200 per class) is the textbook case where hard OT is justified. Keep Sinkhorn as the final step, and also use it to produce the pseudo-labels: Sinkhorn soft targets have the right marginals, which avoids the class 1/5 over-selection that confidence thresholding causes.
- Caveat for the final day: if the final dataset is not balanced or not the same 800, hard Sinkhorn can hurt. The `infer.py` guard (≥100 samples) does not verify balance. Consider a softer version (fewer Sinkhorn iterations or a temperature), or confirm with the organizers that the final data has the same distribution.
- BN adaptation: our models freeze BN statistics (v6+). Recomputing BN statistics on the 800 test images is cheap to try, but the effect on balanced holdout must be measured first. Simulate by recomputing on the holdout in batches and comparing F1. TENT is not recommended.

### Gaps
- No direct published measurement of Sinkhorn/Hungarian vs argmax for Macro F1 in a medical setting was found. Our own `balance_eval.py` numbers are the best evidence we have (+0.008 on v3, and Sinkhorn ≈ Hungarian).

## Q4. How to validate pseudo-label gains honestly with a separate labeled holdout

### Takeaway
Pseudo-labels for the test set never touch the MSR holdout, so the holdout stays clean, with two caveats. (1) The holdout must contain no breast that is a near-duplicate of a test image. Otherwise training on the test image with the teacher's label leaks the teacher's knowledge into holdout predictions and inflates them. (2) The teacher ensemble used to make pseudo-labels must be the same one whose holdout score is the baseline. The comparison is student (train + PL) vs teacher ensemble and vs a student trained without PL, all measured on the same balanced holdout with Sinkhorn.

### Cited Findings
- Per-fold pseudo-label generation avoids target leakage when validation is CV-based (QUEST 1st place). — [QUEST write-up (snippet)](https://www.kaggle.com/competitions/google-quest-challenge/writeups/bibimorph-1st-place-solution-with-code)
- Pseudo-labels go on test; validation is used only to check that the pseudo-labeling settings work. — [fast.ai forum](https://forums.fast.ai/t/pseudo-labeling-in-keras/461)
- Group leakage (same subject on both sides of the split) inflates validation (State Farm); RANZCR linked patient IDs before pseudo-labeling. — [State Farm slides](https://speakerdeck.com/iwiwi/kaggle-state-farm-distracted-driver-detection?slide=22); [RANZCR snippet](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/writeups/all-data-are-ext-1st-place-solution)
- Public-LB gains from test pseudo-labels may not transfer to private LB (Recursion). — [Recursion write-up (snippet)](https://www.kaggle.com/competitions/recursion-cellular-image-classification/writeups/maciej-sypetkowski-1st-place-solution-write-up-cod)

### Inferences (recommended protocol)
1. Freeze the holdout (v6+ md5-hash-based). Check that no holdout case has cos≥0.97 with any test image. If the leak step removed only training images, also drop matching cases from the holdout for this experiment, or report F1 on the "non-overlapping holdout".
2. Run a control: identical student config without PL, same seed and epochs. Otherwise the gain is confounded with seed noise. Our ensemble differences are about 0.005, roughly the noise floor; an honest PL gain must clearly exceed about 0.01, ideally over 2 seeds.
3. Optional pseudo-test simulation: treat a second slice of MSR (e.g. 800 balanced breasts held out from training, labels hidden) as "unlabeled test". Pseudo-label it with the ensemble, train the student on train + this slice, and measure F1 on that same slice (transductive gain) and on the original holdout (inductive gain). This is the only direct estimate of the transductive gain on the 800, since real test labels are unavailable. It costs one more training run.
4. Do not tune the PL weight, threshold or temperature on public LB (the project already decided on no submissions until the final model).

### Gaps
- No literature-standard protocol for "transductive gain estimation without test labels" was found; step 3 is my own design.

## Q5. Is training on unlabeled competition test images allowed on Kaggle, and what are the caveats?

### Takeaway
There is no platform-wide Kaggle rule; it is per-competition. Many Kaggle competitions implicitly allow it, and winners have pseudo-labeled public test sets. Some platforms (DrivenData) and code competitions forbid it, or make it impossible by requiring independent per-sample processing. Our rules list allowed and forbidden items but say nothing explicit about training on test images. The forbidden item is "test classes from information outside the image"; self-generated pseudo-labels come from the image. Ask the organizers before relying on it.

### Cited Findings
- DrivenData moderators: "Training on the test set is not allowed in any form… unsupervised parameter fitting (like PCA), self-supervised learning, manual annotations, pseudo-labeling." — [DrivenData forum](https://community.drivendata.org/t/are-self-supervised-or-pseudo-label-on-test-data-allowed/10314); [second thread](https://community.drivendata.org/t/pseudo-labeling/5412)
- Informal claim that on Kaggle it is "usually fine". — [CodaLab forum](https://competitions.codalab.org/forums/24725/5590)
- The Kaggle Book and NVIDIA's grandmaster playbook describe pseudo-labeling as a standard competition technique. — [Packt Kaggle Book](https://packtpub.com/en-eg/product/the-kaggle-book-9781801817479/chapter/modeling-for-tabular-competitions-9/section/pseudo-labeling-ch09lvl1sec52); [NVIDIA forum](https://forums.developer.nvidia.com/t/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/345396)
- Our rules (repo `baslangic.md` §1): the allowed list includes TTA and "looking at test images manually"; the forbidden list includes leaked labels and test classes from outside the image. Training on test images is not mentioned.

### Inferences
- Interaction with our leak rule (kural 1/3): 545 of 800 test breasts have MSR near-copies that we removed. Pseudo-labeling those test images with model predictions does not use the MSR label, so it is consistent with the rule. But the pseudo-label must never be influenced by the MSR match, for example by using the MSR label "for checking".
- Final-day caveat: if the final evaluation runs `infer.py` offline on new images, the gain from pseudo-labeling the Kaggle 800 shrinks to general domain adaptation. Ask the organizers whether the final data is the same 800.
- Balanced Sinkhorn post-processing is transductive too (it uses the whole test batch). If the organizers require per-sample independence, both Sinkhorn and PL would be affected. Clarify both in one question.

### Gaps
- I could not access the Kaggle competition Rules tab or the Çiçekli rules page text about test-set training.

---

### Recommended concrete recipe (synthesis of the above; my inference, not a sourced result)
1. **Teacher:** the current best ensemble (v6 + v7 TTA + v8 no-TTA), probabilities on all 800 test breasts, then balanced Sinkhorn → soft targets q (rows sum to 1, columns about 200). Optionally sharpen with temperature T=0.5 (FixMatch/ReMixMatch-style). Keep soft labels: they are best per TReNDS and Noisy Student, and safer for the noisy 2↔1 and 4↔5 pairs.
2. **Selection:** use all 800 with weight = max(q), or take the class-balanced top-k (e.g. the 120–150 most confident per class according to Sinkhorn). Do not use a single global threshold; it over-selects classes 1 and 5.
3. **Student:** retrain from the same init (Mammo-CLIP B2, 10 epochs, EMA) on labeled + PL, with the same or stronger noise (augmentation, dropout, stochastic depth, mixup per Arazo). Fine-tuning an existing model on PL is cheaper but more prone to confirmation bias; prefer a fresh student, and at a different resolution or seed for ensemble diversity.
4. **Mixing:** oversample PL to about 10–20% of each batch (800 test samples × 2–4 repeats per epoch), loss weight 0.5–1.0 (soft CE / KL), and guarantee at least 75% labeled samples per batch.
5. **Rounds:** 1, maybe 2. Re-pseudo-label with the new ensemble (teacher + student) only if round 1 shows a clear gain on the holdout.
6. **Validation:** the Q4 protocol (control student without PL, holdout excluding test near-duplicates, Sinkhorn F1, more than one seed if GPU allows).
7. **Expected gain:** small. Roughly a 0.0–0.02 Macro F1 gain on the 800 vs the teacher ensemble is a plausible prior. This is not sourced; Recursion saw no private gain. The main risk is reinforcing the teacher's 2→1 errors.
