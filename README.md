<div align="center">

# two-view-birads

### Two-view mammography BI-RADS classifier

**Takes the CC and MLO mammograms of one breast and predicts its BI-RADS category (1 / 2 / 4 / 5).**
**Trained on free Kaggle GPUs. Runs offline on a laptop CPU.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)
![Kaggle](https://img.shields.io/badge/trained%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research-orange)

</div>

| | |
|---:|---|
| **0.7225** | Macro F1 on the Kaggle private leaderboard (public: 0.7199) |
| **0** | labelled training images provided by the competition |
| **16,398** | labelled breasts assembled from four public datasets, three of them decoded from raw DICOM by this repo |
| **142** | split-zip parts of a national archive streamed and decoded without ever touching disk |
| **607** | patients thrown out of training by the leakage check |
| **~1 s** | per breast per model on CPU with TTA, offline, no GPU |

---

## The problem

Radiologists report screening mammograms with a **BI-RADS** category. In this task:

| BI-RADS | Meaning |
|---|---|
| 1 | Negative |
| 2 | Benign finding |
| 4 | Suspicious, biopsy recommended |
| 5 | Highly suggestive of malignancy |

The competition (Çiçekli TeknoLig 2026, Stage 5: AI in Healthcare) gives 800 breasts, each with a CC and an MLO
view, 200 per class. The metric is Macro F1, so BI-RADS 4 and 5 count for half of the score.

Three things made it hard:

1. **There is no training set.** The competition ships only the 800 unlabelled test samples. Every labelled image
   had to come from public medical datasets, downloaded from their official hosts and decoded from DICOM here.
2. **The test set comes from the same national archive as the main training source.** Competition images are
   2964×2364, the size of MammosighTR DICOMs (2964 · 2364 · 2 bytes = 14.01 MB, matching the archive's
   14,014,668-byte files). Training on a near-copy of a test image would leak its label, so every such image has to
   be found and removed.
3. **The final round runs on my own laptop.** An unseen dataset is handed out on site. My laptop has no GPU and the
   venue may have no internet, so inference is a single offline CPU command.

## Pipeline

```mermaid
flowchart LR
    A["MammosighTR<br/>acikveri.saglik.gov.tr<br/>142 zip parts"] -->|"HTTP stream + stream-unzip"| B["8-bit PNG<br/>long side 1536"]
    V["VinDr-Mammo<br/>PhysioNet (DUA)"] -->|"wget, in-memory DICOM"| B
    Z["Mammo-MX (Zenodo)<br/>LUMINA"] --> B
    B --> C["Shared preprocessing<br/>src/preprocess.py"]
    C --> D["Leakage check<br/>cos ≥ 0.97 → drop patient"]
    D --> E["Two-view EfficientNet-B2<br/>Mammo-CLIP init<br/>GAP + attention-MIL"]
    E --> F["ONNX opset 17<br/>FP32"]
    F --> G["infer.py<br/>ensemble + TTA + Sinkhorn<br/>offline laptop CPU"]
```

Every heavy step runs as a Kaggle kernel; the code for all of them is in [`kaggle_notebooks/`](kaggle_notebooks).

## Engineering highlights

### 1. Decoding 100+ GB of DICOM without storing it

The Ministry of Health publishes MammosighTR as split zip parts (53 for set 1, 89 for set 2), far more than a Kaggle
kernel's disk can hold. [`msr_png.py`](kaggle_notebooks/msr_png1/msr_png.py) chains the parts over HTTP into one
byte stream, unzips it on the fly with `stream-unzip`, and decodes each DICOM in memory (VOI LUT, MONOCHROME1
inversion, resize to 1536 px). Only the PNG is written.

- If a connection drops, the part is re-requested and the bytes already consumed are skipped, so the zip stream
  stays consistent.
- A bounded semaphore keeps at most 24 DICOMs in flight, so the worker pool cannot run out of memory.
- Only cases labelled 1/2/4/5 are decoded. Other entries are drained and discarded.

VinDr-Mammo comes from PhysioNet. The first attempt ran inside Kaggle kernels
([`vindr_png_a` … `vindr_png_f`](kaggle_notebooks)), but kernels pushed from the CLI cannot read Kaggle Secrets,
so the credentialed download was unreliable there. [`tools/vindr_yerel.py`](tools/vindr_yerel.py) does the same
job on a local machine instead: it asks for the PhysioNet password without echoing it, downloads each DICOM with
`curl`/`wget`, converts it in memory the same way, resumes where it stopped, and uploads the PNGs to a **private**
Kaggle dataset, as the data use agreement requires.

### 2. Turning patient labels into breast labels

MammosighTR labels each patient. The competition labels each breast. The finding's side is recovered from the
quadrant columns (`quad_R`, `quad_L`):

- BI-RADS 1: both breasts get label 1.
- BI-RADS 4/5: only the breast with the finding. The other breast has no reliable label, so it is dropped rather
  than guessed.
- BI-RADS 2 with a recorded side: that breast.
- BI-RADS 2 with no recorded side: both breasts go into the batch together as one bag, trained with a case-level
  multiple-instance loss: `-log P(case = 2) = -log[(p1L + p2L)(p1R + p2R) - p1L·p1R]`, i.e. neither breast is 4/5
  and at least one of them is 2 ([`train_v21`](kaggle_notebooks/train_v21/train.py)). Ambiguous labels are used
  without inventing a side.

### 3. Leakage check

Every image, external and competition, goes through the same preprocessing and is reduced to a mean-centred,
L2-normalised 32×64 thumbnail. Each external image is compared with all 1,600 competition images by cosine
similarity, as GPU matrix products in chunks of 8,192 rows. If any view of an external patient reaches
**cos ≥ 0.97**, the **whole patient** leaves the training set. The labels of matched images are never read.

- Each run writes `leak_report.csv` and the match counts at 0.90 / 0.95 / 0.97 / 0.99 / 0.995, so the threshold can
  be audited.
- In the final runs, 1,133 images from 607 MammosighTR patients matched and were removed. No other source matched.
- The same check on a separate 1,300-breast TeknoLig set shared on Kaggle found a near-duplicate in our training
  images for **896 of the 1,300 breasts (69 %)**. The archive overlap is real, and without this step scores would
  be inflated.

### 4. One preprocessing function for training and inference

[`src/preprocess.py`](src/preprocess.py) is prepended verbatim to every Kaggle training script and imported by
`infer.py`, so training and inference cannot drift apart.

- **Polarity.** Most competition PNGs are stored inverted (white background, median brightness 237). Inversion is
  detected from the median of the left and right border strips.
- **Breast mask.** A fixed low threshold, not Otsu: Otsu labels fatty tissue in dense breasts as background. Then the
  largest connected component, with holes filled by a border flood-fill. Burned-in text such as "L CC" or "R-MLO"
  falls outside the mask and is zeroed.
- **Geometry.** Crop to the mask, flip so the chest wall is always on the left, letterbox to 1024×512 keeping the
  aspect ratio.
- **I/O.** 8- and 16-bit PNGs, read through `cv2.imdecode` so Windows paths with non-ASCII characters
  (e.g. `İnbreast`) still open.

### 5. Pairing views without a pairing key (Mammo-MX)

Mammo-MX filenames carry no exam ID. Images from the same patient have consecutive numbers, so each MLO is matched
to a CC within ±3 IDs that has the same laterality, BI-RADS, breast density and patient age. Unmatched images go
through a single-view fallback (the same image in both branches).

### 6. Model

- **Encoder.** `timm` `tf_efficientnet_b2` with 1-channel input, initialised from the **Mammo-CLIP** image encoder
  (pretrained on mammograms). The `efficientnet_pytorch` checkpoint is mapped key by key onto `timm` with shape
  checks (max difference ~1e-5 against the reference), and the 3-channel stem is summed into one channel.
- **Two views, one encoder.** CC and MLO go through the encoder in the same batch.
- **Pooling.** Global average pooling of each view, plus a gated attention-MIL pool over the feature-map tokens of
  *both* views together, so the model can attend to a lesion seen in either view. Head: Linear(3d → 512) → GELU →
  Dropout 0.3 → 4 logits.
- **Training.** BatchNorm statistics frozen, learning rate 1e-4 for the encoder and 1e-3 for the head, AdamW +
  OneCycle, fp16, label smoothing 0.05, class-balanced sampling at the level of training units (single breasts or
  BI-RADS 2 bags).
- **Augmentation built for mammograms.** Rotation ±10° around the chest wall, scale 0.9–1.1, small shifts, gamma,
  brightness and contrast, vertical flip only (the chest wall stays on the left). No colour or elastic transforms.
- **Validation.** 10 % of MammosighTR patients, chosen by an MD5 hash of the patient ID, so the holdout stays the
  same across every version even when the data or the leakage threshold changes.

### 7. What worked and what did not

Twenty-three versions, each an A/B test against an earlier one on the same fixed holdout. The useful lessons:

- **Pseudo-labels help only with a strong teacher.** Labels for the unlabelled competition images come from our own
  Sinkhorn-balanced ensemble, never from outside the image ([`src/make_pseudo.py`](src/make_pseudo.py), the 150–175
  most confident breasts per class). With a 4–5 model ensemble as teacher: +0.008 (v11), then +0.010 in a second
  round (v12). With a single model as teacher: no gain (v14). This matches the Noisy Student finding that teacher
  quality matters.
- **Do not throw away ambiguous labels; model them.** Dropping every BI-RADS 2 breast whose side is unknown (v20)
  removed most of the class-2 signal: case-level BI-RADS 2 sensitivity fell from 0.66 to 0.58. Keeping them with
  the case-level MIL loss (v16) raised it to 0.78.
- **Resolution helps the attention-MIL model.** 1280×640 added +0.021 to v15 (v17) and +0.010 to v16 (v19).
- **Seed noise is about ±0.01.** The same recipe with another seed moved balanced F1 from 0.699 to 0.681 (v6 vs v10),
  so smaller differences are not treated as real.
- **No gain:** a breast-density auxiliary head with an EMD loss (v9), weight EMA (v7), and adding VinDr-Mammo on top
  of the MIL model (v21, v22).

### 8. Offline CPU inference

[`infer.py`](infer.py) is the whole final-round workflow in one command.

- **Ensemble.** Every `models/*/model.onnx` is loaded, each with its own `config.json` (input size, normalisation),
  and the probabilities are averaged. Vertical-flip TTA, the same flip used in training.
- **Sinkhorn class balancing.** The competition test set has exactly 200 breasts per class. With 100 or more
  samples, the probability matrix is rescaled so that each class receives the same total mass. This uses only the
  published class balance, never a label. On balanced subsamples of the holdout it beat both plain argmax and
  multipliers tuned on the holdout.
- **FP32 on purpose.** INT8 dynamic quantization was measured and dropped: on v6 it moved class probabilities by up
  to 0.2. The FP32 ONNX graph with TTA reproduces the Kaggle kernel's outputs to within 6e-4.
- **Robust.** A missing or corrupt view falls back to the other one with a warning; progress and an ETA are printed;
  `--fast` turns TTA off; output is the exact submission header `sample_id,birads`.

[`src/export_onnx.py`](src/export_onnx.py) converts a checkpoint for either head (`gap` for v1–v14,
`gap+attnmil` for v15+). On a random-weight smoke test the exported graph matches PyTorch to 3e-8.

## Results

**Final Kaggle submission: v21 with Sinkhorn balancing. Private leaderboard 0.7225 Macro F1, public 0.7199.**

Logs, holdout probabilities and metrics of every run are in [`runs/`](runs); ensemble comparisons are in
[`submissions/`](submissions). Two metrics on the MammosighTR holdout (1,107 breasts from v6 on):

- **Balanced F1**, the one used for decisions: Macro F1 on class-balanced subsamples of the holdout after Sinkhorn
  balancing, which mirrors the 200-per-class test set ([`src/balance_eval.py`](src/balance_eval.py)).
- **Raw F1**: plain argmax on the whole (imbalanced) holdout.

| Run | Change | Balanced F1 | Raw F1 |
|---|---|---:|---:|
| v1 | MammosighTR set 1, ImageNet EfficientNet-B2 | — | 0.607* |
| v2 | + MammosighTR set 2, LUMINA, INbreast | — | 0.630* |
| v3 | + Mammo-MX, 10 epochs | — | 0.657* |
| v4 | 16 epochs | — | 0.659* |
| v6 | Mammo-CLIP init, frozen BN, split learning rates, fixed hash holdout | 0.699 | 0.674 |
| v7 | + weight EMA | 0.684 | 0.657 |
| v8 | 1280×640 input | 0.687 | 0.649 |
| v9 | + breast-density auxiliary head, EMD loss | 0.672 | 0.640 |
| v10 | v6 recipe, another seed | 0.681 | 0.661 |
| v11 | v10 + pseudo-labels from a 4-model ensemble | 0.689 | 0.666 |
| v12 | second round of pseudo-labels | **0.709** | **0.682** |
| v13 | clean baseline: no INbreast, no pseudo-labels | 0.678 | 0.654 |
| v14 | v13 + pseudo-labels from a single model | 0.676 | 0.637 |
| v15 | v13 + attention-MIL pooling | 0.676 | 0.644 |
| v16 | v15 + case-level MIL loss for side-unknown BI-RADS 2 | 0.684 | 0.652 |
| v17 | v15 at 1280×640 | 0.697 | 0.648 |
| v18 | v16, another seed | 0.687 | 0.663 |
| v19 | v16 at 1280×640 | 0.694 | 0.676 |
| v20 | v15, side-unknown labels dropped | —† | 0.627 |
| v21 | v16 + VinDr-Mammo | 0.687 | 0.668 |
| v22 | v21 with a larger VinDr subset | 0.683 | 0.664 |

\* Random holdout of 467–1,181 breasts, not comparable with v6 onwards.

† Scored on the label-reliable subset only: 0.725, against 0.748 for v16.

v6–v12 trained with the Kaggle copy of INbreast, which is not an official source, so the final models come from the
clean line (v13 onwards). The final-round package averages v17 (1280×640), v18 and v22 (1024×512): **0.709**
balanced F1, against 0.697 for the best clean single model.

A frozen-encoder linear probe ([`probe_v1`](kaggle_notebooks/probe_v1/probe_v1.py)) on the same holdout scored
0.519 for Mammo-CLIP B2 against 0.511 for ImageNet B2: mammography pretraining gives a small but measurable head
start before any fine-tuning.

**Caveats, stated up front:**

- The holdout picks the best epoch and the ensemble members, so the best numbers are slightly optimistic.
- The public leaderboard scores 20 % of the 800 test breasts, about 160 samples, so a couple of points of difference
  is noise. Private and public agree here (0.7225 vs 0.7199).
- **v23 is excluded.** It added a 1,300-breast TeknoLig set from Kaggle (`alphanzcan/teknolig-birads`), but that
  dataset's label file turned out to be a placeholder with every label set to 1. The run collapsed (holdout
  0.600), and the `eval_teknolig` scores built on the same file are meaningless. Its leakage numbers above do not
  depend on labels and stand.
- An earlier four-model ensemble scored 0.684 public; its card is in
  [`models/BIRADS_model_0684`](models/BIRADS_model_0684/README.md).
- Weights are not in the repository yet (see the roadmap). The v9–v14 weights were lost with a teammate's Kaggle
  account; their logs and probabilities are kept in `runs/`.

## Data

| Dataset | Origin | Breasts used | Access / license |
|---|---|---:|---|
| MammosighTR (Eğitim 1 + 2) | Republic of Türkiye Ministry of Health | 12,683 before leakage removal | [acikveri.saglik.gov.tr](https://acikveri.saglik.gov.tr), official open-data portal |
| VinDr-Mammo | Vietnam, *Sci Data* 2023 | 1,907 | [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/), credentialed access, Restricted Health Data License 1.5.0 |
| Mammo-MX | Mexico, 2025 | 2,205 | [Zenodo 10.5281/zenodo.17740027](https://zenodo.org/records/17740027), CC BY 4.0 |
| LUMINA | Istanbul, CVPR 2026 | 436 | [Kaggle](https://www.kaggle.com/datasets/phy710/lumina-mammography-dataset), CC BY-NC 4.0 |
| INbreast | Portugal, 2012 | v2–v12 only | Dropped from v13 on: the Kaggle copy is not an official source |

Pretrained weights: [Mammo-CLIP](https://huggingface.co/shawn24/Mammo-CLIP) B2 image encoder, CC BY-NC-SA 4.0.

Rules the pipeline enforces (full list in [`baslangic.md`](baslangic.md) §0):

1. **No label leakage.** A test image's class never comes from anything but its pixels. Overlapping external images
   are removed from training, and their labels are never read.
2. **Official sources only.** Mirrors with unclear licences are not used.
3. **Patient-grouped splits.** All images of one patient stay on the same side of every split.
4. **Nothing redistributed.** See below.

### Why the training images are not in this repository

The training set is tens of gigabytes of medical images under four different licences. The VinDr-Mammo agreement
forbids sharing the data, LUMINA is non-commercial, and the competition images may not be redistributed. So the
repository holds the code that **rebuilds** the training set from the official hosts instead of the images
themselves. In this order:

| Step | Kernel | Output |
|---|---|---|
| 1 | [`msr_png1`](kaggle_notebooks/msr_png1), [`msr_png2`](kaggle_notebooks/msr_png2) | MammosighTR PNGs + `meta_msr_egitim_{1,2}.csv` |
| 2 | [`mammomx_png`](kaggle_notebooks/mammomx_png) | Mammo-MX PNGs + `meta_mammomx.csv` |
| 3 | [`tools/vindr_yerel.py`](tools/vindr_yerel.py), run locally | VinDr-Mammo PNGs in a private Kaggle dataset (needs PhysioNet credentialed access) |
| 4 | [`cache_v5n`](kaggle_notebooks/cache_v5n), [`cache_v8n`](kaggle_notebooks/cache_v8n) | preprocessed 1024×512 / 1280×640 cache without INbreast (CPU) |
| 5 | [`train_v17`](kaggle_notebooks/train_v17), [`train_v18`](kaggle_notebooks/train_v18), [`train_v22`](kaggle_notebooks/train_v22) | `model.pt`, `config.json`, `result.json`, `leak_report.csv` (GPU) |

## Repository layout

```
infer.py                      offline CPU inference: ONNX ensemble + TTA + Sinkhorn → submission.csv
requirements.txt              inference dependencies (numpy, opencv, onnxruntime)
src/preprocess.py             shared preprocessing (identical in training and inference)
src/export_onnx.py            PyTorch → ONNX opset 17, both model heads
src/balance_eval.py           compare argmax / multipliers / Sinkhorn / Hungarian on balanced holdout subsamples
src/ensemble.py               pick ensemble members on the holdout, write a candidate submission
src/make_pseudo.py            pseudo-labels from ensemble test probabilities
tools/vindr_yerel.py          VinDr-Mammo download + conversion on a local machine
models/v17, v18, v22/         config.json of the final-round ensemble (put model.onnx next to each)
models/BIRADS_model_0684/     model card of an earlier ensemble
runs/                         logs, metrics and holdout / test probabilities of every training run
submissions/                  ensemble comparisons, candidate submissions and the final one
reports/, research_notes/     literature and dataset research behind the design decisions (Turkish)
kaggle_notebooks/
  msr_probe/                  first look inside the MammosighTR zip stream
  msr_png1/, msr_png2/        MammosighTR DICOM stream → PNG
  mammomx_png/                Mammo-MX from Zenodo → PNG
  vindr_png*/                 VinDr-Mammo from PhysioNet → PNG (7 kernels)
  cache_v5*/, cache_v8*/      preprocessing cache (CPU); the `n` versions exclude INbreast
  train/ … train_v23/         two-view training, one folder per version (GPU)
  arkadas_hesap.sh            run a training folder on a teammate's Kaggle account
  probe_v1/                   linear probe: ImageNet vs Mammo-CLIP encoders
  eval_teknolig/              leakage + score check on an external set (see caveats)
baslangic.md                  full design document and rules (Turkish)
```

## Quickstart

**Inference on a CPU.** Expects `<images>/<sample_id>/CC.png` and `MLO.png`, and one or more
`models/<name>/model.onnx`, each with its `config.json`.

```bash
pip install -r requirements.txt
```

```bash
python infer.py --images path/to/test --out submission.csv
```

Options: `--model a/model.onnx --model b/model.onnx` picks models explicitly, `--fast` turns TTA off,
`--denge evet|hayir|otomatik` forces Sinkhorn balancing on or off (default: on for 100+ samples).

**Export a checkpoint.** Use the `config.json` written by the training kernel.

```bash
python src/export_onnx.py --ckpt model.pt --config config.json --out models/v22/
```

**Train on Kaggle.** Needs a Kaggle API token.

```bash
kaggle kernels push -p kaggle_notebooks/train_v22
```

**Local smoke test of a training script.** 256×128 input, one epoch; point `K_INPUT` at a folder laid out like
`/kaggle/input` (and `MCLIP_CKPT` at a local Mammo-CLIP checkpoint).

```bash
SMOKE=1 K_INPUT=./data K_CACHE=./cache K_OUT=./out python kaggle_notebooks/train_v22/train.py
```

## Roadmap

- [ ] Publish the v17 / v18 / v21 / v22 ONNX weights with a model card (Kaggle Models / Hugging Face).
- [ ] Turn the attention-MIL weights into per-pixel heatmaps, so a radiologist can see which region drove each
      prediction.
- [ ] Re-run v23 with the real labels of the 1,300-breast TeknoLig set once they are available.
- [ ] Rebuild the pseudo-label line (v11–v12) on the clean models: it gave the best single model, but its teacher
      still used INbreast.
- [ ] Patient-grouped 5-fold CV instead of a single 10 % holdout.
- [ ] Unit tests for `preprocess.py` and `infer.py`; English version of the design document.

## Acknowledgements

- The Republic of Türkiye Ministry of Health, for releasing MammosighTR on its open-data portal.
- The authors of VinDr-Mammo, Mammo-MX, LUMINA and INbreast, for making their data available, and PhysioNet for
  hosting VinDr-Mammo.
- The authors of Mammo-CLIP, for releasing pretrained mammography encoders.
- Çiçekli AI, for organising TeknoLig 2026.
- The team behind the [CitlembiklerOSS starter notebook](https://www.kaggle.com/code/drkkahraman/citlembikleross-sponsored-by-dorukkdev),
  an early reference for the two-view setup.

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets and the Mammo-CLIP
weights it uses keep their own licences (see [Data](#data)); some of them are non-commercial.

## Disclaimer

Research and competition code. It is not a medical device and has not been validated for clinical use. Do not use
it to make decisions about anyone's health.

## Author

**Tuna Ispir**, Bahçeşehir Koleji İzmir 50. Yıl Fen ve Teknoloji Lisesi.
