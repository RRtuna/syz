<div align="center">

# SYZ · Two-View Mammography BI-RADS Classifier

**Takes the CC and MLO mammograms of one breast and predicts its BI-RADS category (1 / 2 / 4 / 5).**
**Trained on free Kaggle GPUs. Runs offline on a laptop CPU.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20CPU-005CED?logo=onnx&logoColor=white)
![Kaggle](https://img.shields.io/badge/trained%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/status-research-orange)

</div>

| | |
|---:|---|
| **0.684** | Macro F1 on the Kaggle public leaderboard (best ensemble) |
| **0** | labelled training images provided by the competition |
| **34,228** | mammograms decoded from raw DICOM (8,557 cases, Turkish Ministry of Health open data) |
| **142** | split-zip parts streamed and decoded without ever being written to disk |
| **608** | external cases thrown out by the leakage check before training |
| **CPU only** | final-round inference: offline, INT8 ONNX, a laptop with Intel UHD graphics and no GPU |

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
   had to come from public medical datasets, decoded from DICOM by this repo.
2. **The test set probably comes from the same national archive as the main training source.** Competition images
   are 2964×2364, the same size as MammosighTR DICOMs (2964 · 2364 · 2 bytes = 14.01 MB, matching the archive's
   14,014,668-byte files). Any training image that duplicates a test image has to be found and removed, or the
   model just memorises the answers.
3. **The final round runs on my own laptop.** A new, unseen dataset is handed out on site. My laptop has no GPU and
   the venue may have no internet, so inference has to be a single offline CPU command.

## Pipeline

```mermaid
flowchart LR
    A["acikveri.saglik.gov.tr<br/>MammosighTR, 142 zip parts"] -->|"HTTP stream + stream-unzip<br/>Kaggle CPU kernel"| B["8-bit PNG<br/>long side 1536"]
    Z["Mammo-MX (Zenodo)<br/>LUMINA · INbreast"] --> B
    B --> C["Shared preprocessing<br/>src/preprocess.py"]
    C --> D["Leakage check<br/>cos ≥ 0.97 → drop case"]
    D --> E["Two-view EfficientNet<br/>Kaggle GPU"]
    E --> F["Per-class multiplier search<br/>for Macro F1"]
    F --> G["ONNX opset 17<br/>INT8 dynamic quant"]
    G --> H["infer.py<br/>offline laptop CPU"]
```

## Engineering highlights

### 1. Decoding a 100+ GB DICOM archive without storing it

The Ministry of Health publishes MammosighTR as split zip parts (53 for set 1, 89 for set 2), far more than a Kaggle
kernel's disk can hold. [`msr_png.py`](kaggle_notebooks/msr_png1/msr_png.py) chains the parts over HTTP into a
single byte stream, unzips it on the fly with `stream-unzip`, and decodes each DICOM in memory (VOI LUT,
MONOCHROME1 inversion, resize to 1536 px). Only the PNG is written.

- If a connection drops, the part is re-requested and the bytes already consumed are skipped, so the zip stream
  stays consistent.
- A bounded semaphore keeps at most 24 DICOMs in flight, so the worker pool cannot run out of memory.
- Only cases labelled 1/2/4/5 are decoded. Other entries are drained and discarded.

### 2. Turning patient labels into breast labels

MammosighTR labels each patient. The competition labels each breast. The finding's side is recovered from the
quadrant columns (`quad_R`, `quad_L`):

- BI-RADS 1: both breasts get label 1.
- BI-RADS 2: the side with the finding, or both at half weight if no side is recorded.
- BI-RADS 4/5: only the breast with the finding. The other breast has no reliable label, so it is dropped rather
  than guessed.

### 3. Leakage check

Every image, external and competition, goes through the same preprocessing and is reduced to a mean-centred,
L2-normalised 32×64 thumbnail. Each external image is compared against all 1,600 competition images by cosine
similarity, as GPU matrix products in chunks of 8,192 rows. If any view of an external case reaches **cos ≥ 0.97**,
the **whole case** leaves the training set. The labels of matched images are never read. Every run writes
`leak_report.csv` and the match counts at 0.90 / 0.95 / 0.97 / 0.99 / 0.995 so the threshold can be audited.

### 4. One preprocessing function for training and inference

[`src/preprocess.py`](src/preprocess.py) is prepended verbatim to the Kaggle training script and imported by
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
to a CC within ±3 IDs that has the same laterality, BI-RADS, breast density and patient age. Images left unmatched
go through a single-view fallback (the same image in both branches).

### 6. Model and training

- **Architecture.** One `timm` EfficientNet-B2 encoder with 1-channel input. CC and MLO go through it in the same
  batch, their features are concatenated, then Linear(512) → GELU → Dropout 0.3 → 4 logits.
- **Imbalance.** `WeightedRandomSampler` with weight 1/class count × sample weight; cross-entropy with label
  smoothing 0.05.
- **Optimisation.** AdamW with OneCycle, fp16 autocast, `channels_last`.
- **Augmentation built for mammograms.** Rotation ±10° around the chest wall, scale 0.9–1.1, small shifts, gamma,
  brightness and contrast, vertical flip only (the chest wall stays on the left). No colour or elastic transforms.
- **Validation.** 10 % of MammosighTR patients held out, grouped by patient, since that source is closest to the test
  distribution.
- **Macro F1 calibration.** After training, a coordinate search over per-class probability multipliers (31
  log-spaced values, 3 sweeps) maximises holdout Macro F1. The multipliers are kept only if they gain more than
  0.005. Horizontal-flip TTA at prediction time.

### 7. Offline CPU inference

[`src/export_onnx.py`](src/export_onnx.py) exports to ONNX opset 17 with a dynamic batch axis and writes an INT8
dynamically quantized copy. [`infer.py`](infer.py) is the whole final-round workflow in one command:

- reads `config.json` next to the model (input size, class multipliers);
- falls back to a single view when one image is missing or corrupt, and logs a warning instead of crashing;
- shows progress and an ETA; `--fast` turns TTA off;
- writes the exact submission header `sample_id,birads`.

## Results

| Model | Kaggle public LB (Macro F1) | MammosighTR holdout (Macro F1, 1,080 balanced breasts) |
|---|---:|---:|
| 4-member ensemble ([`BIRADS_model_0684`](models/BIRADS_model_0684/README.md)) | **0.684** | 0.637 |
| Best single member | — | 0.635 |

The ensemble averages four EfficientNet models (B5 + three B2) initialised from Mammo-CLIP, a mammography-pretrained
encoder, at 768×460 per view. Details, hyperparameters and per-member scores are in the
[model card](models/BIRADS_model_0684/README.md).

**Caveats, stated up front:**

- The public leaderboard scores 20 % of the 800 test breasts, about 160 samples. Differences of a couple of points
  are within noise.
- Two of the four members were trained with VinDr-Mammo images. The project uses only official sources, so their
  provenance is being re-checked. If they did not come from the official PhysioNet DICOMs they are removed, leaving
  the two MammosighTR-only members (holdout 0.635 each).
- That ensemble removed 451 overlapping patients; the stricter check in this repo flags 608 cases. The 0.684 may
  therefore be slightly optimistic.
- Weights are not in the repository yet (see the roadmap).

## Data

| Dataset | Origin | Role | Access / license |
|---|---|---|---|
| MammosighTR (Eğitim 1 + 2) | Republic of Türkiye Ministry of Health | Main training set: 8,557 cases, 34,228 images | [acikveri.saglik.gov.tr](https://acikveri.saglik.gov.tr), official open-data portal |
| Mammo-MX | Mexico, 2025 | Extra training data (B1, B2 part VII, B4, B5) | [Zenodo 10.5281/zenodo.17740027](https://zenodo.org/records/17740027), CC BY 4.0 |
| LUMINA | Istanbul, CVPR 2026 | Extra training data (harmonised `LUMINA_PNG`) | [Kaggle](https://www.kaggle.com/datasets/phy710/lumina-mammography-dataset), CC BY-NC 4.0 |
| INbreast | Portugal, 2012 | Extra training data | [Kaggle mirror](https://www.kaggle.com/datasets/orvile/inbreast-dataset-bi-rads-classification) |
| VinDr-Mammo | Vietnam | **Not used** in this pipeline: only ~494 BI-RADS 4/5 breasts, and the Kaggle PNG mirrors are licence-unclear | — |

Rules the pipeline enforces (full list in [`baslangic.md`](baslangic.md) §0):

1. **No label leakage.** A test image's class never comes from anywhere but its pixels. Overlapping external images
   are removed from training, and their labels are never read.
2. **Official sources only.** Mirrors with unclear licences are not used.
3. **Patient-grouped splits.** All images of one patient stay on the same side of every split.
4. **Nothing redistributed.** `data/` is git-ignored. Competition data comes from the Kaggle CLI, external data from
   its official host.

## Repository layout

```
infer.py                        offline CPU inference: folder in, submission.csv out
src/preprocess.py               shared preprocessing (identical in training and inference)
src/export_onnx.py              PyTorch → ONNX opset 17 → INT8
kaggle_notebooks/
  msr_png1/, msr_png2/          MammosighTR DICOM stream → PNG (Kaggle CPU kernels)
  mammomx_png/                  Mammo-MX from Zenodo → PNG
  train/, train_v2/, train_v3/  two-view training (Kaggle GPU); v3 uses every source
models/BIRADS_model_0684/       model card of the 0.684 ensemble
baslangic.md                    full design document and rules (Turkish)
citlembikler/                   starter notebook shared by another team (reference only)
```

## Quickstart

**Inference on a CPU.** Expects `<images>/<sample_id>/CC.png` and `MLO.png`.

```bash
pip install onnxruntime opencv-python numpy
```

```bash
python infer.py --images path/to/test --out submission.csv --model models/model_int8.onnx
```

An optional `models/config.json` sets the input size and class multipliers, e.g.
`{"size": [1024, 512], "mult": [1.0, 1.0, 1.0, 1.0]}`.

**Export a checkpoint.**

```bash
python src/export_onnx.py --ckpt model.pt --backbone efficientnet_b2 --out models/
```

**Train on Kaggle.** Needs a Kaggle API token in `~/.kaggle/kaggle.json`.

```bash
kaggle kernels push -p kaggle_notebooks/train_v3
```

**Local smoke test of the training script.** Tiny backbone, 256×128 input, one epoch; point `K_INPUT` at a folder
laid out like `/kaggle/input`.

```bash
SMOKE=1 K_INPUT=./data K_CACHE=./cache K_OUT=./out python kaggle_notebooks/train_v3/train.py
```

## Roadmap

- [ ] Publish the weights with their model card (Kaggle Models / Hugging Face).
- [ ] Run the leakage check over every external source into a single `meta_all.csv` with an `exclude` flag.
- [ ] Replace the single 10 % holdout with patient-grouped 5-fold CV and out-of-fold multiplier tuning.
- [ ] Measure INT8 vs FP32 Macro F1 and per-breast CPU latency, and publish the numbers.
- [ ] Grad-CAM overlays, so a radiologist can see which region drove each prediction.
- [ ] Unit tests for `preprocess.py`; English version of the design document.

## Acknowledgements

- The Republic of Türkiye Ministry of Health, for releasing MammosighTR on its open-data portal.
- The authors of Mammo-MX, LUMINA and INbreast, for making their data public.
- Çiçekli AI, for organising TeknoLig 2026.
- The team behind the CitlembiklerOSS starter notebook, kept in `citlembikler/` as a reference.

## Disclaimer

Research and competition code. It is not a medical device and has not been validated for clinical use. Do not use
it to make decisions about anyone's health.

## Author

**Tuna Ispir**, Bahçeşehir Koleji İzmir 50. Yıl Fen ve Teknoloji Lisesi.
