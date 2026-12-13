# Public mammography datasets with BI-RADS labels (candidates for breast-level BI-RADS 1/2/4/5 training) — status Nov 2026

Scope note: researched 4 Nov 2026 with ~18 tool calls (web search/fetch + Kaggle API `datasets list/metadata`). Several publisher pages (MDPI, Nature, RSNA pubs, figshare) returned 403/redirects, so some numbers come from secondary pages or are listed as gaps. Facts marked "(prior knowledge, unverified this session)" were NOT confirmed by a source in this session and must be checked before use.

## Q1. Facts per dataset (source, license, access, size, BI-RADS level/counts, views, Kaggle practicality)

### Takeaway
Only a handful of datasets give real BI-RADS categories on FFDM with both CC+MLO: KAU-BCMD (official Kaggle copy by the first author, CC0), CDD-CESM low-energy images (TCIA, CC BY 4.0, per-image BI-RADS + pathology), EMBED open 20% (AWS S3, custom research license, exam-level BI-RADS + pathology, very large), the new Romanian RDBMC (Kaggle, CC BY 4.0, per-breast BI-RADS 1-6 + histopathology, dense breasts only), BMCD (Zenodo, CC BY, small), DMID (figshare, research/education only), VinDr-Mammo (PhysioNet DUA; skipped by team). CMMD, NL-Breast-Screening, CBIS-DDSM normals, CSAW, OMI-DB, BCS-DBT do not provide usable BI-RADS 1/2/4/5 labels.

### Cited Findings

Dense table (detail bullets below):

| Dataset | Official source | License | Access | Size | BI-RADS level / categories | CC+MLO | Kaggle practicality |
|---|---|---|---|---|---|---|---|
| **KAU-BCMD** (Saudi, King Abdulaziz Univ.) | Kaggle `asmaasaad/king-abdulaziz-university-mammogram-dataset` (uploader = first author Asmaa S. Alsolami); IEEE DataPort | CC0-1.0 (Kaggle metadata) | open | 1416 cases / 5662 images (v1); DataPort: 1521 cases / 6109 images | BI-RADS 1–5 per case/breast folder (paper); DataPort says only 1,3,4,5 used | yes, both breasts | **Direct Kaggle input, official** (606 MB) |
| **CDD-CESM** (Egypt, NCI Cairo) | TCIA, DOI 10.7937/29kw-ae92 | CC BY 4.0 | open; images via IBM Aspera, CSV/XLSX direct HTTP | 326 patients / 2006 images (1003 low-energy + 1003 subtracted) | per-image overall BI-RADS 1–6 + pathology; normal 757 / benign 587 / malignant 662 | yes | Aspera → not wget-able; download locally and upload as own private Kaggle dataset (CC BY allows). Kaggle copies (`hanaraafatt/cdd-cesm`, `krinalkasodiya/...`) are unofficial |
| **EMBED Open** (Emory, US) | AWS Open Data `s3://embed-dataset-open` (us-west-2) | custom ("research use") | S3 list/download without AWS account (`--no-sign-request`); full set only with IRB case-by-case | open = 20% of 2D+C-view; full set 364k exams / 110k patients | exam-level BI-RADS repeated per finding row; lesions linked to pathology outcomes | yes (4-view screening) | wget/aws-cli from kernel with internet is technically possible; **license text must be read first** |
| **RDBMC** Romanian Dense Breast Mammography Collection (2026) | Kaggle `bajcsiadel96/romanian-dense-breast-mammography-collection` (updated 29 Oct 2026) | CC BY 4.0 (Kaggle metadata) | open | 244 patients / 250 exams / 448 breasts / 2235 images (2D + DBT) | **per-breast BI-RADS 1–6**, healthy 29.0% / benign 44.4% / malignant 26.6%, histopathology | yes | Direct Kaggle input, 32 GB (DICOM+PNG); uploader identity as author not verified |
| **BMCD** (Cyprus, Loizidou et al.) | Zenodo DOI 10.5281/zenodo.5036062 (v3 Feb 2025) | Creative Commons Attribution | open | 100 patients × 2 rounds (prior+recent) × CC+MLO | BI-RADS 1, 2 and 4–5 categories; biopsy for 32 suspicious cases | yes | wget from Zenodo inside kernel; Kaggle copies (`dawidstachowiak/...`, `priyamsaha17/...`, `hanaraafatt/...`) unofficial |
| **DMID** (India, DA-IICT) | figshare 24522883 (v2 Nov 2023) | "research and education use only" (exact license name not retrieved, figshare 403) | open download | 510 images, 300 abnormal | BI-RADS per image in text reports + density, benign/malignant | partially (image-level set) | wget from figshare; Kaggle `orvile/dmid-*` = unofficial re-upload |
| **VinDr-Mammo** (Vietnam) | PhysioNet | PhysioNet Restricted Health Data License 1.5.0 | registered user + sign DUA | 5000 exams / ~20k DICOM | breast-level BI-RADS 1–5 + density | yes | team decision: skipped |
| **CBIS-DDSM** (US, film) | TCIA | CC BY 3.0 (+ TCIA policy) | NBIA/TCIA Data Retriever or IDC; CSVs direct | 1566 participants, 10,239 images, 1645 abnormality cases; 163.5 GB | per-lesion BI-RADS assessment 0–5 + pathology (benign / benign w/o callback / malignant) | yes (abnormality on CC+MLO) | IDC (GCS) download possible; Kaggle `awsaf49/cbis-ddsm...` (86k downloads) is an unofficial re-upload |
| **CMMD** (China) | TCIA | CC BY 4.0 | TCIA Data Retriever / IDC | 1775 patients, 22.9 GB DICOM | **no BI-RADS**; biopsy benign/malignant, molecular subtype for 749 | yes | not useful for BI-RADS 1/2 |
| **NL-Breast-Screening** (Canada) | FRDR DOI 10.20383/103.01093 | CC BY 4.0 on FRDR record; paper says "research purposes" | Globus transfer, ~350 GB | 5997 exams / 26,988 DICOM; normal 4332, false-positive 1516, cancer 149 | **no BI-RADS** (no density, no findings annotation) | yes | not useful (labels only normal/FP/cancer) |
| **RSNA-SMBC** (Emory + BreastScreen Victoria) | Kaggle competition 2023 / RSNA MIRA | RSNA MIRA Dataset Research Use Agreement | competition data | 4-view exams | BI-RADS assessment column, breast-level cancer | yes | see Inferences: BIRADS column only 0/1/2 (unverified) and Emory overlaps EMBED |
| **Mammo-Bench** (IIIT-Hyderabad) | medRxiv 2025.01.31.25321510 | — | — | 19,731 images / 6500 patients (medRxiv) vs 74,436 / 26,500 (later preprint) | harmonized from DDSM, INbreast, KAU-BCMD, CMMD, CDD-CESM, DMID, RSNA | — | a re-packaging of other sets → use originals instead; Kaggle `dhruvkarani22/mammobench-v2` uploader unknown |
| **RBIS-DDSM** | IEEE DataPort DOI 10.21227/nqp1-sp19 | CC BY 4.0 on page vs CC-BY-SA 3.0 in abstract (conflict) | DataPort account | 849 CBIS-DDSM images, ellipse annotations | BI-RADS inherited from CBIS-DDSM | — | redundant with CBIS-DDSM |

Detail bullets:
- KAU-BCMD: collected Apr 2019–Mar 2020 at Sheikh Mohammed Hussein Al-Amoudi Center, Jeddah; 1416 cases, CC+MLO both breasts, 5662 images, "classified into 1 to 5 categories in accordance with BI-RADS"; Kaggle owner `asmaasaad`, license CC0-1.0; description names authors Asmaa S. Alsolami, Wafaa Shalash et al. and links paper — [Kaggle API metadata of asmaasaad/king-abdulaziz-university-mammogram-dataset](https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset); paper "Dataset License: CC0" — [MDPI Data 6(11):111 via search snippet](https://www.mdpi.com/2306-5729/6/11/111)
- KAU-BCMD DataPort version: 1521 cases / 6109 images, "only four BI-RADS categories (1, 3, 4, and 5)", unbalanced — [IEEE DataPort](https://ieee-dataport.org/documents/king-abdulaziz-university-breast-cancer-mammogram-dataset). Conflicts with Kaggle/paper "1 to 5".
- KAU-BCMD unofficial copy: `orvile/kau-bcmd-mamography-dataset` (5.46 GB, 2024) — [Kaggle search via API](https://www.kaggle.com/datasets/orvile/kau-bcmd-mamography-dataset)
- CDD-CESM: CC BY 4.0, 326 subjects, 2006 images, JPEG converted from DICOM "100% quality", average 2355×1315, overall BI-RADS per image in annotations XLSX, images via Aspera Faspex (~1.49 GB), reports/annotations via HTTP — [TCIA CDD-CESM](https://www.cancerimagingarchive.net/collection/cdd-cesm/)
- CDD-CESM counts: normal 757, benign 587, malignant 662; GE Senographe DS + Hologic Selenia Dimensions; labels per image (CSV row per image with side, view, BI-RADS, pathology); ~30% manually cropped; low-energy images "appear like the standard DM images and are non-inferior" (cited prior studies) — [Khaled et al., Sci Data 2022, PMC8967853](https://pmc.ncbi.nlm.nih.gov/articles/PMC8967853); BI-RADS per category only in Fig. 5 histogram (not tabulated).
- EMBED: 20% freely available on AWS Open Data, full set case-by-case after IRB; license "custom", research use; bucket `arn:aws:s3:::embed-dataset-open`, `aws s3 ls --no-sign-request`; 364k exams / 110k patients / 4 hospitals; exam-level BI-RADS repeated per finding row; 60k (registry) vs 40k (RSNA Atlas) annotated lesions linked to pathology — [AWS registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/), [EMBED GitHub](https://github.com/Emory-HITI/EMBED_Open_Data), [RSNA Atlas card](https://atlas.rsna.org/cards/1f51de9a-498c-4e36-bc3d-687dc910aebb), [arXiv 2202.04073](https://arxiv.org/abs/2202.04073)
- RDBMC: 244 patients, 250 exams, 448 breasts, 2235 images, CC+MLO, DICOM + PNG/NPZ, density C/D only, metadata.csv per breast with "BI-RADS score assigned to the breast [1-6]", mass/calcification descriptors, Romanian+English reports, biopsy flag, histopathological diagnosis per lesion, receptor status for malignant; healthy 29.0% / benign 44.4% / malignant 26.6%; license CC BY 4.0 — [Kaggle API metadata bajcsiadel96/romanian-dense-breast-mammography-collection](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)
- BMCD: 100 pairs of sequential mammograms, prior+recent CC and MLO; normal (BI-RADS 1), benign (BI-RADS 2), suspicious (BI-RADS 4–5); every microcalcification annotated by two radiologists; biopsy for 32 suspicious cases; Creative Commons Attribution; v3 13 Feb 2025 — [Zenodo 5036062](https://zenodo.org/records/5036062), [Zenodo v3 14859694](https://zenodo.org/records/14859694)
- DMID: 510 images (300 abnormal), per-image report with density + BI-RADS + findings; DCM+TIFF, masks, metadata CSV; "research and education use only" — [figshare 24522883](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883), [MammoWise arXiv 2602.22462](https://arxiv.org/pdf/2602.22462). Kaggle copies by `orvile` (PNG 341 MB, full 6.8 GB) — Kaggle API search.
- VinDr-Mammo: PhysioNet Restricted Health Data License 1.5.0; only registered users who sign the DUA; 5000 four-view exams; BI-RADS 1–5 at breast level; DICOM — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)
- CBIS-DDSM: CC BY 3.0; 1566 participants, 10,239 images, 163.51 GB; 691+602 train, 201+151 test abnormality cases; pathology; download via TCIA/NBIA Data Retriever or IDC — [TCIA CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/); BI-RADS assessment 0–5 per abnormality — [DatasetNinja](https://datasetninja.com/cbis-ddsm)
- CMMD: CC BY 4.0, biopsy-confirmed benign/malignant, no BI-RADS mentioned, molecular subtype for 749 of 1775 patients, DICOM 22.86 GB, TCIA Data Retriever — [TCIA CMMD](https://www.cancerimagingarchive.net/collection/cmmd/)
- NL-Breast-Screening: no BI-RADS, no density; 5997 exams (5935 unique), 26,988 images; normal 4332 / false-positive 1516 / cancer 149; GE Senographe Essential; 16-bit DICOM ~350 GB — [arXiv 2411.02710](https://arxiv.org/html/2411.02710v1); FRDR record CC BY 4.0, Globus — [FRDR](https://www.frdr-dfdr.ca/repo/dataset/cb5ddb98-ccdf-455c-886c-c9750a8c34c2)
- RSNA-SMBC: license "RSNA MIRA Dataset Research Use Agreement"; Emory + BreastScreen Victoria; BI-RADS, density, benign proof; cancer label at breast level — [RSNA Atlas](https://atlas.rsna.org/cards/fc837a9f-4164-4b5f-9b1c-7407ef5da980), [RSNA challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/screening-mammography-breast-cancer-detection-ai-challenge)
- Mammo-Bench: collates DDSM, INbreast, KAU-BCMD, CMMD, CDD-CESM, DMID, RSNA; size conflict 19,731/6500 vs 74,436/26,500 — [medRxiv](https://www.medrxiv.org/content/10.1101/2025.01.31.25321510.full.pdf), [EasyChair](https://easychair.org/publications/preprint/DfFr)
- RBIS-DDSM: 849 CBIS-DDSM images, ellipse annotations, license conflict CC BY 4.0 vs CC-BY-SA 3.0 — [IEEE DataPort](https://ieee-dataport.org/comment/2712)
- **INbreast copy currently used by the team** (`orvile/inbreast-dataset-bi-rads-classification`): owner `orvile`, license field "DbCL-1.0", counts BI-RADS 1:67, 2:220, 3:23, 4:44, 5:57 (4a/b/c merged, 6→5) — [Kaggle API metadata](https://www.kaggle.com/datasets/orvile/inbreast-dataset-bi-rads-classification). `orvile` also re-uploads KAU-BCMD, DMID, CBIS-DDSM (Kaggle search) → a re-uploader, not the INbreast owners (Univ. Porto/INESC).

### Inferences
- KAU-BCMD is the cleanest legal addition: official owner upload, CC0, Kaggle-native, both views both breasts. Its BI-RADS label is assigned per case folder; verify whether BI-RADS applies to the breast with the finding or the whole case (same issue as MSR quad_R/quad_L).
- The 245 INbreast images on `orvile` are very likely an unofficial re-upload → conflicts with team rule 2. Recommend checking/replacing (official INbreast access was historically via request to the authors; not verified this session).
- RDBMC is the only new (2026) set with explicit per-breast BI-RADS + histopathology; small but high quality for 2-vs-4 and 4-vs-5, dense breasts only (domain shift). It uses DBT + 2D; take only 2D "MAM" files.
- CDD-CESM low-energy images ≈ standard FFDM, and per-image BI-RADS with ~587 benign / 662 malignant gives 2/4/5 signal; exclude subtracted images. JPEG + manual crops differ from our preprocessing.
- EMBED open is by far the largest BI-RADS-labelled FFDM source (BI-RADS 1/2 screening in quantity, diagnostic 4/5 with pathology), but its "custom" license and C-view/synthetic images must be filtered; Emory images also appear in RSNA-SMBC (same institution).
- RSNA-SMBC: (prior knowledge, unverified this session) the Kaggle `train.csv` `BIRADS` column holds only 0/1/2 and only for one site, and competition data rules restrict use to that competition → low value and legally risky; do not use.
- Turkish public BI-RADS data beyond MammosighTR: none found. Iranian/Chinese/Brazilian BI-RADS FFDM datasets: none found with an open license in this session (CMMD has no BI-RADS).

### Gaps
- KAU-BCMD per-category counts (paper table not retrievable, MDPI 403); 1–5 vs 1,3,4,5 discrepancy.
- EMBED exact license wording (redistribution? competition use?) and BI-RADS counts — must be computed from the clinical CSV.
- CDD-CESM per-BI-RADS-category counts (only in figure).
- DMID exact license name.
- RDBMC: whether `bajcsiadel96` is an author/official host and whether a paper exists; BI-RADS per-category counts.
- Not researched for lack of budget (prior knowledge only, unverified): CSAW-CC/CSAW-S (no BI-RADS, access by request), OMI-DB (application, restricted), BCS-DBT (DBT, no BI-RADS), MIAS (film, no BI-RADS), original DDSM (film, BI-RADS per lesion; overlaps CBIS-DDSM), ADMANI (not public), BrEaST (ultrasound, irrelevant), MEXBreast (Mendeley, microcalcifications; found but not checked; overlap risk with Mammo-MX should be checked).

## Q2. Which give BI-RADS 2 in quantity; which give BI-RADS 4/5 with pathology?

### Takeaway
BI-RADS 2 in quantity: EMBED (screening exams), KAU-BCMD (if 2 present), RDBMC (44% benign breasts), CDD-CESM (587 benign images), BMCD (small). 4/5 with pathology: CDD-CESM, RDBMC, EMBED, CBIS-DDSM (film), BMCD (32 biopsies), DMID.

### Cited Findings
- CDD-CESM: benign 587 / malignant 662 images with pathology results — [PMC8967853](https://pmc.ncbi.nlm.nih.gov/articles/PMC8967853)
- RDBMC: benign 44.4%, malignant 26.6% of breasts; histopathological diagnosis per lesion — [Kaggle metadata](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)
- EMBED: lesions linked to ground-truth pathologic outcomes — [AWS registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/)
- BMCD: BI-RADS 1, 2, 4–5; biopsy for 32 suspicious — [Zenodo](https://zenodo.org/records/5036062)
- CBIS-DDSM: pathology labels benign / benign without callback / malignant — [DatasetNinja](https://datasetninja.com/cbis-ddsm)
- KAU-BCMD DataPort release lists only categories 1,3,4,5 (i.e., possibly no BI-RADS 2) — [IEEE DataPort](https://ieee-dataport.org/documents/king-abdulaziz-university-breast-cancer-mammogram-dataset)

### Inferences
- For 2-vs-1 confusion, EMBED is the only large source; other sources add hundreds, not thousands, of BI-RADS 2 breasts.
- For 4-vs-5, sets with BI-RADS assigned by radiologist (CDD-CESM, RDBMC, EMBED) are better than pathology-only sets; pathology helps as an auxiliary label but BI-RADS 4 includes many benign biopsies.

### Gaps
- No exact BI-RADS 2 counts for KAU-BCMD, EMBED, CDD-CESM.

## Q3. Legality for Kaggle competition training; unofficial Kaggle copies

### Takeaway
Clearly permissive and official: KAU-BCMD (CC0, author upload), CDD-CESM (CC BY 4.0, TCIA), CBIS-DDSM (CC BY 3.0), CMMD (CC BY 4.0), BMCD (CC BY), RDBMC (CC BY 4.0 if uploader is author). Restricted/needs reading: EMBED (custom), VinDr (PhysioNet DUA, no redistribution), RSNA (MIRA DUA/competition rules), DMID (research/education only). Unofficial Kaggle re-uploads to avoid: `orvile/*` (INbreast, KAU-BCMD, DMID, CBIS-DDSM), `awsaf49/cbis-ddsm...`, `hanaraafatt/*`, `krinalkasodiya/*`, `dawidstachowiak/breast-microcalcifications-dataset`, `priyamsaha17/*`, `cheddad/miniddsm2`, `skooch/ddsm-mammography`, `dhruvkarani22/mammobench-v2`.

### Cited Findings
- Licenses as listed above: [TCIA CDD-CESM](https://www.cancerimagingarchive.net/collection/cdd-cesm/), [TCIA CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [TCIA CMMD](https://www.cancerimagingarchive.net/collection/cmmd/), [Zenodo BMCD](https://zenodo.org/records/5036062), [PhysioNet VinDr](https://physionet.org/content/vindr-mammo/1.0.0/), [AWS EMBED](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/), [RSNA Atlas](https://atlas.rsna.org/cards/fc837a9f-4164-4b5f-9b1c-7407ef5da980)
- Kaggle uploader identities from Kaggle API `datasets list -s` (4 Nov 2026) and metadata for asmaasaad (author), orvile (re-uploader, license DbCL-1.0 for INbreast).

### Inferences
- CC BY / CC0 data downloaded from the official host and uploaded by us as a private Kaggle dataset is a legal path (attribution kept) when the host is not wget-able (CDD-CESM Aspera).
- DMID "research and education only" is probably compatible with a non-commercial student competition but is not an open license — treat as borderline.

### Gaps
- Exact wording of the EMBED license and DMID license; competition rules of the Çiçekli TeknoLig on external data (not checked).

## Q4. Ranking of top additions by expected value (weak points: 2 vs 1, 4 vs 5)

### Takeaway
1) EMBED Open (if license OK) — huge BI-RADS 1/2 and 4/5 with pathology; 2) KAU-BCMD — official CC0 Kaggle, 1416 cases, both views, zero setup; 3) CDD-CESM low-energy — CC BY 4.0, per-image BI-RADS, ~1250 benign/malignant images; 4) RDBMC — CC BY 4.0, per-breast BI-RADS + histopathology, 448 breasts (dense only); 5) BMCD — small calcification set, quick wget. Also: replace the `orvile` INbreast copy with an official source.

### Cited Findings
- See Q1 sources for sizes and licenses: [AWS EMBED](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/), [Kaggle KAU-BCMD](https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset), [TCIA CDD-CESM](https://www.cancerimagingarchive.net/collection/cdd-cesm/), [Kaggle RDBMC](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection), [Zenodo BMCD](https://zenodo.org/records/5036062)

### Inferences
- Run leak_check (cosine thumbnail) against competition test for every addition anyway; none of these are expected to come from MammosighTR, but Mammo-Bench/MammoNet-style aggregates could contain anything.
- Domain: KAU-BCMD/CDD-CESM are JPEG/PNG-converted, possibly cropped; apply our `src/preprocess.py` and consider a source-ID embedding or source-balanced sampling.
- Expected gain is moderate: our MSR base is ~13k breasts; KAU-BCMD + CDD-CESM + RDBMC + BMCD add roughly 3–4k breasts; only EMBED changes the scale.

### Gaps
- No experiment evidence; EMBED license must be confirmed before ranking it #1.
