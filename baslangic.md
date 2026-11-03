# baslangic.md — Çiçekli TeknoLig 2026 · 5. Etap · BI-RADS Sınıflandırma

**Tuna Ispir — Bahçeşehir Koleji İzmir 50. Yıl Fen ve Teknoloji Lisesi**
Hazırlanma: 22 Ekim 2026 (Perşembe)

> Bu dosya Claude Code için başlangıç bağlamıdır. Proje hakkında bilinen her şey burada. Kodlamaya başlamadan önce baştan sona oku. Bölüm 0'daki kurallar hiçbir koşulda çiğnenmez.

---

## 0. Değişmez kurallar (Claude Code için)

1. ~~TEKNOFEST / Sağlık Bakanlığı kaynaklı hiçbir veri kullanılmayacak.~~ **28 Ekim 2026: Ekip kararı değişti.** Sağlık Bakanlığı verileri (MammosighTR, acikveri.saglik.gov.tr) eğitimde kullanılabilir. Resmi kaynak (acikveri.saglik.gov.tr) tercih edilir (kural 2). Yarışma verisiyle örtüşme riski yüksek olduğu için kural 3 (sızıntı kontrolü, örtüşen harici görüntüyü eğitimden çıkarma) bu kaynakta **zorunlu**. MammosighTR etiketleri yalnızca 0 / 1–2 / 4–5 grupları halinde. 1 ile 2'yi ve 4 ile 5'i ayırmaz.
2. **Yalnızca güvenilir kaynaklar kullanılacak.** Resmi depo ya da veri setinin yazarlarının yayımladığı sürüm kabul edilir. Lisansı şüpheli kopyalar kullanılmaz (ör. VinDr-Mammo'nun Kaggle PNG kopyası). Liste Bölüm 3'te.
3. **Etiket sızıntısı yasak.** Yarışma görüntülerinin gerçek sınıfı, görüntü dışındaki bir kaynaktan (harici veri setindeki eşleşen görüntünün etiketi, dosya adı, metadata vb.) asla alınmaz. Harici bir görüntü yarışma görüntüsüyle örtüşürse, o harici görüntü **eğitimden çıkarılır**. Etiketi hiçbir şekilde kullanılmaz.
4. **Doğrulama yalnızca yarışma verisiyle yapılır.** Harici veri sadece eğitim ve ön-eğitim içindir.
5. **Aynı memenin CC ve MLO görüntüleri, hatta aynı hastanın bütün görüntüleri, her zaman aynı fold'da kalır** (GroupKFold).
6. Tarihler aşağıdaki takvime göre yazılır. Tahmini ya da yaklaşık tarih kullanılmaz.

---

## 1. Yarışma özeti

- **Ad:** Çiçekli TeknoLig 2026 – 5. Etap: Sağlıkta Yapay Zekâ Yarışması (düzenleyen: Çiçekli AI)
- **Kurallar:** https://www.cicekliakademi.com/index.php/teknolig-2026/etaplar/5-etap-saglikta-yapay-zeka-yarismasi
- **Kaggle:** https://www.kaggle.com/competitions/cicekli-yapay-zeka-ligi-bolum-1-birads-siniflandirma (slug: `cicekli-yapay-zeka-ligi-bolum-1-birads-siniflandirma`)
- **Görev:** Her örnek, yani her meme için CC ve MLO mamografisi verilir. Bu iki görüntüden **tek bir BI-RADS sınıfı** tahmin edilir.
- **Sınıflar:** `1, 2, 4, 5`. BI-RADS 0, 3 ve 6 yarışmada **yok**.
- **Metrik:** Macro F1 = (F1₁ + F1₂ + F1₄ + F1₅) / 4. Eşitlik durumunda Quadratic Weighted Kappa (QWK) kullanılır.
- **Gönderim:** CSV, iki sütun: `id` ve sınıf sütunu. Sınıf değerleri yalnızca 1/2/4/5 olabilir. **Sütun adlarını Kaggle'daki sample submission dosyasından birebir kopyala.** Kurallar sayfasında "SINIF" yazıyor, Kaggle'daki gerçek başlık farklı olabilir.
- **Public leaderboard:** Her gönderimde test havuzunun rastgele %20'si ile hesaplanır. Günlük gönderim limiti 10, takım başına en fazla 10 kişi.
- **Kaggle verisi:** 1603 dosya. Bunlar 1600 `.png` (toplam yaklaşık 3,95 GB, kabaca 800 meme × 2 görünüm), 2 `.csv` (yaklaşık 11 KB) ve 1 `.md`. CSV'lerde 4 sütun var (2 tamsayı, 2 metin). **İlk iş: CSV'leri ve `.md`'yi oku, şemayı bu dosyanın Bölüm 6'sına not et.**
- **İzin verilenler:** Harici açık veri, pretrained modeller, ensemble, augmentation, TTA, her türlü yazılım ve donanım, Kaggle/Colab/bulut ortamı, test görüntülerine elle bakmak.
- **Yasaklar:** Sızdırılmış etiket, test sınıflarını görüntü dışı bilgiden almak, platforma veya başka takımların ortamına müdahale.

### Takvim (tarihler kesin)

| Tarih | Olay |
|---|---|
| 20 Ekim 2026 | Yarışma başladı |
| **27 Ekim 2026, 22:00 (TR)** | Teknik soru-cevap toplantısı (online) |
| **30 Ekim 2026, 21:00 UTC = 31 Ekim 2026, 00:00 TR** | Kaggle son gönderim |
| **31 Ekim 2026** | Final: okulda, yüz yüze. Daha önce paylaşılmamış yeni bir veri seti canlı olarak verilecek. **Herkes kendi bilgisayarını getiriyor.** |

**Final için kritik kısıt:** Tuna'nın laptopunda ayrı bir GPU yok (yalnızca Intel UHD Graphics). Eğitim Kaggle'ın ücretsiz GPU'sunda (P100/T4, 12 saatlik oturumlar) yapılacak. Final günü inference **CPU'da ve muhtemelen internetsiz** çalışmalı. Ortam, bağımlılıklar ve model dosyaları önceden laptopa kurulmuş olmalı (Bölüm 9).

---

## 2. Hesap ve ortam

- Kaggle kullanıcı adı: `tunaispir`. Kaggle API için `~/.kaggle/kaggle.json` gerekir. Yoksa Tuna'dan iste, token'ı kesinlikle koda gömme.
- Önerilen akış: Ağır işler (DICOM→PNG dönüştürme, eğitim) Kaggle notebook'larında yapılır. Laptopta yalnızca kod yazılır, küçük denemeler ve CPU inference yapılır.
- İşlenmiş harici veriler Kaggle'a **private dataset** olarak yüklenip notebook'lara eklenir (`kaggle datasets create`).
- Python ≥3.10. Önerilen kütüphaneler: `torch`, `timm`, `albumentations`, `opencv-python`, `pydicom`, `pylibjpeg`, `pylibjpeg-libjpeg`, `pandas`, `scikit-learn`, `imagehash`, `faiss-cpu`, `onnx`, `onnxruntime`, `tqdm`.

---

## 3. Kullanılacak harici veriler (güvenilir, TEKNOFEST dışı)

### 3.1 Ana veri: 4 sınıflı eğitim için

| Öncelik | Veri seti | Resmi kaynak | Modalite | İçerik | 1/2/4/5 eşlemesi | Erişim / lisans |
|---|---|---|---|---|---|---|
| **1** | **VinDr-Mammo** (Vietnam, Sci Data 2023) | https://physionet.org/content/vindr-mammo/1.0.0/ · kod: https://github.com/vinbigdata-medical/vindr-mammo | FFDM (Siemens, IMS, Planmed), DICOM | 5.000 muayene, 20.000 görüntü, her muayenede 4 görünüm (L/R × CC/MLO) | Meme düzeyinde: 1 = 6.703, 2 = 2.338, **3 = 465 → at**, 4 = 381, 5 = 113 | PhysioNet hesabı + DUA imzası (PhysioNet sayfasında "restricted access" yazıyor). Onay süresi doğrulanmadı. Toplam boyut yaklaşık 338 GB. |
| **2** | **LUMINA** (CVPR 2026, İstanbul – Prof. Dr. Cemil Taşçıoğlu Şehir Hastanesi) | Kaggle `phy710/lumina-mammography-dataset` · OSF osf.io/b63jc · kod: https://github.com/NUBagciLab/LUMINA · makale arXiv 2603.14644 | Çok üreticili FFDM (IMS, Metaltronica, Fujifilm, Siemens, Carestream, GE) | 468 hasta, 1.824 görüntü; 1.282 görüntüde tam BI-RADS/yoğunluk etiketi var | Meme düzeyinde: 0 = 173 (at), 1 = 126, 2 = 162, 3 = 12 (at), 4 = 57, 5 = 91, 6 = 20 (at). Kullanılabilir: **436 meme** | Kaggle'da anında eklenebilir. **Yalnızca `LUMINA_PNG` klasörünü kullan** (harmonize edilmiş, 16-bit PNG). Etiketler `Benign_Cases.xlsx` ve `Malign_Cases.xlsx` dosyalarında. Lisans CC BY-NC 4.0. |
| **3** | **Mammo-MX** (Meksika, 2025) | Zenodo https://zenodo.org/records/17740027 (DOI 10.5281/zenodo.17740027) | FFDM (Hologic Selenia Dimensions), DICOM | 3.368 hasta, 13.659 görüntü, CC + MLO | Etiket dosya adında: hasta ID + R/L + CC/MLO + B0–B6 + D1–D4. **B1, B2, B4, B5'i kullan.** | Açık, CC BY 4.0. Toplam 74,6 GB. Yaklaşık klasör boyutları: B1 5,8 GB · B2 ≈54,9 GB (7 parça) · B4 6,7 GB · B5 3,7 GB. B1, B4 ve B5'i tamamen indir. **B2'den yalnızca 1–2 parça** al. |
| **4** | **INbreast** (Portekiz, 2012) | Orijinal depo kapalı. Yaygın kullanılan kopya: Kaggle `orvile/inbreast-dataset-bi-rads-classification` (722 MB). DICOM+XML kopyası: Kaggle `ramanathansp20/inbreast-dataset` | FFDM (Siemens), 14-bit | 115 olgu, 410 görüntü | Görüntü düzeyinde: 1 = 67, 2 = 220, 3 = 23 (at), 4 = 44 (4a/4b/4c birleşik), 5 = 57 (**BI-RADS 6 de 5'e çevrilmiş**; mümkünse 6'ları ayırıp at) | Küçük ama temiz. Ek eğitim verisi olarak kullan. |
| 5 (isteğe bağlı) | **KAU-BCMD** (Suudi Arabistan, MDPI Data 2021) | Yazarların bağlantısı: Kaggle `asmaasaad/king-abdulaziz-university-mammogram-dataset` · IEEE DataPort DOI 10.21227/a4cs-ax02 · PNG kopyası: `orvile/kau-bcmd-mamography-dataset` (7,16 GB) | Dijital, JPG/PNG | 1.416 olgu (v1) | **Herkese açık sürümde BI-RADS 2 yok.** Sadece 1, 4, 5 için kullan. Orvile kopyasındaki dosya sayıları: birads1 = 1.865, birads4 = 102, birads5 = 24. birads3 klasörü varsa at. | Sınıf dengesini bozmasın diye düşük ağırlıkla kullan, ya da hiç kullanma. |

### 3.2 Yalnızca ön-eğitim veya yardımcı başlık için (zaman kalırsa)

| Veri seti | Resmi kaynak | Kullanım |
|---|---|---|
| RSNA Screening Mammography (Kaggle 2022–23) | https://www.kaggle.com/competitions/rsna-breast-cancer-detection · hazır PNG kopyası: `radek1/rsna-mammography-images-as-pngs` | BI-RADS 4/5 bilgisi yok. Yalnızca büyük ölçekli FFDM ön-eğitimi ve "kanser var/yok" yardımcı başlığı için. |
| CMMD (Çin) | TCIA https://www.cancerimagingarchive.net/collection/cmmd/ | Sadece benign/malign bilgisi var, BI-RADS yok. İkili ön-eğitim için. |
| CBIS-DDSM (ABD) | TCIA | Dijitalize film; alan farkı büyük. Düşük öncelik. |

### 3.3 Kullanılmayacaklar ve nedenleri

| Kaynak | Neden |
|---|---|
| MammosighTR / TEKNOFEST 2023–2024 / Sağlık Bakanlığı portalı ve bütün kopyaları | Ekip kararı. Ayrıca yarışma verisiyle örtüşme riski var. Etiketleri de zaten yalnızca 0 / 1–2 / 4–5 grupları. |
| `shantanughosh/vindr-mammogram-dataset-dicom-to-png` | VinDr'nin DUA'sı yeniden dağıtıma izin vermiyor, bu kopyanın lisansı şüpheli. PNG'leri resmi DICOM'lardan kendimiz üreteceğiz. |
| `ayazmehmood550/lumina-mammography-png` | İçeriği doğrulanmadı. Bunun yerine `phy710` kullanılacak. |
| TR-BI-RADS, MAMNET-TR | Herkese açık bir indirme bağlantısı bulunamadı. |
| OPTIMAM, EMBED | Başvuru ve onay süreci 30 Ekim'e yetişmez. |
| MIAS, DMID, CDD-CESM, BCDR, Mammo-Bench | BI-RADS etiketi yok ya da çok az, modalite farklı, ya da bileşenleri zaten listede. |

### 3.4 Başka yapay zekâ raporlarındaki hatalar (dikkat)

Ekibin elindeki iki dış raporda şu hatalar var. Bunlara güvenme:
- "VinDr için CITI eğitimi gerekiyor": PhysioNet sayfası yalnızca kayıt ve DUA istiyor. Hesapta kontrol et.
- "KAU-BCMD'de BI-RADS 2 var": Herkese açık sürümde yok.
- "LUMINA doğrulanamadı": LUMINA doğrulandı (CVPR 2026, arXiv 2603.14644, resmi GitHub var).
- "VinDr'de Hologic cihaz var": Makaleye göre cihazlar Siemens, IMS ve Planmed.

---

## 4. Her veri setini ortak formata çevirme

Hedef, bütün veriyi **tek bir meta tabloya** toplamak: `data/meta_all.csv`

| sütun | açıklama |
|---|---|
| `source` | `comp`, `vindr`, `lumina`, `mammomx`, `inbreast`, `kau` |
| `patient_id` | Kaynağa özgü ön ek ile benzersiz yap (ör. `vindr_<study_id>`) |
| `breast_id` | `patient_id + "_" + laterality` |
| `laterality` | `L` / `R` |
| `view` | `CC` / `MLO` |
| `path` | İşlenmiş PNG'nin yolu |
| `birads` | 1/2/4/5 (yarışma testinde boş) |
| `split` | `train` / `test` / `ext` |

**Kaynak bazında notlar:**
- **VinDr:** `breast-level_annotations.csv` içindeki `study_id`, `image_id`, `laterality`, `view_position`, `breast_birads` (metin, ör. "BI-RADS 4") sütunlarını kullan. 3 olanları at.
  - **İndirme stratejisi:** 338 GB'ın tamamını indirme. Bütün BI-RADS 4/5 memelerini ve 1/2'den dengeli bir alt örnek seç (ör. 1.500 + 1.500 meme). Bunları Kaggle notebook'unda PhysioNet kimlik bilgileriyle (`wget --user`) parça parça indir. Her parçayı hemen ~1024 px PNG'ye çevir ve DICOM'u sil. Sonucu private dataset olarak kaydet.
- **LUMINA:** xlsx dosyalarının şemasını önce incele. Görüntüleri hasta + lateralite + görünüm üzerinden eşle. BI-RADS 0, 3 ve 6'yı, ayrıca etiketi olmayanları at.
- **Mammo-MX:** Dosya adını regex ile ayrıştır (hasta, R/L, CC/MLO, B#, D#). Zip parçalarını Kaggle notebook'unda indir, dönüştür, sil.
- **INbreast:** CC ve MLO eşleştirmesini dosya adı ya da CSV üzerinden yap. Eşleşemeyen tek görüntüler için iki görünümün ikisine de aynı görüntüyü vermek yerine, tek görüntü yolunu (single-view fallback) kullan.

---

## 5. Sızıntı kontrolü (eğitimden önce zorunlu)

**En riskli kaynak LUMINA'dır.** Türk hastanesi kaynaklı ve herkese açık, bu yüzden yarışma verisiyle kısmi örtüşme mümkün. Yarışma train + test görüntülerini bütün harici setlerle karşılaştır. Örtüşen **harici** görüntüleri `meta_all.csv`'de `exclude=1` olarak işaretle.

```python
# tools/leak_check.py
# pip install imagehash timm faiss-cpu pillow pandas tqdm torch torchvision
import glob, os, numpy as np, pandas as pd, torch, torch.nn.functional as F, timm, imagehash, faiss
from PIL import Image, ImageOps
from torchvision import transforms
from tqdm import tqdm

def load_gray(p, size=256):
    im = Image.open(p)
    im = im.convert("I") if im.mode.startswith("I") else im.convert("L")
    arr = np.asarray(im).astype(np.float32)
    lo, hi = np.percentile(arr, (1, 99)); arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1)
    if arr.mean() > 0.5: arr = 1 - arr                 # MONOCHROME1 / ters görüntü düzeltmesi
    im = Image.fromarray((arr * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return im

def hashes(p):
    im = load_gray(p)
    return [imagehash.phash(im, 16), imagehash.phash(ImageOps.mirror(im), 16)]  # ayna çevrilmiş halini de kontrol et

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).to(dev).eval()
tf = transforms.Compose([transforms.Lambda(lambda i: i.convert("RGB")), transforms.Resize((224, 224)),
                         transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

@torch.no_grad()
def embed(paths, bs=32):
    out = []
    for i in tqdm(range(0, len(paths), bs)):
        x = torch.stack([tf(load_gray(p, 224)) for p in paths[i:i+bs]]).to(dev)
        out.append(F.normalize(model(x), dim=1).cpu())
    return torch.cat(out).numpy().astype("float32")

def check(comp_dir, ext_dir, out_csv, ph_thr=10, cos_thr=0.95):
    cp = sorted(glob.glob(f"{comp_dir}/**/*.png", recursive=True))
    ep = sorted(glob.glob(f"{ext_dir}/**/*.png", recursive=True))
    ce, ee = embed(cp), embed(ep)
    index = faiss.IndexFlatIP(ee.shape[1]); index.add(ee)
    sims, idx = index.search(ce, 5)
    eh = {}
    rows = []
    for i, p in enumerate(tqdm(cp)):
        ch = hashes(p)
        for s, j in zip(sims[i], idx[i]):
            q = ep[j]
            if q not in eh: eh[q] = hashes(q)[0]
            d = min(h - eh[q] for h in ch)
            if d <= ph_thr or s >= cos_thr:
                rows.append(dict(comp=p, ext=q, phash=d, cosine=float(s),
                                 flag="high" if (d <= 6 or s >= 0.98) else "review"))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(len(rows), "şüpheli çift ->", out_csv)
```

- `high` olanları harici setten çıkar. `review` olanlara gözle bak.
- Sonuçları 27 Ekim 22:00'deki soru-cevap için not et. Örtüşme çıkarsa düzenleyicilere sorulacak soru: "Yarışma verisinin kaynağı nedir? LUMINA gibi açık setlerle örtüşüyor mu? Örtüşen harici görüntüleri eğitimden çıkarmamız yeterli mi?"

---

## 6. Yarışma verisi şeması (Claude Code dolduracak)

28 Ekim 2026'da `data/comp/` klasörüne indirilip incelendi.

- **Eğitim verisi YOK.** Yalnızca `test/` var: 800 örnek (`test/sample_0001` … `sample_0800`), her klasörde `CC.png` + `MLO.png` (aynı meme). Toplam 1600 PNG, zip 2,18 GB.
- **Sample submission başlığı:** `sample_id,birads` (ör. `sample_0001,1`). 800 satır.
- **`dataset_summary.csv`:** Sınıflar **tam dengeli**, 1/2/4/5 her biri 200. Sol/sağ sayıları: Kategori1 Sol 95 / Sağ 105, Kategori2 Sağ 97 / Sol 103, Kategori4 Sağ 96 / Sol 103 (+1 "Kategori4Sol_Sag"), Kategori5 Sağ 95 / Sol 105. "Arşivde bulunamayan 59 örnek aynı kategoriden yedekle değiştirildi" (58'i Kategori1).
- **README:** "test800, v2. Yeni arşiv exportundan üretilmiştir; sample_id ve etiketler önceki test800 ground truth ile birebir aynıdır."
- **Görüntüler:** 8-bit gri PNG. Çoğu **2964×2364**. Bu boyut, MammosighTR DICOM boyutuyla aynı (2964·2364·2 B = 14,01 MB ≈ MammosighTR'deki 14.014.668 B'lık `.dcm` dosyaları). Yani yarışma verisi büyük ihtimalle aynı arşivden geliyor, **sızıntı kontrolü kritik**. Diğer boyutlar: 3518×2800, 2370×1770, 5844×4710 …
- **Görüntülerin çoğu ters (beyaz arka plan, MONOCHROME1 uygulanmamış)**: ortanca parlaklık 237. Bir kısmı normal (siyah arka plan). Ön işleme ters görüntüyü otomatik algılayıp düzeltmeli. Görüntülerin üzerinde yazı etiketleri var ("L CC", "R-MLO"), kırpma veya maskeleme gerekli.
- **Sonuç:** Doğrulama yarışma verisiyle yapılamaz (kural 4 uygulanamaz). Model tamamen harici veriyle eğitilecek. Doğrulama için harici verinin hasta bazlı ayrılmış bir kısmı ve public LB (%20) kullanılacak.

---

## 7. Modelleme planı

**Ön işleme**
- Memeyi kırp: Otsu eşiği → en büyük bağlı bileşen → bounding box + küçük bir pay. Etiket, yazı ve kenar artefaktlarını temizle.
- Lateraliteyi hizala: Bütün memeleri aynı yöne çevir (ör. göğüs duvarı solda kalacak şekilde).
- Yoğunluğu normalize et: Yüzdelik (percentile) germe. Görüntü MONOCHROME1 ya da tersse çevir. 16-bit PNG'leri doğru oku (`cv2.IMREAD_UNCHANGED`).
- Boyut: Görünüm başına 1024×512 (yükseklik × genişlik). Hızlı denemelerde 512×256.

**Mimari**
- İki görünüm, paylaşımlı backbone (`timm`: `efficientnet_b2`/`b3` veya `convnext_tiny`/`small`, ImageNet pretrained). CC ve MLO özellikleri ayrı ayrı çıkarılır, birleştirilir (concat), sonra MLP ve 4 sınıflı çıkış gelir. İki görünümlü modeller tek görünümlülerden sürekli daha iyi çıkıyor (LUMINA ve VinDr benchmark'ları), bu yüzden logit ortalaması yerine **ortak model** kullan.
- Yalnızca tek görünümü olan örnekler için aynı görüntüyü iki kola ver ve bir "eksik görünüm" bayrağı ekle.

**Eğitim aşamaları**
1. Bütün harici verilerle 4 sınıflı eğitim: VinDr + LUMINA + Mammo-MX + INbreast (+ KAU, düşük ağırlıkla).
2. Yarışma verisiyle fine-tune: 5-fold StratifiedGroupKFold (grup = hasta/meme).
3. İsteğe bağlı: Yardımcı ikili başlık (1–2 ↔ 4–5) ekle. Bu başlık 4/5 ayrımını güçlendirir.

**Dengesizlik ve Macro F1**
- Sınıf ağırlıklı cross-entropy ya da focal loss (γ=2). Batch içinde dengeli örnekleme.
- 4 ve 5 sınıfları kritik. Bunların F1'i, toplam puanın yarısı.
- Eğitimden sonra, OOF olasılıkları üzerinde **sınıf başına çarpan (prior/ölçek) araması** yap ve Macro F1'i doğrudan maksimize et. Bulunan çarpanları test tahminlerine uygula.

**Augmentation (mamografiye uygun olanlar)**
- Yatay çevirme (lateralite hizalamasından sonra dikkatli kullan), ±10° döndürme, küçük ölçek ve kaydırma, parlaklık/kontrast/gamma, hafif gürültü.
- Renk augmentation'ı yok. Aşırı elastik bozulma yok.

**TTA ve ensemble**
- TTA: Yatay çevirme ve küçük ölçek değişimi.
- 5 fold × 1–2 backbone. Olasılıkları ortala, sonra eşik çarpanlarını uygula.
- Final CPU'da çalışacağı için ensemble'ı küçük tut (Bölüm 9).

**Deney takibi**
- Her deneyi `experiments.csv` dosyasına kaydet: tarih, config, fold başına Macro F1, sınıf başına F1, QWK, LB skoru.
- Seed'leri sabitle.

---

## 8. Gün gün plan

| Tarih | Yapılacaklar |
|---|---|
| **22 Ekim (Per)** | Repo iskeletini kur. Yarışma verisini incele (Bölüm 6). Tuna'nın yapacakları: PhysioNet hesabı açıp VinDr DUA'sını imzalamak. LUMINA ve INbreast'i Kaggle notebook'una ekle. Yarışma verisiyle hızlı bir baseline kur (512 px, tek görünüm). |
| **23 Ekim (Cum)** | Ön işleme hattını kur (kırpma, lateralite, normalizasyon). İki görünümlü modelin ilk sürümünü yaz. Mammo-MX B1/B4/B5 dönüştürmesini başlat. Sızıntı kontrolünü LUMINA ve INbreast üzerinde çalıştır. |
| **24 Ekim (Cmt)** | VinDr'den seçilen alt kümeyi indirip dönüştür. `meta_all.csv`'yi tamamla. Sızıntı kontrolünü bütün harici setlerle tekrarla. |
| **25 Ekim (Paz)** | Harici veriyle 4 sınıflı eğitim. Yarışma verisiyle fine-tune. Harici verili ve verisiz sonuçları karşılaştır. |
| **26 Ekim (Pzt)** | 5-fold CV. Loss ve örnekleme ayarları. OOF üzerinde eşik çarpanı araması. İlk ciddi gönderimler. |
| **27 Ekim (Sal)** | İkinci backbone veya ikinci seed. **22:00'de teknik soru-cevap:** Veri kaynağını, örtüşmeyi ve dış veri kullanımını sor. Cevaba göre planı güncelle. |
| **28 Ekim (Çar)** | Ensemble ve TTA. Gönderimler (günde en fazla 10). Final modeli seç. |
| **29 Ekim (Per)** | ONNX'e aktar, INT8 dinamik quantization uygula. Laptopta CPU testi yap: PyTorch ile ONNX çıktılarının aynı olduğunu ve görüntü başına süreyi ölç. Offline kurulum paketini hazırla. **Model ve ayarları dondur.** |
| **30 Ekim (Cum)** | Son Kaggle gönderimleri. Kapanış **30 Ekim 21:00 UTC (31 Ekim 00:00 TR)**. Yeni ve test edilmemiş değişiklik yok. Final provası: Kendi laptopunda, internet kapalıyken, uçtan uca çalıştır. |
| **31 Ekim (Cmt)** | Final, okulda. Laptop ve şarj aletini getir. Yeni klasörü ver, `submission.csv`'yi üret. |

---

## 9. Final günü: CPU ve offline inference

- Model, aynı hesap grafiğiyle ONNX'e aktarılır (opset 17). Ardından `onnxruntime.quantization.quantize_dynamic` ile INT8'e çevrilir. **Quantize edilmiş modelin OOF Macro F1'i düşmemeli**; bunu ölç.
- Tek komutla çalışan bir betik olmalı:
  `python infer.py --images <klasör> --out submission.csv`
  - Betik şunları yapmalı: Klasördeki PNG'leri bul. id ve görünüm eşleştirmesini yarışmadaki dosya adlandırmasına göre yap. Ön işlemeyi eğitimdekiyle **birebir aynı** uygula. Ensemble ve TTA'yı çalıştır, eşik çarpanlarını uygula, sınıfları `{0:1, 1:2, 2:4, 3:5}` olarak eşle. Sütun adları sample submission'daki gibi olmalı.
  - Hatalı veya eksik görüntüde çökmemeli. Tek görünüm yolunu kullanmalı, uyarıyı loglamalı.
  - İlerleme çubuğu ve toplam süre tahmini göstermeli.
- Laptopa kurulacaklar: Python ortamı (venv veya conda) ve bütün paketler. Okulda internet olmayabilir, bu yüzden `pip download` ile wheel'leri yedekle. Model dosyaları (`.onnx`), `config.json` ve eşik çarpanları da laptopta olmalı.
- Süreyi ölç: Toplam süre, final verisinin boyutuna göre kabul edilebilir olmalı. Gerekirse TTA'yı veya fold sayısını azaltan bir `--fast` modu ekle.

---

## 10. Önerilen repo yapısı

```
birads/
├── baslangic.md            # bu dosya
├── configs/                # yaml deney ayarları
├── data/                   # (git'e girmez) meta_all.csv, işlenmiş PNG'ler
├── tools/
│   ├── inspect_comp.py     # yarışma verisini incele
│   ├── prep_vindr.py       # DICOM→PNG + meta
│   ├── prep_lumina.py
│   ├── prep_mammomx.py
│   ├── prep_inbreast.py
│   ├── build_meta.py       # meta_all.csv
│   └── leak_check.py
├── src/
│   ├── preprocess.py       # kırpma, lateralite, normalizasyon (train ve infer ORTAK)
│   ├── dataset.py
│   ├── model.py            # iki görünümlü model
│   ├── train.py
│   ├── tune_thresholds.py  # OOF üzerinde Macro F1 optimizasyonu
│   └── export_onnx.py
├── infer.py                # final günü betiği (CPU, offline)
├── kaggle_notebooks/       # Kaggle'da çalıştırılacak notebook'lar
└── experiments.csv
```

---

## 11. Claude Code için ilk görevler (sırayla)

1. `tools/inspect_comp.py` yaz. Yarışma CSV'lerini ve `.md`'yi oku. Şemayı, sınıf dağılımını ve görüntü özelliklerini Bölüm 6'ya yaz.
2. `src/preprocess.py` yaz: Kırpma, lateralite ve normalizasyon. Örnek çıktıları görsel olarak kaydet ve kontrol et.
3. Yarışma verisiyle hızlı bir baseline kur: 5-fold, tek görünüm, 512 px. İlk OOF Macro F1'i `experiments.csv`'ye yaz.
4. LUMINA ve INbreast hazırlık betiklerini yaz, ardından `leak_check.py`'yi çalıştır.
5. İki görünümlü modeli yaz ve baseline'la karşılaştır.
6. Mammo-MX ve VinDr hazırlık betiklerini yaz (Kaggle notebook'unda çalışacak şekilde).

Her adımın sonunda Tuna'ya kısa bir özet ver: Ne yapıldı, skor ne oldu, sonraki adım ne.
