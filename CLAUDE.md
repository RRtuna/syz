# SYZ (Etap 5) — yeni oturum için devir notu

Çiçekli TeknoLig 2026, 5. Etap: mamografiden BI-RADS sınıflandırma (1/2/4/5, metrik Macro F1).
Kaggle yarışması: `cicekli-yapay-zeka-ligi-bolum-1-birads-siniflandirma`. **Tam bağlam ve değişmez kurallar
`baslangic.md`'de — işe başlamadan oku.** Bu dosya yalnızca güncel durumu ve çalışma şeklini özetler.

## Çalışma şekli

- Türkçe yaz, kısa cevap ver (3-6 satır özet).
- **Ağır iş Kaggle'da:** DICOM→PNG dönüştürme ve eğitim Kaggle kernel'lerinde koşar (`kaggle_notebooks/*`,
  `kaggle kernels push -p <klasor>`). Yerel/cloud ortamda yalnızca kod, küçük deneme ve CPU inference.
- Kaggle API için `~/.kaggle/kaggle.json` (ya da `KAGGLE_USERNAME`/`KAGGLE_KEY` ortam değişkeni) gerekir; yoksa
  kullanıcıdan iste. Token'ı asla koda/commit'e yazma. Kaggle kullanıcı adı: `tunaispir`.
- Kaggle API sık sık "rate limited" der; döngüyle 90 s+ arayla tekrar dene.
- Veri formatı PNG (8-bit, uzun kenar 1536).

## Kritik kurallar (baslangic.md §0'dan)

1. **Sızıntı yasak:** yarışma görüntüsünün sınıfı görüntü dışından alınmaz. Yarışma verisi büyük ihtimalle
   MammosighTR arşivinden (aynı 2964×2364 boyut) → harici veride örtüşen görüntüler eğitimden **çıkarılır**
   (`baslangic.md` §5 leak_check).
2. Yalnızca resmi kaynaklar; lisansı şüpheli kopyalar (ör. VinDr'nin Kaggle PNG kopyaları) kullanılmaz.
3. Aynı hastanın tüm görüntüleri aynı fold'da (GroupKFold).
4. 28 Ekim 2026'dan beri Sağlık Bakanlığı / MammosighTR verisi **serbest** (resmi kaynak acikveri.saglik.gov.tr).

## Veri durumu

`data/` repoda yok (5 GB, yarışma verisi dağıtılamaz). Yarışma verisi: `kaggle competitions download -c <slug>`.
Yarışmada eğitim verisi YOK: yalnızca 800 test örneği (`sample_XXXX/CC.png, MLO.png`), sınıflar dengeli (200'er).
Gönderim başlığı `sample_id,birads`.

| Kaynak | Durum | Nerede |
|---|---|---|
| MammosighTR Eğitim 1 | ✅ tamam, 3245 olgu / 12980 PNG | kernel çıktısı `tunaispir/msr-png-egitim1` |
| MammosighTR Eğitim 2 | ✅ tamam, 5312 olgu / 21248 PNG | kernel çıktısı `tunaispir/msr-png-egitim2` |
| Mammo-MX (B1, B4, B5, B2 parça VII) | kernel COMPLETE; meta sayıları henüz doğrulanmadı | `tunaispir/mammomx-png` |
| LUMINA, INbreast | Kaggle dataset olarak doğrudan eklenir | `phy710/lumina-mammography-dataset`, `orvile/inbreast-dataset-bi-rads-classification` |
| VinDr-Mammo | ✅ resmi PhysioNet DICOM'larından çevrildi (7 Kasım, `vindr_png*` kernel'leri), DUA gereği çıktı private; v21+ eğitimde | dataset `tunaispir/vindr-mammo-png` |

**Meme düzeyinde (yarışma birimi) MSR:** BI-RADS 1 ~3350, 2 ~5500, 4 ~1930, 5 ~2260 meme (~13 bin); diğer
kaynaklarla ~16 bin. 4/5 olgularda bulgusuz karşı meme etiketsiz sayılır, kullanılmaz.

MammosighTR etiketi olgu (hasta) düzeyinde; 4/5'te bulgunun hangi memede olduğu `quad_R`/`quad_L` sütunlarından
çıkarılır. Meta: `meta_msr_egitim_{1,2}.csv` (case, view_code, laterality, view, birads, density, path...).

Kaggle'daki başkalarına ait VinDr PNG kopyaları lisans nedeniyle yasak (kural 2); yalnız kendi PhysioNet çevirimiz kullanılır.
`alphanzcan/teknolig-birads` setinin `sample_submission.csv`'si yer tutucu (tüm etiketler 1): v23 ve `eval_teknolig` bu yüzden geçersiz.

## Kod

- `src/preprocess.py` — eğitim, Kaggle inference ve final CPU inference için **ortak** ön işleme (ters görüntü
  düzeltme, meme maskesi, kırpma, göğüs duvarı solda). Eğitimdekiyle birebir aynı kalmalı.
- `src/export_onnx.py` — ONNX (opset 17), `gap` ve `gap+attnmil` başlıkları; INT8 isteğe bağlı (`--int8`), final pakette kullanılmıyor.
- `infer.py` — offline CPU tahmini (models/*/model.onnx ensemble + TTA + Sinkhorn): `python infer.py --images <klasor> --out submission.csv`.
- `kaggle_notebooks/train_v*` — Kaggle'dan çekilen tüm eğitim kernel'leri; final gönderim v21 + Sinkhorn (private LB 0,7225),
  sonuçlar `results/`. Eski not: `kaggle_notebooks/train_v3` (`tunaispir/birads-train-v3`, GPU); girdi: MSR + Mammo-MX
  kernel çıktıları, LUMINA, INbreast, yarışma verisi.
- `citlembikler/` — başka bir takımın paylaştığı başlangıç notebook'u (ResNet-18 iki görünüm; sınıflandırma
  başlığı eğitilmeden tahmin yapıyor, yalnızca referans).

## Açık işler

1. Mammo-MX çıktısının sayılarını doğrula (`kaggle kernels output tunaispir/mammomx-png --file-pattern '.*\.csv$'`).
2. Tüm harici setlerle sızıntı kontrolü → `meta_all.csv` (`exclude=1`).
3. `birads-train-v3` sonuçlarını incele (`kaggle kernels output tunaispir/birads-train-v3`), sonraki eğitim sürümü.
4. Yarışma takvimi: Kaggle son gönderim 30 Ekim 2026 idi; geç gönderim/yeni bölüm durumunu kullanıcıya sor.
