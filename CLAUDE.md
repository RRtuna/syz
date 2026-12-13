# SYZ (Etap 5) — yeni oturum için devir notu

Çiçekli TeknoLig 2026, 5. Etap: mamografiden BI-RADS sınıflandırma (1/2/4/5, metrik Macro F1).
Kaggle yarışması: `cicekli-yapay-zeka-ligi-bolum-1-birads-siniflandirma`. **Tam bağlam ve değişmez kurallar
`baslangic.md`'de — işe başlamadan oku.** Bu dosya yalnızca güncel durumu ve çalışma şeklini özetler.

## Güncel durum (13 Aralık 2026)

Yarışma bitti: final gönderim `submissions/final_v21_sinkhorn.csv`, private LB **0,7225** (public 0,7199). Repo açık
kaynak başvurusu için düzenlendi: İngilizce `README.md`, MIT `LICENSE`, tüm Kaggle kernel kodları `kaggle_notebooks/`,
koşu sonuçları `runs/` (eski `results/` buraya taşındı), final paket kodu kökte (`infer.py`, `models/v17|v18|v22/config.json`).
`citlembikler/` silindi (başka takımın notebook'u). Repo adı 13 Aralık'ta `syz` → `two-view-birads` oldu
(GitHub: `RRtuna/two-view-birads`; eski adres yönleniyor). Commit'ler RRtuna adına; kullanıcı commit'lerde Claude
yazar/ortak yazar satırı istemiyor. Aşağıdaki notlar yarışma dönemine aittir.

## Çalışma şekli

- Türkçe yaz, kısa cevap ver (3-6 satır özet).
- **Ağır iş Kaggle'da:** DICOM→PNG dönüştürme ve eğitim Kaggle kernel'lerinde koşar (`kaggle_notebooks/*`,
  `kaggle kernels push -p <klasor>`). Yerel/cloud ortamda yalnızca kod, küçük deneme ve CPU inference.
- Kaggle API için `~/.kaggle/kaggle.json` (ya da `KAGGLE_USERNAME`/`KAGGLE_KEY` ortam değişkeni) gerekir; yoksa
  kullanıcıdan iste. Token'ı asla koda/commit'e yazma. Kaggle kullanıcı adı: `tunaispir`.
- Kaggle API sık sık "rate limited" der; döngüyle 90 s+ arayla tekrar dene.
- Veri formatı PNG (8-bit, uzun kenar 1536).
- Çalışan kernel'in canlı logu: `kaggle kernels logs -f <owner/slug>` (`timeout 60` ile sar). `kernels output`
  çok dosyalı çıktılarda (ör. 41k PNG) rate limit'e takılır; log için `kernels logs` kullan.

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
| Mammo-MX (B1, B4, B5, B2 parça VII) | ✅ v3 logu: 2205 meme (1:549, 2:589, 4:694, 5:373) | `tunaispir/mammomx-png` |
| LUMINA, INbreast | Kaggle dataset olarak doğrudan eklenir | `phy710/lumina-mammography-dataset`, `orvile/inbreast-dataset-bi-rads-classification` |
| VinDr-Mammo | ✅ 3 Kasım'da atlanmıştı, 7–9 Kasım'da resmi PhysioNet'ten `tools/vindr_yerel.py` ile yerelde indirildi (v21+) | private dataset `tunaispir/vindr-mammo-png` |

**Meme düzeyinde (yarışma birimi) MSR:** BI-RADS 1 ~3350, 2 ~5500, 4 ~1930, 5 ~2260 meme (~13 bin); diğer
kaynaklarla ~16 bin. 4/5 olgularda bulgusuz karşı meme etiketsiz sayılır, kullanılmaz.

MammosighTR etiketi olgu (hasta) düzeyinde; 4/5'te bulgunun hangi memede olduğu `quad_R`/`quad_L` sütunlarından
çıkarılır. Meta: `meta_msr_egitim_{1,2}.csv` (case, view_code, laterality, view, birads, density, path...).

Kaggle'daki başkalarına ait VinDr PNG kopyaları lisans nedeniyle yasak (kural 2); yalnız kendi PhysioNet çevirimiz kullanılır.

## Kod

- `src/preprocess.py` — eğitim, Kaggle inference ve final CPU inference için **ortak** ön işleme (ters görüntü
  düzeltme, meme maskesi, kırpma, göğüs duvarı solda). Eğitimdekiyle birebir aynı kalmalı.
- `src/export_onnx.py` — ONNX opset 17, `gap` ve `gap+attnmil` başlıkları, `--config` ile; INT8 yalnız `--int8` ile (kullanma).
- `infer.py` — offline CPU tahmini (models/*/model.onnx ensemble + TTA + Sinkhorn): `python infer.py --images <klasor> --out submission.csv`.
- `kaggle_notebooks/train_v3` — `tunaispir/birads-train-v3` (GPU, effnet_b2 1024×512, 10 epoch, ~200 dk); girdi: MSR +
  Mammo-MX kernel çıktıları, LUMINA, INbreast, yarışma verisi. **Sonuç:** holdout (MSR %10, 1181 meme) Macro F1
  0.657 (TTA), çarpanlı 0.679, QWK 0.829; sınıf F1 [1:0.64, 2:0.64, 4:0.59, 5:0.75]. Sızıntı: cos≥0.97 → 608 olgu
  (833 MSR memesi) çıkarıldı. F1 son epoch'ta hâlâ artıyordu.
- `kaggle_notebooks/train_v4` — v3 ile aynı, yalnız 16 epoch (`tunaispir/birads-train-v4`, 3 Kasım 2026'da başlatıldı).
- `kaggle_notebooks/train_v5` — v4 + LUMINA düzeltmesi: `RIGHT_OR_LEFT=BILATERAL` satırları (169 benign + 1 malign
  olgu) eskiden atlanıyordu; artık L ve R memeye açılıyor. LUMINA 186 → 436 meme (1:126, 2:162, 4:57, 5:91).
  Ayrıca hız: (a) ön işleme önbelleği ayrı CPU kernel'inde üretilir (`kaggle_notebooks/cache_v5`, `train.py` →
  `../train_v5/train.py` symlink; GPU yoksa `CACHE_ONLY` modu, çıktı `cache/*.png` + `onbellek.json`, ~7 GB) ve v5
  bunu girdi olarak okur (~30 dk GPU tasarrufu); (b) Kaggle T4 x2 → `nn.DataParallel` (BN replika başına 8 görüntü).
  Yerel duman testi (CPU, sahte veri) iki modda da geçti. Ölçülen (3 Kasım): önbellek okuma 17,9 dk (v4'te ön işleme
  71,6 dk); 2×T4 DataParallel epoch'u yalnız ~%10 hızlandırdı (16,6 dk vs 18,1 dk) → darboğaz GPU değil, veri
  yükleme (4 CPU, PNG çözme + augmentation, /kaggle/input okuma). v5 v4 ile paralel koşuyor.
  ⚠ Holdout v4'ten farklı (1174 vs 1181 meme): sınırdaki bir sızıntı eşleşmesi MSR olgu sayısını değiştirince
  `rng.choice` bambaşka olgular seçiyor. Sonraki sürümde holdout'u olgu kimliğinin hash'ine bağla.
- `kaggle_notebooks/train_v6` — v5 + Mammo-CLIP B2 başlangıcı (`tunaispir/birads-train-v6`, 3 Kasım ~21:35'te
  gönderildi). **v5'in DataParallel'i kapalı** (`dp=False`): v5 2×T4 DataParallel ile 4. epoch'ta (~100 dk) RAM'den
  öldü ("Killed"; ep3 holdout F1 0.603), v4 tek GPU 16 epoch sorunsuz. Her epoch logunda RAM (rss/boş) var.
  Kernel, HF `shawn24/Mammo-CLIP` `b2-model-best-epoch-10.tar` dosyasını (1,4 GB) indirir; image_encoder
  (`efficientnet_pytorch` anahtarları) sırayla timm `tf_efficientnet_b2`'ye eşlenir (yerelde 260×260'ta referansla
  fark ~1e-5; başka boyutta fark padding'den: efficientnet_pytorch 260 px'e göre static padding kuruyor). Checkpoint
  omegaconf içerdiği için `weights_only=True` reddediyor → izin listeli kısıtlı unpickler (kod çalıştırmaz).
  Ayrıca: Mammo-CLIP normalizasyonu (0,3089 / 0,2505, `config.json`'a yazılır, `infer.py` okur), BN istatistikleri
  sabit, LR kodlayıcı 1e-4 / baş 1e-3, holdout olgu kimliğinin md5 hash'ine bağlı, `holdout_probs.csv` (ensemble
  için). Boyut 1024×512 → `birads-cache-v5` önbelleği kullanılır. CPU duman testi geçti.
  ⚠ Mammo-CLIP lisansı CC BY-NC-SA 4.0 (yalnız ticari olmayan araştırma/eğitim).
- `kaggle_notebooks/train_v7` — v6 + ağırlık EMA (0.9995; her epoch ham ve EMA ayrı ölçülür, iyisi seçilir), 10 epoch,
  TTA'lı/TTA'sız olasılıklar ayrı (`*_tta`/`*_notta`), dengeli holdout F1 (argmax/Sinkhorn), çarpan yok, test
  Sinkhorn'lu. `config.json`'a `tta` bayrağı yazar (`infer.py` uyar). 3 Kasım ~22:30 UTC'de v6 ile **paralel**
  gönderildi (kullanıcı kararı; GPU kotası tahminen ~9 saat kalmıştı, ikisi ~11 saat ister → kota bitebilir).
- `kaggle_notebooks/train_v8` + `cache_v8` — v7 + 1280×640 (BI-RADS 4/5 ince detay; Mammo-CLIP 1520×912'de eğitilmiş).
  `tunaispir/birads-cache-v8` (CPU, ~70 dk, ~11 GB) 3 Kasım ~22:40 UTC'de gönderildi; `train_v8` v6 ya da v7 bitince
  gönderilecek (Kaggle 2 eşzamanlı GPU oturumu). GPU kotası kullanıcıya göre haftalık 20 saat.
- `kaggle_notebooks/probe_v1` — `tunaispir/birads-probe-v1` (4 Kasım ~08:00 UTC gönderildi): donuk kodlayıcı + lojistik regresyon ile ImageNet B2 / Mammo-CLIP B2 / Mammo-CLIP B5 karşılaştırması, v7 holdout'u (1107 meme), 1024×512 önbellek. B5 → timm `tf_efficientnet_b5` eşlemesi yerelde doğrulandı (456 px'te fark ~1e-6). Mammo-FM (`batmanLab/Mammo-FM`) varsayılan KAPALI (`USE_MAMMOFM=1`): özel akademik lisans — yalnız akademik kurum / kâr amacı gütmeyen araştırma, ağırlık ve türev model yeniden dağıtılamaz, damıtma yasak; kullanıcı teyidi bekleniyor.
  **Sonuç (4 Kasım 09:30):** dengeli Sinkhorn F1 hepsi ~0,51–0,54: Mammo-CLIP B5 0,539, ImageNet B2 0,537, Mammo-CLIP B2 0,536 → donuk özelliklerde fark yok; B5'e geçiş gerekçesiz (v9 B2 ile). Fine-tune (0,68–0,70) donuk yoklamadan çok daha iyi; kazanç ön eğitimden değil ince ayardan geliyor. Mammo-FM kullanılmayacak (kullanıcı kararı).
- `models/BIRADS_model_0684/README.md` — kullanıcının dışarıda eğittiği 4 üyeli Mammo-CLIP ensemble'ı (LB 0,684, kendi
  MSR doğrulaması 0,637). Ağırlıklar Kaggle dataset `tunaispir/mertmetinmodel`'de (incelendi; mimari, donuk
  katmanlar, ön işleme README'de). B2 üyeleri v6 ile aynı Mammo-CLIP checkpoint'inden başlıyor. b5/f03'teki VinDr
  BENIOKU'ya göre PhysioNet'ten (resmi kaynak).
- **Kaggle CLI 2.x kimlik:** ortamdaki `KAGGLE_KEY` yeni tip token; `KAGGLE_USERNAME/KEY` (legacy) 401 veriyor.
  Her komutta `export KAGGLE_API_TOKEN="$KAGGLE_KEY"` kullan (değeri asla yazdırma).

## Açık işler

1. ✅ `birads-train-v4` bitti: holdout (1181 meme) TTA F1 0.659, çarpanlı 0.675, QWK 0.823; en iyi epoch 14
   (TTA'sız 0.670, sınıf [0.62, 0.70, 0.61, 0.76]). v3 ile fiilen aynı (0.657 / 0.679) → 16 epoch kazandırmadı;
   dikey-çevirme TTA'sı 0.670 → 0.659 düşürüyor, sonraki sürümde TTA'yı holdout'ta ayrıca ölç. v5 RAM'den öldü.
1b. ✅ **Son işlem kararı (`src/balance_eval.py`, 3 Kasım):** v3/v4 holdout'u yeniden kuruldu (F1 result.json ile
   birebir). Dengeli alt örneklerde (sınıf başı 174, 200 tekrar) Macro F1: v3 argmax 0.677 / holdout'a uydurulmuş
   çarpan (dürüst yarı-yarı CV) 0.669 / Sinkhorn 0.685 / Hungarian 0.680; v4 0.668 / 0.660 / 0.671 / 0.660;
   v3+v4 ortalaması 0.686 / 0.677 / 0.685 / 0.679. → **Çarpanlar zararlı (aşırı uyum), kullanma.** Sinkhorn
   dengeleme `infer.py`'de varsayılan (≥100 örnek, `--denge`). Ensemble tek modelden iyi. Not: v4 dengeli
   değerlendirmede v3'ten kötü; 16 epoch işe yaramadı. Eğitim kernel'lerinin `submission.csv`'si hâlâ çarpanlı —
   final tahmini `test_probs.npy` üzerinden yap.
2. Tüm harici setlerle sızıntı kontrolü → `meta_all.csv` (`exclude=1`). (Eğitim kernel'i içinde küçük-resim kosinüs
   kontrolü zaten yapılıyor.)
3. Ara durum (4 Kasım 00:40 UTC): v6 ep3 0.616, ep5 0.589 (dalgalı); v7 ep3 ham 0.629 / EMA 0.615 (v4 aynı epoch'larda ~0.55). `birads-cache-v8` tamam (41884 görüntü, 0 hata). v8 GPU slotu boşalınca gönderilir.
   **v7 bitti (02:41 UTC):** en iyi ham ep7 0.654 (TTA 0.657), EMA son ep 0.639; dengeli Sinkhorn 0.684 (TTA) / 0.681 → v3 düzeyi (0.685), Mammo-CLIP+EMA belirgin kazanç getirmedi. Hata çoğunlukla 2→1 (494'ün 198'i) ve 4↔5. v8 (1280×640) 02:41'de gönderildi.
   **v6 bitti (04:35 UTC):** 16 epoch, en iyi ep7 0.676 (ani sıçrama, iyimser), son ep 0.663; dengeli Sinkhorn 0.699. **Ensemble v6+v7(TTA) dengeli Sinkhorn 0.701** (argmax 0.697) → aday `submissions/aday_v6_v7tta_sinkhorn.csv` (`src/ensemble.py`, test dağılımı 216/177/218/189; GÖNDERİLMEDİ). v8 ilk denemede CUDA OOM (bs8 1280×640), gradient checkpointing ile 2. sürüm ~03:20 UTC'de gönderildi (~10:00 UTC'de bitmesi beklenir). v8 bitince: `ensemble.py --run v6=.. --run v7=..:tta --run v8=..:tta`.
   **v8 bitti (11:08 UTC, ~7,8 saat GPU):** 1280×640, en iyi ham ep7 0.655 (EMA son 0.644); dengeli Sinkhorn TTA 0.687 / TTA'sız 0.686 → tek başına 1024×512'den (v7 0.684) fiilen farksız, yüksek çözünürlük tek modelde kazandırmadı. Ama ensemble'a çeşitlilik katıyor: **v6+v7(TTA)+v8(TTA'sız) dengeli Sinkhorn 0.713** (argmax 0.709; v6+v8 TTA 0.712, v6+v7 0.701) → aday `submissions/aday_v6_v7tta_v8_sinkhorn.csv` (test 220/173/214/193; GÖNDERİLMEDİ), tablo `submissions/ensemble_results_v6v7v8.csv`. Kombinasyonlar arası farklar ~0,005 (gürültü düzeyi). GPU kotası bu hafta ~20 saate ulaştı → `train_v9` (B2 + yoğunluk yardımcı başı + EMD, repoda hazır, smoke test geçti) kota yenilenince gönderilecek. → **4 Kasım ~17:10 UTC'de takım arkadaşının hesabında başlatıldı: `veyselispir/birads-train-v9`** (`kaggle_notebooks/arkadas_hesap.sh`; veri/önbellek kernel'leri public yapıldı, arkadaş yarışma kurallarını kabul etti). Arkadaşın token'ı ortamda yok; kullanıcıdan alınır, asla dosyaya yazılmaz. **`train_v10`** = v6 tarifi + farklı eğitim tohumu (`train_seed=7`; holdout hash'i seed=42, v6–v9 ile aynı) + 12 epoch, ensemble çeşitliliği için; 4 Kasım ~21:20 UTC'de `veyselispir/birads-train-v10` olarak v9'a paralel gönderildi. **`train_v11`** = v10 + test pseudo-label (aynı tohum → v10 ile temiz A/B): `src/make_pseudo.py` ensemble test olasılıklarını Sinkhorn'lar, sınıf başı en güvenli 150 örneği seçer; `build_v11.py pseudo.csv <klasör>` CSV'yi train.py'ye gömer (Kaggle script yalnız code_file yükler), sonra `arkadas_hesap.sh <klasör>` ile değil doğrudan `kaggle kernels push -p <klasör>` (id'yi arkadaş hesabına çevir). Örnekleme ağırlığı ×3 (`pl_oversample`). CPU duman testi geçti. **v9 bitti (~21:40 UTC):** en iyi ham ep6 0.643; dengeli Sinkhorn TTA 0.672 / TTA'sız 0.671 → v7'den (0.684) kötü: yoğunluk yardımcı başı + EMD kazandırmadı. Ensemble'a da katkı yok (v6+v7+v8+v9 0.707 vs v6+v7+v8 0.713, `submissions/ensemble_results_v6789.csv`); aday değişmedi. PL'ler v6+v7(TTA)+v8(TTA'sız)+v9(TTA) ortalamasından üretildi (`train_v11/pseudo_v6789.csv`, Sinkhorn güven eşiği sınıf başı 0,50–0,75) ve **`veyselispir/birads-train-v11` ~21:50 UTC'de gönderildi.** **v10 bitti (5 Kasım ~02:00 UTC):** 12 epoch, son ep 0.652, en iyi ep10 0.657; dengeli Sinkhorn 0.681 (v6 aynı tarif 0.699 → v6'nın tohumu şanslıydı; tohum gürültüsü ~±0,01). Ensemble'a katkı yok (v6+v7+v8+v10 0.700, `submissions/ensemble_results_v67810.csv`). **v11 bitti (03:09 UTC, PL'li):** son ep 0.656, en iyi ep9 0.663; dengeli Sinkhorn 0.689 vs v10 0.681 (aynı tohum) → PL +0,008 (gürültü sınırında, olumlu). v6+v7t+v8n+v11 dengeli Sinkhorn 0.715 (vs 0.713) → aday `submissions/aday_v6_v7tta_v8_v11_sinkhorn.csv` (test 216/187/212/185; GÖNDERİLMEDİ), tablo `submissions/ensemble_results_v67811.csv`. **`train_v12`** = v11 + 2. tur PL (v6+v7t+v8n+v11 ensemble'ından, sınıf başı 175, `train_v12/pseudo_v67811.csv`; 1. turla ortak 600'ün etiketi %100 aynı) + `train_seed=42` (v6 ile A/B) + 9 epoch; `veyselispir/birads-train-v12` 5 Kasım ~03:20 UTC gönderildi (~07:00 UTC bitmesi beklenir; arkadaş GPU kotası ~4-5 saat kalmış olabilir). **v12 bitti (~07:40 UTC):** en iyi ep7 0.684, son ep8 0.671; dengeli Sinkhorn 0.709 vs v6 0.699 (aynı tohum) → 2. tur PL +0,010, en iyi tek model. Ensemble tavanda: v6+v11+v12 0.715, 5'li 0.715 (argmax 0.718), 4'lü 0.715 → aday değişmedi (`submissions/ensemble_results_v6781112.csv`). PL holdout'ta (MSR) ölçülüyor; test dağılımına etkisi daha büyük olabilir. **`train_v13`** = final için INbreast'siz (kullanıcı kararı 5 Kasım: `orvile/...` kopyası resmi değil, kural 2): `use_inbreast` varsayılan KAPALI (`USE_INBREAST=1` açar), metadata'dan dataset çıkarıldı; PL isteğe bağlı (`PSEUDO_FILE`/`build_v11.py` yoksa PL'siz); 12 epoch, `train_seed=42`. CPU duman testi geçti; PL'siz olarak `veyselispir/birads-train-v13` 5 Kasım 06:51 UTC gönderildi **v13 bitti (11:20 UTC):** log'da INbreast yok (ek kaynak yalnız lumina+mammomx), en iyi ep10-11 0.657; dengeli Sinkhorn 0.678 (v6 0.699, v10 0.681 → tohum aralığında; INbreast'in etkisi gürültüden ayırt edilemez). **`train_v14`** = v13 + PL (yalnız v13 tahmininden, INbreast'siz; `train_v14/pseudo_v13.csv`, sınıf başı 150; v12 PL'leriyle ortak 556'nın %96,9'u aynı), 12 epoch, seed 42 → v13 ile temiz A/B; `veyselispir/birads-train-v14` 11:28 UTC gönderildi (~16:00 UTC). **v14 bitti (16:10 UTC):** en iyi ep8 0.654; dengeli Sinkhorn 0.676 vs v13 0.678 → tek (zayıf) öğretmenden PL kazandırmadı (önceki +0,008/+0,010 kazançlar 4-5 modelli ensemble öğretmenden geliyordu; Noisy Student'la uyumlu: öğretmen kalitesi önemli). INbreast'siz ensemble v13+v14 0.700 (tablo `submissions/ensemble_results_v13_v14.csv`). **Araştırma 3 (5 Kasım, `reports/BIRADS makale ve mimari incelemesi.md`):** görevimizi birebir tanımlayan TEKNOFEST 2024 (1/2/4/5, MLO+CC, macro F1), kazanan yöntem yayımlanmamış; portalda kullanmadığımız resmi `MG_YARISMA` (2.000 olgu) var → etiketleri 1/2, 4/5 ayrıysa sızıntı kontrolüyle 2. doğrulama + 4/5 verisi. Öneriler: seçici havuzlama (top-k/dikkat-MIL), kadran güdümlü zayıf konum denetimi, FixRes ince ayarı, ağırlık çorbası, belirsiz BI-RADS 2 olgularına olgu düzeyi MIL kaybı. Holdout analizi (5'li ensemble): BI-RADS 2 memelerinin %95'i iki memeli (tarafsız) olgulardan; 203 adet 2→1 hatasının %40'ı {1,2}, %53'ü {1,1} deseninde; 2 duyarlılığı olgu düzeyinde %70, meme düzeyinde %54. **`train_v15`** = v13 (INbreast'siz, PL'siz, seed 42, 12 epoch) + seçici havuzlama: `global_pool=''`, GAP(CC) ⊕ GAP(MLO) ⊕ iki görünümün 4. aşama jetonları (2×32×16) üzerinde ortak kapılı dikkat-MIL → MLP (3·d); dikkat parametreleri baş LR'sinde. v13 ile temiz A/B. CPU duman testi geçti. ⚠ `infer.py`/`export_onnx.py` yeni başı henüz tanımıyor. 3. hesap `conisinsvemia` (token kullanıcıdan, dosyaya yazılmaz) yarışma kurallarını KABUL ETMEDİ (kullanıcı kararı; çoklu hesapla katılım riski) → **NO_COMP modu**: yarışma kaynağı yok, sızıntı listesi (606 olgu, v13 `leak_report.csv` cos≥0,97) `build_v15.py leak_report.csv <klasör> conisinsvemia [onbellek]` ile gömülür, test tahmini kernel'de yapılmaz (`model.pt` indirilip ayrıca). PL'li eğitimler bu hesapta koşamaz (test görüntüsü gerekir). `conisinsvemia/birads-train-v15` 16:54 UTC gönderildi (`tunaispir/birads-cache-v5` ile). Temiz önbellekler (yarışma görüntüsü ve INbreast yok, CPU): `conisinsvemia/birads-cache-v5n` (1024×512) ve `birads-cache-v8n` (1280×640), klasörler `cache_v5n`/`cache_v8n`, 16:57 UTC gönderildi; `tunaispir/birads-cache-v5/v8` yarışma görüntüsü içerdiği için kullanıcı private yapacak. **`train_v16`** = v15 + olgu düzeyi MIL: tarafı bilinmeyen BI-RADS 2 olgusunun iki memesi aynı batch'te tek birim, kayıp −log[(p1L+p2L)(p1R+p2R)−p1L·p1R]; örnekleme birim düzeyinde sınıf dengeli (v6–v15'te sınıf 2 örnekleme kütlesi w=0,5 yüzünden ~yarıydı → v15 ile A/B'de bu da değişiyor). `conisinsvemia/birads-train-v16` 17:08 UTC gönderildi. **`train_v17`** = v15 (gap+attnmil, INbreast'siz, PL'siz) + 1280×640 (FixRes yönü) + gradient checkpointing, 10 epoch; temiz önbellekler `conisinsvemia/birads-cache-v5n`/`v8n` 5 Kasım ~18:50'de tamamlandı; v17 `conisinsvemia` hesabında `birads-cache-v8n` ile, v15 ya da v16 bitip GPU slotu boşalınca gönderilir (scratchpad `p17.sh`). **v15 bitti (21:30 UTC):** dengeli Sinkhorn 0.676 (v13 0.678) → dikkat-MIL havuzlama kazandırmadı. **v16 bitti (21:45):** 0.684 → olgu düzeyi MIL kaybı +0,007, en iyi temiz tek model; v15+v16 0.694, v13+v14+v15+v16 0.707 (`submissions/ensemble_results_v13_v16.csv`; v13/v14 ağırlıkları kayıp). **Temiz paket** `paket/birads_temiz_v15v16.zip` (git dışı; private dataset `tunaispir/birads-temiz-v15v16`, yedek `tunaispir/birads-yedek-v6v7v8`), `scratchpad/pack.sh` ile üretilir. v17 (v15+1280×640) 21:31'de, **v18** (= v16 + `train_seed=7`, cache_v5n) 21:55'te `conisinsvemia`'da gönderildi. **v18 bitti (6 Kasım ~02:00 UTC):** dengeli Sinkhorn 0.687 (v16 aynı tarif 0.684, tohum farkı); v15+v16+v18 0.690, v15+v16 0.694 (fark gürültü) → paket değişmedi (`submissions/ensemble_results_v13_v18.csv`). **v19** = v16 + 1280×640 + grad ckpt, 10 epoch (`conisinsvemia/birads-train-v19`, ~02:05 UTC; ⚠ hesabın haftalık GPU kotası v15–v19 ile ~30 saate ulaşabilir). **v17 bitti (6 Kasım ~05:10 UTC):** 1280×640 v15 tarifi, dengeli Sinkhorn **0.697** (v15 0.676 → çözünürlük +0,021), en iyi temiz tek model. Temiz ensemble v17+v18 **0.705**, v16+v17+v18 0.701, 4'lü 0.700 (`submissions/ensemble_results_v15_v18.csv`). **Güncel temiz paket** `paket/birads_temiz_v17v18.zip` (dataset `tunaispir/birads-temiz-v17v18`), ONNX torch'la ~2e-6 eşleşiyor. **v19 bitti (6 Kasım ~11:30 UTC):** v16+1280×640, dengeli Sinkhorn 0.694 (v16 0.684 → çözünürlük +0,010). Ensemble tavanda: v16+v17+v18+v19 0.7065, v17+v18 0.705 → paket değişmedi (`submissions/ensemble_results_v16_v19.csv`); v19 ONNX scratchpad `models_clean/v19`. **`train_v20`** = v15 (1024×512) + yalnız güvenilir meme etiketleri (kullanıcı kararı 6 Kasım: güvenli olmayan etiket kullanılmaz): tarafı bilinmeyen MSR BI-RADS 2 (w=0,5) ve iki taraflı kadranlı MSR 4/5 olguları eğitimden çıkarılır; holdout aynı (v15 ile A/B). `conisinsvemia` haftalık 30 saat GPU kotası doldu → `tunaispir/birads-train-v20` (yarışma verili, `conisinsvemia/birads-cache-v5n`) ~12:00 UTC gönderildi. Veri araştırması (`research_notes/Meme düzeyinde BIRADS 2 veri setleri/`): meme düzeyinde güvenilir BI-RADS 2 için tek gerçekçi kaynak VinDr-Mammo (PhysioNet kayıt+DUA, ~2338 BI-RADS 2 meme; kullanıcının hesap açması gerekir); MG_YARISMA test etiketi 1-2 / 4-5 gruplu (ince sınıf yok); CDD-CESM küçük (~99 BI-RADS 2). **v20 bitti (6 Kasım ~16:30 UTC):** 3968 belirsiz BI-RADS 2 + 128 iki taraflı 4/5 meme çıkarıldı (eğitim sınıf 2: mammomx 589, msr 536, lumina 162). Holdout son ep 0.58 (v15 0.644). Yalnız güvenilir holdout memelerinde (1:252, 2:26, 4:160, 5:195; sınıf 2 çok az → gürültülü) dengeli Sinkhorn: v15 0.731, v16 0.748, v17 0.747, v20 0.725; belirsiz-2 olgularda olgu düzeyi 2 duyarlılığı v15 0.66, v16 0.78, v20 0.58 → **güvenilmeyen etiketleri atmak kazandırmadı** (sınıf 2 sinyalinin çoğu kayboldu); onları olgu düzeyi MIL ile kullanmak (v16) en iyisi. VinDr (`tunaispir/vindr-png`, meme düzeyinde güvenilir ~2337 BI-RADS 2) MIL'li tarifle eklenecek; kullanıcı kernel'i arayüzden Save & Run All ile çalıştırmalı (CLI push'u Kaggle Secret'a erişemiyor). **VinDr (7-8 Kasım):** Kaggle Secret'lı kernel'ler (`vindr_png*`) güvenilmez çıktı (CLI push'u secret okuyamıyor, etkileşimli oturum çıktıları kayboldu); kullanıcı `tools/vindr_yerel.py` ile kendi bilgisayarında indiriyor (wget.exe, `--n1 0 --parca i/3`, `--yukle`). Private dataset `tunaispir/vindr-mammo-png` (8 Kasım 17:29): 2928 PNG = tam meme BI-RADS 2: 969, 4: 381, 5: 113 (4/5 tamam, 2 ~%41). **`train_v21`** = v16 (MIL, 1024×512, seed 42) + VinDr (`add_vindr`, `use_vindr=True`), `tunaispir/birads-train-v21` 8 Kasım ~17:45 UTC gönderildi; v16 (0.684) ile A/B. **v21 bitti (23:33 UTC):** VinDr 1463 meme (2:969, 4:381, 5:113) eklendi; en iyi ep7 0.669, dengeli Sinkhorn 0.687 vs v16 0.684 → +0,003, gürültü; ensemble'a katkı yok (v17+v18 0.705 en iyi, v16+v21+v17+v18 0.697; `submissions/ensemble_results_v16_v21.csv`). VinDr'nin kalan ~%59 BI-RADS 2'si gelince tekrar denenebilir; kazanç beklentisi düşük. **`train_v22`** = v21 + VinDr dataset'in 9 Kasım 03:43 sürümü (1,04 GB, ~6700 PNG) + önbellek `tunaispir/birads-cache-v5` (v21'deki 70 dk yeniden hesaplama hatası düzeltildi); `tunaispir/birads-train-v22` 9 Kasım gönderildi, v21/v16 ile A/B. **v22 bitti (9 Kasım ~09:30 UTC):** önbellek doğru okundu (41110/44924 hazırdan); VinDr 1907 meme (2:1411, 4:381, 5:113); en iyi ep8 0.664; dengeli Sinkhorn 0.683 (v21 0.687, v16 0.684) → VinDr kazandırmadı. v22+v17+v18 0.709 (v17+v18 0.705, gürültü; `submissions/ensemble_results_v16_v22.csv`). Yarışma 9 Kasım 05:00 UTC'de kapandı; gönderilecek dosya `submissions/final_v21_sinkhorn.csv` (v21, kullanıcı elle yükledi). **Final paket (9 Kasım):** `paket/birads_temiz_v17v18v22.zip` (git dışı; private dataset `tunaispir/birads-temiz-v17v18v22`), dengeli holdout 0,709; v22 ONNX kernel test olasılıklarıyla birebir eşleşti. **Çalışan tahmin hattı:** `src/export_onnx.py --ckpt model.pt --config config.json [--pool gap+attnmil] --out models/<ad>/`, `infer.py --model a/model.onnx --model b/model.onnx` (ya da `models/*/model.onnx`) ensemble + Sinkhorn; v6 ile doğrulandı (FP32+TTA kernel'le 6e-4 fark). **INT8 kullanma** (0,2'ye varan fark). CPU hızı ~1 sn/örnek/model (TTA'lı). **Yedek çalışan model (5 Kasım 17:20):** v6 + v7(TTA) + v8(TTA'sız) ONNX FP32, kernel olasılıklarıyla 5e-4–1,3e-3 farkla doğrulandı; dengeli holdout F1 **0,713**. ⚠ INbreast'li (kural 2) → yalnız yedek; temiz modeller (v15+) gelince değiştirilecek. ONNX'ler scratchpad `models_fb/` (repoda değil; `tunaispir/birads-train-v6/7/8` çıktılarından `export_onnx.py` ile yeniden üretilir, v8 config'inde `tta=false`). Kullanıcı kararı (5 Kasım): hiçbir kernel private yapılmayacak. ⚠ **`veyselispir` hesabına erişim 5 Kasım ~17:00'de kayboldu** (token reddediliyor): v9–v14 ağırlıkları kayıp; olasılıklar/loglar `runs/` altında saklı (sızıntı listesi `runs/leak_cases_cos097.txt`). ⚠ Mevcut v6–v12 hepsi INbreast'li → final ensemble INbreast'siz modellerle yeniden kurulmalı; PL de INbreast'siz modellerin tahmininden üretilmeli. `cache_v5`/`cache_v8` önbelleği INbreast PNG'leri içeriyor ama v13 onları okumaz.
   **Araştırma 2 (4 Kasım gece, `reports/BIRADS ek veri ve pseudo label.md`):** ⚠ kullandığımız INbreast kopyası `orvile/...` resmi değil (kural 2) → final modelde çıkarılmalı/resmi kaynakla değiştirilmeli (kullanıcıya soruldu). Ek veri: KAU-BCMD (resmi Kaggle `asmaasaad/...`, CC0, ama BI-RADS 2 yok, 4/5 az), CDD-CESM (TCIA CC BY, Aspera), RDBMC (Kaggle CC BY, 448 meme, yükleyici doğrulanmadı), BMCD (Zenodo, küçük), EMBED Open (lisans özel, okunmadı) → hiçbiri büyük kazanç vaat etmiyor. BI-RADS 2 karşı meme gürültüsü hipotezi: `breast_rows` zaten taraf bilgisi olan 2'lerde (373 olgu) yalnız bulgulu memeyi, olmayanlarda (2223) iki memeyi w=0,5 alıyor. Okuyucu kappa'sı 0,28–0,37 → 1↔2 ve 4↔5 hatalarının bir kısmı etiket gürültüsü; gerçekçi tavan dengeli ~0,73–0,75.
   `birads-train-v6`'yı izle (`timeout 60 kaggle kernels logs -f tunaispir/birads-train-v6`): RAM satırları büyüyor
   mu, holdout F1 v4'ü geçiyor mu? 0684 üyeleri (`tunaispir/mertmetinmodel`) ensemble adayı.
4. Sonraki adaylar: v3+v4+v5(+v6) olasılık ensemble'ı; test 200'er dengeli olduğu için dengeli atama (Hungarian, v3'te
   75 tahmini değiştiriyor); daha büyük backbone / 5-fold; test görüntüleriyle pseudo-label.

## Gönderim kararı (3 Kasım 2026)

**Son modele kadar yarışmaya hiçbir gönderim yapılmaz** (kullanıcı kararı). Model seçimi yalnız holdout ile.
Yarışma hâlâ gönderim kabul ediyor (LB'de 2-3 Kasım gönderimleri var). Public LB (3 Kasım): Çitlembikler 0.777,
Mert1250bk 0.661. Çitlembikler'in paylaştığı notebook eğitimsiz; gerçek modeli gizli. Sızıntı raporuna göre
800 test örneğinin 545'inin MSR'de neredeyse aynı kopyası var (cos≥0.97) → örtüşmeyi çıkarmayan modeller LB'de şişer;
biz çıkarıyoruz (kural 1/3).

**9 Kasım öğleden sonra — `alphanzcan/teknolig-birads` ETİKETSİZ:** `sample_submission.csv` 1300 satırın hepsi `birads=1` (şablon); README "325'er" diyor ama etiket dosyası yok. → `birads-eval-teknolig` sonucu (F1 0,108) anlamsız; `train_v23` (teknolig'i 1 diye öğrenir) geçersiz, kullanıcı Kaggle arayüzünden iptal etmeli (CLI'da cancel yok). Sızıntı ölçümü geçerli: 1300 örneğin 896'sı MSR eğitim görüntüleriyle cos≥0,97 (set büyük ölçüde MammosighTR).
