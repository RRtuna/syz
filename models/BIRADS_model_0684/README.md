# BIRADS_model_0684

4 üyeli olasılık ortalaması ensemble'ı. Bu kartı kullanıcının paylaştığı özetten yazdım (3 Kasım 2026).
Ağırlık dosyaları repoda yok: Kaggle dataset `tunaispir/mertmetinmodel` (`b5.pt`, `f02.pt`, `f03.pt`, `f03b.pt`,
`tahmin.py`, Mammo-CLIP'in `efficientnet_custom.py` kodu, `submission_0684.csv`). İçerik 3 Kasım'da incelendi (aşağıda).

| Özellik | Değer |
|---|---|
| Tür | 4 modelin olasılık ortalaması |
| Girdi | Aynı memenin CC ve MLO görüntüleri, 768×460 piksel, gri tonlu |
| Çıktı | BI-RADS 1 / 2 / 4 / 5 |
| Başlangıç ağırlıkları | Mammo-CLIP (UPMC), mamografi üzerinde önceden eğitilmiş EfficientNet kodlayıcı |
| Mimari | İki görünüm aynı kodlayıcıdan geçer, özellikler birleştirilir (concat), ardından Dropout 0,5 ve 4 sınıflı doğrusal katman |
| Skor | Kaggle public LB **0,684**. Ayrılmış MammosighTR doğrulaması (1.080 dengeli örnek): 0,637 |

## Üyeler

| Üye | Kodlayıcı | Eğitim verisi | Eğitilen kısım | Epoch | Seed | Doğrulama F1 |
|---|---|---|---|---|---|---|
| b5 | EfficientNet-B5 | VinDr + LUMINA + Mammo-MX + MammosighTR (×3 ağırlık) | Son %40 | 14 | 0 | 0,634 |
| f03 | EfficientNet-B2 | VinDr + LUMINA + Mammo-MX + MammosighTR (×3) | Son %70 | 12 | 4 | 0,629 |
| f02 | EfficientNet-B2 | Yalnız MammosighTR | Son %80 | 12 | 6 | 0,635 |
| f03b | EfficientNet-B2 | Yalnız MammosighTR | Son %70 | 12 | 7 | 0,635 |

Yalnız MammosighTR ile eğitilen modellerin eğitim kümesi 14.567 meme çifti: BI-RADS 1 7.158, 2 4.163,
4 1.505, 5 1.741. Testle çakışan 451 hasta bu kümeden çıkarıldı.

## Eğitim ayarları (dört üyede ortak)

- Optimize edici: AdamW. Öğrenme oranı kodlayıcıda 1e-4, sınıflandırma katmanında 1e-3. Ağırlık azaltma 0,01.
- Öğrenme oranı planı: OneCycle, ilk %10 ısınma.
- Kayıp: çapraz entropi, etiket yumuşatma 0,05.
- Yığın: etkin yığın 24 (4×6 veya 6×4 gradyan biriktirme). Karışık hassasiyet (fp16).
- Örnekleme: her epoch 4.000 çift, ağırlıklı rastgele seçim. Her sınıfın ağırlığı eşit. Sınıf içinde her kaynağın
  payı eşit, MammosighTR'ninki ×3.
- Batch normalization: istatistikler sabit tutuldu, eğitimde güncellenmedi.
- Veri artırma:
  - Geometrik: ±10° döndürme, 0,9–1,15 ölçek, ±%8 kaydırma, dikey çevirme.
  - Yoğunluk: gamma 0,6–1,6, kontrast ±%25, parlaklık ±0,08, %30 olasılıkla gürültü.

## Ön işleme

1. Polarite düzeltme: arka plan parlaksa görüntü ters çevrilir.
2. Meme bölgesine kırpma.
3. Meme sol tarafa yönlendirilir.
4. Kontrast normalizasyonu: yüzde 1 ile 99,5 … *(ekran görüntüsünde kesik; kalan adımlar eksik)*

Bu ön işleme `src/preprocess.py` ile aynı değil (çözünürlük 768×460, `train_v3`'te 1024×512). Ensemble'da her
model kendi ön işlemesiyle çalıştırılmalı.

## Dataset incelemesi (3 Kasım 2026)

- **Mimari (`tahmin.py`, `FT`):** `EfficientNet.from_name("efficientnet-b2"/"b5")` (Mammo-CLIP'in efficientnet_pytorch
  kopyası; static padding, 260/456 px'e göre). Gri görüntü 3 kanala `expand` edilir; CC ve MLO aynı kodlayıcıdan
  geçer, havuzlanmış özellikler `view(b, -1)` ile birleştirilir (B2: 2×1408 = 2816, B5: 2×2048 = 4096) →
  `Dropout(0.5)` → `Linear(·, 4)`. Ara MLP yok (bizim v3–v6'da `Linear(2d, 512) → GELU → Dropout → Linear(512, 4)`).
- **Ağırlıklar:** düz `state_dict`, `torch.load(weights_only=True)` ile açılıyor. B2 7,7 M, B5 28,4 M parametre.
- **Başlangıç = v6 ile aynı checkpoint:** f02/f03/f03b'nin donuk katmanları Mammo-CLIP `b2-model-best-epoch-10`
  image_encoder'ı ile bit düzeyinde aynı. Donuk kısım: f02'de stem + blok 0–3, f03/f03b'de stem + blok 0–5.
  BN running istatistikleri değişmemiş (sabit BN doğrulandı).
- **Girdi:** 768×460, normalizasyon (x/255 − 0,31) / 0,25. Ön işleme bizimkinden farklı: kontrast yüzdelikleri
  kırpmadan sonra yalnız ön plan pikselinden (>12), görüntü dikeyde ortalanır.
- **TTA:** yorumda "yatay çevirme" yazıyor ama `t.flip(3)` [B, V, C, H, W]'de H eksenini, yani dikey çevirmeyi
  yapıyor. Bu eğitimdeki dikey çevirme artırımıyla tutarlı, hata değil.
- **Sınıf dengeleme:** üye ortalamasından sonra her sınıfın toplam olasılığı eşitlenir (test 200'er dengeli;
  100 örnekten azsa kapanır). `submission_0684.csv` dağılımı: 1: 233, 2: 153, 4: 238, 5: 176.
- **VinDr:** BENIOKU'ya göre PhysioNet'ten (resmi kaynak) → kural 2 açısından sorun yok (beyana dayalı).
- **Sızıntı:** testle eşleşen 451 MSR hastası ORB + RANSAC görüntü eşlemesiyle çıkarılmış. Bizim kontrolümüz
  (küçük resim kosinüs ≥0,97) 608 olgu buluyor; iki liste karşılaştırılmadı.
- **LB 0,684 public kısımda (~160 örnek):** gürültülü, holdout'la birlikte değerlendirilmeli.

## Açık sorular / uyarılar

- **Sızıntı (kural 1):** 451 hasta çıkarılmış. Bizim kontrolümüz (cos≥0,97) 608 olgu buldu. Eşik/yöntem
  farklıysa LB 0,684 şişmiş olabilir. Ayrıca VinDr/LUMINA/Mammo-MX'li üyelerde hangi temizliğin yapıldığı belirsiz.
- Doğrulama kümesi `train_v3` holdout'undan farklı (1.080 dengeli örnek vs 1.181 meme). Skorlar doğrudan
  karşılaştırılamaz.
- Mammo-CLIP ağırlıklarının kaynağı ve lisansı kontrol edilmeli.
