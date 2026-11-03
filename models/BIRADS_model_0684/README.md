# BIRADS_model_0684

4 üyeli olasılık ortalaması ensemble'ı. Bu kartı kullanıcının paylaştığı özetten yazdım (3 Kasım 2026).
Ağırlık dosyaları repoda yok. Kaggle dataset'e yüklenecek: `tunaispir/birads-model-0684` (henüz doğrulanmadı).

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

## Açık sorular / uyarılar

- **VinDr kaynağı (kural 2):** b5 ve f03'ün eğitiminde VinDr var. Projede VinDr kullanılmıyor ve VinDr'nin Kaggle
  PNG kopyaları yasak. Veri resmi PhysioNet DICOM'larından gelmiyorsa bu iki üye çıkarılmalı. Kalan ensemble
  f02 + f03b olur.
- **Sızıntı (kural 1):** 451 hasta çıkarılmış. Bizim kontrolümüz (cos≥0,97) 608 olgu buldu. Eşik/yöntem
  farklıysa LB 0,684 şişmiş olabilir. Ayrıca VinDr/LUMINA/Mammo-MX'li üyelerde hangi temizliğin yapıldığı belirsiz.
- Doğrulama kümesi `train_v3` holdout'undan farklı (1.080 dengeli örnek vs 1.181 meme). Skorlar doğrudan
  karşılaştırılamaz.
- Mammo-CLIP ağırlıklarının kaynağı ve lisansı kontrol edilmeli.
