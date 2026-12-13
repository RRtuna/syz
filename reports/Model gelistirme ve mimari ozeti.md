# SYZ BI-RADS modelleri: geliştirme süreci ve mimari (7 Kasım 2026)

Görev: mamografiden meme düzeyinde BI-RADS 1/2/4/5 sınıflandırması, metrik Macro F1. Girdi bir memenin iki görünümü (CC + MLO). Yarışmada eğitim verisi yok; yalnız 800 test örneği var (sınıflar 200'er dengeli). Bu yüzden eğitim tamamen harici veriyle yapıldı ve model seçimi yalnız kendi doğrulama setimizle.

## 1. Veri

| Kaynak | Meme | Not |
|---|---|---|
| MammosighTR (MSR, Sağlık Bakanlığı, resmi) | ~13 bin | BI-RADS 1 ~3350, 2 ~5500, 4 ~1930, 5 ~2260. Etiket **olgu (hasta) düzeyinde** |
| Mammo-MX (Zenodo, CC BY 4.0) | 2205 | B1, B4, B5, B2 parça VII |
| LUMINA (Kaggle) | 436 | iki taraflı (BILATERAL) satırlar L ve R'ye açıldı |
| INbreast | kullanılmadı (v13+) | elimizdeki kopya resmi kaynak değildi, kural 2 |
| VinDr-Mammo (PhysioNet) | indirme sürüyor | meme düzeyinde BI-RADS; ~2337 BI-RADS 2 meme |

**Olgu etiketinden meme etiketine:** BI-RADS 1 olgusunda iki meme de 1. BI-RADS 4/5 olgusunda yalnız bulgulu meme (`quad_R`/`quad_L` sütunlarından), karşı meme etiketsiz sayılıp kullanılmaz. BI-RADS 2'de bulgunun tarafı çoğunlukla bilinmiyor (olguların ~%81'inde kadran yok): iki meme de ağırlık 0,5 ile alınır.

**Sızıntı önlemi:** yarışma görüntüleri büyük ihtimalle MSR arşivinden. Küçük resim kosinüs benzerliği ≥ 0,97 olan harici olgular (606 olgu) eğitimden çıkarıldı. Aynı hastanın tüm görüntüleri aynı tarafta (olgu kimliğinin md5 hash'ine bağlı %10 holdout, 1107 meme, tüm sürümlerde aynı).

## 2. Ön işleme (`src/preprocess.py`, eğitimde ve tahminde ortak)

Ters (beyaz arka planlı) görüntüyü düzelt → yüzdelik germe → eşikle meme maskesi + en büyük bileşen (yazı ve etiketler dışarıda kalır) → sınırlayıcı kutuyla kırp → göğüs duvarı solda olacak şekilde çevir → 1024×512 (v17/v19'da 1280×640). DICOM'lar 8-bit PNG'ye (uzun kenar 1536) dönüştürülüp saklanır; ön işleme önbelleği ayrı bir CPU kernel'inde üretilir.

## 3. Mimari

```
CC  (1×H×W) ─┐                         ┌─ GAP(CC)  ─┐
             ├─ ortak EfficientNet-B2 ─┤            ├─ birleştir (3×1408) → Linear 512 → GELU → Dropout 0,3 → Linear 4
MLO (1×H×W) ─┘   (Mammo-CLIP başlangıç)└─ GAP(MLO) ─┘
                                        └─ iki görünümün 4. aşama jetonları → kapılı dikkat-MIL ─┘
```

- **Kodlayıcı:** timm `tf_efficientnet_b2`, tek kanallı girdi, iki görünüm aynı ağırlıkları paylaşır (siyam). Başlangıç ağırlığı Mammo-CLIP B2 (mamografi görüntü-rapor ön eğitimi; lisans CC BY-NC-SA 4.0, yalnız ticari olmayan araştırma). Checkpoint, kod çalıştırmayan izin listeli bir unpickler ile okunur.
- **Baş (v6–v14):** iki görünümün küresel ortalama havuzu (GAP) birleştirilip MLP.
- **Baş (v15 ve sonrası):** GAP(CC) ⊕ GAP(MLO) ⊕ ortak **kapılı dikkat-MIL** (iki görünümün 4. aşama jetonları tek torbada, tanh·sigmoid kapılı dikkat) → MLP. Amaç küçük bulguları (kitle, kalsifikasyon) seçici ağırlıklandırmak.
- **Kayıp:** etiket yumuşatmalı (0,05) çapraz entropi, örnek ağırlığıyla. **v16 ve sonrası:** tarafı bilinmeyen BI-RADS 2 olgusunun iki memesi aynı batch'te tek birim; olgu düzeyi kayıp `−log[(p1L+p2L)(p1R+p2R) − p1L·p1R]` ("iki memeden en az biri 2"). Örnekleme birim düzeyinde sınıf dengeli.

## 4. Eğitim tarifi

AdamW (kodlayıcı LR 1e-4, baş 1e-3, weight decay 0,01), OneCycle (ilk %10 ısınma), fp16, batch 8, BN istatistikleri donuk. 10–12 epoch (1280×640'ta gradient checkpointing). Artırma: ±10° döndürme, ölçek 0,9–1,1, kaydırma, gama, parlaklık/kontrast, üst-alt çevirme (göğüs duvarı solda kalır). Tahminde üst-alt çevirme TTA'sı (doğrulamada yararına göre açılır). Eğitim Kaggle T4 GPU'da; bir 1024×512 modeli ~4–5 saat, 1280×640 ~8 saat.

## 5. Nasıl geliştirdik (dengeli Sinkhorn Macro F1, aynı 1107 memelik doğrulama)

| Sürüm | Değişiklik | F1 |
|---|---|---|
| v3/v4 | EfficientNet-B2 ImageNet, 1024×512 (v4: 16 epoch) | 0,685 / 0,671 |
| v6 | Mammo-CLIP başlangıcı, BN donuk, ayrı LR | 0,699 |
| v7 | + ağırlık EMA | 0,684 |
| v8 | 1280×640 | 0,687 |
| v9 | + yoğunluk yardımcı başı + EMD kaybı | 0,672 (kazandırmadı) |
| v11/v12 | + test pseudo-label (ensemble öğretmenden), 2 tur | 0,689 / 0,709 |
| v13 | INbreast'siz, PL'siz | 0,678 |
| v14 | + tek öğretmenden PL | 0,676 (kazandırmadı) |
| v15 | + kapılı dikkat-MIL havuzlama | 0,676 (kazandırmadı) |
| v16 | + olgu düzeyi MIL kaybı | 0,684 |
| v17 | v15 tarifi, 1280×640 | **0,697** |
| v18 | v16 tarifi, farklı tohum | 0,687 |
| v19 | v16 tarifi, 1280×640 | 0,694 |
| v20 | belirsiz BI-RADS 2 ve iki taraflı 4/5'i eğitimden çıkar | düştü (~0,58 son epoch) |

**İşe yarayanlar:** Mammo-CLIP başlangıcı, pseudo-label (yalnız çok modelli güçlü öğretmenle), yüksek çözünürlük (temiz tarifte +0,01–0,02), olgu düzeyi MIL, ensemble. **Yaramayanlar:** EMA, yoğunluk başı + EMD, 16 epoch, dikkat-MIL tek başına, zayıf tek öğretmenden PL, belirsiz etiketleri atmak (sınıf 2 sinyalinin çoğu kayboluyor).

## 6. Son işlem ve ensemble

Test sınıfları dengeli olduğu için olasılıklar **Sinkhorn** ile sınıf toplamları eşit olacak şekilde ölçeklenir (`infer.py`'de ≥100 örnekte otomatik). Holdout'a uydurulmuş sınıf çarpanları aşırı uyum yaptığı için kullanılmıyor. Modeller olasılık ortalamasıyla birleştirilir. Çıkarım FP32 ONNX ile CPU'da (~1 sn/örnek/model); INT8 olasılıkları 0,2'ye kadar kaydırdığı için kullanılmıyor.

## 7. Güncel durum

| Paket | F1 (dengeli) | Not |
|---|---|---|
| `birads_temiz_v17v18.zip` | **0,705** | INbreast'siz, kurallara uygun, güncel |
| `birads_temiz_v15v16.zip` | 0,694 | önceki temiz paket |
| `birads_yedek_v6v7v8.zip` | 0,713 | INbreast'li (resmi olmayan kopya), yalnız yedek |

Ensemble tavanda: 4 temiz model birlikte 0,7065, v17+v18 0,705.

## 8. Sınırlar

- **Ölçüm gürültüsü ±0,01:** aynı tarifin farklı tohumları 0,02'ye kadar ayrışıyor; sınıf başına ~170–250 meme var. 0,005'lik farklar yorumlanmamalı.
- **Gerçek test skoru bilinmiyor:** yarışmaya hiçbir gönderim yapılmadı (karar: son modele kadar). Doğrulama MSR'den; yarışma testinin dağılımı farklı olabilir.
- **Hata yapısı:** hatanın çoğu BI-RADS 2'nin 1 olarak tahmini (2→1) ve 4↔5. İkisi de etiket gürültüsüyle ilgili: okuyucular arası uyum düşük (kappa 0,28–0,37) ve BI-RADS 2 etiketinin tarafı çoğunlukla bilinmiyor. Gerçekçi tavan ~0,73–0,75.
- **Lisans:** Mammo-CLIP başlangıcı yalnız ticari olmayan kullanım için. VinDr PhysioNet sözleşmesi verinin paylaşılmasını yasaklıyor; dataset private kalmalı.

## 9. Sıradaki adımlar

1. VinDr'nin meme düzeyinde güvenilir ~2337 BI-RADS 2 memesini v16 tarifine eklemek (indirme sürüyor).
2. Temiz ensemble'dan pseudo-label ile yeniden eğitim (yarışma test görüntüsü gerektiği için yalnız `tunaispir` hesabında).
3. Daha yüksek çözünürlükte (1536×768) kısa ince ayar ve 1280×640'ta ek ensemble üyeleri.
