# TEKNOFEST 2023/2024/2025 mamografi verisi ve MammosighTR üzerinde BI-RADS çalışmaları: makale/repo kataloğu, mimariler, sonuçlar

Kapsam notu (5 Kasım 2026):
- RSNA tam metni (pubs.rsna.org) bu oturumda da 403 verdi; PMC'de tam metin yok, PubMed'de yalnız "Just Accepted" özeti var. MammosighTR ayrıntıları bu yüzden ikincil kaynaklardan geliyor: HealthManagement özeti, açık veri portalı, MAM-CLIP veri kartı ve 2024 şartnamesi.
- Google Scholar, YÖK Tez ve IEEE Xplore (SIU) doğrudan sorgulanamadı. Arama motoru, Semantic Scholar (atıf listesi; anahtar kelime aramasında 429), Europe PMC, arXiv API, GitHub ve Kaggle listeleri kullanıldı.
- Önceki notlarda olanlar burada tekrarlanmadı: ardabakici PDR'ı (EffNet-B3, 4 görüntü mozaiği), LayerLords 2024 (YOLOv8s kırpma + YOLO-cls 512), finalist ortalama F1'leri, kappa 0,85/0,74/0,81, MAM-CLIP Tablo 2 özeti. Yalnız yeni ayrıntılar ve düzeltmeler eklendi.
- Etiketler: "olgu" = hasta/muayene (4 görüntü), "meme" = tek taraf CC+MLO, "görüntü" = tek görünüm.

## 1. Bu Türk verisini (TEKNOFEST 2023 / MammosighTR / TEKNOFEST 2024) kullanan çalışmalar: makale makale katalog

### Takeaway
Bu veride BI-RADS sınıflandırması yapan hakemli çalışma sayısı çok az. İki önemli kaynak var:
- **MAM-CLIP** (arXiv, 2026). Görüntü düzeyi, 3 sınıfta macro F1 ~0,70–0,71.
- **huseyincavusbi/mammosightr** (GitHub, 1 Kasım 2026). Resmi 2.000 olguluk YARISMA testinde olgu düzeyi 3 sınıf macro F1 0,630.

Diğerleri ikincil: bir dedektör kıyas makalesi (CMES 2026, ince ayarsız, ikili 1-2/4-5), bir yoğunluk dış doğrulaması (LoRSA) ve birkaç öğrenci reposu.

Ortak bulgular:
- 4-5 ile 1-2'yi ayırmak kolay (resmi testte 4-5 F1 ~0,90). Zor kısım BI-RADS 0 ve grup içi ayrım.
- Hiçbir çalışma 1↔2 ya da 4↔5 için sayı raporlamıyor. Bizim 4 sınıflı, meme düzeyi, dengeli ~0,70–0,715'imizle doğrudan kıyaslanabilir bir sonuç yok.

### Cited Findings

**A. huseyincavusbi/mammosightr: "Case-level BI-RADS/density/quadrant benchmark" (GitHub, güncelleme 1 Kasım 2026, resmi yarışma gönderimi değil)**

Veri ve görev:
- Eğitim: EGITIM1+EGITIM2 = 10.740 olgu / 42.074 görüntü. Test: resmi YARISMA = 2.000 olgu / 8.000 görüntü. Toplam 12.740 olgu / 50.074 görüntü. — [README](https://github.com/huseyincavusbi/mammosightr)
- Görev olgu düzeyinde: BI-RADS 3 sınıf (0 / 1-2 / 4-5), yoğunluk A–D ve kadran (taraf doğruluğu). Skor TEKNOFEST 2023 formülünü taklit ediyor: `0,70·BI-RADS + 0,15·yoğunluk + 0,15·kadran`, BI-RADS yanlışsa yardımcılar sıfırlanıyor. — [README](https://github.com/huseyincavusbi/mammosightr)

Mimari:
- Donuk ConvNeXt-small kodlayıcı: MAM-CLIP'in bu veride ince ayarlanmış `convnext_small_ftune.pth` ağırlığı. Her görünüm için 768 boyutlu tek özellik.
- Hiyerarşik dikkat-MIL: görünüm → meme tarafı → olgu.
- Üç baş: BI-RADS, yoğunluk, kadran. Kayıp kapılı, ağırlıklar 0,70/0,15/0,15.
- AdamW, lr 1e-3, 5 epoch, batch = 1 olgu.
- Gönderilen model: 3 tohumlu "logit soup".
- YARISMA DICOM'ları "klasik" yöntemle 768×1024'e işlenmiş (8.000 görünüm, 0 hata).
- Kaynak: [README](https://github.com/huseyincavusbi/mammosightr)

Sonuçlar [3 sınıf 0/1-2/4-5, olgu düzeyi, resmi YARISMA n=2000, 4-fold CV ortalaması]:
- BI-RADS macro-F1 0,630 ± 0,012; yoğunluk macro-F1 0,731 ± 0,007; kadran taraf doğruluğu 0,675 ± 0,001; kapılı skor 0,641 ± 0,008. — [README](https://github.com/huseyincavusbi/mammosightr)
- Sınıf bazında F1 [BI-RADS 0, 1-2, 4-5], fold'lara göre — [cv4_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/cv4_metrics.json):
  - Fold 1: [0,396, 0,579, 0,871]
  - Fold 2: [0,421, 0,598, 0,911]
  - Fold 3: [0,381, 0,615, 0,899]
  - Fold 4: [0,406, 0,568, 0,912]
  - Aynı fold'ların iç doğrulamasında (fold-1 val, n=2.685 olgu): [0,707, 0,892, 0,950], macro 0,850. Yani ~0,22 puanlık iç/dış fark; düşüş en çok 1-2 (0,89 → ~0,58) ve 0 (0,71 → ~0,40) sınıflarında.

Ablation'lar (hepsi YARISMA, 3 sınıf):
- **Olgu düzeyi MIL ve görüntü düzeyi:** 0,630 ile 0,501 macro-F1. Görüntü düzeyi taban modeli aynı görünüm özellikleri üzerinde 10 epoch eğitilmiş. Görüntü düzeyi sınıf F1'leri [0,378, 0,513, 0,612]. — [README](https://github.com/huseyincavusbi/mammosightr); [image_level_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/image_level_metrics.json)
- **Donuk ve kısmi ince ayar:** Kapılı skor 0,641 ile 0,582. İnce ayar son aşamayı 1.200 dengeli olguda 3 epoch eğitiyor ve testte BI-RADS macro 0,538 veriyor; 1-2 F1'i 0,284'e düşüyor. — [finetune_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/finetune_metrics.json)
- **Kayıp:** CE soup 0,6286, EMD soup 0,6244. Doğrulamada logit bias kalibrasyonu sonrası: CE 0,6352, EMD 0,6257. EMD kazandırmamış; yoğunlukta EMD çöküyor (macro 0,357). — [improve_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/improve_metrics.json)
- **Sınıf ağırlığı ("push", BI-RADS ağırlıkları [1,64, 0,81, 0,87]) + bias/τ ayarı:** 0,6226 → 0,6378 (5 tohum soup'unun ayarlanmış hali). — [push_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/push_metrics.json)
- **Soup boyutu:** 3, 5 ve 8 tohum ayarlı halde 0,6279 / 0,6378 / 0,6277 veriyor, yani gürültü ~±0,005. — [combined_soup_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/combined_soup_metrics.json)
- **İki kodlayıcılı ensemble (1536 boyut):** 0,6148, kalibreli 0,6209. Tek soup'tan kötü. — [ensemble_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/ensemble_metrics.json)
- **Tam başlar (8.055 olgu, tek tohum):** 0,6196. **1.200 olguluk alt küme:** 0,6127. Yani 6,7 kat veri yalnız +0,7 puan getirmiş (donuk özellik + küçük baş rejiminde). — [full_heads_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/full_heads_metrics.json); [track_a_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/track_a_metrics.json)

YARISMA'nın sınıf dağılımı (görüntü düzeyi "true_counts", 0 / 1-2 / 4-5): 1.380 / 3.036 / 3.584. İç doğrulamada (fold-1 görüntüleri): 1.326 / 7.126 / 2.049. — [image_level_metrics.json](https://github.com/huseyincavusbi/mammosightr/blob/main/reports/image_level_metrics.json)

Lisans: Repo MIT; veri CC BY-NC 4.0. Ham veri kopyası HF'de `huseyincavus/MammosighTR`. — [README](https://github.com/huseyincavusbi/mammosightr)

**B. MAM-CLIP (Gulluk & Gevaert, arXiv 2605.19359, 19 Mayıs 2026).** Ayrıntılar §3'te.
- Görüntü düzeyi, görünüm füzyonu yok, 4-fold CV.
- ConvNeXt, 1024×768 çözünürlük, YOLOX ile kırpma.
- 3 sınıf ({1,2}/{0}/{4,5}) macro F1: tüm veride 0,706 (VLM ön eğitimli) ile 0,700 (ImageNet).
- [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)

**C. Azgınoğlu, *CMES* 146(1), 2026, "A Comparative Benchmark of DL Architectures … Using the MammosighTR Dataset"** (Kayseri Üniversitesi; alındı 9 Kasım 2025, yayın 29 Ocak 2026)

Kurulum:
- 31 hazır (pretrained) dedektör, ince ayar yapılmadan değerlendirilmiş: YOLOv8/9/10/11 (n…x), YOLOv3, RetinaNet, FCOS, ATSS, VFNet, Faster/Cascade/Dynamic/Double-Head R-CNN, DETR, Deformable DETR. Modeller "DEM toolkit", MMDetection ve YOLO'dan alınmış. — [CMES tam metin](https://www.techscience.com/CMES/v146n1/65744/html)
- Veri: Dataset-1 = Eğitim-1 (3.979 hasta / 15.916 görüntü), Dataset-2 = test (2.000 hasta / 8.000 görüntü). Yoğunluk oranları: D1'de A/B/C/D %15,38 / 38,24 / 31,25 / 15,13; D2'de %12,45 / 41,75 / 35,65 / 10,15. — [CMES](https://www.techscience.com/CMES/v146n1/65744/html)
- Görev **ikiliye indirilmiş: BI-RADS 1-2 ile 4-5**. Eşik altı tespit negatif sayılıyor. Bir memede şüpheli bulgu varsa hasta pozitif. Eşik 0,25–0,9 arasında, evaluation setinin kendisinde Macro F1'e göre seçilmiş (yazarlar da "dataset-specific tuning" etkisini kabul ediyor). — [CMES](https://www.techscience.com/CMES/v146n1/65744/html)

Sonuçlar:
- Yalnız metindeki aralıklar mevcut; tablolar görüntü olduğu için model başı sayı çekilemedi.
  - Hasta düzeyi Macro F1: tek aşamalı ~0,80–0,83, iki aşamalı ~0,84–0,85 (özette 0,84–0,86), Deformable DETR ~0,83–0,85.
  - Meme düzeyi: D1'de ~%84–86, D2'de ~%83–85.
  - Tek aşamalı dedektörlerde recall >0,88.
  - Yanlışlar en çok B ve C yoğunluğunda.
  - [CMES](https://www.techscience.com/CMES/v146n1/65744/html)
- Makalede iç tutarsızlıklar var: hasta sayısı (12.740 ile 5.979) uzlaştırılmamış; iki aşamalı modellerin avantajı bir yerde %2–4, başka yerde %1–2. — [CMES](https://www.techscience.com/CMES/v146n1/65744/html)

**D. LoRSA (arXiv 2608.07749, 7 Ağustos 2026)**
- Parametre-verimli ince ayar (DINOv3-Base). Görev 4 sınıf **yoğunluk**. Kaynak alan VinDr-Mammo; MammosighTR yalnız resmi test bölümüyle görülmemiş dış alan olarak kullanılıyor. — [arXiv abs](https://arxiv.org/abs/2608.07749)
- MammosighTR dış test sonucu: doğruluk 0,6656, dengeli doğruluk 0,5011, macro-F1 0,5150, QWK 0,6855. En güçlü rakibe göre +2,15 puan macro-F1. BI-RADS sonucu yok. — [arXiv HTML](https://arxiv.org/html/2608.07749)

**E. T3murT/MammosighTR-BIRADS-Classification (GitHub, Haziran 2026)**
- YOLOv8m-cls, YOLO11m-cls ve EfficientNet-B0 karşılaştırması, 3 sınıf (0 / 1-2 / 4-5).
- Ön işleme: CLAHE, meme kırpma, 512×512.
- README'de "18.879 vaka" yazıyor. Bu sayı resmi 10.740/12.740 ile uyuşmuyor; muhtemelen görüntü ya da alt küme sayısı.
- Tek sayısal sonuç: YOLO11m-cls'de 4-5 recall'u %57,0 (YOLOv8m-cls'den %39 daha az parametreyle).
- [README](https://github.com/T3murT/MammosighTR-BIRADS-Classification); hazırlık notebook'u [Kaggle temurturan/mammosight-dataset-prep](https://www.kaggle.com/code/temurturan/mammosight-dataset-prep)

**F. Kaggle "DemoSYZ" (alphanzcan, 29 Ekim 2026; bizim yarışmanın, `cicekli-yapay-zeka-ligi-bolum-1-birads-siniflandirma`, public notebook'u)**
- Veri: `gulluk/mammosightr-preprocessed` kopyasından sınıf başı 3.000 görüntü (BI-RADS 1/2/4/5), StratifiedGroupKFold (hasta grubu).
- Model: ResNet-18 ImageNet, tek görüntü 384×384, sınıf ağırlıklı CE, AdamW 1e-4, 100 epoch.
- Doğrulama macro-F1 (4 sınıf, görüntü düzeyi), çıktısı görünen 25–88. epoch'larda 0,449–0,519 arasında dalgalanıyor. İlk epoch'ların çıktısı kesik.
- Sızıntı kontrolü yok.
- [Kaggle kodu](https://www.kaggle.com/code/alphanzcan/demosyz) (yalnız metin olarak okundu).

**G. TR-BI-RADS (Ülgü, Zalluhoğlu, Birinci, Yarbay, Sezer; *Neural Computing and Applications* 36(7):3699–3709, 2024)**
- Sağlık Bakanlığı ve Hacettepe kaynaklı yeni bir BI-RADS benchmark'ı. Bir CNN ve INbreast deneyleri var.
- Yazarların üçü (Ülgü, Birinci, Sezer) MammosighTR makalesinde de yazar.
- Veri kaynağı, boyutu ve sonuç sayıları erişilebilir sayfada yok.
- [Avesis](https://avesis.hacettepe.edu.tr/yayin/e2387745-595f-4a41-be10-28e217cc03c3/tr-bi-rads-a-novel-dataset-for-bi-rads-based-mammography-classification); [DOI](https://doi.org/10.1007/s00521-023-09251-z)

**H. Bu veriyi kullanmayan ya da BI-RADS modellemeyen, kontrol edilip elenen kaynaklar**
- JIIM 2026 "Node-Based Workflow Management System" (KoGa platformu, Kocaeli/Gazi). MammosighTR'ye atıf yapıyor ama BI-RADS modeli yok. — [PubMed 42745114](https://doi.org/10.1007/s10278-026-02305-3)
- MDPI *Mathematics* 2026 "Density-Aware Multi-Dataset … BI-RADS" (Mass-Bench). Veriler CBIS-DDSM, INbreast, VinDr ve DMID; Türk verisi yok. — [DOI](https://doi.org/10.3390/math14122080)
- DergiPark JAIHS 2026 "GPT-5.5 BI-RADS kalsifikasyon". Veri CBIS-DDSM; Türk verisi yok. — [PDF](https://dergipark.org.tr/en/download/article-file/6008484)

**I. Üçüncü taraf veri kopyaları (kural 2 açısından kullanılmamalı; resmi kaynak acikveri)**
- HF: [`gulluk/mammosightr-preprocessed`](https://huggingface.co/datasets/gulluk/mammosightr-preprocessed) (YOLOX ile kırpılmış PNG, görüntü düzeyi etiket, CC BY-NC 4.0); HF `huseyincavus/MammosighTR` (ham).
- Kaggle: [`huseyincavus/mamo-tr`](https://www.kaggle.com/datasets/huseyincavus/mamo-tr) (160 GB), [`akrambounenni/mammosightr-dataset`](https://www.kaggle.com/datasets/akrambounenni/mammosightr-dataset) (3,6 GB), [`orvile/mammosightr-dataset`](https://www.kaggle.com/datasets/orvile/mammosightr-dataset) (0,7 MB).
- Bu bilgiler Kaggle CLI listesinden ve HF/GitHub sayfalarından.

### Inferences
- **YARISMA test dağılımı (çıkarım):** 8.000 görünüm = 2.000 × 4 ve sayılar 4'ün tam katı. Olgu düzeyine çevrilince YARISMA ≈ 345 BI-RADS 0 / 759 BI-RADS 1-2 / 896 BI-RADS 4-5 olgu (%17 / 38 / 45). Eğitim kümesinde görüntülerin ~%20'si 4-5. Yani resmi test 4-5 açısından çok daha zengin. Aynı oran, test görüntü etiketlerinin olgu etiketi 4 görünüme kopyalanarak üretildiğini düşündürüyor. Eğitim tarafında ise MAM-CLIP kuralı kullanılmış: 4/5 olgunun karşı memesi BI-RADS 1 sayılıyor. Bu durumda "görüntü düzeyi 0,501 ile MIL 0,630" kıyası etiket tanımı farkıyla karışık; MIL'in kazancı abartılı olabilir.
- **"Büyük domain gap" (iç 0,825, test 0,641) büyük olasılıkla üç etkenin karışımı:**
  - (a) Kodlayıcı, MAM-CLIP tarafından aynı EGITIM verisinde etiketle ince ayarlanmış. İç doğrulama fold'u büyük ihtimalle kodlayıcının gördüğü görüntüler, bu yüzden iç skor şişik.
  - (b) Ön işleme uyuşmuyor: eğitimde YOLOX kırpmalı PNG'ler, YARISMA'da "klasik" ön işleme.
  - (c) Sınıf önseli kayıyor (yukarıdaki dağılım).
  - "Donuk özellik ince ayardan iyi" bulgusu da 1.200 olguluk küçük deneyle ve sızıntılı kodlayıcıyla elde edildi. Bizim tam ince ayar rejimimize genellenmemeli.
- **Bizim deneyimimizle tutarlı noktalar:**
  - EMD kazandırmadı (biz: v9).
  - Tohum soup gürültüsü ±0,005 (biz: tohum gürültüsü ~±0,01).
  - Doğrulamada logit bias kalibrasyonu yalnız +0,5…+1,5 puan getirdi. Bizde holdout'a uydurulmuş çarpan aşırı uydu, önsel tabanlı Sinkhorn kazandı.
  - Zayıf ikinci kodlayıcıyla ensemble kötüleşti. Ensemble'a girecek üyelerin tek başına da iyi olması gerekiyor.
- **Sızıntı uyarısı (kural 1):** MAM-CLIP'in `convnext_*_ftune.pth` ağırlıkları ve bunlara dayanan huseyincavusbi başları TEKNOFEST/MSR etiketleriyle eğitildi. Bizim test örneklerinin 545/800'ünün MSR'de kopyası var. Bu ağırlıkları başlangıç ya da ensemble üyesi yapmak, test görüntüsünün sınıfını dolaylı olarak dışarıdan almak olur. Örtüşenleri çıkaramadığımız için kullanılmamalı. Yalnız atlas üzerinde ön eğitilmiş `pretrain_convnext_*.ckpt` bu açıdan temiz, ama atlas kitaplarının lisansı belirsiz (§3).
- **Somut veri fırsatı (çıkarım):** Acikveri'deki `MG_YARISMA` (2.000 olgu; ~896 olgu 4-5, ~759 olgu 1-2) bizde hiç kullanılmıyor; CLAUDE.md'de yalnız Eğitim 1/2 var. Bu küme etiketli; huseyincavusbi ve CMES etiketleriyle değerlendirme yaptı. Etiketler 1/2/4/5 ayrımını da içeriyorsa:
  - Sızıntı kontrolünden sonra ~1.650 olgu ve yüzlerce ek 4/5 memesi eklenebilir (MSR'nin ~4.190 4/5 memesine göre kayda değer).
  - 4↔5 hatası için en doğrudan ek veri bu olur.
  - Ama önce iki şey kontrol edilmeli: (i) YARISMA etiket dosyası (Bilgi.zip ya da MG_YARISMA içi) ince BI-RADS içeriyor mu, (ii) bizim test örneklerimizden ne kadarı YARISMA'yla örtüşüyor.

### Gaps
- huseyincavusbi'nin YARISMA etiketlerini nereden aldığı (portal dosyası) ve bu etiketlerin ince BI-RADS (1 ile 2, 4 ile 5 ayrı) içerip içermediği doğrulanamadı.
- CMES tablolarındaki model başı sayılar okunamadı (tablolar görüntü). "DEM toolkit"in ön eğitim verisi belirtilmemiş.
- TR-BI-RADS'ın veri kaynağı, boyutu ve sonuçları alınamadı (Springer oturum yönlendirmesi). MammosighTR'nin öncülü olup olmadığı bilinmiyor.
- YÖK Tez Merkezi, IEEE SIU 2023/2024/2025, UBMK, ASYU ve TIPTEKNO'da bu veriyi kullanan bir çalışma bulunamadı. Bu arama motoru araçlarıyla ulaşılabilen sonuçlara dayanıyor; tez ve bildiri veritabanları doğrudan sorgulanamadı, bu yüzden yokluğu kesin değil.

## 2. MammosighTR veri makalesi (Koç, Karakaş, Sezer ve ark., *Radiology: AI* 2025;7(6):e240841)

### Takeaway
Etiketler **olgu (muayene) düzeyinde** ve uzlaşıya dayalı. Birden çok bulgu varsa en yüksek riskli BI-RADS yazılıyor. Kadran bilgisi beş kategoriden oluşuyor: üst-dış, üst-iç, alt-dış, alt-iç, merkez; ayrıca çoklu kadran. Kadran ve yoğunluk da olgu düzeyinde tutuluyor; meme tarafı ancak kadran hücrelerinden çıkarılabiliyor.

Önceki notlara yeni eklenenler:
- Örnekleme: 14.352 olgu örneklenmiş, 12.740'ı tutulmuş.
- Cihaz: FUJIFILM %91, CR %10,9.
- BI-RADS 0'da kappa 0,72.
- Kadran tanımları.
- Model taban sonucu yok; yalnız yarışma istatistikleri var.

### Cited Findings
- **Künye:** 31 yazar; Ankara Bilkent Şehir Hastanesi, Sağlık Bakanlığı, Hacettepe ve TÜSEB. Basılı sayı: Kasım 2025, 7(6):e240841, PMID 40801802. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/40801802/)
- **Kaynak havuz:** 40–69 yaş, iki yılda bir tarama. 1 Ocak 2023 itibarıyla ulusal havuz 3.511.025 olgu; Mart 2016–Aralık 2022 arası; 347 merkez. — [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Seçim:** 14.352 olgu örneklenmiş, 12.740'ı tutulmuş. Dışlananlar: eksik görünüm, düşük kalite, kimlik bilgisi içeren görüntü ve implant. — [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Cihaz ve yaş:**
  - Üretici: FUJIFILM %91 (11.591), SIEMENS %6 (774), GIOTTO %1,3 (165), diğer %1,6 (209).
  - Teknik: dijital mamografi %89,1 (11.357), bilgisayarlı radyografi (CR) %10,9 (1.382).
  - Yaş: 40–49: 5.636; 50–59: 4.575; 60–69: 2.489; 70–79: 40.
  - [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Sınıf dağılımı:**
  - Zenginleştirme öncesi havuz: BI-RADS 1-2 %93,6, 0 %5,11, 4 %0,43, 5 %0,24.
  - Küratörlü set: 4-5 %39,4 (5.021/12.740).
  - Kategori başı sayılar ve popülasyon ağırlıklandırma oranları özette yok (makalede olduğu söyleniyor).
  - [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Etiketleme süreci:**
  - 19 radyolog (5–15 yıl deneyim).
  - İki birincil okuyucu, önceki BI-RADS'a ve histopatolojiye kör olarak yapılandırılmış etiket veriyor.
  - Altı kıdemli radyolog doğruluyor (kör).
  - Son kıdemli hakem uyuşmazlıkları çözüyor ve **olguları eğitim/test kümelerine o dağıtıyor**.
  - Referans radyolog uzlaşısı. Histopatoloji ve takip yalnız olgu seçimine rehberlik ediyor, etiketi belirlemiyor.
  - Birden çok bulguda en yüksek riskli BI-RADS kaydediliyor.
  - [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Kadran ve uyum:**
  - Kadran kategorileri: üst-dış, üst-iç, alt-dış, alt-iç, merkez ve uyum tablosunda "çoklu kadran". Retroareolar ve aksiller ayrıca anılmıyor.
  - Fleiss κ (1.000 olgu): BI-RADS 0,85, yoğunluk 0,74, kadran 0,81. Düşük kalan alt gruplar: heterojen yoğun meme 0,68, **BI-RADS 0 0,72**, merkez lezyon 0,69.
  - [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Model sonucu:** Makalede taban model yok, yalnız yarışma sonuçları var. 42 finalistin ortalama F1'leri (%95 GA): BI-RADS 0 için 0,255 (0,207–0,304), 1-2 için 0,417 (0,340–0,493), 4-5 için 0,537 (0,427–0,647). Duyarlılık, özgüllük ve doğruluk ortalamaları makalede var, özette değerleri yok. — [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Sınırlılıklar:** 4-5'in aşırı örneklenmesi ve kategoriler arasında farklı doğrulama düzeyi. Önerilen çözümler: popülasyon kestirimleri için yeniden ağırlıklandırma ve sınıf farkında öğrenme. — [HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- **Portal (acikveri) bilgileri:**
  - Eğitim 10.740 olgu + 2.000 olgu test. Dosyalar: `MG_EGITIM_1.zip.001–053`, `MG_EGITIM_2.zip.001–089`, `MG_YARISMA.zip.001–028` ve `Bilgi.zip`.
  - Portal 3 sınıf (BI-RADS 0 / 1-2 / 4-5), yoğunluk a–d ve "BI-RADS sınıfına neden olan şüpheli bulgunun kadranı" diye tanımlıyor.
  - Lisans metni sayfada yok.
  - [acikveri DataSetDetail/3](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- **Ham kaynak alanlar (MAM-CLIP veri kartından):**
  - BI-RADS "Kategori N" alanından okunuyor; taraf `SAĞ`/`SOL`; boş kadran = NaN, "" ya da [].
  - Kohortta BI-RADS 3 ve 6 yok.
  - Hasta kimliği alanı `HASTANO`.
  - [DATA_CARD.md](https://github.com/igulluk/MAM-CLIP/blob/main/DATA_CARD.md)
- **İnce etiketler:** Görüntü düzeyinde BI-RADS 0, 1, 2, 4, 5 ayrı ayrı mevcut, yani ham tabloda 1 ile 2 ve 4 ile 5 ayrı. Sayılar (10.740 hasta / 42.074 görüntü): 0: 5.300; 1: 18.448; 2: 10.088; 4: 3.799; 5: 4.439. — [DATA_CARD.md](https://github.com/igulluk/MAM-CLIP/blob/main/DATA_CARD.md); [HF kartı](https://huggingface.co/datasets/gulluk/mammosightr-preprocessed)
  - **Düzeltme:** `baslangic.md`'deki "MammosighTR etiketleri yalnızca 0 / 1–2 / 4–5" ifadesi yalnız portal açıklaması için doğru. Ham etiket tablosu ince kategorileri içeriyor (bizim `meta_msr_egitim_*` de öyle).
- **Hastadan memeye etiket kuralı (MAM-CLIP veri kartı):**
  - BI-RADS 1 → iki meme 1.
  - BI-RADS ≠1 ve bulgu iki tarafta → iki meme hasta skorunu alıyor.
  - Bulgu tek tarafta → o meme hasta skoru, karşı meme **1**.
  - Hiçbir tarafta kadran yok → **iki meme hasta skoru**. Bu durumda **2.293 hasta** var, "çoğu BI-RADS 2". Gerekçe: "BI-RADS 2/0 bulguları çoğu zaman kadranla yerelleştirilmiyor".
  - [DATA_CARD.md](https://github.com/igulluk/MAM-CLIP/blob/main/DATA_CARD.md)
- **İkincil kaynaklardaki eğitim kümesi:** CMES makalesi Eğitim-1'i 3.979 hasta / 15.916 görüntü olarak veriyor. Buradan Eğitim-2 ≈ 6.761 hasta çıkıyor (10.740 − 3.979; çıkarım). — [CMES](https://www.techscience.com/CMES/v146n1/65744/html)

### Inferences
- **Etiket çevirimimiz MAM-CLIP'ten daha temiz.** Biz 4/5 olguların bulgusuz karşı memesini atıyoruz. MAM-CLIP ve ona dayanan HF kopyası ise karşı memeyi BI-RADS 1 yapıyor; bu meme gerçekte BI-RADS 2 bulgusu taşıyabilir. HF kopyasını (ya da DemoSYZ gibi onu kullanan çözümleri) taklit etmek 1↔2 gürültüsünü artırır.
- **2.293 "kadransız" hasta sayısı bizim gözlemimizi doğruluyor.** Bizde taraf bilgisi olmayan 2.223 BI-RADS 2 olgusu, taraflı yalnız 373 olgu var. Yani BI-RADS 2 olgularının ~%85'inde hangi memenin "2" olduğu bilinmiyor. 2→1 hatasının önemli bir kısmı büyük olasılıkla meme düzeyi etiket gürültüsü.
  - En doğrudan çare olgu düzeyi MIL kaybı: iki memenin olasılıkları noisy-OR ya da max ile birleştirilip olgu etiketine karşı CE uygulanır. Böylece model temiz memeye "2" demeye zorlanmaz.
  - Şu anki w=0,5 ağırlığından daha ilkeli bir çözüm. Etki büyüklüğü literatürde ölçülmemiş.
- **CR oranı (%10,9) ve 4 üretici,** ön işlemedeki "ters görüntü düzeltme" ve yoğunluk normalizasyonunun neden kritik olduğunu açıklıyor. Görünüm ya da cihaz bazlı hata analizi yapmaya değer (CR olgularında F1 düşüyor mu?).
- **BI-RADS 0'ın kappa'sı (0,72) en düşük.** Yarışmalarda en zor sınıf olması bununla uyumlu. Bizim görevde 0 yok, bu bizim için avantaj.
- **Test kümesini kıdemli hakemin ayırması** ve YARISMA'nın 4-5 açısından zengin olması, resmi test olgularının bilinçli seçildiğini düşündürüyor. Bizim Kaggle testimiz de (200'er dengeli) muhtemelen benzer bir küratörlükten geçti.

### Gaps
- Makalenin tam metni okunamadı (403). Olgu başına sınıf tablosu (0, 1, 2, 4, 5 ayrı; eğitim ile test ayrı), yoğunluk dağılımı, kadran etiketinin tek bulgu mu yoksa tüm bulgular mı olduğu, 1↔2 ve 4↔5 için ayrı kappa ve popülasyon ağırlıkları alınamadı. ResearchGate kaydı var ([394473984](https://www.researchgate.net/publication/394473984_MammosighTR_Nationwide_Breast_Cancer_Screening_Mammogram_Dataset_with_BI-RADS_Annotations_for_Artificial_Intelligence_Applications)) ama denenmedi.
- Görüntü çözünürlüğü ve piksel aralığı özetlerde yok. Bizim gözlemimiz: 2964×2364 baskın.

## 3. MAM-CLIP (Gulluk & Gevaert, arXiv 2605.19359, 2026): tam mimari, tarif, sonuçlar, ablation, kod/lisans

### Takeaway
MAM-CLIP, PMC-CLIP tarzı bir görme-dil ön eğitimi yapıyor. Yapı: ConvNeXt (Tiny/Small) + PubMedBERT, 1024×768, InfoNCE + 0,5·MLM, 2.313 atlas görüntü-başlık çifti. Ardından **görüntü düzeyinde, görünüm füzyonu olmadan** ince ayar yapılıyor.

Kazanç yalnız 3 sınıfta raporlanmış ve tam veride küçük: macro-F1 +0,6 puan (0,706 ile 0,700). Ablation olarak yalnız "VLM ile ImageNet" ve "başlık ile +2.000 etiket" kıyası var.

İnce ayar tarifi (kayıp, epoch, augmentation) makalede yok. 5 sınıf sonuçları yalnız grafik halinde.

### Cited Findings
- **Veri (makaledeki sayılar):** TEKNOFEST 2023, 10.735 hasta, en fazla 4 görüntü/hasta, 42.940 görüntü.
  - Şekil 2 sınıf sayıları (görüntü düzeyi): **0: 5.406; 1: 18.890; 2: 10.262; 4: 3.854; 5: 4.528; 6: 0**.
  - EMBED: 0: 25.864; 1: 25.000 ve 2: 25.000 (her biri 25 bine kırpılmış); 4: 6.083; 5: 617; 6: 783. EMBED'de 6, 5'e katılıyor ve 3 dışlanıyor.
  - [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
  - Yayınlanan sürüm farklı: 10.740 hasta / 42.074 görüntü, 840 hastada 3 görünüm var ([DATA_CARD.md](https://github.com/igulluk/MAM-CLIP/blob/main/DATA_CARD.md)). Makalenin 42.940'ı = 4 × 10.735; tablo "All (43K)", Şekil 3 başlığı "All(44)" bin diyor. Sayılar tutarsız.
- **Sınıf kurulumu:**
  - 5 sınıf: 0, 1, 2, 4, 5 (6 → 5'e katılıyor, 3 dışlanıyor).
  - 3 sınıf: {1,2} / {0} / {4,5}.
  - Birim görüntü. Görünüm ya da taraf füzyonu yok. Her deney 4-fold CV; fold'ların hasta bazlı gruplandığı yazmıyor.
  - [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
- **Ön işleme:** DICOM'dan YOLOX ile meme kırpma; ayrıntılar kodda. Giriş 1024×768. — [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
- **Mimari:**
  - Görsel kodlayıcı ImageNet ön eğitimli ConvNeXt. Repoda `convnext_tiny` ve `convnext_small` var; `cfg.yaml` varsayılanı small, `embed_dim: 768`.
  - Metin kodlayıcı `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` ([CLS] çıktısı); `context_length 100`.
  - MLM için 1 katmanlı, 8 başlı füzyon transformer'ı; maske oranı 0,15; **λ = `mlm_coeff` 0,5**.
  - [cfg.yaml](https://github.com/igulluk/MAM-CLIP/blob/main/train/cfg.yaml); [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
- **Ön eğitim tarifi:**
  - Veri: *Atlas of Mammography* (De Paredes 2007, PyMuPDF ile) ve *ACR BI-RADS Atlas* 2013 (PyMuPDF + pytesseract OCR) → 2.313 çift. Birden çok görüntüye ait başlık her görüntüyle ayrı çift yapılıyor.
  - Optimizasyon: AdamW, lr 1e-4, batch 64, 25 epoch, tek A100, en düşük doğrulama kaybındaki checkpoint seçiliyor. — [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
  - Repo `cfg.yaml`'ında farklılıklar: `batch_size 8` + `effective_batch_size 64` (gradyan biriktirme), `weight_decay 1e-6`, **`max_epochs 75`**. Makalede 25 epoch yazıyor, tutarsız. — [cfg.yaml](https://github.com/igulluk/MAM-CLIP/blob/main/train/cfg.yaml)
  - "heavy" augmentation: Resize → HorizontalFlip 0,5 → VerticalFlip 0,5 → OneOf(downscale…) → grid distortion (p=0,2). — [dataset.py](https://github.com/igulluk/MAM-CLIP/blob/main/train/files/dataset.py)
- **İnce ayar:** "Hem ImageNet modeli hem VLM görsel kodlayıcısı iki sınıflandırma verisinde ince ayarlandı" deniyor. Kayıp, epoch, LR, sınıf dengesizliği yönetimi, augmentation ve TTA belirtilmemiş; README'de de yok. — [arXiv PDF](https://arxiv.org/pdf/2605.19359v1); [README](https://github.com/igulluk/MAM-CLIP)
- **Tablo 2 [3 sınıf, görüntü düzeyi, TEKNOFEST, 4-fold ort. ± ss; ImageNet modeline her satırda 2.000 örnek fazla veriliyor]:**

  | VLM örnek | ImageNet örnek | VLM F1 | ImageNet F1 |
  |---|---|---|---|
  | 1K | 3K | 0,597±0,015 | 0,597±0,012 |
  | 3K | 5K | 0,646±0,007 | 0,654±0,008 |
  | 10K | 12K | 0,685±0,004 | 0,668±0,008 |
  | 20K | 22K | 0,701±0,003 | 0,692±0,007 |
  | 30K | 32K | 0,711±0,008 | 0,697±0,006 |
  | 41K | All (43K) | 0,706±0,002 | 0,700±0,008 |

  Kaynak: [arXiv PDF](https://arxiv.org/pdf/2605.19359v1). 30K'da 0,711, tüm veride 0,706. Veri artışı 30K'dan sonra doymuş görünüyor.
- **5 sınıf:** TEKNOFEST 5 sınıf macro-F1 yalnız Şekil 3b'de; y ekseni 0,25–0,55 aralığında. EMBED 3 sınıf ekseni 0,40–0,54, EMBED 5 sınıf ~0,30–0,45. Metinde sayı yok. — [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
- **Nitel kodlayıcı seçimi:**
  - Düşük çözünürlükte eğitildikleri için Med-Flamingo ve BiomedCLIP ViT kodlayıcılarından kaçınılmış.
  - "ResNet tabanlı modeller ConvNeXt'ten düşük doğruluk verdi" deniyor; sayı yok.
  - λ, MLM açık/kapalı ve çözünürlük ablation'ı yok.
  - [arXiv PDF](https://arxiv.org/pdf/2605.19359v1)
- **Kod, ağırlık ve lisans:**
  - Kod MIT.
  - Yayınlanan veri (YOLOX ile kırpılmış PNG, `all_pngs.zip` ~11 GB, `metadata_image_level.json`) **CC BY-NC 4.0**.
  - Ağırlıklar Google Drive'da: `pretrain_convnext_{tiny,small}.ckpt` (VLM) ve `convnext_{tiny,small}_ftune.pth` (TEKNOFEST'te ince ayarlı kodlayıcı). Ağırlıkların ayrı lisansı yazılmamış. Atlas kitapları dağıtılmıyor, kullanıcı kendi PDF'inden çıkarıyor.
  - [README](https://github.com/igulluk/MAM-CLIP); [DATA_CARD.md](https://github.com/igulluk/MAM-CLIP/blob/main/DATA_CARD.md)

### Inferences
- **Bizim için doğrudan kazanç beklentisi düşük:**
  - VLM ön eğitimin tam veride getirisi +0,6 puan (3 sınıf); ss 0,002–0,008 düzeyinde, yani gürültüye yakın.
  - Bizim probe_v1'de Mammo-CLIP ile ImageNet donuk özellikleri de farksızdı.
  - Kazancın ince ayardan geldiği bulgumuzla tutarlı.
- **Görüntü düzeyi + gruplanmamış 4-fold CV riski:** Aynı memenin CC ve MLO'su farklı fold'lara düşebilir; bu sızıntı skorları şişirebilir (çıkarım). MAM-CLIP'in ~0,70'i bu yüzden meme düzeyi dürüst bir holdout'la kıyaslanmamalı.
- **ConvNeXt-Small 1024×768 + "heavy" augmentation,** ensemble çeşitliliği için B2'ye alternatif ikinci bir aile olabilir. Dikey çevirme ve grid distortion bizim tarifte yok. Ama bizim v4 ölçümünde dikey-çevirme TTA'sı zarar vermişti; eğitim augmentation'ı olarak ayrıca ölçülmeli.
- **Ağırlık kullanımı:** `*_ftune.pth` kural 1 nedeniyle kullanılamaz (§1 Inferences). `pretrain_*.ckpt` TEKNOFEST etiketi görmemiş, ama ticari olmayan lisans ve atlas telif durumu belirsiz. Kullanılacaksa kullanıcı onayı gerekir.

### Gaps
- İnce ayar hiperparametreleri, 5 sınıf sayıları ve fold gruplama yöntemi bilinmiyor.
- Ağırlıkların lisansı ve hangi fold ya da tüm veriyle eğitildikleri belirtilmemiş.
- Mammo-CLIP ile kıyas yok.

## 4. TEKNOFEST 2023/2024/2025 Sağlıkta Yapay Zekâ mamografi yarışmaları: görevler, takımlar, repolar, sonuçlar

### Takeaway
- **2023:** 3 sınıflı (0 / 1-2 / 4-5) olgu düzeyi BI-RADS + yoğunluk + kadran.
- **2024:** **Her olgu iki projeksiyon (MLO + CC) içeriyor**; bu fiilen tek meme demek (çıkarım). Sınıflar **BI-RADS 1/2/4/5**; ayrıca kitle ve şüpheli kalsifikasyon bounding box'ı ve rapor NER var. Bu, bizim yarışmanın birimi ve sınıflarıyla birebir aynı.
- **2025:** Mamografi yok (polip, inme, kardiyomegali).

Kazanan takımların (2023 lise: Kulak kardeşler; 2024 üniversite: Başkent; 2024 lise: meslek lisesi takımı) yöntemleri hiçbir yerde yayımlanmamış. Bulunan finalist repoları basit tek görüntü CNN'leri (EffNet-B0/B3, YOLO-cls 512, Keras ResNet/VGG) ve skor içermiyor. "Üst takımlar neyi farklı yaptı" sorusu kaynakla cevaplanamıyor.

### Cited Findings

**2023**
- **Kategori:** "Bilgisayarlı Görüyle Tarama Mamografilerinde BI-RADS Kategorisi ve Meme Kompozisyonu Tahmini". 2024 şartnamesi geriye dönük olarak 2023 çıktılarını şöyle tarif ediyor: yoğunluk, BI-RADS (BI-RADS0, BI-RADS1-2, BI-RADS4-5) ve kadran. "BI-RADS0 kategorisinin varlığı … en zorlu kategoriyi oluşturmuştur". — [2024 şartnamesi](https://cdn.teknofest.org/media/upload/userFormUpload/Sa%C4%9Fl%C4%B1kta_Yapay_Zeka_Yar%C4%B1%C5%9Fmas%C4%B1_2024_%C5%9Eartname_K9hd0.pdf)
  - Çelişki: Önceki notta ve bu oturumdaki bir arama özetinde 2023 V1 şartnamesinin "BI-RADS0, BI-RADS1-2, BI-RADS4 ve BI-RADS5" (4 sınıf) kullandığı yazıyor ([2023 V1 şartname](https://cdn.teknofest.org/media/upload/userFormUpload/2023_Teknofest_SYZ_Teknik_Sartname_V1_aKaKc.pdf)). Portal ve 2024 şartnamesi ise 3 sınıf diyor. Muhtemelen sonraki şartname sürümünde 4 ve 5 birleştirildi; doğrulanmadı.
- **Katılım:**
  - İlk başvuruda 409 takım, ölçüt F1. Tablo 1'de veri erişimi "Restricted", örneklem "N/A". Ocak 2024 itibarıyla türetilmiş yayın "None". — [DIR 2026 sistematik derleme (Beşler & Koç), PMC12954092](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954092/)
  - Tüm SYZ yarışmaları için 1.573 başvuru ve 89 finalist takım; final 27 Nisan–1 Mayıs 2023, İstanbul Atatürk Havalimanı. — [TÜSEB haberi](https://www.tuseb.gov.tr/public/index.php/tr/haberler/teknofest-2023-saglikta-yapay-zeka-yarismalari-20230510) (arama özeti; sayfa bu oturumda 503 verdi)
  - Mamografide 42 finalist ([HealthManagement](https://healthmanagement.org/c/women/news/mammosightr-nationwide-bi-rads-labelled-mammograms)).
- **Lise birincisi:** Enes Mahmut Kulak ve Melih Kulak (Bartın Hasan Sabri Çavuşoğlu Fen Lisesi, danışman Hasan Sinanoğlu). Haberde teknik ayrıntı yok. — [bartin.info, 28 Nisan 2023](https://www.bartin.info/bartinli-mucit-kardesler-teknofeste-damga-vurdu)
- **Lise Türkiye ikincisi:** Edirne Şehit Nefize Çetin Özsoy BİLSEM'den 3 öğrenci. — [Edirne MEB](https://edirne.meb.gov.tr/www/teknofest-2023-turkiye-finalinde-edirnemizden-2-turkiye-ikinciligi/icerik/5124) (arama özeti; açılmadı)
- **Üniversite düzeyi birincisi:** Hiçbir kaynakta bulunamadı.
- **Mergen1 reposu (2023):**
  - U-Net segmentasyon (göğüs kası / meme / meme başı). Etiketler ITK-SNAP'te 110 hasta × 4 = 440 DICOM üzerinde elle çizilmiş; meme başı ve meme etiketi sonradan birleştirilmiş.
  - Kadran geometrik olarak bulunuyor: meme başı orta noktası, en büyük kontur ve MLO'da göğüs kasının en alt noktası.
  - BI-RADS için EfficientNet-B0, yoğunluk için DenseNet121.
  - Skor yok, yalnız karışıklık matrisi görselleri var.
  - [GitHub uraninjo/Mergen1-Teknofest-Mammography-Classification](https://github.com/uraninjo/Mergen1-Teknofest-Mammography-Classification)

**2024**
- **Görev (şartname):**
  - "Yarışma için paylaşılacak eğitim ve test verisinde her olgu iki projeksiyon (MLO ve CC) görüntü içerecektir."
  - Kitle ve "sadece şüpheli morfoloji gösteren" kalsifikasyon alanları bounding box ile veriliyor. "Ek olarak olgunun görüntüsüne ait riski en yüksek BI-RADS kategori bilgisi verilecektir."
  - Üç çıktı isteniyor: kitle tespiti, kalsifikasyon tespiti ve "BI-RADS (BI-RADS 1,2,4,5)".
  - BI-RADS 1 olguda kutu yok; kutular iç içe olabiliyor (kitle içinde şüpheli kalsifikasyon).
  - [2024 şartnamesi](https://cdn.teknofest.org/media/upload/userFormUpload/Sa%C4%9Fl%C4%B1kta_Yapay_Zeka_Yar%C4%B1%C5%9Fmas%C4%B1_2024_%C5%9Eartname_K9hd0.pdf)
- **Puanlama:**
  - Final puanı: %70 aşama 1 (görüntü), %30 aşama 2 (rapor NER + BI-RADS).
  - Aşama 1 içinde ağırlıklar: kitle 0,30, kalsifikasyon 0,35, BI-RADS 0,35.
  - BI-RADS için ölçüt makro F1; tespit için mAP@IoU=0,50:0,05:0,95.
  - [2024 şartnamesi](https://cdn.teknofest.org/media/upload/userFormUpload/Sa%C4%9Fl%C4%B1kta_Yapay_Zeka_Yar%C4%B1%C5%9Fmas%C4%B1_2024_%C5%9Eartname_K9hd0.pdf)
- **Veri koşulları:**
  - Görüntüler DICOM ve PNG, raporlar TXT (etiketsiz) ve JSON (etiketli); veri 06.05.2024'te paylaşılmış.
  - **Gizlilik Sözleşmesi** zorunlu; final günü ıslak imza.
  - 2024 verisi açık veri portalında yok; kategori sayfasında yalnız MammosighTR (2023) listeleniyor.
  - [2024 şartnamesi](https://cdn.teknofest.org/media/upload/userFormUpload/Sa%C4%9Fl%C4%B1kta_Yapay_Zeka_Yar%C4%B1%C5%9Fmas%C4%B1_2024_%C5%9Eartname_K9hd0.pdf); [acikveri kategori 12](https://acikveri.saglik.gov.tr/Home/DataSets?categoryId=12)
- **Katılım ve organizasyon:**
  - 5.393 takım başvurmuş, 58 finalist; final 5–8 Eylül 2024, Antalya.
  - Veri Teleradyoloji Sistemi'nden; koordinasyon Emrah Karakaş (MammosighTR'nin 2. yazarı).
  - [SBSGM](https://sbsgm.saglik.gov.tr/TR-105816/teknofest-2024-saglikta-yapay-zeka-yarismalari-tamamlandi.html)
  - Ön elemeyi 580'den fazla takım geçmiş; raporuyla başarılı 207 takıma radyologlarca etiketlenmiş eğitim verisi verilmiş. — [TÜSEB 2024 haberi](https://www.tuseb.gov.tr/haberler/teknofest-2024-saglikta-yapay-zeka-yarismasi-rekor-katilimla-tamamlandi-20241101) (arama özeti; açılmadı)
- **Kazananlar:**
  - **Üniversite 1.:** Başkent Üniversitesi-Sağlıkta Yapay Zeka Takımı (Fatih Güven, kaptan ve radyoloji araştırma görevlisi; Büşra Kübra Karaca Aydemir; Zübeyr Özeren; danışman Murat Koçak). Ödül 4 Ekim 2024, Adana. Sayfada teknik ayrıntı yok. — [teknofest.org takım sayfası](https://www.teknofest.org/tr/competitions/competition_report_detail/7222)
  - **Lise 1.:** İstanbul ve Ordu'dan meslek lisesi takımı (Akın Korkmaz, Yiğit Uslu, Mümin Esad Gül, Umut Elmas, Ufuk Durmuş). Görev "kitle tespiti ve zararlı-zararsız"; model ve skor verilmemiş. — [AA, 6 Ekim 2024](https://www.aa.com.tr/tr/teknofest/liselilerin-hazirladigi-mamografi-analiz-eden-yazilim-odulunu-teknofestte-aldi/3352788)
  - **Türkiye 2.:** LayerLords, YOLO tabanlı (önceki not: [Aakayy7/SYZ-2024](https://github.com/Aakayy7/SYZ-2024)).
- **Diğer finalist repoları:**
  - busragmsy, görüntü tarafı: Keras ResNet, AlexNet, VGG ve "DCNN"; kitle/kalsifikasyon tespiti + BI-RADS; README'de skor yok. — [mamografi_analizi](https://github.com/busragmsy/mamografi_analizi)
  - busragmsy, rapor tarafı: BI-RADS tahmini için BERT (BI-RADS 1 dengesizliğine augmentation), NER için spaCy. — [mamografi_NLP](https://github.com/busragmsy/mamografi_NLP)
  - İTÜ PIMI – HEVI AI (Öksüz grubu) finalist sayfası var ama teknik ayrıntı yok. — [teknofest.org](https://www.teknofest.org/en/competitions/competition_report_detail/5962)

**2025 (ve 2026)**
- **2025:** Konu polip, inme ve kardiyomegali; başvuru 2.755 lise + 520 üniversite takımı. — [TÜYZE haberi](https://tuyze.tuseb.gov.tr/haberler/teknofest-2025-saglikta-yapay-zeka-yarismasi-sonuclandi-20251016) (arama özeti)
  - Kazananlar: lise Dura_Vision / ÇFL AI / ÇGMPL Neuronauts; üniversite Başkent / Anlak / SCU-NöroVizyon. — [TÜSEB X gönderisi](https://x.com/tusebgovtr/status/1978822139814772960) (arama özeti)
  - Mamografi kategorisi yok.
- **2026:** SYZ 1. aşama genetik varyant sınıflandırması. — [GitHub SCU-NOROVIZYON 2026](https://github.com/SCU-NOROVIZYON/SCU-NOROVIZYON-TEKNOFEST-2026-BIRINCI-ASAMA)
  - Kaggle'da kaynağı belirsiz bir `teknofest_kalsifikasyon_2026` veri seti ve bununla eğitilmiş bir YOLO11x 1280 px kalsifikasyon dedektörü var. — [Kaggle dataset](https://www.kaggle.com/datasets/ahmetcangunay1/teknofest-kalsifikasyon-2026); [Kaggle kod](https://www.kaggle.com/code/ahmetcangunay1/yolo11x-mamografi)

### Inferences
- **Kaynağımız (çıkarım):** Bizim yarışmanın birimi (tek meme, CC+MLO), sınıfları (1/2/4/5) ve ölçütü (macro F1), TEKNOFEST 2024 aşama-1 tanımıyla birebir örtüşüyor. Bu yüzden Çiçekli TeknoLig 5. etap test verisi büyük olasılıkla 2024 görüntü setinden (aynı teleradyoloji arşivi, aynı koordinatör) türetildi.
  - 2024 etiketi "olgunun riski en yüksek BI-RADS'ı" ve 2024'te olgu = iki projeksiyon. Yani test etiketi gerçek anlamda **meme düzeyinde**. MSR'deki olgu düzeyi etiket ise iki memeye yayılıyor; aradaki fark, özellikle BI-RADS 2'de, eğitim/test etiket uyumsuzluğu demek.
  - 545/800 örneğin MSR kopyası olması, 2024 setinin MSR olgularını yeniden kullandığını düşündürüyor.
- **Organizatörlerin işaret ettiği yön:** 2024'te 4/5'i belirleyen şüpheli kitle ve şüpheli kalsifikasyon kutuları ayrıca puanlanmış. Organizatörler 4/5'in lezyon morfolojisine bağlı olduğunu açıkça kabul ediyor. Lezyon farkında bir yardımcı hedef (kutu ya da yama dalı) 4↔5'e yardım edebilir. Ama 2024 kutuları gizlilik sözleşmeli ve açık değil (kural 2), kendi kaynağımız da yok.
- **Kazanan yöntemler yayımlanmamış.** Bulunan finalist çözümleri bizim tarifimizden zayıf: düşük çözünürlük (384–832), tek görüntü, sızıntı kontrolü yok. Rakip analizinden öğrenilecek yeni bir yöntem yok.

### Gaps
- 2023 üniversite düzeyi kazananı, 2023 ve 2024 resmi final skor tabloları ve kazanan PDR/KTR raporları bulunamadı. teknofest.org takım sayfalarında PDF yok.
- 2024 veri setinin boyutu, sınıf dağılımı ve MammosighTR ile örtüşmesi hakkında resmi bilgi yok.
- "teknofest_kalsifikasyon_2026" veri setinin kaynağı doğrulanamadı. Bizim yarışmanın başka bir bölümüyle ilgili olabilir.

## 5. MammosighTR'ye ya da TEKNOFEST mamografi verisine atıf yapan 2025–2026 çalışmaları

### Takeaway
Semantic Scholar'a göre MammosighTR makalesinin 4 atfı var (5 Kasım 2026): MAM-CLIP, Azgınoğlu (CMES), LoRSA ve KoGa iş akışı (JIIM). Bunların yalnız MAM-CLIP'i BI-RADS sınıflandırması eğitiyor. Atıf vermeyen ama veriyi kullanan en kapsamlı çalışma GitHub'daki huseyincavusbi benchmark'ı. DIR derlemesi TEKNOFEST 2023 için Ocak 2024 itibarıyla "türetilmiş yayın yok" diyor.

### Cited Findings
- **Semantic Scholar atıf listesi:**
  - (1) KoGa "Node-Based Workflow Management System", JIIM 2026
  - (2) LoRSA, arXiv 2608.07749
  - (3) MAM-CLIP, arXiv 2605.19359
  - (4) Azgınoğlu, CMES 2026
  - Toplam atıf sayısı 4. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1148/ryai.240841/citations)
- **arXiv tam metin araması:** "TEKNOFEST" yalnız MAM-CLIP'i, "MammosighTR" yalnız LoRSA'yı döndürüyor. — [arXiv API](https://export.arxiv.org/api/query?search_query=all:TEKNOFEST)
- **Europe PMC:** "MammosighTR OR TEKNOFEST mammography" sorgusu yalnız veri makalesini ve DIR derlemesini ilgili olarak döndürdü. DIR derlemesi: TEKNOFEST 2021 (inme, 1 türev yayın), 2022 (abdomen, 1 türev yayın), 2023 (mamografi, türev yayın yok). — [Europe PMC REST](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=MammosighTR); [PMC12954092](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954092/)
- **Frontiers in AI 2026 derlemesi** ("Mammography datasets and AI for breast cancer detection: challenges, bias…", PMC13728873): Tam metinde "TEKNOFEST", "MammosighTR", "Turkish", "Türkiye" ve "KETEM" geçmiyor. Türk verisini listelemiyor. — [Europe PMC fullTextXML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13728873/fullTextXML)
- **Aynı ekibin önceki TEKNOFEST veri makaleleri:** 2021 inme verisi *Eurasian J Med* 2022; 2022 abdomen acil verisi *Eur Radiol* 2024. Mamografi makalesi bu serinin üçüncüsü. — [PMC12954092 kaynakça](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954092/)
- Atıf vermeyen ama veriyi kullanan çalışmalar §1'de: huseyincavusbi, T3murT, DemoSYZ, LayerLords ve busragmsy (2024 verisi), Mergen1 (2023).

### Inferences
- Literatür çok ince. Bu veride "ne işe yaradı" sorusuna kaynakla verilebilecek cevap sınırlı:
  - Yüksek çözünürlük + ConvNeXt (MAM-CLIP, nitel).
  - Görünümler üzerinden olgu ya da meme düzeyinde birleştirme (huseyincavusbi, karışık etkenli).
  - Önsel ya da bias kalibrasyonu (küçük kazanç).
  - Atlas VLM ön eğitimi (tam veride +0,6 puan).
- Bizim mevcut tarif (Mammo-CLIP B2, 1024×512, CC+MLO füzyonu, dengeli örnekleme, Sinkhorn, ensemble) bu çalışmaların hepsinden daha dikkatli kurulmuş. Sızıntı kontrolü ve meme düzeyi etiket temizliği hiçbirinde yok.
- **En yüksek beklenen getiri sırası (çıkarım; ölçülmüş değil):**
  - (1) YARISMA 2.000 olgunun ince etiketleri varsa sızıntı kontrolüyle eğitime eklenmesi (4/5 verisi).
  - (2) Kadransız BI-RADS 2 olguları (2.223) için iki memeli olgu düzeyi MIL/noisy-OR kaybı (2→1 hatası).
  - (3) ConvNeXt-Small 1024×768 + heavy augmentation ile çeşitlilik üyesi (ensemble).

### Gaps
- Google Scholar "cited by" sayfası ve Semantic Scholar anahtar kelime araması (429) kullanılamadı. Dergi dışı Türkçe bildiri ve tezlerdeki atıflar kaçmış olabilir.
- MAM-CLIP'e (Mayıs 2026) atıf yapan sonraki çalışmalar ayrıca aranmadı.
