# Mamografi yarışmalarından kazanan çözümler ve eğitim hileleri (RSNA 2023, VinDr, Teknofest/MammosighTR)

Kapsam notu: Kaggle tartışma/writeup sayfaları JS ile render edildiği için doğrudan çekilemedi (WebFetch boş başlık döndü).
Aşağıdaki RSNA ayrıntıları GitHub README'lerinden ve arama motorunun bu writeup'lardan çıkardığı alıntılardan geliyor.
Writeup'ların tam metni (ablation tabloları dahil) okunamadı. Ayrıntılar için Gaps bölümlerine bakın.

## 1. RSNA 2023 ilk 10 çözüm: backbone, çözünürlük, ROI, augmentation, harici veri, yardımcı hedefler, çoklu görünüm, TTA/ensemble/EMA, kayıp, örnekleme

### Takeaway
En iyi RSNA çözümleri birbirine benziyor: önce küçük bir detektörle (YOLOX) meme ROI kırpılıyor, ardından yüksek
çözünürlükte (1. sıra 2048×1024) ConvNeXt-small ya da EfficientNet-B3…B5/V2-S/M ile tek görüntü sınıflandırılıyor.
Bunlara harici veri (VinDr, CMMD, MiniDDSM, CDD-CESM, BMCD), yumuşak pozitif etiket ya da BI-RADS/yoğunluk ön
eğitimi ve fold/backbone ortalaması ekleniyor. Raporlanan kazançlar şöyle: yumuşak etiket CV'yi artırıyor;
yardımcı kayıp yakınsamayı ciddi ölçüde hızlandırıyor; çoklu görünüm füzyonu CV'yi 0.488'den 0.525'e çıkarıyor;
düz BCE, focal ve ağırlıklı BCE'den daha iyi çalışıyor.

### Cited Findings
- Sıralama: 1 mr.robot, 2 cancerdetectman, 3 H.B.M.F., 4 CDI, 5 Racers, 6 Chiral Mistrals, 7 luddite&MT, 8 BCC,
  9 Remek, 10 Slow Start. Yarışmada 1687 takım ve 2146 yarışmacı vardı. — [Albumentations yarışma sayfası](https://albumentations.ai/adoption/competitions/kaggle/rsna-breast-cancer-detection/); [RSNA duyurusu](https://www.rsna.org/news/2023/may/mammography-ai-challenge-winners)
- **1. sıra (mr.robot / dangnh0611):** Fold başına 4 adet ConvNeXt-v1-small, 2048×1024 çözünürlükte, yarışma verisinin
  4 fold'unda doğrulama. — [1st place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- 1. sıra ROI: YOLOX-nano 416×416, elle işaretlenmiş 521 eğitim ve 50 doğrulama görüntüsündeki meme kutularıyla eğitilmiş
  ve TensorRT'ye çevrilmiş. Pipeline şu sırayla ilerliyor: DICOM çözme → ROI tespiti → kırpma → normalizasyon → 8-bit PNG. Eğitim iki aşamalı
  (`stage1_*`, `stage2_*`). Dört fold birlikte ~8 gün sürüyor (tek A100'de fold başına ~2 gün). Çıkarımda 4 fold tek FP32 TensorRT motorunda
  birleştiriliyor. — [GitHub dangnh0611/kaggle_rsna_breast_cancer](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
- 1. sıra harici veri: VinDr-Mammo, MiniDDSM, CMMD, CDD-CESM, BMCD. VinDr'de yalnız BI-RADS 5 kanser sayılmış, diğer
  her şey normal. Yazar, BI-RADS 4'te kanser olasılığının ~%30 olduğunu, bu yüzden bu belirsiz olgular için yumuşak/belirsiz
  etiket ya da pseudo-label'ın daha uygun olacağını söylüyor. — [1st place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- 1. sıra yumuşak pozitif etiket: Etiket meme düzeyinde, ama kanser sinyali her görüntüde görünmeyebiliyor. Bu nedenle pozitif
  hedef 1.0 yerine 0.9 alınmış. Writeup'a göre bu "CV'yi iyileştirdi ve eşiğin davranışını çok daha iyi hale getirdi".
  Son ablation'da ise standart label smoothing'den açıkça daha iyi çıkmamış. — [1st place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- **3. sıra (H.B.M.F.):** YOLOX ile **sabit 1.6:1 en-boy oranında** ROI çıkarılıyor, ROI birkaç farklı sınıflandırıcıya veriliyor ve sonuçların ortalaması alınıyor.
  Detektör Mini-DDSM'nin Normal görüntülerinde çok sayıda hatalı kutu ürettiği için bu görüntüler atılmış.
  Yarışmada sıralama sarsıntısı (shake) riski yüksek olduğundan final gönderimleri muhafazakâr seçilmiş. — [3rd place writeup (arama alıntısı)](https://www.kaggle.com/c/rsna-breast-cancer-detection/discussion/391725)
- **4. sıra (CDI, darraghdog):** Meme düzeyinde 1D-CNN ile görüntüler birleştiriliyor (aggregation). Writeup'a göre "yardımcı kayıp (auxiliary loss) yakınsama
  süresini çok iyileştirdi". Final ensemble'da EfficientNet B3, B4, B5, V2-S ve V2-M var. Küçük kanserler nedeniyle yeniden boyutlandırma
  kalitesi önemli: "PIL yavaştı ama sonuçlar tüm cv2 yöntemlerini geçti". — [4th place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/cdi-4th-place-solution);
  config adı `cfg_dh_4c_aux14B_b3.py` ([GitHub](https://github.com/darraghdog/Breast-Cancer-Detection/blob/90cd5bad2de228105246f170cf55cc7649e599ec/configs/cfg_dh_4c_aux14B_b3.py)).
  Repo 40 GB GPU belleği öneriyor; daha küçük GPU'lar için config'lerde gradient checkpointing seçeneği var. — [GitHub darraghdog/breast-cancer-detection](https://github.com/darraghdog/breast-cancer-detection)
- **5. sıra (Racers):** İki backbone (efficientnetv2_s, efficientnet_b5_ns) VinDr üzerinde **BI-RADS + yoğunluk + lezyon
  sınıflandırması** ile 20 epoch çok görevli ön eğitimden geçirilmiş. Final, 10 tek-görüntü modelinin ortalaması. "Basit BCE en iyisiydi;
  ağırlıklı BCE ve focal loss çok daha kötüydü ya da ıraksadı." Çoklu görüntü/çoklu görünüm mimarileriyle iyi skor alamamışlar ve basit
  yolu seçmişler. — [5th place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/racers-5th-place-solution)
- **6. sıra (Chiral Mistrals, RabotniKuma kısmı):** README'deki deney tablosu şöyle (metrik pF1):

  | Config | Açıklama | CV | Public | Private |
  |---|---|---|---|---|
  | Aug07lr0 | Çoklu görünüm, 1024×512 | 0.493 | 0.64 | 0.46 |
  | Res02lr0 | Çoklu görünüm, 1536×768 | 0.488 | 0.59 | 0.46 |
  | Res02mod2 | Çoklu görünüm füzyonu, 1536×768 | 0.516 | – | – |
  | Res02mod3 | Çoklu görünüm füzyonu, 1536×768 | 0.525 | 0.63 | 0.48 |

  Tabloya göre füzyonsuz modelde 1024'ten 1536'ya çıkmak kazandırmamış, kazancı füzyon getirmiş. Eğitim en az 48 GB GPU belleği istiyor. — [GitHub analokmaus/kaggle-rsna-breast-cancer](https://github.com/analokmaus/kaggle-rsna-breast-cancer)
- Organizatörlerin analizi (Radiology): 1537 çalışan algoritma 10 830 tek-meme muayenesinde değerlendirilmiş. İlk 3 algoritmanın ensemble'ı
  duyarlılık %60.7 / özgüllük %98.8, ilk 10'unki %67.8 / %97.8 vermiş. Farklı algoritmalar farklı kanserleri yakalıyor; ensemble
  geri çağırma oranını düşük tutarken duyarlılığı artırıyor. — [AuntMinnie](https://www.auntminnie.com/home/article/15753154/algorithms-from-ai-mammography-challenge-perform-well); [Radiology 10.1148/radiol.241447](https://pubs.rsna.org/doi/10.1148/radiol.241447)

### Inferences
- Bizim kurulum (EffNet-B2, 1024×512) RSNA'nın alt ucunda kalıyor. Kazananlar ConvNeXt-small ya da EffNet-B3…B5/V2 kullanıyor ve
  1. sıra 2048×1024'te çalışıyor. Ancak 6. sıranın tablosu yalnız çözünürlük artırmanın (1024→1536) tek başına kazandırmadığını
  gösteriyor. v8 (1280×640) sonucu da bu açıdan değerlendirilmeli.
- RSNA ikili bir kanser görevi. BI-RADS 4/5 ayrımı (bulgu morfolojisi) ve 1/2 ayrımı (benign kalsifikasyon, lenf nodu) için
  yüksek çözünürlük ve ROI kırpma muhtemelen RSNA'dakine benzer şekilde önemli. Bu bir çıkarım, kaynakta ölçülmüş değil.
- 5. sıranın "BI-RADS + yoğunluk çok görevli ön eğitim" yöntemi bize doğrudan uyuyor: MSR'de `density` sütunu var, bu yüzden yoğunluk
  yardımcı başlığı neredeyse bedava. 4. sıranın raporuna göre yardımcı kayıp yakınsamayı hızlandırıyor, bu da sınırlı GPU kotasında değerli.
- 1. sıranın yumuşak etiket gerekçesi bizim durumumuza birebir uyuyor. Olgu düzeyindeki etiketin iki memeye ve iki görünüme
  yayılmasında, sinyal yalnız bir görünümde bulunabiliyor.
- Focal ve ağırlıklı kayıplar RSNA'da zarar vermiş. Bizde sınıflar dengeli, bu yüzden düz CE/BCE ve label smoothing güvenli varsayılan.

### Gaps
- 1. sıranın ablation tablosu (her bileşenin pF1 katkısı), augmentation listesi, EMA/TTA kullanımı ve 2. aşamanın içeriği
  (pseudo-label mı, ince ayar mı) okunamadı. Kaggle writeup'ı JS ile render ediliyor.
- 2. sıra (cancerdetectman) writeup'ının içeriği hiç bulunamadı. Bulunan tek şey "2ndPlaceSolutionSingleViewInfer" adlı bir Kaggle notebook'u
  ([liushuzhi](https://www.kaggle.com/code/liushuzhi/2ndplacesolutionsingleviewinfer)); adından tek görünümlü çıkarım yaptığı anlaşılıyor.
- 7–10. sıraların ayrıntıları ve NextViT kullanımı doğrulanamadı.

## 2. Teknofest "Sağlıkta Yapay Zeka" mamografi BI-RADS yarışmaları ve MammosighTR makaleleri

### Takeaway
MammosighTR (Teknofest 2023 verisi) üç sınıfla geliyor: BI-RADS 0, 1-2 ve 4-5. Bizim 1/2/4/5 dört sınıfımızla doğrudan
karşılaştırılabilir bir model benchmark'ı bulunamadı. Raporlanan yarışma F1'leri düşük: finalist ortalamaları BI-RADS 0 için 0.255,
1-2 için 0.417, 4-5 için 0.537. Açık bir kazanan çözüm yazısı ya da GitHub reposu bulunamadı.

### Cited Findings
- MammosighTR: Türkiye ulusal tarama programından, 2016–2022 arası 12 740 tarama olgusu. Etiketler meme kompozisyonu, BI-RADS ve
  kadran düzeyinde konum. — [HealthManagement özeti](https://healthmanagement.org/c/imaging/news/mammosightr-nationwide-bi-rads-labelled-mammograms); makale: Koç, Karakaş, Sezer ve ark., *Radiology: AI* 2025 ([10.1148/ryai.240841](https://pubs.rsna.org/doi/abs/10.1148/ryai.240841), tam metne 403 nedeniyle erişilemedi)
- Zenginleştirmeden önce olguların ~%93.6'sı BI-RADS 1-2, yalnız %0.24'ü BI-RADS 5. Biyopsiyle doğrulanmış 4-5 olgular üst örneklenmiş:
  5021 olgu (%39.4); popülasyon prevalansı ise %0.67. — [RSNA RYAI özeti](https://pubs.rsna.org/doi/abs/10.1148/ryai.240841)
- Açık veri sayfasına göre DICOM formatında, üç sınıf var (BI-RADS 0, 1-2, 4-5): 10 740 eğitim olgusu ve 2000 test olgusu; ayrıca yoğunluk a–d ve kadran bilgisi. — [acikveri.saglik.gov.tr](https://acikveri.saglik.gov.tr/Home/DataSets?categoryId=12)
- 2023 yarışmasında 42 finalist takım vardı. Takımların ortalama F1'leri: BI-RADS 0 için 0.255, 1-2 için 0.417, 4-5 için 0.537. Takımların 1-2 ve
  4-5 F1'leri arasında güçlü pozitif korelasyon görülmüş. Raporlanan yanlılık kaynağı: 4-5 olguların fazla örneklenmesi. — [HealthManagement](https://healthmanagement.org/c/decision-support/news/mammosightr-nationwide-bi-rads-labelled-mammograms)
- 2023 puanlaması: BI-RADS %70, kompozisyon %15, kadran %15 ağırlıklı. BI-RADS yanlışsa kompozisyon ve kadran da yanlış sayılıyor. Bir
  ortaöğretim takımının (ID 180522) yöntemi: hastanın 4 görüntüsü 4728×5928 boyutunda tek görüntüde birleştirilip 832×832'ye küçültülmüş, EfficientNet-B3 ile batch 4,
  85 epoch eğitilmiş. Sonuç 3 sınıfta test doğruluğu 0.685 (eğitim doğruluğu 0.994, aşırı uyum). Sınıf dağılımı korunmadan yapılan bölmede doğruluk
  0.56–0.58'de kalmış. İki aşamalı bir ensemble denenmiş: önce yoğunluk AB/CD olarak ayrılıyor, sonra her grup için ayrı BI-RADS modeli çalışıyor. — [Takım PDR'ı (pdf)](https://ardabakici.com/papers/teknofest2023.pdf)
- 2024 yarışması iki aşamalıydı: (1) görüntüde kitle/kalsifikasyon tespiti ve BI-RADS tahmini, (2) rapordan NER ve BI-RADS tahmini. 5393 takım başvurmuş,
  58 takım finale kalmış. Ölçüt makro F1. — [Sağlık Bakanlığı SBSGM](https://sbsgm.saglik.gov.tr/TR-105816/teknofest-2024-saglikta-yapay-zeka-yarismalari-tamamlandi.html); [2024 şartnamesi](https://cdn.teknofest.org/media/upload/userFormUpload/Sa%C4%9Fl%C4%B1kta_Yapay_Zeka_Yar%C4%B1%C5%9Fmas%C4%B1_2024_%C5%9Eartname_K9hd0.pdf)
- 2023 ön eleme (PDR) listesinde lise kategorisinde "Zen Yapay Zeka" 93.67 puanla ilk sırada. Bu puan rapor puanı, model skoru değil. — [Teknofest duyurusu](https://www.teknofest.org/en/content/announcement/teknofest-2023-artificial-intelligence-in-health-competition-project-presentation-report-results-have-been-announced)
- MammosighTR üzerinde detektör mimarilerini karşılaştıran bir benchmark var (Azgınoğlu, *CMES* 2026). Model başına sonuçlar alınamadı. — [Avesis kaydı](https://avesis.kayseri.edu.tr/yayin/0a71a17b-c6d3-4ad9-b8d6-9832656f963b/a-comparative-benchmark-of-deep-learning-architectures-for-ai-assisted-breast-cancer-detection-in-mammography-using-the-mammosightr-dataset-a-nationwide-turkish-screening-study-20162022)
- Ayrıca TR-BI-RADS adlı bir Türk BI-RADS veri seti makalesi var (Hacettepe). İçeriği incelenmedi. — [Avesis](https://avesis.hacettepe.edu.tr/yayin/e2387745-595f-4a41-be10-28e217cc03c3/tr-bi-rads-a-novel-dataset-for-bi-rads-based-mammography-classification)

### Inferences
- Bizim holdout'taki ~0.70 dengeli Macro F1, Teknofest 2023 finalist ortalamalarının (1-2 için 0.42, 4-5 için 0.54) çok üstünde. Ancak görevler
  farklı: 3 sınıf, BI-RADS 0 dahil ve olgu düzeyinde. Yine de MSR'den ve gerçek yarışma verisinden gelen sınıf sinyalinin gürültülü
  olduğunu gösteriyor.
- Yoğunluğa göre ayrılmış modeller ya da yoğunluk yardımcı başlığı Teknofest takımlarında da motivasyon olarak görülüyor (yoğun memede lezyon zor
  ayrışıyor). Ölçülmüş bir kazanç raporu yok.
- "1-2 ve 4-5 F1'leri arasında güçlü korelasyon" bulgusu, genel model kalitesinin her iki sınıf grubunu birlikte yükselttiğini düşündürüyor.

### Gaps
- Teknofest 2023 ve 2024 dereceye giren takımların model ayrıntıları ve skorları bulunamadı. GitHub'da bir kazanan reposu da bulunamadı.
- MammosighTR makalesinin tam metni (403) ve olası model baseline'ları okunamadı.

## 3. Sınırlı hesapla eğitim hileleri (AMP, gradient checkpointing, ilerleyici çözünürlük, yüksek çözünürlükte son epoch'lar, damıtma, pseudo-label)

### Takeaway
Yarışma kaynaklarında doğrudan ölçülen tek somut sınırlı-hesap hileleri şunlar: gradient checkpointing (4. sıra config'lerinde
seçenek olarak var), yardımcı kayıpla hızlı yakınsama, 1. sıranın aşamalı eğitimi ve küçük bir ROI detektörü. Pseudo-label konusunda
1. sıra yazarı, belirsiz BI-RADS 4 için önerisini yalnız fikir olarak dile getiriyor. İlerleyici çözünürlük ve damıtma için kaynaklı
bir kazanç rakamı bulunamadı.

### Cited Findings
- 4. sıra (CDI): Önerilen bellek ≥40 GB. Daha küçük GPU'lar için eğitim config'lerinde gradient checkpointing açılabiliyor. Altyapı NVIDIA PyTorch 22.10 Docker. — [GitHub darraghdog](https://github.com/darraghdog/breast-cancer-detection)
- 4. sıra: "Yardımcı kayıp yakınsama süresini çok iyileştirdi." — [4th place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/cdi-4th-place-solution)
- 1. sıra: İki aşamalı eğitim (`stage1`/`stage2` checkpoint'leri). Tek A100'de fold başına ~2 gün. Çıkarım TensorRT ile hızlandırılmış. — [GitHub dangnh0611](https://github.com/dangnh0611/kaggle_rsna_breast_cancer)
- Pseudo-label pratiği (RSNA tartışması): Hataları en aza indirmek için yalnız en yüksek güvenli OOF tahminleri pseudo-label olarak kullanılmalı. — [RSNA tartışma 372567 (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/discussion/372567)
- 6. sıra: Batch ve LR düşürülerek bellek ihtiyacı azaltılabiliyor. 1024×512 çoklu görünüm modeli, 1536×768 füzyonsuz modelle aynı private skoru (0.46) almış. — [GitHub analokmaus](https://github.com/analokmaus/kaggle-rsna-breast-cancer)

### Inferences
- 20 saat/hafta T4 bütçesiyle şu sıra mantıklı görünüyor. (a) 1024×512'de ana eğitim, ardından 1280×640 ya da 1536×768'de kısa ince ayar
  (2–3 epoch). Bu yaygın bir pratik; bu çalışmada ölçülmüş bir kaynak bulunamadı. (b) AMP ve gradient checkpointing ile B3/B4 ya da ConvNeXt-small denemek.
  (c) Test görüntülerinde yalnız yüksek güvenli tahminleri pseudo-label olarak kullanmak (800 test, sınıflar 200'er dengeli).
  Burada dikkat: test görüntüleri MSR'de örtüşüyor olabilir. Sızıntı kuralı yalnız etiketin görüntü dışından alınmasını yasaklıyor.
  Modelin kendi tahminiyle pseudo-label kural dışı görünmüyor, ama kullanıcı onayı gerekli.
- CDI'nin PIL sonucu, bizim önbellek üretimindeki yeniden boyutlandırma yöntemini (cv2 INTER_AREA ile PIL LANCZOS karşılaştırması) kontrol etmeye değer olduğunu gösteriyor.

### Gaps
- İlerleyici çözünürlük, büyük modelden küçük modele damıtma ve EMA'nın RSNA'daki ölçülmüş katkısı için kaynaklı rakam bulunamadı.
  Writeup tam metinleri gerekiyor.

## 4. BI-RADS 1↔2 ve 4↔5 karışıklığını azaltma (benign kalsifikasyon, lenf nodu, olgu-düzeyi etiket gürültüsü)

### Takeaway
Doğrudan "1 ile 2" ya da "4 ile 5" karışıklığını hedefleyen yarışma çözümü bulunamadı. Raporlanmış en yakın kanıtlar şunlar: ordinal kayıplar
(EMD, MCE&WK) sabit EfficientNet-B3'te macro-F1 ve AUROC'u tutarlı biçimde artırıyor; çoklu görünüm özellik birleştirme VinDr'de F1'i
%5'e kadar artırıyor; meme/görüntü düzeyindeki etiket belirsizliği için yumuşak etiketler kullanılıyor (RSNA 1. sıra).

### Cited Findings
- Ordinal kayıp: Sabit EfficientNet-B3 ile, 5 tohum ortalamasında, CE yerine ordinal kayıplar (özellikle EMD ve MCE&WK) "tutarlı biçimde daha yüksek
  AUROC ve macro-F1" veriyor. Kazanç özellikle ağır yanlış sınıflamaları (uzak sınıfa atama) azaltmada belirgin. — [Clinically Aware Learning, PMC12787087](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12787087/)
- Çoklu görünüm: Nguyen ve ark. her görünümden CNN özelliği çıkarıp özellikleri birleştiriyor ve LightGBM ile BI-RADS ve yoğunluk tahmin ediyor.
  Bu yöntem tek görünümlü modelden F1'de %5'e kadar daha iyi. — [arXiv 2112.04490](https://arxiv.org/abs/2112.04490)
- Beş sınıflı BI-RADS çok daha zor: dört görünümlü CNN-VSSM modelinde 5 sınıfta en iyi F1 0.490, 3 sınıfta 0.779. — [arXiv 2507.16955](https://arxiv.org/html/2507.16955v1)
- Meme düzeyindeki etiketi tüm görüntülere yaymanın yarattığı belirsizlik için RSNA 1. sırası pozitif hedefi 0.9 yaptı. BI-RADS 4 gibi belirsiz olgular için
  yumuşak etiket ya da pseudo-label önerdi. — [1st place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- 5. sıra VinDr'de BI-RADS, yoğunluk ve lezyon tipi ile çok görevli ön eğitim yaptı. Lezyon tipi hedefi bulgu morfolojisini öğretiyor. — [5th place writeup (arama alıntısı)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/racers-5th-place-solution)

### Inferences
- 4↔5 için: MSR'de kadran bilgisi var (`quad_R`/`quad_L`). Kadran ya da bulgu konumunu yardımcı hedef yapmak ya da kadrana göre kırpılmış yama
  dalı eklemek, 4/5 morfolojisine (spiküler kitle, pleomorfik kalsifikasyon) odaklanmayı sağlayabilir. Kaynakta ölçülmüş bir kazanç yok.
- 1↔2 için: BI-RADS 2'nin tanımlayıcı bulguları (iri benign kalsifikasyon, intramamarian lenf nodu) küçük. Yüksek çözünürlük ve ROI kırpma (RSNA'daki
  YOLOX yaklaşımı) bu yüzden önemli olabilir. Olgu-düzeyi etiket gürültüsünü azaltmak için ordinal ve yumuşak hedefler denenebilir: 2 için [1:0.1, 2:0.9]
  ya da EMD kaybı. Ayrıca iki memeyi birlikte gören (bilateral) bir model, olgu düzeyindeki 1/2 etiketiyle daha tutarlı olabilir.
- Kendi bulgumuz zaten bu yönde: Sinkhorn/Hungarian dengeli atama tek modele göre küçük ama gerçek bir kazanç verdi (balance_eval). Organizatörlerin
  RSNA analizindeki "farklı modeller farklı vakaları yakalar" bulgusu da ensemble'ı destekliyor.

### Gaps
- BI-RADS 1 ile 2'yi (benign kalsifikasyon ve lenf nodu) ayırmaya özel, ölçülmüş bir teknik bulunamadı.
- Olgu-düzeyi etiketin iki memeye uygulanmasından doğan gürültüyü azaltmak için MIL ya da co-teaching gibi yöntemlerin mamografi BI-RADS'ta raporlanmış
  kazancı aranmadı veya bulunamadı.
