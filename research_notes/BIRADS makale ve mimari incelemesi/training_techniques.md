# Gürültülü, sıralı ve dengesiz etiketli mamografi sınıflandırmasında eğitim ve çıkarım teknikleri: ölçülmüş etki büyüklükleri ve T4 bütçemize uygunluk

**Kapsam notu (5 Kasım 2026).** Önceki notlarda ele alınan konular burada tekrar edilmiyor, gerektiğinde yalnız atıf yapılıyor. Bunlar: sıralı kayıplar (EMD, CDW-CE, CORAL/CORN), DITL/A-DWCE (VinDr'de CE'ye göre +1,5 puan Macro F1), Arazo ve ark.'nın confirmation bias reçetesi (mixup + batch başına asgari etiketli örnek), etiket kayması için EM/BBSE/TENT/BN uyarlaması, Sinkhorn/PT-MAP ve RSNA 2023 ilk 10 özeti ([competition_tricks.md](</home/user/syz/research_notes/BIRADS skor artırma mimarileri/competition_tricks.md>), [pseudo_label.md](</home/user/syz/research_notes/BIRADS ek veri ve pseudo label/pseudo_label.md>), [rapor](</home/user/syz/reports/BIRADS ek veri ve pseudo label.md>)). Kaynakların neredeyse hiçbiri bizim kurulumumuzu ölçmüyor: meme düzeyi, 4 sınıflı BI-RADS, dengeli test, Macro F1. Aşağıdaki "beklenen kazanç" değerleri bu yüzden benim çıkarımım. Tek koşu gürültümüz ±0,01 olduğundan +0,01'in altındaki hiçbir fark tek koşuyla kanıtlanamaz.

**Karşılaştırma için mevcut tarif** ([train_v13/train.py](/home/user/syz/kaggle_notebooks/train_v13/train.py)):
- Model: `tf_efficientnet_b2`, Mammo-CLIP başlangıcı, 1024×512, 9–16 epoch, batch 8.
- Optimizasyon: AdamW (kodlayıcı LR 1e-4, baş 1e-3, wd 1e-2) ve OneCycleLR (pct_start 0,1). OneCycle LR'yi eğitimin sonunda fiilen 0'a indiriyor.
- BN: çalışma istatistikleri donuk.
- Kayıp ve örnekleme: CE + label smoothing 0,05, sınıf dengeli `WeightedRandomSampler` (1/cls_n × örnek ağırlığı × PL ağırlığı 3).
- Baş: Linear(2d→512) → GELU → Dropout 0,3 → Linear(512→4).
- Augmentation: ±10° döndürme, 0,9–1,1 ölçek, küçük öteleme, %50 olasılıkla gamma 0,7–1,4, kontrast 0,85–1,15, parlaklık ±0,08, %50 olasılıkla üst-alt çevirme.
- Kullanılmayanlar: `drop_path_rate` verilmemiş (timm varsayılanı 0). Mixup, CutMix, Cutout ve elastik dönüşüm yok.
- TTA: `flip(2)`, yani yükseklik ekseninde (üst-alt) çevirme. Görev tanımında "horizontal flip" yazıyor; eğitimdeki `im[::-1]` ile aynı dönüşüm.
- Tohumlar: v6, v7, v8, v12, v13 ve v14 aynı torch tohumunu (42) kullanıyor; v10 ve v11 `train_seed=7` kullanıyor ([train_v*/train.py](/home/user/syz/kaggle_notebooks/)).

**Öncelik özeti (tamamı çıkarım; kanıtlar aşağıdaki bölümlerde):**

| # | Teknik | En güçlü kanıt | T4 maliyeti | Beklenen Δ dengeli Macro F1 |
|---|---|---|---|---|
| 1 | Aynı başlangıçlı ve aynı tohumlu koşuların ağırlık çorbası (v6, v7, v8, v12–v14); açgözlü ekleme | DiWA'da ağırlık ortalaması ≈ ensemble (67,6 vs 67,2); açgözlü çorba en iyi tek modelden +0,7 | 0 GPU, CPU'da dakikalar | Ensemble düzeyi, tek model maliyetiyle; çorba bozulursa 0 |
| 2 | Holdout'ta seçilmiş ya da öğrenilmiş TTA (öteleme/kırpma, 1,0–1,1 ölçek) | Öğrenilmiş birleştirme ImageNet'te +1 ile +3; TTA'nın değiştirdiği tahminlerin ~1/3'ü yanlışa dönüyor | Yalnız çıkarım, dakikalar | 0 ile +0,005 |
| 3 | 1024×512 checkpoint'ten 1–2 epoch 1280×640 ince ayar (çeşitlilik üyesi) | FixRes: düşük çözünürlükte eğitip yüksek çözünürlükte ince ayarlamak, tam yüksek çözünürlüklü eğitime eşit | ~1–1,6 sa | Ensemble'a +0,003 ile +0,01 (v8'in katkısı +0,012 idi) |
| 4 | 3. PL turu: 800 örneğin tamamı, yumuşak Sinkhorn hedefi, `drop_path_rate` 0,1–0,2 | Noisy Student: turlar +0,5 / +0,3 puan, öğrenci gürültüsü kazancı taşıyor; Curriculum Labeling: PL oranını artırmak her turda kazandırıyor | 1 koşu (~4 sa) | +0,003 ile +0,008 |
| 5 | LS 0,05 → 0,1–0,15, ya da SCE / ELR | %20 gürültüde LS ImageNet'te +0,7, CIFAR-100'de +3,6; Clothing1M'de SCE +1,9, ELR +3,8 | 1 koşu | 0 ile +0,01 |
| 6 | SWA kuyruğu: son 3 epoch sabit LR, epoch başına ağırlık ortalaması | SWA ImageNet'te +0,6 ile +0,8; SWAD dağılım içinde SWA'ya göre +0,6 | 1 koşu (ek maliyet ~0) | 0 ile +0,005 |
| 7 | Kare kök örnekleme + Sinkhorn (isteğe bağlı cRT) | Kare kök 46,8 vs sınıf dengeli 45,1, cRT 49,6 (ağır dengesizlikte) | 1 koşu; cRT dakikalar | 0 ile +0,005 |
| 8 | Çapraz uydurmalı confident learning ile ağırlık düşürme | ImageNet'te "orta" kazanç; DITL +1,5 puan (önceki not) | ~4–7 sa | 0 ile +0,015 |
| – | Önerilmeyenler: SAM (adım 1,7–3,2×), Co-teaching (2×), DivideMix (≥3×, çökme riski), FixMatch/Mean Teacher, eğitim verisinde offline damıtma, CLAHE/histogram eşitleme, LDAM/focal | | | |

Atıf yapabilmek için aynı koşuda en fazla bir değişiklik denenmeli ve eşleştirilmiş tohum kullanılmalı (v10/v11 gibi). Mümkünse iki tohumla koşulmalı.

## 1. Gürültülü ve öznel etiketlerle öğrenme: label smoothing ayarı, okuyucu uyuşmazlığından yumuşak etiket, co-teaching, DivideMix, ELR, GCE/SCE, confident learning, small-loss seçimi

### Takeaway
En sağlam kanıt ucuz, tek ağlı yöntemlerde. Label smoothing (α≈0,1–0,2), SCE ve ELR gerçek ya da sentetik gürültüde CE'ye göre +0,7 ile +3,8 puan kazandırıyor ve bizdeki "7. epoch'tan sonra düşüş" evresini hedefliyor. İki ağlı yöntemler (Co-teaching, DivideMix) tıbbi benchmark'larda tutarsız, DivideMix yüksek gürültüde çöküyor; 2–3 kat maliyetleri yüzünden 4,5 saatlik koşu bütçemize de sığmıyorlar.

### Cited Findings
- **Gürültüde label smoothing:** Gürültü %20 ve simetrik. CIFAR-100 ResNet-32: CE 57,06, LS (α=0,1) 60,70. ResNet-56: 54,93 → 59,04. CIFAR-10 ResNet-32: 80,44 → 83,95. ImageNet ResNet-v2-50'de α = 0 / 0,1 / 0,2 / 0,4 / 0,6 için doğruluk 70,86 / 71,12 / **71,55** / 70,95 / 70,59; forward correction α=0,4'te 73,35. Yazarlara göre α'yı gerçek gürültü oranından büyük seçmek bile yardımcı olabiliyor. Kalibrasyon (ECE) için en iyi değer 0,1. — [Lukasik ve ark., ICML 2020](https://ar5iv.labs.arxiv.org/html/2003.02819)
- **LS ve damıtma (çelişkili kanıt):** Gürültüsüz veride LS ile eğitilmiş öğretmen daha kötü damıtıyor. LS aynı sınıfın temsillerini sıkı kümelere çekiyor ve sınıflar arası benzerlik bilgisini logit'lerden siliyor. — [Müller, Kornblith, Hinton, NeurIPS 2019](https://arxiv.org/abs/1906.02629). Buna karşılık %20 gürültüde öğretmene LS uygulamak damıtmayı iyileştiriyor: CIFAR-100 ResNet-56 öğrencisi 64,31 → 65,63, öğrenciye LS uygulandığında ise 64,50. — [Lukasik ve ark.](https://ar5iv.labs.arxiv.org/html/2003.02819)
- **Gerçek dünya gürültüsü (Clothing1M, ResNet-50):** CE 69,10, GCE 69,75, SCE 71,02, ELR 72,87, ELR+ 74,81 (arama motorunun ELR tablosundan alıntısı). — [ELR, Liu ve ark., NeurIPS 2020](https://arxiv.org/pdf/2007.00151). Başka bir tabloda CE 69,21, DivideMix 74,76. — [DLT, arXiv 2104.02570](https://arxiv.org/pdf/2104.02570). CE taban değeri makaleden makaleye 68,94 ile 69,21 arasında değişiyor. — [SELC, arXiv 2205.01156](https://arxiv.org/pdf/2205.01156)
- **Tıbbi benchmark (LNMBench):** 10 yöntem, 7 veri seti (PathMNIST, DermaMNIST, BloodMNIST, OrganCMNIST, DRTiD, KaggleDR+, CheXpert) ve 3 gürültü tipi; ResNet; ölçüt son 5 epoch'un ortalama doğruluğu. Ortalamada Co-teaching ve DISC en iyi. Simetrik gürültüde Co-teaching+ ile DivideMix, örneğe bağlı gürültüde Co-teaching ile CoDis, **gerçek dünya gürültüsünde SCE ile CDR** önde. Sayılar yalnız şekillerde. — [GitHub LNMBench](https://github.com/myyy777/LNMBench)
- Pattern Recognition 2026 benchmark'ı da Co-teaching ve DISC'i en tutarlı buluyor; DivideMix simetrik gürültüde güçlü. Gerçek gürültülü veride tıbbi öz-denetimli ön eğitimli DivideMix varyantı daha yüksek (arama özeti). — [Pattern Recognition 2026](https://www.sciencedirect.com/science/article/pii/S0031320326006126)
- **Çökme riski:** İkili DermaMNIST ve PathMNIST'te, %20 ve %40 gürültüde DivideMix ile UNICON'un duyarlılığı 0,97'nin üstünde ama özgüllüğü düşük, yani tahmin çöküyor. Co-teaching özgüllüğü koruyor, ancak %40 gürültüde DermaMNIST duyarlılığı 0,508'e iniyor. — [arXiv 2604.23875](https://arxiv.org/html/2604.23875)
- **Maliyet:** DivideMix, PatchCamelyon'da GPU belleği yetmediği için batch 64 ile sınırlandırılmak zorunda kalınmış. — [Co-Correcting, arXiv 2109.05159](https://arxiv.org/pdf/2109.05159)
- Öz-denetimli ön eğitim (SimCLR veya rotasyon), %50–60 gürültüde hem Co-teaching'i hem DivideMix'i iyileştiriyor (COVID-QU-Ex). — [PMC11321236](https://pmc.ncbi.nlm.nih.gov/articles/PMC11321236/)
- **Mixup ve etiket bozulması:** CIFAR-10'da %20 bozuk etikette en iyi/son epoch test hatası ERM ile 12,7 / 16,6, mixup (α=8) ile 5,9 / 6,4. %50 bozuk etikette ERM 18,8 / 44,6, mixup+dropout 10,9 / 10,9. ERM'in son epoch'ta çok daha kötü olması, gürültülü etiketlerin eğitimin sonlarında ezberlendiğini gösteriyor. — [Zhang ve ark., ICLR 2018](https://ar5iv.labs.arxiv.org/html/1710.09412)
- **Confident learning (CL):** ImageNet doğrulama setinde 2.916 etiket hatası (%6) tahmin ediliyor. Algoritmanın işaretlediği adayların %54'ü kitle kaynaklı kontrolde gerçekten hatalı çıkıyor. Temizlenmiş veriyle eğitim doğruluğu "orta düzeyde" artırıyor; özette sayı yok. — [Northcutt ve ark., JAIR 2021](https://arxiv.org/abs/1911.00068)
- Retina görüntülerinde yinelemeli Cleanlab: veri ne kadar gürültülüyse etiket doğruluğu o kadar artıyor ve kazancın büyüğü ilk turda geliyor. Gürültüsüz veride otomatik temizlik etiket doğruluğunu hafifçe düşürüyor. — [PMC11701072](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701072)
- CL ve özellik tabanlı CL, etiket hatası tespitinde duyarlılık pahasına kesinliği önceliyor; bazı hatalar kaçıyor. — [arXiv 2601.10084](https://arxiv.org/pdf/2601.10084)
- **Okuyucu dağılımından yumuşak etiket:**
  - CIFAR-10H'de insan etiket dağılımıyla eğitim, daha kaymış test setlerine genellemeyi ve saldırılara karşı dayanıklılığı artırıyor (özet; tablo okunmadı). — [Peterson ve ark., ICCV 2019](https://arxiv.org/abs/1908.07086v1)
  - Deri lezyonunda kitle kaynaklı etiketlerle yapılan bir çalışmada uyuşmazlıklı örnekleri çıkarmak en iyi sonucu vermiş; uyuşmazlık tek başına kullanıldığında da rastgeleden iyi. — [Cheplygina & Pluim 2018](https://www.alphaxiv.org/abs/1806.08174.md)
  - Meme yoğunluğu sınıflamasında her radyoloğun etiketini ayrı modelleyen karışıklık matrisli CNN (RegL) ensemble'ı, 279 görüntülük testte doğruluk 0,85 ve kappa 0,71'e ulaşıyor. — [CMPB 2022](https://repisalud.isciii.es/handle/20.500.12105/15173)
  - Glokom taramasında smoothing derecesi uyuşmazlık tipine ve okuyucu becerisine göre ayarlanıyor; göğüs röntgeninde smoothing gücü raporlardaki belirsizlik ifadelerine bağlanıyor. İki çalışmanın da sayıları alınamadı. — [arXiv 2406.03903](https://arxiv.org/pdf/2406.03903); [arXiv 2508.02495](https://arxiv.org/html/2508.02495v1)
- SAM, gürültülü etiketlere ait gradyan bileşenlerinin ağırlığını düşürerek gürültüye dayanıklılık sağlıyor. Bulgu teorik ve tıbbi olmayan deneylere dayanıyor. — [Luong ve ark., AISTATS 2026](https://proceedings.mlr.press/v300/luong26a.html)
- **Bizim gözlemimiz:** v6 (16 epoch) logda en iyi değeri ep7'de veriyor (0,676), son epoch'ta 0,663'e iniyor. v7 ve v8'de de en iyi ham epoch ep7. — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
- Bizim gürültümüz simetrik değil, yapısal. Kaynakları iki: olgu düzeyindeki 2 etiketinin bulgusuz memeye yayılması ve 1↔2 / 4↔5 sınırlarındaki okuyucu belirsizliği. Simetrik gürültüde öne çıkan DivideMix bize uymuyor. LNMBench'te gerçek gürültüde önde olan SCE ve tek ağlı ELR daha uygun adaylar.
- "En iyi epoch 7, sonra düşüş" deseni, mixup tablosundaki "ERM'in son epoch'u en iyi epoch'undan çok kötü" deseniyle aynı. Bu, geç epoch'larda gürültülü etiketlerin ezberlendiğini düşündürüyor; 16 epoch'un kazandırmaması da bununla tutarlı. ELR (erken öğrenme hedeflerine bağlı düzenleyici), SCE ve daha güçlü LS tam bu evreyi hedefliyor.
- Maliyet sırası (T4, 1024×512, 10–12 epoch ≈ 3,5–4 sa):
  - LS 0,05 → 0,1–0,15 ve SCE/GCE: ek maliyet yok.
  - ELR: hesap ~1×; 13 bin × 4 boyutlu hedef belleği ister.
  - Co-teaching: ~2×. 12 epoch ~7 saate çıkar ve bütçeyi aşar; ya 6 epoch ya da 768×384 gerekir.
  - DivideMix: ≥3× (iki ağ, MixMatch, her epoch GMM). Elenmeli.
- Lukasik'e göre α gürültü oranından büyük de seçilebilir. 1↔2 sınırındaki tahmini gürültümüz yüksek, bu yüzden 0,05 muhtemelen düşük kalıyor. Öte yandan Müller'e göre güçlü LS öğretmenin damıtma değerini düşürüyor; ensemble'ı PL öğretmeni olarak kullandığımız için LS'yi artırmak PL kalitesini etkileyebilir. Lukasik'in gürültülü deneyinde ise LS'li öğretmen daha iyi damıtıyor. Bizim veri gürültülü olduğu için ikinci sonucun daha geçerli olduğunu düşünüyorum.
- Sınıf çiftine özgü yumuşak hedef (2 için {1: 0,1, 2: 0,9}; 5 için {4: 0,1, 5: 0,9}), "klinik bilgili LS"in en ucuz biçimi. Bu, kaynaklarda bizim kurulumumuzda ölçülmüş değil. MSR meta verisinde okuyucu başına etiket yok (sütunlar case, view_code, laterality, view, birads, density, path…; [CLAUDE.md](/home/user/syz/CLAUDE.md)). Gerçek okuyucu dağılımı olmadığından en yakın vekil ensemble olasılıkları.
- CL örneklem dışı olasılık gerektiriyor; eğitim örnekleri üzerindeki kendi tahminlerimiz ezberlenmiş durumda.
  - İki yarıya çapraz uydurma (2 × ~1,8 sa) ve ardından temiz bir koşu (~3,5 sa) toplam ≈ 7 sa tutar.
  - Daha ucuz seçenekler: 512×256'da çapraz uydurma (kabaca 4× ucuz) ya da ezberden önceki erken epoch'ların (1–3) kayıplarıyla small-loss sıralaması.
  - Hedeflenecek kitle muhtemelen 1↔2 sınırı. Bu yöntem ailesinin kazanç tavanı için en iyi işaret DITL'in +1,5 puanı ([önceki rapor](</home/user/syz/reports/BIRADS ek veri ve pseudo label.md>)).
- Beklenen kazanç: LS, SCE ve ELR için 0 ile +0,01, CL için 0 ile +0,015. Hepsi tohum gürültüsüyle aynı büyüklükte.

### Gaps
- Mamografi ya da BI-RADS için gürültülü etiket yöntemlerini karşılaştıran ölçülmüş bir çalışma bulunamadı. LNMBench'in sayıları yalnız şekillerde.
- Clothing1M değerleri arama motorunun tablo alıntılarından alındı, PDF'lerde doğrulanmadı. Co-teaching'in Clothing1M sonucu bulunamadı.
- CL'nin tıbbi sınıflamadaki sayısal kazancı (segmentasyon dışında) ve ImageNet ResNet-18 budama tablosu alınamadı.
- CIFAR-10H yumuşak etiket kazancının sayıları okunamadı.

## 2. Regularizasyon ve optimizasyon: mixup/CutMix, SWA/SWAD, model soups ve koşular arası ağırlık ortalaması, SAM, stochastic depth, katman bazlı LR, ilerleyici çözünürlük ve son epoch'larda yüksek çözünürlük

### Takeaway
Ağırlık ortalamasının kanıtı güçlü, ama kazancın çoğu dağılım dışında: DomainBed'de ERM'e göre +1,4 (SWA) ile +2,7 (SWAD) puan, dağılım içinde birkaç onda bir puan. Koşular arası çorba ensemble ile başa baş gidiyor, tek model maliyetinde, ve bizde neredeyse bedava test edilebilir. Mixup'ın kazancı uzun eğitim istiyor; SAM adım başına 1,7–3,2 kat pahalı. FixRes, tam yüksek çözünürlüklü eğitim yerine kısa bir yüksek çözünürlüklü ince ayarın yetebileceğini gösteriyor.

### Cited Findings
- **SWA:** CIFAR-100'de aynı bütçede SGD'ye göre +0,6 ile +1,4 (WRN-28-10 80,82 → 81,46; PreResNet-164 78,49 → 79,77; VGG-16 72,55 → 73,91). 1,5 kat bütçede kazanç +1,3 ile +1,9. ImageNet'te önceden eğitilmiş modellerin üstüne 10 ek SWA epoch'u: ResNet-50 76,15 → 76,97, ResNet-152 78,31 → 78,94, DenseNet-161 77,65 → 78,44. Kazancın çoğu ilk 5 epoch'ta geliyor (ResNet-50 76,83). LR sabit ya da döngüsel tutuluyor. BN'li ağlarda sonda veri üzerinden bir geçişle BN istatistikleri yeniden hesaplanmalı. — [Izmailov ve ark., UAI 2018](https://ar5iv.labs.arxiv.org/html/1803.05407)
- **SWAD:** DomainBed (5 veri seti, ResNet-50) ortalamaları: ERM 64,2 (yazarların kopyası), SWA 65,6, SWAD 66,9. EMA yalnız PACS'ta ve farklı bir protokolle raporlanmış: EMA 85,5, ERM 85,3. PACS'ta SWAD, SWA'dan dağılım içinde 0,6, dağılım dışında 1,2 puan iyi. SWAD her iterasyonda ağırlık örnekliyor, başlangıç ve bitişi doğrulama kaybına göre seçiyor; BN donuk. — [Cha ve ark., NeurIPS 2021](https://ar5iv.labs.arxiv.org/html/2102.08604)
- **DiWA (ayrı koşuların ağırlık ortalaması), DomainBed ortalamaları:**
  - Rastgele baş başlangıcıyla: ERM 64,6, MA 66,6, 20 modelli ensemble 67,1, tek tip DiWA (M=20) 66,8.
  - Önce lineer yoklama (LP) ile başlatılmış başla: ERM 65,6, ENS 67,2, tek tip DiWA M=20 67,6, M=60 68,0.
  - Yöntemin iki koşulu var: ortak başlangıç ve ılımlı hiperparametre aralığı. Sınıflandırıcılar benzer başlatılmazsa DiWA üyelerinden kötü olabiliyor.
  - Kaynak: [Ramé ve ark., NeurIPS 2022](https://ar5iv.labs.arxiv.org/html/2205.09739)
- **Model soups:**
  - CLIP ViT-B/32 ImageNet: en iyi tek model 80,38, tek tip çorba 79,97, açgözlü çorba 81,03, ensemble 81,19. Tek tip çorba dağılım kaymasında en iyi tek modeli geçiyor (51,45 vs 47,83).
  - ViT-G/14: açgözlü çorba 90,94, en iyi model 90,72.
  - Tek tip çorba, üyelerden biri düşük doğruluklu olduğunda bozuluyor. Yüksek LR ile yapılan ince ayarlar arasında hata bariyeri oluşuyor. Yöntem ortak, önceden eğitilmiş bir başlangıç varsayıyor.
  - Kaynak: [Wortsman ve ark., ICML 2022](https://ar5iv.labs.arxiv.org/html/2203.05482)
- Dermoskopide yedi farklı çözünürlükte ince ayarlanmış modellerin ağırlık ortalaması, holdout performansını korurken dış klinik verisinde genellemeyi ve kalibrasyonu iyileştirmiş. Özette sayı yok. — [Maron ve ark., EJC 2022](https://epub.ub.uni-muenchen.de/112091)
- **Mixup (ImageNet):** 90 epoch'ta ResNet-50 +0,2, ResNet-101 +0,6; 200 epoch'ta ResNet-50 +1,5. Önerilen α aralığı 0,1–0,4; büyük α yetersiz uyuma yol açıyor. — [Zhang ve ark.](https://ar5iv.labs.arxiv.org/html/1710.09412)
- **Pseudo-label eğitiminde mixup:** Hatayı her augmentation düzeyinde düşürüyor (CIFAR-10, 4 bin etiket): orta augmentation'da 22,8 → 16,11, RandAugment'ta 11,38 → 8,88. SWA'nın katkısı küçük (8,88 → 8,59). — [Curriculum Labeling, AAAI 2021](https://ar5iv.labs.arxiv.org/html/2001.06001)
- **Mamografide CutMix:** VinDr-Mammo'da ikili görev (BI-RADS 2 vs 4+5), ResNet-34, 800×800, iki görünümlü füzyon. Taban Macro F1 75,98; bölge seçimli CutMix 76,54 (+0,56); Fourier uyarlamasıyla 76,96; tam sentezle 77,32. Aynı makalede füzyonsuz model 71,48, DIVF füzyonu 75,98. Tek koşu, tohum varyansı verilmemiş. — [Nguyen ve ark., ICCVW 2023](https://ar5iv.labs.arxiv.org/html/2309.03506)
- **RSNA 2023 (arama alıntıları):** 10. sıra CutMix, MixUp, grid distortion, elastik dönüşüm ve CLAHE kullanmış; ablasyon sayıları okunamadı. 6. sıra EMA ve basit ağırlık ortalaması kullanmış; pF1 kararsız olduğu için AUCPR'yi vekil metrik almış. — [10. sıra](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/slow-start-10th-place-solution); [6. sıra](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/chiral-mistrals-6th-place-solution-multi-view-mult)
- **SAM (tıbbi):** GDPH&SYSUCC meme ultrasonu (2.405 görüntü, tek %80/%20 bölme, %100 eğitim doğruluğuna kadar eğitim).
  - ResNet-50: Adam 80,2 → SAM 84,0; eğitim 12 dk'dan 38 dk'ya çıkıyor.
  - VGG16: 84 → 87,5; 14 dk'dan 24 dk'ya.
  - ViT: 80 → 82,5.
  - ASAM ve GSAM ResNet-50'de 84,2 ama 420 ve 1.440 dk sürüyor. WSAM ve CR-SAM ResNet-50'de tabanın altında kalıyor.
  - Yazarlar yalnız SAM'i tutarlı buluyor. — [arXiv 2408.04065 / IEEE Access 2025](https://arxiv.org/abs/2408.04065)
  - ISBI 2022'deki bir çalışma, kalp ultrasonu ve COVID röntgeninde SAM ile %5–10 genelleme artışı bildiriyor (özet alıntısı). — [ISBI 2022](https://rc.signalprocessingsociety.org/conferences/isbi-2022/spsisbi22vid0033)
- **Öğrenci gürültüsü (stochastic depth, dropout, augmentation):** Noisy Student'ta bu üçü öğrenciden kaldırılınca B5 doğruluğu 83,9'dan 83,2'ye iniyor (1,3 M etiketsiz; denetimli taban 83,3). 130 M etiketsizde 85,1 → 84,3. — [Xie ve ark., CVPR 2020](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Çözünürlük (FixRes):** RandomResizedCrop ile 224'te eğitilen ResNet-50, ince ayarsız testte 224'te 77,0, 288'de 78,4 alıyor. Sınıflandırıcı ve son BN ince ayarlanınca 384'te 79,0'a çıkıyor. 128'de eğitilip 224'te ince ayarlanan model 77,1 alıyor, yani 224'te tam eğitimle (77,0) aynı. Etkinin çoğu RandomResizedCrop'tan geliyor: sabit kırpmayla eğitimde en iyi test çözünürlüğü 256'ya iniyor (75,2) ve fark küçülüyor. — [Touvron ve ark., NeurIPS 2019](https://ar5iv.labs.arxiv.org/html/1906.06423)
- **Bizim gözlem:** v8 (1280×640, ~7,8 GPU-saat) tek başına v7'den farksız (0,687 vs 0,684), ama ensemble'a çeşitlilik katıyor (v6+v7 0,701 → v6+v7+v8 0,713). EMA (0,9995) belirgin kazanç getirmedi. — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
- **EMA ve SWA:** OneCycleLR LR'yi sonda fiilen 0'a indiriyor. EMA'nın (0,9995) zaman sabiti ~2.000 adım; epoch başına ~1.700 adımla (batch 8) bu ≈ 1,2 epoch ediyor. Bu yüzden EMA son ağırlıkla neredeyse aynı ve kazandırmaması beklenen bir sonuç. SWA'nın kazancı sabit ya da döngüsel LR'li bir kuyruktan geliyor. Örnek: son 3 epoch'ta LR'yi maksimumun 0,2–0,3 katında tutup her epoch'ta (ya da çeyrek epoch'ta bir) ağırlıkları ortalamak. BN istatistikleri donuk olduğu için yeniden hesaplamaya gerek yok. Kaynaklardaki dağılım içi kazanç (ImageNet'te +0,6 / +0,8, PACS'ta SWAD'ın SWA'ya karşı +0,6) bizde kabaca 0 ile +0,005 F1'e karşılık gelebilir. Asıl değeri final günü gelecek bilinmeyen veriye karşı dayanıklılık.
- **Koşular arası çorba en ucuz deney.**
  - Adaylar: aynı Mammo-CLIP başlangıcından ve aynı torch tohumuyla (42) eğitilmiş v6, v7, v8, v12, v13 ve v14. Tohum aynı olduğu için baş başlangıcı da muhtemelen aynı; bu, ortalamanın çalışıp çalışmadığına bakarak dolaylı doğrulanır.
  - Uygulama: ağırlıkların tek tip ortalaması holdout'ta CPU'da dakikalar içinde ölçülür. Açgözlü çorba (holdout'ta ölçerek üye ekle) tek tip çorbanın bozulma riskini azaltır. Holdout'a aşırı uyumu önlemek için `src/balance_eval.py`'deki yarı-yarı protokol kullanılmalı.
  - DiWA'ya göre baş başlangıcı farklı olan koşular (v10/v11, tohum 7) ortalamayı bozabilir.
  - Maron'un yedi çözünürlüklü çorbası, aynı başlangıçtan gelen v8'in (1280×640) de çorbaya girebileceğini düşündürüyor.
  - Getirisi: çorba ensemble'a yaklaşırsa CPU çıkarım maliyeti 4–5 modelden 1'e iner.
- **Mixup/CutMix:** Mamografide ölçülmüş tek kazanç +0,56 F1 (tek koşu, ikili görev); ImageNet'te kısa eğitimde kazanç +0,2. 10–12 epoch'luk tarifimizde büyük kazanç beklemiyorum. En güçlü gerekçeler gürültülü etiket (CIFAR-10'da %20 gürültüde son epoch hatası 16,6 → 6,4) ve PL (Arazo, Curriculum Labeling). Bu yüzden mixup'ı ilk önce PL'li bir öğrenci koşusunda, küçük α (0,2–0,4) ile denemek mantıklı. Uyarı (çıkarım): iki mamogramı karıştırmak küçük kalsifikasyonların kontrastını yarıya indirir. CutMix'te de yapıştırılan bölge lezyonu içermeyebilir ve etiket oranı yanlış olur; Nguyen'in "bölge seçimi" bu sorun için var.
- **SAM:** Ölçülen tıbbi örnekte adım başına 1,7–3,2 kat yavaş. 4,5 saatlik bütçede 1024×512'de en fazla 4–5 epoch'a izin verir, kanıt da küçük ve tek bölmeli. Önerilmez; en fazla kısa bir son ince ayarda denenebilir.
- **Stochastic depth:** Bizde kapalı (`drop_path_rate` verilmemiş). Noisy Student ablasyonu, PL kazancının bir kısmını öğrenci gürültüsünün taşıdığını gösteriyor. PL öğrencilerinde `drop_path_rate=0,1–0,2` sıfır maliyetli bir değişiklik.
- **Katman bazlı LR:** Kodlayıcı ve baş için zaten iki ayrı LR grubu var (1e-4 / 1e-3). CNN ince ayarında katman bazlı LR azaltma (LLRD) için ölçülmüş kanıt bulamadım (Gaps).
- **Yüksek çözünürlük:** FixRes'in "128'de eğit, 224'te ince ayarla = 224'te tam eğit" sonucu, v8'in 7,8 saatlik tam eğitimi yerine bir 1024×512 checkpoint'ini 1280×640'ta 1–2 epoch (≈1–1,6 sa) ince ayarlamanın benzer bir çeşitlilik üyesi üretebileceğini düşündürüyor. Affine ölçek aralığımız dar (0,9–1,1) ve RandomResizedCrop kullanmıyoruz. Bu yüzden ince ayarsız "testte daha yüksek çözünürlük" kazancı muhtemelen küçük; yine de 1,1× test çözünürlüğü holdout'ta dakikalar içinde ölçülebilir.

### Gaps
- RSNA 2023 çözümlerinde EMA, SWA, mixup ve elastik augmentation'ın ölçülmüş katkısı okunamadı (Kaggle yazıları JS ile render ediliyor).
- BN'li CNN'lerde (EfficientNet) model soups davranışını inceleyen bir çalışma bulunamadı. DiWA'da M=5 sonucu verilmemiş.
- Mamografide SAM, LLRD, stochastic depth ve ilerleyici yeniden boyutlandırma (EfficientNetV2 tarzı) için ölçülmüş sonuç bulunamadı.
- Dört sınıflı BI-RADS'ta mixup/CutMix ablasyonu bulunamadı.

## 3. Bilgi damıtma, self-distillation, Noisy Student / yarı denetimli öğrenme ve dönüştürücü test pseudo-label'ı (tur sayısı, yumuşak ve sert etiket, eşikler, confirmation bias)

### Takeaway
Literatür bizim ölçtüğümüz desenle uyumlu: her PL turu kazandırıyor ama getiri azalıyor (Noisy Student'ta +0,5, sonra +0,3 puan). Sonraki turu değerli kılabilecek üç değişikliği kanıt destekliyor: etiketsiz verinin tamamını yüzdelik takvimle dahil etmek, yumuşak hedef kullanmak ve öğrenciyi gürültülendirmek. Eğitim verisi üzerinde ensemble'dan tek modele damıtma ise T4 bütçemizde önerilmez: çok uzun eğitim istiyor ve öğretmenin eğitim örneklerindeki tahminleri ezberlenmiş.

### Cited Findings
- **Turlar:** EfficientNet-L2 öğrencisi 1. turda 87,6, 2. turda 88,1, 3. turda 88,4 alıyor. 3. turda etiketsiz:etiketli batch oranı 14:1'den 28:1'e çıkarılmış. 1. turun öğretmeni olan B7'nin doğruluğu 85,0. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Yumuşak ve sert etiket:** Alan dışı etiketsiz veride sert etiket performansı bozabiliyor, yumuşak etiket dayanıklı. Sayılar yalnız Şekil 5'te. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Eşik ve dengeleme:** Güven eşiği 0,3, sınıf dengeleme açık. Dengelemenin katkısı küçük modellerde küçük ama tutarlı. B0: denetimli 77,3, NS 77,9, dengelemesiz 77,6. B2: 80,0, 80,7, 80,6. B3: NS ve dengelemesiz ikisi de 82,1. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Öğretmen, başlangıç ve batch oranı:**
  - PL'ler gürültülü öğretmenle (aug, SD, dropout) üretilince doğruluk 83,9'dan 83,7'ye iniyor.
  - 86,4'lük öğretmenden başlatılan B7 öğrencisi 86,4'te takılıyor, sıfırdan eğitilen 86,9'a çıkıyor.
  - Etiketsiz:etiketli batch oranı güçlü öğretmenle önem kazanıyor: L2 öğretmeni (87,4) ile 3:1 oranda 87,4, 6:1 oranda 87,9.
  - Kaynak: [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Curriculum Labeling (CIFAR-10, 4 bin etiket, WRN-28):** Her tur etiketsiz verinin artan bir yüzdeliğini ekliyor: 1. turda en güvenli %20 (8 bin), 5. turda tamamı (41 bin). Her turda tüm etiketsiz set yeniden etiketleniyor. Modeli her tur yeniden başlatınca hata 10,04 → 8,56 → 7,03 → 6,22 → 5,41, önceki turdan ince ayarla devam edince 9,85 → 7,99 → 7,20 → 6,55 → 6,42. İnce ayar ilk iki turda biraz daha iyi, yeniden başlatma 3. turdan sonra öne geçiyor. Makale metni "en az %1" kazanç iddia ediyor, ama tablo bunu her turda desteklemiyor. — [Cascante-Bonilla ve ark., AAAI 2021](https://ar5iv.labs.arxiv.org/html/2001.06001)
- **Sabit eşik ile yüzdelik:** Orta augmentation'da 5 tur sonunda hata sabit 0,9 eşiğiyle 12,92, sabit 0,9995 eşiğiyle 15,29, yüzdelik takvimle 8,92. Tek seferlik sabit eşiklerde (0,1–0,9) hata 17,11–22,11, yüzdelikte 8,92. Güçlü augmentation'da sabit eşikler 6,21–8,57, yüzdelik 5,27. — [Curriculum Labeling](https://ar5iv.labs.arxiv.org/html/2001.06001)
- **Uzun ve tutarlı damıtma:** ResNet-50 öğrencisi, BiT-ResNet-152x2 öğretmenden (83,0) 9.600 epoch'luk damıtmayla 82,8'e ulaşıyor; aynı makalede bir yerde 82,31 de geçiyor, tutarsızlık doğrulanmadı. Önceden hesaplanmış, sabit öğretmen çıktılarıyla eğitilen öğrenci 600 epoch'tan sonra aşırı uyuyor. Öğretmen ve öğrenciye aynı augmentasyonlu görüntünün verildiği "function matching", 1.200 epoch'ta "consistent teaching"in 4.800 epoch'luk sonucunu yakalıyor. — [Beyer ve ark., CVPR 2022](https://arxiv.org/abs/2106.05237)
- **Ensemble → tek model:** CIFAR-100'de 10 bağımsız ResNet-34'ün ortalaması doğruluğu ~%5 artırıyor. Tek modeli gerçek etiket yerine ensemble çıktısına uydurmak, ensemble'ın üstünlüğünü aynı boyutta tek bir modele damıtıyor. Damıtılmış modellerin ensemble'ı, orijinal tek modellerin ensemble'ını geçmiyor. Tohumlar arası std %0,1–0,4. Self-distillation örtük olarak ensemble ve damıtmanın birleşimi gibi çalışıyor. — [Allen-Zhu & Li, ICLR 2023](https://arxiv.org/abs/2012.09816)
- **Self-distillation (Born-Again):** Aynı mimarili öğrenciler öğretmenlerini geçiyor. DenseNet tabanlı BAN'lar CIFAR-100'de tek modelde %15,5 doğrulama hatası veriyor (özet; öğretmen değerleri doğrulanmadı). — [Furlanello ve ark., ICML 2018](https://proceedings.mlr.press/v80/furlanello18a.html)
- **Yüksek çözünürlüklü öğretmen → düşük çözünürlüklü öğrenci (histoloji):** Çölyak veri setinde düşük çözünürlüklü öğrenci, yüksek çözünürlüklü öğretmeni 4 kat daha az hesapla geçiyor. Akciğer adenokarsinomunda 1,25× büyütmedeki öğrenci, 10× öğretmenin %3 yakınında kalıyor ve 64 kat ucuz. — [DiPalma ve ark. 2021](https://arxiv.org/abs/2101.04170)
- Tıbbi segmentasyonda ensemble'dan damıtılan tek ağ, ensemble'a göre performans kaybetmeden daha küçük ve hızlı. — [JMI 2022](https://ebooks.spiedigitallibrary.org/journals/journal-of-medical-imaging/volume-9/issue-05/052407/Knowledge-distillation-with-ensembles-of-convolutional-neural-networks-for-medical/10.1117/1.JMI.9.5.052407.full)
- OCT'de FixMatch ve MixMatch tüm etiket oranlarında transfer öğrenmeyi geçiyor; Mean Teacher bileşenini kapatmak sonucu değiştirmiyor. — [MCML](https://mcml.ai/publications/mfm+20/)
- **Bizim ölçümümüz:** Test PL'sinin 1. turu (v11) +0,008, 2. turu (v12) +0,010 getirdi; en iyi tek model 0,709. v11'in seçimi: Sinkhorn'lu ensemble'dan sınıf başına en güvenli 150 örnek (800'ün %75'i), sert etiket, örnekleme ağırlığı ×3. — [CLAUDE.md](/home/user/syz/CLAUDE.md); [train.py](/home/user/syz/kaggle_notebooks/train_v13/train.py)

### Inferences
- Getiri azalıyor ama sıfırlanmıyor. Noisy Student'ta ardışık turların ek kazancı +0,5'ten +0,3'e iniyor (~%60); 3. turdaki kazanç da ancak etiketsiz oranı büyütülünce geldi. Bizde 2. turun kazancı 1. turdan küçük değil. Bu, 3. turun da pozitif olabileceğini ama tek koşu gürültüsü (±0,01) içinde kalacağını düşündürüyor.
- 3. tur için önerilen değişiklikler (çıkarım):
  1. Curriculum Labeling'deki gibi seçilen oranı artır: %75'ten %100'e, yani 800 örneğin tamamı.
  2. Sert etiketin alan dışı riskine karşı Sinkhorn sonrası olasılıkları yumuşak hedef olarak kullan.
  3. Öğrenciyi gürültülendir: `drop_path_rate` 0,1–0,2, mevcut augmentation, PL örneklerinde isteğe bağlı mixup.
  4. Öğretmen tahminini gürültüsüz üret; TTA ortalaması sorun değil.
  5. Öğrenciyi her turda Mammo-CLIP'ten başlat. Zaten böyle yapıyoruz; Noisy Student da sıfırdan başlatmanın daha iyi olduğunu söylüyor.
  6. PL ağırlığını koru: ×3 ile 800 × 3 = 2.400 etkin örnek, 13 bin etiketli örneğin yanında ~%16. Noisy Student'taki yüksek oranlar (14:1) bize uymuyor, çünkü bizim etiketsiz setimiz küçük ve aynı alandan.
- Holdout'u şişirmeden 3. turun dönüştürücü kazancını ölçmenin tek yolu hâlâ önceki notta tarif edilen "sahte test" simülasyonu ([pseudo_label.md](</home/user/syz/research_notes/BIRADS ek veri ve pseudo label/pseudo_label.md>)).
- **Eğitim verisi üzerinde damıtma önerilmez.** Öğretmenlerin eğitim örneklerindeki tahminleri ezberlenmiş, yani one-hot'a yakın. Örneklem dışı tahmin yalnız holdout ve testte var. Beyer'e göre önceden hesaplanmış sabit öğretmen çıktıları aşırı uyuma yol açıyor ve damıtma yüzlerce, hatta binlerce epoch istiyor; biz 4,5 saatlik bir koşuda ~12 epoch yapabiliyoruz. Çevrimiçi öğretmen (3 B2'nin ileri geçişi) adım başına ~+1× maliyet ekler. Bu yüzden bizdeki doğru damıtma biçimi zaten yaptığımız şey: test üzerinde, ileride istenirse başka etiketsiz veri üzerinde de, ensemble PL'si.
- **Born-Again / self-distillation** tek modeli iyileştirebilir. Ancak aynı veri üzerinde öğretmen çıktıları ezberlendiğinde aktarılan bilgi azalır. Müller'e göre LS'li öğretmen (bizde 0,05) daha az "karanlık bilgi" taşır. Ölçülmemiş; düşük öncelik.
- **FixMatch / Mean Teacher:** 800 etiketsiz örnek için ikinci, güçlü augmentation'lı bir ileri-geri geçiş maliyeti ekler; OCT kanıtı da Mean Teacher'ı gereksiz buluyor. Önerilmez; offline PL daha ucuz.

### Gaps
- Tıbbi görüntülemede çok turlu, dönüştürücü (test setinde) PL ve yumuşak/sert etiket karşılaştırması için ölçülmüş sonuç bulunamadı. Noisy Student'ın yumuşak/sert farkı yalnız şekilde.
- Bilinen sınıf marjinalleriyle (Sinkhorn) üretilen PL'nin eşiksiz kullanımını ölçen bir çalışma bulunamadı.
- Mamografide FixMatch, Mean Teacher ve Noisy Student için sayısal sonuç yine bulunamadı (önceki notla aynı boşluk).
- Beyer'deki 82,8 ve 82,31 değerleri tutarsız görünüyor (arama özeti); kesin değer doğrulanmadı.

## 4. Dengesizlik ve Macro F1 karar kuralları: logit adjustment, balanced softmax, class-balanced kayıp, LDAM, focal; test önselinin dengeli olduğu bilinirken sonradan karar (Sinkhorn/Hungarian); TTA

### Takeaway
Sınıf dengeli örnekleme ve Sinkhorn, logit adjustment ile balanced softmax'ın sağladığı önsel düzeltmeyi zaten içeriyor. Bizim hafif dengesizliğimizde (~2,8:1) bu yöntem ailesinin ek kazancı küçük. Geriye iki ucuz kaldıraç kalıyor: temsil öğrenimi için örnekleme biçimi (kare kök ya da kademeli örnekleme, veya sınıflandırıcıyı sonradan yeniden eğitme) ve holdout'ta seçilmiş ya da öğrenilmiş TTA. Kaynaklara göre TTA'nın değiştirdiği tahminlerin üçte biri yanlışa dönüyor.

### Cited Findings
- **Örnekleme ve ayrık sınıflandırıcı (Kang ve ark.):** ImageNet-LT ResNeXt-50, ortak eğitim: örnek dengeli 44,4, sınıf dengeli 45,1, kare kök 46,8, kademeli dengeli 47,2. Temsil sabit tutulup sınıflandırıcı 10 epoch boyunca sınıf dengeli örneklemeyle yeniden eğitilince (cRT) 49,6, LWS ile 49,9. iNaturalist 2018 ResNet-50 (90 epoch): ortak eğitim 61,7, cRT 65,2, LWS 65,9. Ayrık eğitimde temsil için en iyi örnekleme örnek dengeli, yani doğal dağılım. — [Kang ve ark., ICLR 2020](https://ar5iv.labs.arxiv.org/html/1910.09217)
- Dengesizlik CNN performansına zarar veriyor. Aşırı örnekleme neredeyse tüm senaryolarda baskın yöntem; dengesizliği tamamen kaldıracak düzeyde uygulanmalı ve CNN'lerde aşırı uyuma yol açmıyor. Toplam doğru sayısı önemliyse önsel olasılıkları telafi eden eşikleme uygulanmalı. — [Buda, Maki, Mazurowski, Neural Networks 2018](https://arxiv.org/abs/1710.05381)
- Logit adjustment, logit'leri etiket sıklığına göre ya eğitimden sonra ya da kaybın içinde kaydırıyor. — [Menon ve ark., ICLR 2021](https://mlanthology.org/iclr/2021/menon2021iclr-longtail). Resmi olmayan bir yeniden üretimde CIFAR-10-LT doğruluğu: taban 0,7127, sonradan ayar 0,7816, LA kaybı 0,7857. CIFAR-100-LT: 0,3985 / 0,4404 / 0,4402. — [logit-adj-pytorch](https://github.com/Chumsy0725/logit-adj-pytorch)
- RSNA 2023'te focal ve ağırlıklı BCE, düz BCE'den kötü çıktı (önceki not). — [competition_tricks.md](</home/user/syz/research_notes/BIRADS skor artırma mimarileri/competition_tricks.md>)
- **TTA:**
  - 30 augmentation'lı standart politikada tahminler ortalanınca ImageNet ResNet-50 75,78 → 76,91, ResNet-18 69,37 → 71,02, Flowers-102 ResNet-50 91,72 → 91,96.
  - ImageNet ResNet-18'de TTA'nın değiştirdiği etiketlerin üçte birinden biraz fazlası yanlışa dönüyor.
  - 128 augmentation'lı genişletilmiş politika daha az kazandırıyor (ResNet-50 75,53 → 75,87).
  - Öğrenilmiş birleştirme (ClassTTA/AugTTA) ImageNet'te +0,97 ile +3,13 getiriyor. Öğrenilen ağırlıklar kırpma, öteleme ve bulanıklık için yüksek; kontrast, cutout, kesme (shear) ve parlaklık için sıfır.
  - Kaynak: [Shanmugam ve ark., ICCV 2021](https://ar5iv.labs.arxiv.org/html/2011.11156)
- **Mamografide TTA:** MIRAI risk modelinde (1.269 muayene) TTA ortalaması 5 yıllık AUC'yi değiştirmedi (0,77 → 0,77; bildiri özeti). — [APS 2026](https://meetings-archive.aps.org/smt/2026/mar-j57/5/). DDSM'de boyut ve çevirme augmentation'lı çok ölçekli CNN AUC 0,92 ± 0,02, yalnız çevirmeyle 0,89 ± 0,02. Bunlar eğitim augmentation'ı, çalışma 2017 tarihli. — [Lotter ve ark., arXiv 1707.06978](https://arxiv.org/pdf/1707.06978)
- FixRes'e göre testte daha yüksek çözünürlükten gelen kazanç çoğunlukla RandomResizedCrop'tan kaynaklanıyor (bkz. soru 2). — [Touvron ve ark.](https://ar5iv.labs.arxiv.org/html/1906.06423)
- **Bizim ölçümlerimiz:**
  - Sonradan karar (v3): Sinkhorn 0,685, argmax 0,677. Holdout'a uydurulan çarpanlar zararlı çıktı.
  - Üst-alt çevirme TTA'sı: v4'te 0,670 → 0,659 düşürdü, v7'de 0,681 → 0,684, v8'de 0,686 → 0,687; yani etkisi ~0.
  - Eğitimde sınıf dengeli örnekleyici kullanılıyor (1/cls_n).
  - MSR meme sayıları: BI-RADS 1 ~3.350, 2 ~5.500, 4 ~1.930, 5 ~2.260.
  - Kaynak: [CLAUDE.md](/home/user/syz/CLAUDE.md); [train.py](/home/user/syz/kaggle_notebooks/train_v13/train.py)

### Inferences
- Sınıf dengeli örneklemede modelin örtük eğitim önseli eşit dağılım; test önseli de eşit. Sonradan logit adjustment bu yüzden fiilen bir şey değiştirmiyor, Sinkhorn da marjinalleri tam olarak dayatıyor. Balanced softmax, LDAM, class-balanced kayıp ve focal'dan anlamlı kazanç beklemiyorum; RSNA'daki focal sonucu da olumsuz.
- **Olası istisna: BI-RADS 2'nin az görülmesi.** Sınıf dengeli örnekleme, en kalabalık ve en çok hata yapılan sınıf olan BI-RADS 2'yi (~5.500 meme, ~%42) doğal örneklemeye göre ~0,6 kat sıklıkla gösteriyor, BI-RADS 4'ü ise ~1,7 kat.
  - Kang'ın sonuçlarında kare kök ya da kademeli örnekleme ortak eğitimde sınıf dengeliden iyi (46,8 / 47,2 vs 45,1). Ancak bu sonuç çok daha ağır bir dengesizlikten (ImageNet-LT) geliyor.
  - Bizim ~2,8:1 oranımızda etkinin küçük olması beklenir. Önsel farkını Sinkhorn sonradan düzeltir.
  - Maliyet: kare kök örnekleme bir koşu tutar. cRT ise önbelleğe alınmış birleşik özellikler üstünde dakikalar sürer; kodlayıcı donuk kalır, yalnız MLP baş eğitilir.
  - Beklenen kazanç 0 ile +0,005.
- **TTA:** Bizim üst-alt çevirme TTA'mız ölçümde ~0 getiriyor. Bu, "TTA'nın değiştirdiği tahminlerin üçte biri yanlışa dönüyor" bulgusuyla uyumlu.
  - Shanmugam, az sınıflı ve bol etiketli durumda (bizimki gibi) ClassTTA'yı öneriyor. Aday augmentation'lar küçük öteleme/kırpma ve 1,0–1,1 ölçek; kontrast ve parlaklık değil.
  - Holdout'a (1.107–1.181 meme) uydurma riski var. Bu yüzden `balance_eval.py`'deki yarı-yarı protokolle ölçülmeli.
  - Beklenen kazanç 0 ile +0,005.
- Sinkhorn/Hungarian kararı korunmalı; yeni kaynakların hiçbiri bu kararı değiştirmiyor.

### Gaps
- LDAM-DRW, class-balanced kayıp (Cui ve ark.) ve balanced softmax için sayılar alınmadı. Logit adjustment'ın resmi tabloları doğrulanmadı.
- Mamografi BI-RADS sınıflamasında çevirme ya da ölçek TTA'sı ablasyonu bulunamadı.
- Hafif dengesizlikte (≤3:1) örnekleme stratejilerini karşılaştıran tıbbi bir çalışma bulunamadı.

## 5. Mamografi için kanıtlı veri artırma ve üretici/merkez arası genelleme

### Takeaway
Mamografide ölçülmüş en iyi kanıt Garrucho ve ark.'ndan. Yoğunluk ölçeği standardizasyonu ile Cutout birlikte, eğitim alanı dahil altı alanın ortalama FROC AUC'sini 0,79'dan 0,87'ye çıkarıyor, eğitim alanının kendi testinde ise değiştirmiyor (0,91 → 0,90). Histogram eşitleme ve yoğunluk tersine çevirme performansı "çarpıcı biçimde" düşürüyor. Test örneklerimizin 545/800'ünün MSR'de neredeyse aynı kopyası olduğu için test alanımız fiilen dağılım içi. Bu yüzden DG augmentation'larının holdout/test F1'ini artırması beklenmez; yalnız final günü gelecek bilinmeyen veriye karşı sigorta işlevi görürler.

### Cited Findings
- **Tek kaynaklı DG:** Eğitim OPTIMAM Hologic'te, model Deformable DETR, görev kitle tespiti, ölçütler 0,75 FPPI'de TPR ve FROC AUC. Değerler "eğitim alanının testi / eğitim alanı dahil 6 alanın ortalaması":
  - Taban: 0,91 / 0,79
  - Yoğunluk ölçeği standardizasyonu (ISS): 0,91 / 0,86
  - Cutout: 0,92 / 0,82
  - RandConv: 0,90 / 0,77 (neredeyse her alanda kötüleştirdi)
  - MixStyle: 0,90 / 0,81
  - ISS + Cutout: 0,90 / 0,87
  - ISS + Cutout + Swin: 0,93 / 0,89

  INbreast'te ISS + CO + MS ile AUC 0,81'den 0,99'a çıkıyor; BCDR'de hiçbir yöntem işe yaramıyor. Histogram eşitleme ve yoğunluk tersine çevirme de denenmiş, ama "performansı çarpıcı biçimde düşürdüğü için" rapora alınmamış. ISS ile Cutout'un hesap yükü ihmal edilebilir. — [Garrucho ve ark., Artificial Intelligence in Medicine 2022](https://arxiv.org/abs/2201.11620)
- ISS iki adımlı: önce eğitim görüntülerinden standart histogram dönüm noktaları öğreniliyor, sonra giriş yoğunlukları bu noktalara doğrusal olarak eşleniyor. — [Garrucho ve ark.](https://arxiv.org/abs/2201.11620)
- Mini-DDSM'de hasta düzeyinde çapraz doğrulamada ROI augmentation ROC-AUC'yi 0,9144'ten 0,9181'e çıkarıyor (+0,0037). Yazarlar sonucu yalnız 4 kata dayandığı için "kanıtlayıcı değil, düşündürücü" sayıyor. — [arXiv 2509.20585](https://arxiv.org/abs/2509.20585v2)
- CycleGAN ile tek bir üretici stilinden birden çok üretici stili üretip çok görünümlü karşıtlıklı öğrenme yapan bir yöntem (MSVCL+) önerilmiş; sayıları alınamadı. — [arXiv 2304.10226](https://arxiv.org/pdf/2304.10226)
- VinDr'de bölge seçimli CutMix +0,56 Macro F1 getirdi; RSNA 10. sıra elastik dönüşüm, grid distortion ve CLAHE kullandı, sayı yok (ikisi de soru 2'de). — [Nguyen ve ark.](https://ar5iv.labs.arxiv.org/html/2309.03506); [10. sıra](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/slow-start-10th-place-solution)
- Bizim mevcut augmentation'ımız: ±10° döndürme, 0,9–1,1 ölçek, öteleme (%3 yatay, %5 dikey), %50 olasılıkla gamma 0,7–1,4, kontrast 0,85–1,15 ve parlaklık ±0,08, %50 olasılıkla üst-alt çevirme. Cutout, mixup ve elastik dönüşüm yok. — [train.py](/home/user/syz/kaggle_notebooks/train_v13/train.py)
- 800 test örneğinin 545'inin MSR'de neredeyse aynı kopyası var (cos≥0,97). — [CLAUDE.md](/home/user/syz/CLAUDE.md)

### Inferences
- Bizim gamma, kontrast ve parlaklık augmentation'larımız Garrucho'nun "yoğunluk tabanlı augmentation" sınıfına giriyor. ISS ise bir ön işleme adımı: `src/preprocess.py`'yi değiştirir ve eğitimle çıkarımda birebir aynı kalmalıdır. Test alanı MSR olduğundan ISS'nin bize katkısı, Mammo-MX ve LUMINA gibi farklı üreticilerden gelen görüntülerin eğitimde tutarlı görünmesi olur. Holdout F1'inde doğrudan kazanç beklemiyorum.
- Cutout sıfır maliyetli ve Garrucho'da eğitim alanında bile +0,01 AUC getiriyor. Ancak büyük yamalar küçük bir 4/5 lezyonunu tamamen silip etiketi gürültülü yapabilir (çıkarım). Küçük yama (görüntünün %5–10'u) ve p=0,5 makul görünüyor. Beklenen kazanç 0 ile +0,005.
- CLAHE ve histogram eşitleme ön işleme olarak eklenmemeli. Garrucho'da zarar verdiler; RSNA'da kullanıldılar ama katkıları ölçülmedi.
- Elastik deformasyon için ölçülmüş bir kanıt yok. BI-RADS 2'nin benign kalsifikasyonları ince doku ayrıntısında taşınıyor, deformasyon kalsifikasyon morfolojisini bozabilir (çıkarım). Öncelik düşük.
- Final günü verisi farklıysa (organizatöre sorulacak soru, bkz. önceki rapor) ISS + Cutout en ucuz sigorta. Final verisi MSR dağılımındaysa atlanabilir.

### Gaps
- Garrucho'nun çalışması kitle tespiti üzerine; BI-RADS sınıflamasında üretici kaymasını ölçen bir çalışma bulunamadı.
- Dört sınıflı BI-RADS'ta gamma, kontrast, elastik ve CLAHE'yi ayrı ayrı ablate eden bir çalışma bulunamadı.
- MSVCL+ ve RSNA 10. sıranın sayıları alınamadı.
