# Bölgesel mamografi veri setlerinde meme düzeyinde BI-RADS 2 ve BI-RADS 1/2 etiket güvenilirliği

Kapsam notu (6 Kasım 2026):
- Bu oturumda 20 civarı araç çağrısı yapıldı.
- Resmi portaldaki `Bilgi.zip` (Sağlık Bakanlığı, acikveri) **indirilip satır satır sayıldı**. Bölüm A'daki MammosighTR / MG_YARISMA sayıları doğrudan bu dosyalardan geliyor. Kaynak bağlantısı: [acikveri DataSetDetail/3](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3), dosya `/Document/Download/301`.
- CDD-CESM'in resmi `Radiology-manual-annotations.xlsx` dosyası da (TCIA) indirilip sayıldı.
- pubs.rsna.org ve PubMed bu oturumda erişilemedi (403 / çerez).
- Önceki notlarda olanlar burada tekrarlanmadı: KAU-BCMD, RDBMC, BMCD, EMBED ve TEKNOFEST/MammosighTR literatür kataloğu. Bkz. `reports/BIRADS ek veri ve pseudo label.md` ve `research_notes/BIRADS makale ve mimari incelemesi/teknofest_mammosightr.md`.

## A. Ek resmi veri: meme düzeyinde BI-RADS 2 içeren bölgesel setler (Türkiye öncelikli)

### Takeaway
**MG_YARISMA (2.000 olgu) 1 ile 2'yi ve 4 ile 5'i AYIRMIYOR.** Test etiket dosyasında yalnız üç grup var: `BI-RADS0` / `BI-RADS1-2` / `BI-RADS4-5`. Dolayısıyla YARISMA'nın kullanım alanı sınırlı:
- 4 sınıflı doğrulama kümesi olamaz.
- Gruplanmış (kısmi etiketli) bir yardımcı veri olarak kullanılabilir. Her iki taraf kadranından meme düzeyinde 4-5 tarafı çıkarılabiliyor.

Eğitim-1/2 dosyalarında ince sınıf (`BI-RADS 0/1/2/4/5`) zaten var ve kullanıyoruz. Bu dosyalar, BI-RADS 2 olgularının yalnız ~%14'ünde (373/2.754) tek taraf kadran bilgisi olduğunu doğruluyor.

Taranan diğer bölgesel setler arasında 4 sınıfı meme düzeyinde içeren, resmi ve yeni tek ek kaynak CDD-CESM (Mısır, CC BY 4.0) oldu: düşük enerjili DM görüntülerinde ~99 BI-RADS 2 memesi. Küçük ve alanı farklı.

### Cited Findings

**A1. MammosighTR resmi etiket dosyaları (Bilgi.zip, 5 xlsx, tarih 20 Temmuz / 13 Ağustos 2025)**

Bilgi.zip içeriği:
- `Supplementary_TRAIN1.xlsx` (3.979 satır)
- `Supplementary_TRAIN2.xlsx` (6.761 satır)
- `Supplementary_TESTSET.xlsx` (2.000 satır)
- `age_bins...xlsx` (12.740 satır)
- `detector_generation_classified...xlsx` (12.740 satır)

Kaynak: [acikveri, Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

Sütunlar:
- TRAIN dosyalarında: `CASENUMBER`, `BIRADS CATEGORY` (gruplu), `BREAST DENSITY`, `QUADRANT INFORMATION (RIGHT)`, `QUADRANT INFORMATION (LEFT)` ve ayrıca **`BI-RADS 0/1/2/4/5`** (ince sınıf).
- **TESTSET'te ince sınıf sütunu yok.** Yalnız `CASENUMBER`, `BIRADS CATEGORY`, `BREAST DENSITY` ve sağ/sol kadran sütunları var. Kadran değerleri CENTER, UOQ, LOQ, UIQ ya da LIQ; liste biçiminde, örneğin `["CENTER","UOQ"]`.
- Kaynak: [acikveri, Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

TESTSET (= MG_YARISMA) olgu dağılımı:
- BI-RADS4-5: 896. Bunların kadran tarafı L 454, R 434, iki taraf 8, kadransız 0.
- BI-RADS1-2: 759. Kadran tarafı L 124, R 120, iki taraf 94, kadransız 421.
- BI-RADS0: 345.
- Yoğunluk: B 802, C 719, D 266, A 213.
- Kaynak: [Bilgi.zip/Supplementary_TESTSET.xlsx](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

TRAIN1, ince sınıf × kadran tarafı (L / R / iki taraf / yok):

| Sınıf | L | R | İki taraf | Yok |
|---|---|---|---|---|
| BI-RADS 1 | 1 | 1 | 0 | 747 |
| BI-RADS 2 | 52 | 51 | 54 | 843 |
| BI-RADS 4 | 345 | 335 | 13 | 0 |
| BI-RADS 5 | 400 | 387 | 16 | 0 |
| BI-RADS 0 | – | – | – | – |

BI-RADS 0 toplam 734 olgu. Kaynak: [Bilgi.zip/Supplementary_TRAIN1.xlsx](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

TRAIN2, aynı tablo:

| Sınıf | L | R | İki taraf | Yok |
|---|---|---|---|---|
| BI-RADS 1 | 1 | 0 | 0 | 928 |
| BI-RADS 2 | 138 | 132 | 104 | 1.380 |
| BI-RADS 4 | 618 | 570 | 17 | 0 |
| BI-RADS 5 | 687 | 716 | 21 | 0 |

BI-RADS 0 toplam 1.449 olgu. Kaynak: [Bilgi.zip/Supplementary_TRAIN2.xlsx](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

Diğer doğrulanan sayılar:
- TRAIN1 + TRAIN2'de 0 dışı olgu sayısı 3.245 + 5.312. Bu, bizim `msr-png-egitim1/2` olgu sayılarımızla birebir aynı. — [Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- TESTSET ile TRAIN arasında `CASENUMBER` çakışması 0; TRAIN1 ile TRAIN2 arasında da 0. — [Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- Cihaz: 11.592 FUJIFILM / 1.148 diğer. DR 11.358 / CR 1.382. — [Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- Yaş: 40–49 5.636, 50–59 4.575, 60–69 2.489, 70–79 40. — [Bilgi.zip](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)

Portal ve lisans bilgileri:
- MG_YARISMA, 28 parçalı zip olarak dağıtılıyor (`/Document/Download/361`–`388`; parça 28 yaklaşık 519 MB). Portal sayfası lisans adı vermiyor; yalnız bir "Terms of Use" PDF'ine bağlantı var. — [acikveri](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- Portaldaki sınıf tanımı da yalnız "BI-RADS 0, BI-RADS 1-2, BI-RADS 4-5" ve her olgu için yoğunluk ile "şüpheli bulgunun kadranı". — [acikveri](https://acikveri.saglik.gov.tr/Home/DataSetDetail/3)
- Önceki notlara göre (üçüncü taraf repo README'si) veri CC BY-NC 4.0. — [huseyincavusbi/mammosightr](https://github.com/huseyincavusbi/mammosightr)

**A2. BreastMammo / DenseMammo (arXiv 2608.10271, 2026; yazar listesinde Türk ve ABD kurumları var)**
- BreastMammo: 447 hasta, 894 görüntü. Tek memenin CC+MLO'su. 576 benign ve 318 malign görüntü, patoloji doğrulamalı. "BI-RADS assessment scores" ve ACR A–D yoğunluk içeriyor.
- DenseMammo: 620 hasta, 2.480 görüntü (4 görünüm), yalnız yoğunluk etiketi.
- Format DICOM ve 16 bit PNG. Erişim: [OSF n4yr2](https://osf.io/n4yr2/), [OSF 4azcr](https://osf.io/4azcr/).
- Veri kaynağı hastane ve ülke metinde adlandırılmamış. BI-RADS kategori sayıları metinde yok (yalnız Şekil 1a'da). Veri lisansı belirtilmemiş; sayfadaki CC BY 4.0 makaleye ait.
- Kaynak: [arXiv HTML](https://arxiv.org/html/2608.10271)

**A3. CDD-CESM (Mısır, Kahire; TCIA)**
- 326 hasta, 2.006 görüntü (1.003 düşük enerjili DM + 1.003 CESM), JPG formatında.
- Lisans CC BY 4.0 (görüntü, rapor ve anotasyonlar için). Görüntüler Aspera ile, anotasyon xlsx'i doğrudan indiriliyor.
- Kaynak: [TCIA CDD-CESM](https://www.cancerimagingarchive.net/collection/cdd-cesm/)

Resmi `Radiology-manual-annotations.xlsx`, "all" sayfası, yalnız DM satırları (bu oturumda sayıldı):
- Görüntü düzeyi BIRADS sayıları: 1 → 371, 2 → 165, 3 → 107, 4 → 172, 5 → 116, 6 → 4.
- Çok bulgulu kodlar da var: `3$2` 25, `4$2` 21, `5$2` 14 ve birkaç diğer.
- (Patient_ID, Side) birimine göre **566 meme**:
  - 1: 205
  - 2: 98, artı `2$2` 1
  - 3: 60
  - 4: 98, artı `4$2` 11 ve `2$4` 1
  - 5: 66, artı `5$2` 7
  - 6: 3
- Kaynak: [TCIA Radiology-manual-annotations.xlsx](https://www.cancerimagingarchive.net/wp-content/uploads/Radiology-manual-annotations.xlsx)

**A4. RSNA Screening Mammography açık veri yayını (Radiology: AI 2025, ryai.250375)**
- Arama özetine göre "BI-RADS scores are provided at the breast level for both sites". Veri zenginleştirilmiş: 833 kanser, 1.188 biyopsi kanıtlı benign ve 3.897 taramada anormal işaretlenmiş muayene. — [RSNA (arama özeti; tam metin 403)](https://pubs.rsna.org/doi/10.1148/ryai.250375)

**A5. Elenen ya da uygun olmayan setler**
- **BRAX** bir mamografi seti değil; Brezilya göğüs röntgeni seti (40.967 görüntü, PhysioNet credentialed). — [BRAX, Sci Data](https://www.nature.com/articles/s41597-022-01608-8); [PhysioNet](https://physionet.org/content/brax/)
- **TecSalud** (19.031 negatif; 369 pozitif, yani 131 BI-RADS 4 ve 238 BI-RADS 5): BI-RADS 2 ayrımı yok. Ülke arama sonucunda doğrulanamadı. — [arama özeti, arXiv 2411.02710 civarı](https://arxiv.org/pdf/2411.02710)
- **"Full Field Digital Mammography Dataset from a Population Screening Program"** (Sci Data 2025): BI-RADS ve yoğunluk içeriyor; Kaggle yarışmasında kullanılmış. Yazarlar örneklenen kayıtlarda taraf (laterality) hataları olduğunu not ediyor. — [Nature Sci Data](https://www.nature.com/articles/s41597-025-05866-0); [arXiv](https://arxiv.org/pdf/2411.02710)
- **VinDr-Mammo** (Vietnam): meme düzeyinde BI-RADS var, PhysioNet Credentialed DUA ile. Kural gereği 3 Kasım'da atlandı. — [Sci Data](https://www.nature.com/articles/s41597-023-02100-7)
- VinDr tabanlı **yoğunluk + maske seti** (Data in Brief, 745 görüntü) yeni görüntü getirmiyor, VinDr alt kümesi. — [PMC11827099](https://pmc.ncbi.nlm.nih.gov/articles/PMC11827099/)

### Inferences
- **YARISMA'nın gerçek değeri (çıkarım):**
  - Tek taraflı 888 adet 4-5 olgusundan 888 meme "4 ya da 5" kısmi etiketi alır: −log(p₄+p₅).
  - Bulgusuz 421 adet 1-2 olgusunun 842 memesi büyük olasılıkla BI-RADS 1 ya da bulgusu raporlanmamış 2'dir; kısmi etiket −log(p₁+p₂).
  - Tek taraf kadranlı 244 adet 1-2 olgusunun bulgulu tarafı "1-2", karşı tarafı da "1-2" sayılabilir.
  - Kabaca ~2.900 meme kısmi etiket elde edilir. Bu etiketler 4-5 ile 1-2 ayrımına yardım eder, ama bizim asıl zorluğumuz olan 1↔2 ve 4↔5 ayrımına bilgi taşımaz.
  - Doğrulama açısından da yalnız "grup içi doğruluk" (2 sınıflı F1) ölçülebilir; 4 sınıflı Macro F1 ölçülemez.
- **Kadran sütunu ile BI-RADS 2 bulgu tarafı:**
  - Train'de BI-RADS 2 olgularının yalnız 373'ünde (103 + 270) tek taraf kadran var. Bu sayı CLAUDE.md'deki 373 ile aynı, yani `breast_rows` bu bilgiyi zaten kullanıyor; kaçırılan bir laterality sütunu yok.
  - 158 BI-RADS 2 olgusunda iki taraf kadranlı. Bunlarda iki meme de 2 sayılabilir (bulgular iki tarafta).
  - Kalan 2.223 olguda bulgu tarafı bilinmiyor. Bu bilgi resmi dosyalarda yok.
- **BI-RADS 1 olgularında kadran yok, BI-RADS 2'lerin %81'inde de yok.** Bu tablo, kadranın büyük ölçüde "şüpheli/raporlanan bulgu" için doldurulduğunu ve benign 2 bulgularının çoğunun yerinin kaydedilmediğini düşündürüyor.
- **Sızıntı riski:** Kaggle yarışmasının 800 test örneğinin 545'i MSR eğitim kümelerinde neredeyse aynı kopyaya sahip. Kalan ~255'in bir kısmı YARISMA'dan gelebilir (çıkarım; doğrulanmadı). YARISMA kullanılacaksa kosinüs eşleşmeleri yarışma testine karşı da çıkarılmalı.
- **CDD-CESM** bize en çok ~99 BI-RADS 2 ve ~110 BI-RADS 4 memesi katar. Ancak düşük enerjili CESM görüntüleri (JPG, farklı cihaz ve nüfus) alan kayması getirir. Beklenen kazanç küçük (çıkarım).
- **BreastMammo** patoloji kanıtlı tanı setidir (447 meme). BI-RADS 1 içermesi beklenmez. Türk kaynaklıysa MSR ile örtüşme kontrolü gerekir (çıkarım).

### Gaps
- MG_YARISMA'nın ince BI-RADS etiketi başka bir yerde yayımlanmış mı (ör. TEKNOFEST 2023 final sonuç dosyası)? Bulunamadı. Portal yalnız gruplu etiket veriyor.
- acikveri "Terms of Use" PDF'inin içeriği okunmadı. Lisans adı (CC BY-NC 4.0) yalnız üçüncü taraf README'den biliniyor.
- RSNA 2025 açık veri yayınının lisansı, hangi BI-RADS değerlerini içerdiği (Kaggle'daki 0/1/2 kodlaması mı?) ve indirme yeri doğrulanamadı (403).
- İran, Suudi Arabistan (KAU-BCMD dışında), Hindistan (DMID), Çin (CMMD), Rusya ve Meksika (Mammo-MX dışında) için bu oturumda meme düzeyinde BI-RADS 2 içeren yeni (2020–2026) resmi bir set bulunamadı. Bu ülke setleri tek tek resmi sayfalarından doğrulanmadı.
- DergiPark / YÖK Tez'de Türk üniversitelerine ait açık bir mamografi seti bulunamadı. TR-BI-RADS (Hacettepe/SB, NCA 2024) verisinin açık olup olmadığı belirsiz (önceki notlar).

## B1. BI-RADS 1 ile 2 arasındaki okuyucu uyumu ve BI-RADS 2'nin keyfîliği

### Takeaway
1 ile 2 için doğrudan, kategoriye özgü bir kappa bulunamadı. En somut veri Barselona tarama programından:
- 21 radyolog, 100 muayene: 6 kategorili ağırlıksız kappa okuyucular arası 0,37, okuyucu içi 0,53.
- **En sık okuyucular arası anlaşmazlık I ile II arası** (okuyucu çiftlerinin %7,8'inde I→II, %3,0'ında II→I).
- Aynı radyolog 6 ay sonra yeniden okuyunca ~%11 olasılıkla 1↔2 değiştiriyor.

Yani 1/2 sınırı etiket gürültüsünün ana kaynağı.

### Cited Findings
- **Redondo ve ark., Br J Radiol 2012 (Barselona tarama programı):**
  - Tasarım: 21 radyolog, 100 tabakalı muayene (13 kanser), her muayene ~6 ay arayla iki kez okunmuş.
  - BI-RADS 6 kategori ağırlıksız κ: okuyucular arası 0,37 (0,36–0,38), okuyucu içi 0,53 (0,50–0,55).
  - Ağırlıklı κ: 0,58 ve 0,72.
  - Geri çağırma kararı κ: 0,53 ve 0,66.
  - Kaynak: [PMC3500788](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500788/)
- **Aynı çalışmada 1↔2 değişimleri:**
  - Okuyucular arası: I→II 1.623 çift (%7,76), II→I 616 çift (%2,95). Makale I→II'yi en sık anlaşmazlık olarak veriyor.
  - Okuyucu içi: I→II 116 (%5,81), II→I 108 (%5,41).
  - Kaynak: [PMC3500788](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500788/)
- **Berg ve ark. tipi gruplama sonuçları** (arama özeti):
  - 11 radyologda BI-RADS κ 0,52.
  - 1, 2 ve 4A birleştirilince κ 0,56'ya çıkıyor. Birleştirmenin kappa'yı az artırması, düşük uyumun büyük kısmının kategori sınırlarında olduğuna işaret ediyor.
  - Kaynak: [arama özeti, PMC3500788 çevresi](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500788/)
- **Malmö denemesi:** okuyucular arası uyum %80,9, κ 0,77. Uyum ortamdan ortama büyük değişiyor. — [arama özeti](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500788/)
- **Klinik sıklık (tek kurum, 98.357 hasta):** BI-RADS 1 %77,6 (76.352), BI-RADS 2 %14,1 (13.830). — [ScienceDirect S1092913418300170](https://www.sciencedirect.com/science/article/abs/pii/S1092913418300170)
- **BI-RADS 2'nin klinik anlamı:** 1 ve 2 aynı sonucu doğurur (rutin tarama). Bu nedenle radyoloğun benign bulguyu (benign kalsifikasyon, intramammaryal lenf nodu vb.) raporlayıp 2 vermesi ile hiç raporlamayıp 1 vermesi klinik olarak eşdeğerdir. — [AAFP 2010](https://www.aafp.org/pubs/afp/issues/2010/0715/p114.html); [Cleveland Clinic](https://my.clevelandclinic.org/health/articles/bi-rads-breast-imaging-reporting-and-data-system)
- **Topluluk radyologlarında** 1, 2 ve 0 kategorilerinin önerilerle uyumu %96–98. Bu sayı okuyucular arası değil, kategori-öneri uyumu. — [AJR 179(1)](https://www.ajronline.org/doi/10.2214/ajr.179.1.1790015)
- **ACR BI-RADS v2025 (6. baskı)** Aralık 2025'te yayımlandı. — [PMC13266138](https://pmc.ncbi.nlm.nih.gov/articles/PMC13266138/)

### Inferences
- **Etiket gürültüsünün boyutu (çıkarım):** Tek okuyucunun 1/2 etiketinde, başka bir okuyucuyla ~%10, kendisiyle ~%11 anlaşmazlık bekleniyor. MSR'de kategori dağılımı dengeli (1 ve 2 benzer sayıda); bu durumda gerçek 1/2 meme etiketlerinin belirgin bir kısmı keyfî. Önceki raporda tahmin edilen ~0,73–0,75 "gerçekçi tavan" bu verilerle tutarlı.
- **MSR'de bulgu yeri:** BI-RADS 2 olgularının %81'inde kadran yok. Bu, BI-RADS 2'yi doğuran bulgunun çoğu zaman lokalize edilmeyen genel ya da benign bir bulgu (ör. dağınık benign kalsifikasyon, lenf nodu) olduğunu düşündürüyor. Model için ayırt edici sinyal zayıf (çıkarım; resmi bulgu tipi alanı yok).

### Gaps
- 1 ile 2'ye özgü kategori kappa'sı (ör. Lazarus 2006 AJR, Berg 2000) bu oturumda tam metinden doğrulanamadı.
- BI-RADS 2 atamalarının ne kadarının hangi benign bulgu tipinden geldiğine dair (kalsifikasyon / lenf nodu / implant / ameliyat değişikliği) tarama popülasyonu istatistiği bulunamadı.

## B2. Hasta düzeyi etiketten meme düzeyi tahmin: MIL, rapor metni, karşı meme, yumuşak etiket

### Takeaway
Olgu (muayene) düzeyi etiketten iki aşamalı MIL ile eğitip taraf, görünüm ve bölge çıkarımı yapan çalışmalar var. Örneğin "Case-level Breast Cancer Prediction" (arXiv 2310.12677), kanserin "bir ya da iki tarafta olabileceği" varsayımına özgü bir MIL havuzlaması kuruyor. Ancak **BI-RADS 2'yi hasta etiketinden memeye indiren, ölçülmüş bir çalışma bulunamadı.**

Bizim v16'daki olgu düzeyi kayıp, −log[(p1L+p2L)(p1R+p2R) − p1L·p1R], bu literatürün "en az bir pozitif" MIL varsayımının çok sınıflı bir uyarlaması. Holdout'ta +0,007 getirdi.

### Cited Findings
- **arXiv 2310.12677, "Case-level Breast Cancer Prediction for Real Hospital Settings":**
  - Yalnız klinisyenin muayene geneli tanısıyla eğitim; görüntü ya da ROI etiketi yok.
  - İki düzeyli (yama + görüntü) MIL; değişken görüntü sayılı olgular için dinamik eğitim.
  - Kanserin "bir ya da iki tarafta olabileceği" gözlemine dayanan alana özgü MIL havuzlaması.
  - Model taraf, görünüm ve bölgeyi gösterebiliyor. Özete göre görüntü düzeyi etiketli modellere göre "performans kaybı yok"; sayılar özette yok.
  - Kaynak: [arXiv 2310.12677](https://arxiv.org/abs/2310.12677)
- **MammoDG (IJCV 2026):** eşli CC/MLO ile meme düzeyi sınıflama, MIL + karşıtlık öğrenmesi, alanlar arası tarama. — [Springer](https://link.springer.com/article/10.1007/s11263-026-02979-w)
- **Dikkat tabanlı MIL** (Cancers 2023): CC+MLO, lezyon konumu olmadan görüntü etiketiyle eğitim. — [PMC10216803](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10216803/)
- **Enhanced MI-Net** (EMBC 2025): dikkat havuzlaması ve derin denetim; CBIS-DDSM'de AUC %86. — [PubMed 41336723](https://pubmed.ncbi.nlm.nih.gov/41336723/)
- **Shen ve ark. (Sci Rep 2019):** uçtan uca tüm görüntü etiketiyle eğitim; daha önce MIL ile kayıp fonksiyonunu değiştiren çalışmalardan söz ediyor. — [Sci Rep](https://www.nature.com/articles/s41598-019-48995-4)
- **İki aşamalı MIL** (arXiv 2004.11726): mamogram etiketiyle kanser tespiti. — [arXiv](https://arxiv.org/pdf/2004.11726)
- **huseyincavusbi/mammosightr** (önceki not): aynı MSR verisinde olgu düzeyi hiyerarşik dikkat-MIL (görünüm → taraf → olgu), resmi YARISMA'da 3 sınıf macro F1 0,630; görüntü düzeyi taban 0,501. Kıyas, etiket tanımı farkıyla karışık. — [GitHub](https://github.com/huseyincavusbi/mammosightr)
- **RSNA 2023 birincisi:** meme düzeyi etiketin her görüntüde görünmemesi gerekçesiyle pozitif hedefi 0,9'a yumuşatmış (önceki nottan, arama özeti). — [Kaggle writeup](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/writeups/mr-robot-1st-place-solution)
- **Rapor metninden etiket:** BRAX örneğinde etiketler Portekizce serbest metin raporlardan NLP ile çıkarılmış. Mamografide de yöntem olarak mümkün, ama MSR'de rapor metni yayımlanmıyor. — [BRAX Sci Data](https://www.nature.com/articles/s41597-022-01608-8)
- **CDD-CESM rapor metni** dağıtıyor (medical reports ZIP). Bu küçük sette meme düzeyi etiketin metinle denetlenmesi mümkün. — [TCIA](https://www.cancerimagingarchive.net/collection/cdd-cesm/)

### Inferences
Bizim duruma uygulanabilir seçenekler, beklenen etki sırasıyla (hepsi çıkarım):

1. **Olgu düzeyi MIL (v16 yapıldı).** Doğal genişlemeler:
   - (a) İki taraf kadranlı 158 adet BI-RADS 2 olgusunda iki memeye kesin 2 etiketi. Şu an da böyle mi, kontrol edilmeli.
   - (b) Kadranı olmayan 2'lerde MIL. Kadransız oranı %81 olduğu için bu olguların bir kısmında "bulgu var ama lokalize değil" anlamı olabilir.
2. **Karşı meme kısmi etiketi:** Tek taraflı 4/5 olgularının bulgusuz karşı memesine −log(p₁+p₂). MSR train'de 4.058 tek taraflı 4/5 olgusu var (345+335+400+387+618+570+687+716), yani 4.058 karşı meme. Şu an bu memeler atılıyor. YARISMA'dan da 888 meme eklenebilir.
3. **Yumuşak etiket / etiket yumuşatma:** Belirsiz 2 memelerinde hedef (1: a, 2: 1−a). Okuyucu verisi (%10–11 anlaşmazlık) a≈0,1–0,3 aralığını gerekçelendirir. MIL kaybıyla birlikte ya da onun yerine denenebilir.
4. **Rapor metni:** MSR'de yok, uygulanamaz.

### Gaps
- Olgu etiketinden meme düzeyi BI-RADS (özellikle 2) tahmin edip okuyucu meme etiketiyle doğrulayan bir çalışma bulunamadı.
- arXiv 2310.12677'nin sayısal sonuçları ve veri setleri (özette adlandırılmamış) tam metinden okunmadı.
