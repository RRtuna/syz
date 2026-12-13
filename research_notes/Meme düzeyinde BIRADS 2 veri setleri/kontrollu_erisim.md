# Kontrollü erişimli / başvurulu mamografi veri setleri: meme düzeyinde BI-RADS (özellikle 2 vs 1)

Durum tarihi: 6 Kasım 2026. Yöntem: resmi sayfalar ve yayınlar üzerinden web araştırması (WebFetch/WebSearch).
"Doğrulandı" = kaynak sayfada okundu; "çıkarım" = kaynaklardan türetildi ya da önceki bilgiye dayanıyor, kaynakta görülmedi.
Proje bağlamı: CLAUDE.md'ye göre VinDr-Mammo 3 Kasım 2026'da "PhysioNet zahmetine değmez" diye atlandı. Aşağıdaki bulgular bu kararı yeniden açabilir: meme düzeyinde BI-RADS 2 için VinDr en hızlı erişilen ve en doğrudan kaynak.

## S1. Meme/bulgu düzeyinde, taraflı BI-RADS kaydı ve BI-RADS 2 ayrı mı? Sayılar?

### Takeaway
Meme düzeyinde, taraflı ve 1/2/4/5 ayrı etiketli tek kaynak **VinDr-Mammo** (yaklaşık 6703 / 2338 / 381 / 113 meme, FFDM). **EMBED** bulgu satırı düzeyinde BI-RADS ve `side` (L/R/B) veriyor; büyük ama taraf ve BI-RADS türetmesi kendimize kalıyor. **RSNA-SMBC**'de meme düzeyinde yalnız 0/1/2 var (4/5 yok). OPTIMAM, CSAW, ADMANI BI-RADS kullanmıyor. CBIS-DDSM lezyon düzeyinde BI-RADS veriyor ama taranmış film. **BRAX göğüs röntgeni, mamografi değil.**

### Cited Findings
**VinDr-Mammo (Vietnam, PhysioNet)**
- 5000 dört görünümlü inceleme = 20.000 DICOM; 4000 eğitim / 1000 test. `breast-level_annotations.csv`'de her görüntü için `breast_birads` (görüntüdeki memenin değerlendirmesi) ve `breast_density` var. `finding_annotations.csv`'de bulgu başına `finding_birads` var, ama BI-RADS 2 bulgular kutulanmamış: yalnız 3/4/5 işaretli — [PhysioNet VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/)
- Bölünmeye göre BI-RADS sayıları (2026 arXiv makalesi): eğitim 1: 4842, 2: 1688, 3: 327, 4: 265, 5: 78; doğrulama 520 / 183 / 45 / 40 / 12; test 1341 / 467 / 93 / 76 / 23 — [arXiv 2607.06309](https://arxiv.org/pdf/2607.06309) (arama özeti üzerinden; makalenin kendisi açılıp okunmadı)
- Eşit oranları koruyan resmi bölünme (iteratif tabakalama) — [VinDr-Mammo preprint](https://www.medrxiv.org/content/medrxiv/early/2022/03/10/2022.03.07.22272009.full.pdf)

**EMBED (Emory, AWS Open Data)**
- Tam set: 110.000 hastadan 3,4 milyon görüntü (2013–2020). Açık sürüm toplamın %20'si (2D + C-view), "S3 Bucket [Controlled Access]", özel lisans — [AWS Registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/)
- Açık alt küme: 22.382 hasta, 76.373 inceleme, 480.323 görüntü. %76'sı 2D FFDM, %24'ü C-view (DBT'den sentetik 2D); DBT açık sürümde yok. Klinik tabloda bulgu başına bir satır var. `asses` BI-RADS'ı 0/1/2/3/4/5/6 olarak kodluyor; `side` L/R/B "o satırdaki bulgunun tarafı"; `bside` patolojinin tarafı — [EMBED_Open_Data GitHub](https://github.com/Emory-HITI/EMBED_Open_Data)
- **Çelişki:** GitHub README `asses` için "assigned globally for an exam but repeated in each finding row" diyor; HITI dokümantasyonu ise `asses`'i bulgu düzeyinde tanımlıyor — [README](https://github.com/Emory-HITI/EMBED_Open_Data) vs [HITI Label Assignment](https://docs.hitilab.com/docs/datasets/embed/label-assignment)
- Tarama incelemelerinde yalnız BI-RADS 0/1/2 var (~%90'ı 1 ya da 2). Tanısal incelemelerde 1–5 var (~2/3'ü 1/2, ~1/3'ü 4/5). BI-RADS 3 çok az. Kesin kategori sayıları verilmiyor — [HITI Label Assignment](https://docs.hitilab.com/docs/datasets/embed/label-assignment)
- Açık sette 60.000 etiketli lezyon var; görüntüleme tanımlayıcılarına ve patoloji sonucuna bağlı — [AWS Registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/)

**RSNA-SMBC (RSNA Screening Mammography Breast Cancer Detection)**
- Kaynak: Emory (site 1) ve BreastScreen Victoria (site 2), yaklaşık 20.000 inceleme. `laterality` sütunu var. `BIRADS` sütunu: 0 = takip gerekli, 1 = kanser açısından negatif, 2 = "normal". Yalnız eğitim verisinde var — [RSNA AI-Challenge-Data wiki](https://github.com/RSNA/AI-Challenge-Data/wiki/RSNA-Screening-Mammography-Breast-Cancer-Detection); [arXiv 2307.11274](https://arxiv.org/pdf/2307.11274)

**OPTIMAM / OMI-DB (Birleşik Krallık)**
- 172.282 kadın (Mayıs 2020); normal, benign, tarama ile bulunan kanser ve interval kanser olarak sınıflanmış. Sonuca göre (normal/malign) NBSS'den çekiliyor — [RSNA Atlas OMI-DB](https://atlas.rsna.org/cards/910c2064-5957-4562-9104-35161406b9ea); [arXiv 2004.04742](https://arxiv.org/pdf/2004.04742)
- İkincil özet: 154.832 normal, 6909 benign, 9690 tarama kanseri, 1888 interval kanser — [DeepAI özeti](https://deepai.org/publication/optimam-mammography-image-database-a-large-scale-resource-of-mammography-images-and-clinical-data)

**CSAW (İsveç)**
- CSAW-CC: Karolinska'dan 873 kanser vakası yayımlanmış ve kontroller; "available upon request". Kontur etiketi var, BI-RADS yok — [SND CSAW-CC](https://snd.se/en/catalogue/dataset/2021-204-1); [MammoExpert tablosu, arXiv 2606.21119](https://arxiv.org/pdf/2606.21119)
- CSAW-M: maskeleme düzeyi (5 uzmanın sıralı puanı), BI-RADS değil — [CSAW-M arXiv](https://arxiv.org/pdf/2112.01330)
- CSAW-S: 172 hasta, segmentasyon — [Zenodo/researchdata CSAW-S](https://researchdata.se/en/catalogue/dataset/doi-10-5281-zenodo-4030660)

**ADMANI (Avustralya, BRAIx)**
- 629.863 kadından 4,4 milyon görüntü. Kullanım yürürlükteki BRAIx Multi-Institutional Agreement'a bağlı. Halka açık tek parça, RSNA yarışmasına verilen 40.000 görüntü / 10.000 epizot. Geniş erişim "pending funding and governance" — [ADMANI PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10077091/); [RSNA Atlas](https://atlas.rsna.org/cards/0950cb73-880b-4664-9b75-444de4c113db)

**CBIS-DDSM (TCIA)**
- 2620 taranmış film çalışmasından türetilmiş, 1566 katılımcı. Vaka = CC+MLO'da görülen bir anormallik (kütle eğitim 691, kalsifikasyon eğitim 602, kütle test 201, kalsifikasyon test 151). Görüntü kimliğinde taraf var (ör. LEFT_CC). Boyut 163,51 GB. Eğitim/test bölünmesi BI-RADS'a göre yapılmış — [TCIA CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/)

**BRAX (Brezilya, PhysioNet)**
- **Göğüs röntgeni veri seti** (40.967 görüntü, 14 bulgu etiketi). BI-RADS ya da mamografi içermiyor — [PhysioNet BRAX](https://physionet.org/content/brax/1.1.0/)

### Inferences
- VinDr meme düzeyi toplamları (eğitim+doğrulama+test): BI-RADS 1 = 6703, 2 = 2338, 3 = 465, 4 = 381, 5 = 113 meme. Toplamı 10.000 = 5000 × 2 meme ediyor; doğrulama kümesi eğitimden ayrı sayılınca tutarlı. Görüntü sayısı bunun 2 katı (CC+MLO). **BI-RADS 2 tarafı kesin**, bu da projenin aradığı şey. Ama 4/5 az (~494 meme; CLAUDE.md'deki rakamla aynı).
- EMBED: tarama BI-RADS 2 satırlarında `side` alanı L/R/B olarak dolu olabilir. Ama "B" (iki taraflı) ve inceleme düzeyinde tek `asses` (README'ye göre) olasılığı, MSR'deki taraf belirsizliği sorununu kısmen geri getirir. Açık alt kümede tanısal incelemelerden çok sayıda 4/5 bekleniyor (60.000 lezyon). Bunlar tablolardan (<1 GB) sayılmadan bilinemez. Tanısal incelemeler çoğunlukla spot/büyütme görünümü içerir; CC+MLO filtrelemesi gerekir.
- RSNA-SMBC BI-RADS'ı (0/1/2) muhtemelen yalnız Emory sitesinden geliyor; "1 = negative for cancer, 2 = normal" tanımı belirsiz ve ACR BI-RADS 2 (benign) ile birebir örtüşmeyebilir. 4/5 olmadığı için tek başına sınırlı. Emory verisi olduğu için EMBED ile örtüşebilir.
- OMI-DB, CSAW ve ADMANI İngiliz/İsveç/Avustralya tarama sistemlerinden geliyor; ACR BI-RADS 1/2 ayrımı yok. Bizim hedef için uygun değiller.
- CBIS-DDSM: lezyon düzeyinde BI-RADS (2 dahil) var, ama taranmış film ve normal (BI-RADS 1) meme yok. FFDM alan kayması büyük.
- Kaynakta görülmedi (önceki bilgi, doğrulanmadı): BCS-DBT (TCIA) yalnız DBT, etiketleri normal/actionable/benign/cancer, BI-RADS yok; NYU mamografi verisi kamuya açık değil (yalnız modeller); CMMD (TCIA, Çin) benign/malign, BI-RADS yok.

### Gaps
- EMBED açık alt kümede kesin BI-RADS 1/2/4/5 meme sayıları ve `side` alanının dolu olma oranı bulunamadı (erişim gerekiyor).
- VinDr sayıları ikincil kaynaktan (arXiv 2607.06309 arama özeti); Scientific Data makalesi (nature.com) yönlendirme yüzünden açılamadı. Tutarlılık kontrolü olumlu.
- OMI-DB'nin tam etiket şeması (BI-RADS yok olduğu çıkarım; Radiology: AI makalesi 403 verdi).
- Çin ve Kore hastane veri setleri (talep üzerine) için kaynak taranmadı.

## S2. Erişim: kim başvurabilir, belgeler, süre, ücret, yarışma ve model paylaşımı

### Takeaway
Türkiye'deki öğrenci takımı için gerçekçi sıra: **VinDr-Mammo** (PhysioNet "Restricted": hesap + DUA imzası, credentialing/CITI şartı sayfada yok, büyük olasılıkla günler) > **EMBED** (akademik/kâr amacı gütmeyen kurum + sorumlu PI, onay süresi belirtilmemiş, 90 gün erişim, model ağırlığı yayımlamak yasak) > **RSNA-SMBC** (MIRA, ticari olmayan) >> OPTIMAM (kurumsal başvuru, komite, CRT sözleşmesi, haftalar-aylar), CSAW-CC (ortak akademik gruplar), ADMANI (fiilen kapalı).

### Cited Findings
**VinDr-Mammo**
- "Only registered users who sign the specified data use agreement can access the files." Lisans: PhysioNet Restricted Health Data License 1.5.0, DUA: Restricted Health Data Use Agreement 1.5.0. Sayfa credentialing ya da eğitim şartından söz etmiyor — [PhysioNet VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/)
- Karşılaştırma: PhysioNet "credentialed" setlerinde (ör. BRAX) CITI "Data or Specimens Only Research" eğitimi ve Credentialed DUA gerekiyor — [PhysioNet BRAX](https://physionet.org/content/brax/1.1.0/). Credentialing onayı "typically takes 1-2 weeks"; referans gecikmeleri ve başvuru yığılması uyarıları var — [PhysioNet FAQ](https://physionet.org/about/faqs/); [PhysioNet haber 397](https://www.physionet.org/news/post/397/)

**EMBED**
- Başvuru HITI Lab Data Portal'dan (data.hitilab.com); sayfada e-posta ile kayıt anlatılıyor, kurumsal adres şartı yazmıyor. Erişim yalnız akademik ya da kâr amacı gütmeyen araştırma kurumlarındaki araştırmacılara, ticari olmayan araştırma için; DUA "lead principal investigator" altında kurum içinde kullanım şart koşuyor. Başvuru onaylanabilir, düzeltmeye geri gönderilebilir ya da reddedilebilir; süre belirtilmemiş. Onaylı erişim **90 gün**. Kendi AWS hesabı gerekmiyor; yerele indirme ücretsiz (egress yok). Toplam ~2,5 TB, alt küme indirilebilir; tablolar <1 GB ve önce onlar önerilir — [HITI Open Data FAQ](https://docs.hitilab.com/docs/datasets/embed/open-data-faq)
- Lisans: "academic, non-commercial research purposes only"; "Any commercial use, sale, or other monetization is prohibited". Yeniden dağıtım yasak. **"YOU MAY NOT PUBLICLY RELEASE OR COMMERCIALIZE MODELS, MODEL WEIGHTS, OR EMBEDDING SPACES"** (yazılı izin olmadan). Türev eser yasağı var. Kurumdaki her kullanıcı ayrı kayıt olmalı. Yarışmalardan söz edilmiyor — [EMBED_license.md](https://github.com/Emory-HITI/EMBED_Open_Data/blob/main/EMBED_license.md)
- İletişim: hari.trivedi@emory.edu — [AWS Registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/)

**RSNA-SMBC**
- İndirme MIRA'dan (mira.rsna.org/dataset/3). Kullanım "non-commercial purposes only, including academic research and education"; deneklerin kimliğini belirleme/iletişim yasak. Model paylaşımından söz yok — [RSNA wiki](https://github.com/RSNA/AI-Challenge-Data/wiki/RSNA-Screening-Mammography-Breast-Cancer-Detection)
- Lisans: RSNA MIRA Dataset Research Use Agreement. AWS'de controlled-access S3, zip (DCM + CSV) — [RSNA Atlas](https://atlas.rsna.org/cards/fc837a9f-4164-4b5f-9b1c-7407ef5da980); [AWS Registry RSNA-SMBC](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/)

**OPTIMAM**
- Başvuran sağlık kurumu, akademik merkez, kâr amacı gütmeyen ya da ticari kuruluşa bağlı olmalı; akademik başvuruyu ilgili sicili olan bir PI yönetmeli. Süreç: web formu → ayrıntılı başvuru formu → iç alt komite + bilimsel değerlendirme → Cancer Research Technology (CRT) paylaşım sözleşmesi. Erişim tek projeyle sınırlı, üçüncü taraflarla paylaşım yasak, yayın politikası var. Ücret ve süre belirtilmemiş — [OMI-DB Getting Access](https://medphys.royalsurrey.nhs.uk/omidb/getting-access/)
- 30'dan fazla akademik/ticari grupla paylaşılmış — [DeepAI özeti](https://deepai.org/publication/optimam-mammography-image-database-a-large-scale-resource-of-mammography-images-and-clinical-data)

**CSAW**
- CSAW-CC kısıtlı; yalnız ortak akademik gruplara kısmi erişim, "available upon request" — [researchdata.se CSAW-CC](https://researchdata.se/en/catalogue/dataset/2021-204-1)
- CSAW-M: CSAW-M Research Use License; figshare hesabıyla, kullanım amacı yazılarak talep ediliyor — [CSAW-M figshare](https://figshare.scilifelab.se/articles/dataset/CSAW-M_An_Ordinal_Classification_Dataset_for_Benchmarking_Mammographic_Masking_of_Cancer/14687271)

**ADMANI**
- Kullanım BRAIx Multi-Institutional Agreement'a bağlı; geniş erişim "pending funding and governance" — [RSNA Atlas ADMANI](https://atlas.rsna.org/cards/0950cb73-880b-4664-9b75-444de4c113db)

**CBIS-DDSM**
- CC BY 3.0, herkese açık, NBIA Data Retriever ile; TCIA Data Usage Policy geçerli — [TCIA](https://www.cancerimagingarchive.net/collection/cbis-ddsm/)

### Inferences
- **VinDr-Mammo, Türkiye'deki öğrenci için en hızlı yol:** PhysioNet hesabı + DUA imzası; credentialing şartı yoksa aynı gün ile birkaç gün arası sürer (çıkarım: sayfada "registered users who sign the DUA" yazıyor; ama giriş yapınca ek şart çıkıp çıkmadığı doğrulanmadı). Kural 2 açısından resmi kaynak PhysioNet, Kaggle PNG kopyaları değil. Restricted DUA tipik olarak yeniden dağıtımı yasaklar; eğitilmiş modelin paylaşımı ve yarışmada kullanım DUA metninden ayrıca okunmalı (DUA metni okunmadı).
- **EMBED:** öğrencinin başvurabilmesi için üniversitede bir PI (danışman hoca) gerekir; onay süresi bilinmiyor (birkaç gün ile haftalar arası, çıkarım). Yarışmada kullanım riskli: (a) yarışmada ödül varsa "monetization" yasağıyla çelişebilir; (b) yarışma modeli/kodu teslim ya da paylaşım isterse "model weights public release" yasağına takılır; (c) 90 günlük erişim süresi var. Yarışmaya model teslimi gerekiyorsa Emory'den yazılı izin istenmeli. Ayrıca açık set 2,5 TB ve indirmesi Kaggle'a aktarılamaz (yeniden dağıtım yasağı → Kaggle'da private dataset de "kopya" sayılabilir). Eğitim Kaggle kernel'inde yapılıyor, bu yüzden ciddi pratik engel.
- **RSNA-SMBC:** Kaggle'daki yarışma verisinin kullanım kuralları yarışmaya bağlı; MIRA/AWS sürümü ticari olmayan araştırma lisanslı. 4/5 içermiyor, yalnız 1-vs-2 yardımcı görevi için. Etiket anlamı belirsiz.
- **OPTIMAM / CSAW-CC / ADMANI:** kurumsal sözleşme ve komite gerektiriyor ve BI-RADS içermiyor → günler-haftalar ölçeğinde gerçekçi değil.
- Hepsinde ortak risk: yarışma verisinin kaynağı (MSR) Türkiye; bu setlerde sızıntı riski yok, ama alan kayması (cihaz/popülasyon) var.

### Gaps
- PhysioNet Restricted Health Data Use Agreement 1.5.0 metni (model paylaşımı, yarışma kullanımı) okunmadı.
- EMBED onay süresi, öğrenci ve Türkiye'den başvuru kabulü hakkında resmi bilgi yok; e-posta ile sorulmalı.
- RSNA MIRA Research Use Agreement metni (Google Doc) okunmadı.
- OPTIMAM ücreti ve süresi yayımlanmamış.

## S3. İndirme formatı, boyut, alt küme indirilebilir mi?

### Takeaway
VinDr ~20.000 DICOM (tam boyut kaynakta yok; tahminen yüzlerce GB); EMBED açık set ~2,5 TB ama tablolar <1 GB ve seçici indirme mümkün; CBIS-DDSM 163,5 GB DICOM; RSNA zip (DCM + CSV).

### Cited Findings
- VinDr: 20.000 DICOM + CSV; indirme boyutu sayfada yok — [PhysioNet VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/)
- EMBED: ~2,5 TB, 480.323 görüntü; alt küme indirilebilir; tablolar `s3://embed-dataset-open/tables/` (<1 GB); AWS CLI kimlik bilgileri HITI tarafından veriliyor — [HITI Open Data FAQ](https://docs.hitilab.com/docs/datasets/embed/open-data-faq)
- CBIS-DDSM: 163,51 GB DICOM, CSV açıklamalar; .tcia manifest ile — [TCIA](https://www.cancerimagingarchive.net/collection/cbis-ddsm/)
- RSNA-SMBC: zip içinde DCM ve CSV, controlled-access S3 — [AWS Registry RSNA-SMBC](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/)

### Inferences
- EMBED'de önce tabloları indirip tarama/tanısal incelemelerden CC+MLO 2D, taraflı BI-RADS 1/2/4/5 alt kümesini seçmek, sonra yalnız o görüntüleri (ör. birkaç on bin) çekmek mümkün. Ama işleme yerel/kurumsal makinede yapılmalı; Kaggle'a yükleme lisansla çelişir.
- VinDr: PhysioNet `wget` ile tek tek dosya indirmeye izin verir, alt küme (yalnız BI-RADS 2 memeleri) indirilebilir (çıkarım, PhysioNet genel davranışı).

### Gaps
- VinDr'nin toplam indirme boyutu doğrulanmadı.
- RSNA-SMBC'nin MIRA'daki boyutu ve başvuru akışı (onay gerekiyor mu) doğrulanmadı.
