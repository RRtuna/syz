# Meme düzeyinde BI-RADS 2 içeren açık FFDM veri setleri

Kapsam notu (6 Kasım 2026): ~16 araç çağrısı sınırında yapıldı. Bazı resmi sayfalar (nature.com, mdpi.com, figshare)
403/yönlendirme verdi; bu setlerde sayılar ikincil kaynaktan ya da hiç doğrulanamadı → "Gaps" altında işaretli.
Yalnızca bu oturumda kaynakla görülen bilgi "Cited Findings"te; eğitim bilgisinden gelenler "Inferences/Gaps"te ve
"doğrulanmadı" diye işaretli.

## 1. Hangi setler BI-RADS'ı meme düzeyinde ve BI-RADS 2'yi ayrı sınıf olarak veriyor?

### Takeaway
Doğrulanmış tek büyük aday **VinDr-Mammo**: her görüntü satırında o memenin BI-RADS'ı (1–5) var, BI-RADS 2 ayrı ve
~%23 (~2.340 meme). Diğerleri ya görüntü düzeyinde (CDD-CESM, DMID, KAU-BCMD) küçük/eksik sınıflı, ya BI-RADS
içermiyor (CMMD), ya da lisansı yarışma dışı kullanım için belirsiz (RSNA). Mammo-Bench bağımsız veri değil, mevcut
setlerin derlemesi.

### Cited Findings
**VinDr-Mammo (PhysioNet, v1.0.0)**
- 5.000 dört görüntülü muayene, ~20.000 görüntü, her meme için CC+MLO; 4.000 eğitim / 1.000 test muayenesi — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)
- `breast-level_annotations.csv` sütunları: `study_id, series_id, laterality, view_position, height, width, breast_birads, breast_density, split`; `breast_birads` = o görüntüdeki memenin BI-RADS'ı (1–5) → meme (lateralite) düzeyinde etiket — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)
- Bulgu kutuları yalnız BI-RADS 3/4/5 bulgular için; **BI-RADS 2 bulgular işaretlenmemiş** (yani BI-RADS 2 meme etiketi var, konum yok) — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)
- Meme düzeyi dağılım (10.000 meme): BI-RADS 1 %67,0, **2 %23,4**, 3 %4,7, 4 %3,8, 5 %1,1; BI-RADS 6 yok (patoloji yok) → yaklaşık 6.700 / **2.340** / 470 / 380 / 110 meme (sayılar yüzdeden türetildi) — [makale özeti, notesbylex](https://notesbylex.com/nguyen-et-al-2023-vindr-mammo-a-large-scale-benchmark-dataset-for-cad-in-full-field-digital-mammography) (ikincil; asıl kaynak [Sci Data 2023, doi 10.1038/s41597-023-02100-7](https://doi.org/10.1038/s41597-023-02100-7) erişilemedi)
- Test bölümü BI-RADS/yoğunluk/bulgu dağılımını koruyacak şekilde iteratif tabakalı — [BenchMD/arama özeti](https://arxiv.org/pdf/2304.08486); [notesbylex](https://notesbylex.com/nguyen-et-al-2023-vindr-mammo-a-large-scale-benchmark-dataset-for-cad-in-full-field-digital-mammography)
- Cihaz: Siemens, IMS, Planmed; Hospital 108 ve Hanoi Medical University Hospital, 2018–2020; yoğunluk C %76,5 — [notesbylex](https://notesbylex.com/nguyen-et-al-2023-vindr-mammo-a-large-scale-benchmark-dataset-for-cad-in-full-field-digital-mammography)
- Format DICOM; DICOM'da yalnız `Manufacturer`/`Manufacturer's Model Name` etiketleri bırakılmış (`metadata.csv`) — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)
- Etiketleme: >10 yıl deneyimli 3 radyolog; her muayeneyi 2 radyolog bağımsız okumuş, uyuşmazlıkta 3. radyolog hakemliği — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/); "double read with disagreement resolved by arbitration" — [arXiv 2203.11205](https://arxiv.org/abs/2203.11205)
- Lisans: PhysioNet Restricted Health Data License 1.5.0 + Restricted Health Data Use Agreement; kayıt + DUA imzası gerekir — [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/)

**CDD-CESM (TCIA)**
- 326 hasta, 2.006 CESM görüntüsü (düşük enerji + çıkarılmış birlikte; ayrı sayı verilmemiş); düşük enerji 0,64 GB, çıkarılmış 0,82 GB — [TCIA](https://www.cancerimagingarchive.net/collection/cdd-cesm/)
- Her görüntü için "overall BI-RADS assessment" (XLSX; ayrıca kitle şekli/kenarı, kalsifikasyon vb. sekmeler) → **görüntü düzeyi**; sınıf dağılımı sayfada yok — [TCIA](https://www.cancerimagingarchive.net/collection/cdd-cesm/)
- Format JPG (RadiAnt ile DICOM'dan %100 kalite), ort. ~2355×1315 px; görüntüler Aspera (IBM Aspera Connect) ile, diğer dosyalar doğrudan; lisans **CC BY 4.0**; kaynak Ulusal Kanser Enstitüsü, Kahire Üniv. — [TCIA](https://www.cancerimagingarchive.net/collection/cdd-cesm/)

**KAU-BCMD (King Abdulaziz Univ.)**
- Orijinal makale (MDPI Data 2021, 6(11):111): 1.416 olgu, her memede 2 görünüm, 5.662 görüntü; 0–6 ölçeği — [arama özeti / RePEc](https://ideas.repec.org/a/gam/jdataj/v6y2021i11p111-d664061.html)
- IEEE DataPort sürümü: 1.521 olgu, 6.109 görüntü, CC+MLO iki meme; "yalnız BI-RADS 1, 3, 4, 5" içerir (**BI-RADS 2 yok**), dengesiz; Al-Amoudi Merkezi, Nisan 2019–Mart 2020 — [IEEE DataPort](https://ieee-dataport.org/documents/king-abdulaziz-university-breast-cancer-mammogram-dataset)
- Kaynaklar 0–5 / 0–6 / {1,3,4,5} konusunda çelişiyor — [IEEE DataPort](https://ieee-dataport.org/documents/king-abdulaziz-university-breast-cancer-mammogram-dataset); [RePEc](https://ideas.repec.org/a/gam/jdataj/v6y2021i11p111-d664061.html)

**DMID (Hindistan)**
- 510 görüntü (300'ü anormal), her görüntüye yoğunluk, BI-RADS ve bulgu içeren metin raporu; DCM + TIFF, maske, piksel anotasyonu, CSV; lisans "yalnız araştırma ve eğitim amaçlı" — [figshare kaydı (arama özeti)](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883); makale [Springer, doi 10.1007/s13534-023-00339-y](https://link.springer.com/10.1007/s13534-023-00339-y)
- BI-RADS bölümleme tablosu (407 eğitim / 51 doğrulama / 52 test) başka bir çalışmada — [arXiv 2508.09225](https://arxiv.org/pdf/2508.09225)

**RSNA Screening Mammography (RSNA-SMBC)**
- ~20.000 kadın, hasta başına genelde 4 görüntü; metadata'da BIRADS alanı (0 = ek inceleme gerekli, 1 = kanser yok; 2'nin tanımı snippet'te kesik) — [arXiv 2307.11274 / arama özeti](https://arxiv.org/pdf/2307.11274)
- AWS Open Data'da yeniden yayımlandı (atıf istenir) — [AWS Registry](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/); RSNA Atlas kartı lisans olarak "RSNA MIRA Dataset Research Use Agreement" gösteriyor — [RSNA Atlas](https://atlas.rsna.org/cards/fc837a9f-4164-4b5f-9b1c-7407ef5da980)

**Mammo-Bench (IIIT-Hyderabad, 2025)**
- Bağımsız veri değil: DDSM, INbreast, KAU-BCMD, CMMD, CDD-CESM, DMID, RSNA derlemesi; BI-RADS etiketleri kaynak setlerden; sürüme göre 19.731 görüntü/6.500 hasta ya da 74.436 görüntü/26.500 hasta (çelişkili); bir bileşen açık değil — [medRxiv 2025.01.31.25321510](https://www.medrxiv.org/content/10.1101/2025.01.31.25321510v1.full-text); [EasyChair](https://easychair.org/publications/preprint/DfFr)

**INbreast**
- 115 olgu / 410 görüntü (90 olgu 4 görüntü, 25 mastektomi 2 görüntü), Centro Hospitalar de São João (Porto), Academic Radiology 2012 — [AuntMinnieEurope](https://www.auntminnieeurope.com/clinical-news/article/15644167/portuguese-team-creates-mammography-image-database)
- Erişim (2012): INESC Porto sayfası üzerinden e-postayla talep, açık indirme değil — [mammoimage Google Groups](https://groups.google.com/g/mammoimage/c/cT1gveBhFSQ)

**TR-BI-RADS (Türkiye, 2024)** — ek aday
- Ülgü, Zalluhoğlu, Birinci, Yarbay, Sezer; Neural Computing and Applications 36(7):3699–3709, 2024, doi 10.1007/s00521-023-09251-z; BI-RADS tabanlı sınıflandırma benchmark'ı (yazarlar Sağlık Bakanlığı ile ilişkili isimler; boyut/sınıf/erişim sayfada yok) — [Hacettepe AVESİS](https://avesis.hacettepe.edu.tr/yayin/e2387745-595f-4a41-be10-28e217cc03c3/tr-bi-rads-a-novel-dataset-for-bi-rads-based-mammography-classification)

### Inferences
- **VinDr-Mammo projemizin sorununa (taraf bilgisi olmayan BI-RADS 2) doğrudan cevap veren tek doğrulanmış set:** ~2.340 meme düzeyi BI-RADS 2, ~6.700 BI-RADS 1, CC+MLO iki meme. 3 Kasım'daki "atla" kararı yalnız 4/5 sayısına (~490 meme) bakılarak verilmişti; BI-RADS 2 açısından değerlendirme farklı. Ancak etiket çift okuma + hakemlik ile; konum kutusu yok (BI-RADS 2 için zaten gerekmiyor). Vietnam popülasyonu, çoğunlukla yoğunluk C, Siemens/IMS/Planmed → alan kayması olası.
- VinDr lisansı PhysioNet credentialed (CITI eğitimi + DUA); ticari kullanım/yarışma kullanımı DUA metnine bağlı — DUA metni bu oturumda okunmadı. Kaggle'daki VinDr PNG kopyaları zaten kural 2 ile yasak; ham DICOM PhysioNet'ten indirilmeli (~yüzlerce GB, bkz. Gaps).
- CDD-CESM yalnız düşük enerji görüntüleri FFDM'ye benzer; görüntü düzeyi BI-RADS → aynı meme CC/MLO'da birleştirilerek meme düzeyine çevrilebilir, ama BI-RADS 2 sayısı bilinmiyor, ~326 hasta küçük.
- KAU-BCMD (en azından DataPort sürümü) BI-RADS 2 içermiyor → BI-RADS 2 hedefi için işe yaramaz (önceki araştırmayla tutarlı).
- DMID 510 görüntü, küçük; lisans "araştırma/eğitim" → yarışma kullanımı belirsiz.
- RSNA: BIRADS alanı yalnız tarama sonucu (0/1/2) ve lisans "Research Use Agreement" → yarışma için riskli; ayrıca BIRADS 4/5 yok.
- Mammo-Bench: yeni bilgi katmıyor, kaynak setlerle örtüşür; resmi kaynaklardan tek tek almak daha temiz (kural 2).
- TR-BI-RADS: Sağlık Bakanlığı kökenli olabilir → MammosighTR ile örtüşme ihtimali yüksek (sızıntı riski); erişimi doğrulanmadı.

### Gaps
- VinDr-Mammo'nun kesin sınıf sayıları (eğitim/test ayrı) ve toplam boyut (eğitim bilgime göre ~338 GB DICOM; doğrulanmadı), çözünürlük; Sci Data makalesi erişilemedi.
- PhysioNet Restricted Health Data DUA 1.5.0'ın ticari/yarışma kullanımına izin verip vermediği okunmadı.
- CDD-CESM'de BI-RADS sınıf dağılımı ve etiketleyen radyolog bilgisi yok.
- KAU-BCMD orijinal sürümünde BI-RADS 2 olup olmadığı, sınıf sayıları, lisans (önceki araştırmada Kaggle `asmaasaad/...` CC0 diye not edilmişti; bu oturumda doğrulanmadı) — MDPI sayfası 403.
- DMID BI-RADS sınıf dağılımı ve meme/görüntü düzeyi (figshare 403).
- RSNA BIRADS=2 tanımı, kaç görüntüde dolu olduğu, kullanım sözleşmesinin yarışma kullanımına izni.
- INbreast'in 2024–2026'da resmi olarak hâlâ dağıtılıp dağıtılmadığı bulunamadı (2012 e-posta talep süreci dışında güncel bilgi yok). INbreast görüntü düzeyi BI-RADS (1–6, 4a/b/c dahil) içerir — eğitim bilgisi, doğrulanmadı.
- **CMMD (TCIA):** bu oturumda kontrol edilmedi; eğitim bilgime göre yalnız benign/malign + moleküler alt tip, BI-RADS yok (doğrulanmadı).
- **BMCD (Zenodo), RDBMC, LUMINA, Mammo-MX, MIAS/mini-MIAS:** bu oturumda aranmadı (çağrı bütçesi). MIAS taranmış film, FFDM değil ve BI-RADS kategorisi vermez (eğitim bilgisi). LUMINA/Mammo-MX'in meme düzeyi etiketi proje kodunda zaten kullanılıyor (CLAUDE.md: Mammo-MX 2205 meme, 1:549, 2:589, 4:694, 5:373; LUMINA 436 meme) — kaynak sayfadan teyit edilmedi.
- TR-BI-RADS boyutu, sınıfları, erişimi ve MSR ile ilişkisi bilinmiyor (makale tam metni okunmadı).
- 2023–2026'daki diğer yeni açık setler (ör. EMBED Open, CBIS-DDSM film olduğu için dışarıda) sistematik taranmadı.
