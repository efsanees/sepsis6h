# Proje Planı — Yoğun Bakımda İlk 6 Saatlik Ölçümlerle Sepsis Gelişiminin Erken Tahmini ve Modelin Hastaneler Arası Taşınabilirliği

**Ders:** Veri Madenciliği Uygulamaları (Doktora, 2026 Güz) — Konu 2: *Klinik zaman serilerinde erken kötüleşme tahmini ve model taşınabilirliği*
**Durum (25 Kasım 2026):** Literatür taraması tamamlandı ve sunuldu (21 Ekim). Sıradaki sunumlar: veri seti, kullanılacak yöntemler, proje.
**Zaman:** 14 haftalık takvime göre yaklaşık 9.–10. haftadayız. Kalan süreye sığması için plan **6 haftalık sıkıştırılmış** olarak hazırlandı (bkz. §9). Tarihleri dersin gerçek teslim tarihlerine göre kaydırın.

> Bu çalışma bir **araştırma değerlendirmesidir**, klinik karar aracı olarak kullanılmaz (ders metnindeki şart; raporda açıkça yazılacak).

> **Güncel durum (2 Aralık 2026):** Plandaki tüm "olmazsa olmazlar" ve ekstraların çoğu tamamlandı: E1–E5, 10 ablation/duyarlılık analizi, alt gruplar, SHAP, hata analizi, iki kontrol deneyi, karar eğrisi analizi, 10 tekrarlı bölme, taşınabilirlik reçetesi, 11 şekil ve makale düzeninde rapor ([report/rapor.md](report/rapor.md)). Tekrarlı bölme, ana bölmedeki yön asimetrisinin bölmeye özgü olduğunu gösterdi; sağlam bulgu iki yönlü ve modele bağlı taşınabilirlik kaybıdır. MIMIC-IV/eICU genişletmesi ve konformal belirsizlik yapılmadı. Sunum: claude.ai'de hazır.

---

## 1. Araştırma soruları ve hipotezler

**AS1 — Erken tahmin:** Yoğun bakıma yatışın ilk 6 saatindeki vital bulgu ve laboratuvar ölçümleriyle, sonraki 48 saat içinde sepsis gelişimi tahmin edilebilir mi?
**AS2 — Taşınabilirlik:** Bir hastane sisteminde geliştirilen model diğer hastane sisteminde ayırt ediciliğini (AUROC, PR-AUC) ve kalibrasyonunu korur mu? Kayıp ayırt edicilikte mi, kalibrasyonda mı?
**AS3 — Eksik ölçüm:** Ölçüm sıklığı ve eksiklik örüntüsü bilgi taşır mı ve bu bilgi hastaneye özgü mü (taşınabilirliği bozuyor mu)?
**AS4 — Alt gruplar:** Performans ve kalibrasyon yaş, cinsiyet ve ünite tipine göre farklılaşıyor mu?

| # | Hipotez (sınanabilir biçimde) | Nasıl sınanacak |
|---|---|---|
| H1 | Gradyan artırmalı ağaçlar ve zamansal model, iç doğrulamada SIRS / değiştirilmiş qSOFA ve lojistik regresyondan daha yüksek AUROC ve PR-AUC verir. | Eşleştirilmiş bootstrap ile model farkı ve %95 GA |
| H2 | Dış doğrulamada ayırt edicilik sınırlı, kalibrasyon belirgin biçimde bozulur; hedef hastaneden küçük bir örneklemle yeniden kalibrasyon kalibrasyonu büyük ölçüde düzeltir. | A→B, B→A; kalibrasyon eğimi/kesişimi; %5–10–25 hedef örneklemle güncelleme |
| H3 | Eksiklik özellikleri iç doğrulamada kazanç sağlar, ancak bu kazanç dış doğrulamada küçülür ya da tersine döner. | Ablation × doğrulama türü etkileşimi |
| H4 | Karmaşık modellerin basit modellere üstünlüğü dış doğrulamada azalır. | İç ve dış doğrulamada model sıralaması ve farkları |

**Literatürdeki boşluk ve katkı iddiası (taslak):**
- ML tabanlı sepsis modellerinin büyük çoğunluğu geriye dönük ve tek merkezlidir; sepsis tanımları farklı olduğundan sonuçlar birleştirilemiyor (Fleuren vd. 2020: YBÜ'de AUROC 0.68–0.99).
- Dış doğrulamada ciddi düşüş görülür: yaygın kullanılan Epic Sepsis Model'de AUROC 0.63 (Wong vd. 2021); çok merkezli derin öğrenmede iç doğrulamada 0.846 iken dış doğrulamada 0.761, hedef veriden %10 ince ayarla 0.807 (Moor vd. 2023). Veri kayması (dataset shift) bilinen bir başarısızlık nedenidir (Finlayson vd. 2021).
- Kalibrasyon nadiren raporlanır (Van Calster vd. 2019).
- **Bu projenin katkısı:** Saatlik kayan tahmin yerine klinikte yorumlanabilir **sabit 6 saatlik pencere** tasarımında, iki ayrı hastane sisteminde (i) ayırt edicilik ve kalibrasyon kaybını ayrı ayrı ölçen, (ii) eksik ölçüm örüntüsünün taşınabilirliğe etkisini ablation ile sınayan, (iii) kaynak hastanede seçilen alarm eşiğinin hedef hastanede ne kadar yanlış alarm ürettiğini gösteren sistematik bir karşılaştırma.
  *(Literatür tablonuzda bu üçünü birlikte yapan çalışma yoksa, boşluğu bu şekilde yazın.)*

---

## 2. Veri

### 2.1 Ana veri: PhysioNet/CinC Challenge 2019 (açık erişim)
- **Kaynak:** https://physionet.org/content/challenge-2019/1.0.0/ — `training_setA` (≈20.336 hasta) ve `training_setB` (≈20.000 hasta). İki **farklı hastane sistemi**, farklı EHR altyapıları (Reyna vd. 2019).
- **Neden bu veri:** Kimlik doğrulamalı erişim gerektirmiyor; hemen indirilebiliyor. Saatlik ızgaraya oturtulmuş 40 değişken içeriyor (8 vital bulgu, 26 laboratuvar, 6 demografik/yatış bilgisi). Sepsis-3'e göre etiketlenmiş. İki ayrı hastane sistemi taşınabilirlik sorusuna doğrudan karşılık geliyor. Takvimdeki "4. haftada veri yoksa açık veriye yönel" kuralına da uyuyor.
- **Dikkat (etiket kaydırması):** Veri sayfasına göre sepsisli hastada `SepsisLabel = 1`, **t ≥ t_sepsis − 6** saatlerinde 1'dir. Etiket 6 saat önceye kaydırılmıştır. Gerçek başlangıç: `t_sepsis = (SepsisLabel'ın ilk 1 olduğu ICULOS) + 6`. **1. haftada veri sayfasından ve birkaç hasta dosyasından doğrulanacak.**
- **Eksik:** Müdahale zamanları (antibiyotik, kültür, vazopresör) bu veride yok. Ders metni bunları anıyor. Bu durum sınırlılık olarak yazılacak, istenirse aşağıdaki genişletmeyle giderilecek.

### 2.2 İsteğe bağlı genişletme: MIMIC-IV (+ eICU-CRD)
- Yalnızca PhysioNet **credentialed** erişiminiz (CITI eğitimi + veri kullanım sözleşmesi) **zaten varsa**. Yoksa kritik yola alınmayacak; başvuru ve onay süresi kalan takvim için risklidir.
- MIMIC-IV'te Sepsis-3 başlangıcı `mimic-code` kavramlarıyla türetilir ve müdahale zamanları vardır. eICU çok merkezli (≈200 hastane) olduğu için bölgeler veya hastaneler arası doğrulama yapılabilir.
- Not: Challenge'daki A sisteminin kaynağını kontrol edin. MIMIC ile aynı hastaneyse (BIDMC), MIMIC bağımsız bir dış doğrulama sayılmaz.

### 2.3 Etik ve veri planı
- Kimliksizleştirilmiş, açık lisanslı veri. Veri `data/raw/` altında tutulur ve git'e eklenmez.
- Lisans ve atıf: Reyna vd. 2019 + PhysioNet standart atfı.

### 2.4 Kohort ve sonuç tanımı (landmark tasarım)
| Öğe | Tanım |
|---|---|
| Gözlem penceresi | YBÜ'nün ilk 6 saati (`ICULOS` 1–6) |
| Tahmin anı | 6. saatin sonu |
| Sonuç (ana) | 6 < t_sepsis ≤ 6 + 48 saat → 1; aksi hâlde 0 |
| Dahil | Yaş ≥ 18; YBÜ kaydı ≥ 7 saat (en az 1 saat izlem) |
| Hariç | İlk kayıtta `SepsisLabel = 1` olanlar (başlangıç ≤ 7. saat, belirsiz; gözlem penceresinde zaten sepsis var) |
| Duyarlılık analizleri | Ufuk 24 saat / tüm yatış; 6–12. saatte başlayanları dışlayan “boşluk” analizi; ufuk sonrası sepsis gelişenleri negatif saymak yerine dışlamak |
| Erken uyarı süresi | Doğru pozitiflerde (t_sepsis − 6) dağılımı |

Beklenen sınıf dengesizliği: Ham veride sepsis oranı ≈ %7. Kohort filtreleri sonrası daha düşük olacağı için **PR-AUC birincil ölçütlerden biri**.

---

## 3. Özellik mühendisliği (yalnızca ilk 6 saat)
- **Vital bulgular** (HR, O2Sat, Temp, SBP, MAP, DBP, Resp): son değer, min, maks, ortalama, eğim (doğrusal trend), değişkenlik.
- **Laboratuvar** (laktat, WBC, kreatinin, trombosit, bilirubin, BUN, pH, HCO3, …): son değer ve “ölçüldü mü” bilgisi. Çok seyrek değişkenler (ör. EtCO2) için eksiklik eşiği belirlenip raporlanacak.
- **Eksiklik / ölçüm sıklığı** (AS3 için ayrı özellik grubu): değişken başına ölçüm sayısı, son ölçümden geçen süre, hiç ölçülmedi göstergesi.
- **Demografik:** Age, Gender, HospAdmTime. `Unit1/Unit2` hastaneler arasında farklı doldurulmuş olabilir ve hastaneyi ele veren bir vekil değişkene dönüşebilir. EDA'da kontrol edilip ablation'a eklenecek.
- **Doldurma ve ölçekleme:** Pipeline içinde, **yalnızca eğitim verisine fit edilerek** (medyan + gösterge). Zamansal model eksikliği kendi içinde ele alır.

**Sızıntı (leakage) kontrol listesi**
- [ ] Hiçbir özellik 6. saatten sonraki satırları kullanmıyor (birim test).
- [ ] `SepsisLabel` ve ondan türeyen hiçbir şey özellik değil.
- [ ] Ayrım hasta düzeyinde; aynı hasta eğitimde ve testte yok.
- [ ] Doldurma, ölçekleme, özellik seçimi ve hiperparametre seçimi yalnızca geliştirme verisinde yapılıyor.
- [ ] Dış test hastanesi model seçiminde **hiç** kullanılmıyor.

---

## 4. Modeller (ders şartı: en az iki temel karşılaştırma)
| Kod | Model | Rol |
|---|---|---|
| B0 | SIRS (≥2 kriter) ve **değiştirilmiş qSOFA** (RR ≥ 22, SBP ≤ 100; veride GKS yok) | Eğitimsiz klinik skor tabanı |
| B1 | Lojistik regresyon (L2), basit klinik özellikler (en kötü vitaller + temel laboratuvarlar) | “Basit klinik model” (ders metni) |
| M1 | LightGBM (alternatif XGBoost), tüm özellikler + eksiklik grubu | Gradyan artırmalı ağaç |
| M2 | **GRU-D** (eksiklik maskesi ve zaman farkıyla) 6×40'lık saatlik dizide; yedek olarak maske girdili GRU | Zamansal model |

- **Dengesizlik:** Sınıf ağırlıklandırma, SMOTE veya alt örnekleme yapılmayacak, çünkü üçü de olasılıkları kaydırıp kalibrasyonu bozar. Dengesizlik, PR-AUC ve sabit özgüllükte duyarlılık ile raporlanacak. *(Uygulamada güncellendi.)*
- **Hiperparametre arama:** Yalnızca geliştirme hastanesinde 5 katlı iç çapraz doğrulama. Her model için **eşit arama bütçesi** (ör. Optuna, 50 deneme), adil karşılaştırma için.
- **Donanım:** RTX 3050 (4 GB) GRU-D için yeterli; dizi kısa olduğundan CPU'da da çalışır.

---

## 5. Deney tasarımı
| Deney | Eğitim → Test | Amaç |
|---|---|---|
| E1 İç doğrulama | A (%80) → A (%20); B (%80) → B (%20), hasta düzeyinde tabakalı | Üst sınır / AS1 |
| E2 Dış doğrulama | A (tamamı) → B; B (tamamı) → A | AS2 |
| E3 Birleşik | A+B (%80) → her hastanenin %20'si | “Veri paylaşılsaydı” karşılaştırması |
| E4 Güncelleme | E2 modeli + hedefin %5 / %10 / %25'i ile (a) kesişim, (b) lojistik yeniden kalibrasyon, (c) yeniden eğitim; geri kalan hedefte test | H2; Moor vd. ve Van Calster vd. ile karşılaştırma |
| E5 Kayma analizi | Değişken dağılım farkları (SMD), eksiklik oranı farkları, **hastane sınıflandırıcısı** (özelliklerden hastaneyi tahmin etme AUROC'u), yalnızca eksiklik özellikli modelin aktarımı | Düşüşün kaynağını göstermek (AS3) |

**Ablation / duyarlılık (ders şartı)**
1. Eksiklik özellikleri var / yok / yalnızca eksiklik (E1 ve E2'de ayrı ayrı → H3)
2. Yalnızca vital bulgular ve vital + laboratuvar
3. Gözlem penceresi 3 / 6 / 12 saat (Zargoush vd. 2021 ile bağlantılı)
4. Tahmin ufku 24 / 48 saat / tüm yatış
5. Hastane vekili olabilecek değişkenler (`Unit1/2`, `HospAdmTime`) çıkarıldığında
6. Boşluk analizi (6–12. saatte başlayanlar dışlandığında)

**Alt grup analizi (AS4):** Yaş (18–44, 45–64, 65–79, ≥80), cinsiyet, ünite (MICU/SICU), YBÜ'ye doğrudan yatış ile servisten geliş (`HospAdmTime`). Her alt grupta AUROC, PR-AUC, kalibrasyon eğimi ve kesişimi, %95 GA. Küçük alt gruplar ayrıca işaretlenecek.

**İstatistik:** Hasta düzeyinde 1000 tekrarlı bootstrap ile %95 GA. Model farkları için eşleştirilmiş bootstrap (AUROC'ta DeLong ek olarak). GRU-D için 5 farklı tohum (seed).

---

## 6. Değerlendirme ölçütleri
- **Ayırt edicilik:** AUROC, PR-AUC (prevalans çizgisiyle birlikte)
- **Kalibrasyon:** Brier skoru, kalibrasyon eğimi ve kesişimi (calibration-in-the-large), güvenilirlik eğrisi (loess veya 10'luk gruplar), ECE
- **Belirli yanlış alarm düzeyinde duyarlılık:** Özgüllük %90 ve %95'te duyarlılık, PPV, 100 hasta başına alarm sayısı
  - **Eşik aktarımı:** Eşik kaynak hastanenin doğrulama verisinde seçilir ve hedefte **aynen uygulanır**. Hedefteki gerçekleşen yanlış alarm oranı raporlanır; hedefte optimum seçilmiş eşikle karşılaştırılır.
- **Açıklanabilirlik:** LightGBM için SHAP. A ve B modellerinde en önemli değişkenlerin sıralama korelasyonu.
- **Hata analizi:** Yanlış negatif ve yanlış pozitiflerden seçki: hangi ölçümler eksikti, sepsis kaç saat sonra başladı.
- (İsteğe bağlı) Karar eğrisi analizi (net fayda)

---

## 7. Kod yapısı ve tekrarlanabilirlik
```
vm/
├─ PROJE_PLANI.md
├─ README.md                 # çalıştırma yönergesi (ders teslimi)
├─ requirements.txt          # sürümleri sabitlenmiş
├─ configs/                  # deney ayarları (YAML): pencere, ufuk, model, tohum
├─ data/
│  ├─ raw/                   # training_setA, training_setB (git'e girmez)
│  └─ processed/             # kohort + özellik tabloları (parquet)
├─ src/
│  ├─ data/      download.py, load.py, cohort.py
│  ├─ features/  build_features.py, sequences.py
│  ├─ models/    baselines.py, gbm.py, grud.py
│  ├─ eval/      metrics.py, calibration.py, bootstrap.py, subgroups.py, thresholds.py
│  └─ experiments/ run_internal.py, run_external.py, run_update.py, run_ablation.py, run_all.py
├─ tests/                    # sızıntı ve kohort birim testleri
├─ notebooks/                # 01_eda, 02_sonuc_gorselleri
├─ results/                  # tablolar, şekiller, deney günlüğü (experiment_log.csv)
├─ report/                   # makale taslağı, sunum
└─ makaleler/                # literatür (mevcut)
```
- Tek komutla tüm sonuçlar: `python -m src.experiments.run_all --config configs/main.yaml`
- Sabit tohumlar, YAML konfigürasyon, her çalıştırmada sonuç, ayar ve git commit kimliği `results/experiment_log.csv` dosyasına yazılır (9. hafta kanıtı: “deney günlüğü”).
- Git deposu başlatılacak; veri ve büyük çıktılar `.gitignore`'da.
- **Ortam:** Python 3.12 kurulu ancak gerekli paketlerin hiçbiri yok. Proje içinde sanal ortam (`.venv`) kurulacak: `numpy pandas pyarrow scikit-learn lightgbm xgboost torch shap optuna scipy statsmodels matplotlib seaborn pyyaml tqdm jupyter pytest`.

---

## 8. Literatür → tasarım kararı eşlemesi
| Makale | Plandaki karşılığı |
|---|---|
| Singer vd. 2016 (Sepsis-3) | Sonuç tanımı |
| Johnson vd. 2018 (sepsis tanımlama yöntemleri) | Tanım seçiminin kohortu değiştirmesi → sınırlılık |
| Reyna vd. 2019 (PhysioNet Challenge) | Veri seti, iki hastane sistemi, etiketleme |
| Johnson vd. 2023 (MIMIC-IV), Pollard vd. 2018 (eICU) | İsteğe bağlı genişletme |
| Moor vd. 2023 (uluslararası sepsis tahmini) | Dış doğrulama düşüşü ve ince ayar → E2/E4 karşılaştırması |
| Wong vd. 2021 (Epic Sepsis Model) | Motivasyon: dış doğrulamada başarısızlık, alarm yükü |
| Finlayson vd. 2021 (veri kayması) | E5 kayma analizi, tartışma |
| Fleuren vd. 2020; Yadgarov vd. 2024 (meta-analizler) | Heterojenlik, boşluk tanımı |
| Van Calster vd. 2019 (kalibrasyon) | Kalibrasyon ölçütleri, güncelleme (E4) |
| Desautels vd. 2016 (InSight, az EHR verisi) | Yalnızca vital bulgu ablation'ı |
| Nemati vd. 2018 (AISE) | Yorumlanabilir özellikler, karşılaştırma |
| Zargoush vd. 2021 (gözlem penceresi ve ufuk) | Ablation 3 ve 4 |
| Shashikumar vd. 2021 (COMPOSER) | Kayma altında belirsizlik → tartışma veya gelecek çalışma |
| Persson vd. 2024 (NAVOY, ileriye dönük RKÇ) | Kısa girdi penceresi, ileriye dönük doğrulama ihtiyacı |
| El-Rashidy vd. 2022; Su vd. 2021; Shi vd. 2025 | Karşılaştırma tablosu (farklı hedefler ve yöntemler) |

---

## 9. Zaman çizelgesi (6 haftalık sıkıştırılmış plan)
| Sprint | Tarih (tahmini) | Yapılacaklar | Ders kanıtı / teslim |
|---|---|---|---|
| S1 | 25 Kas – 1 Ara | Ortam ve git kurulumu; veriyi indirme; etiket kaydırmasını doğrulama; kohort; EDA (eksik değerler, sınıf dağılımı, aykırı değerler, A ve B farkları); araştırma önerisi (2–3 sayfa) hazır değilse tamamlama | Veri örneği, değişken sözlüğü, veri kalitesi raporu → **Veri seti sunumu** |
| S2 | 2 – 8 Ara | Deney protokolünü dondurma (ayrımlar, sızıntı testleri, ölçütler, eşik kuralı); özellik pipeline'ı; B0 ve B1 sonuçları (E1 ve E2) | **Ara teslim 2: Veri ve deney protokolü**; ilk sonuç tablosu → **Yöntem sunumu** |
| S3 | 9 – 15 Ara | LightGBM ve GRU-D ilk sürümleri; E1, E2, E3 tam tablo; hatalı örnek seçkisi | **8–10 dk ara sunum + çalışan kod** |
| S4 | 16 – 22 Ara | Ayar arama, E4 güncelleme, E5 kayma analizi, ablation'lar, alt gruplar, bootstrap GA | **Ara teslim 3: tüm karşılaştırmaları içeren ara rapor**, deney günlüğü |
| S5 | 23 – 29 Ara | SHAP, hata analizi, sınırlılıklar; makale taslağı (Giriş, Yöntem, Deneyler, Sonuçlar, Kaynakça) | Hata analizi + makale taslağı |
| S6 | 30 Ara – 5 Oca | Geri bildirimleri işleme, README ve tek komutla yeniden üretim kontrolü (temiz ortamda), sunum provası | **Nihai rapor + kod**, 12 dk sunum + 8 dk soru-cevap |

**Değerlendirmeyle eşleşme:** Öneri ve literatür 10, veri ve protokol 15, temel modeller ve ara sunum 10, ana yöntem ve deneyler 25, rapor 20, kod ve tekrarlanabilirlik 10, savunma 10 puan.

---

## 10. Olmazsa olmazlar ve ekstralar
**Mutlaka yapılacaklar:** Kohort ve etiket doğrulaması · B0, B1, M1 · E1 ve E2 (iki yön) · AUROC, PR-AUC, kalibrasyon, sabit özgüllükte duyarlılık ve bootstrap GA · E4'te yeniden kalibrasyon · ablation 1, 3 ve 5 · yaş ve cinsiyet alt grupları · README ve tek komutla çalıştırma · makale düzeninde rapor.
**Zaman kalırsa:** M2 (GRU-D) tam ayar araması · E3 · E5'te hastane sınıflandırıcısı · karar eğrisi · MIMIC-IV / eICU genişletmesi · konformal belirsizlik (COMPOSER'dan esinle).

## 11. Riskler ve önlemler
| Risk | Önlem |
|---|---|
| Etiket kaydırmasının yanlış yorumlanması | S1'de veri sayfası ve örnek dosyalarla doğrulama; kohort birim testleri |
| Kohort sonrası düşük pozitif sayısı ve geniş GA'lar | Ufuk 48 saat; PR-AUC; bootstrap; gerekirse ufuk genişletilir |
| `Unit1/2` gibi hastane vekili değişkenler | EDA'da tespit, ablation 5 |
| GRU-D'nin zaman alması veya düşük performansı | Maske girdili GRU'ya geçiş. Kazanmaması da geçerli bir bulgudur; raporlanır |
| Takvim sıkışıklığı | Sprint sonunda “olmazsa olmazlar” kontrolü; ekstralar ancak bunlar tamamlanınca |
| Müdahale verisinin olmaması | Sınırlılık olarak yazılır; credentialed erişim varsa MIMIC-IV genişletmesi |

## 12. Hemen yapılacak ilk adımlar
1. `vm/` içinde git deposu ve `.venv` kurulumu, `requirements.txt`
2. Challenge 2019 verisini `data/raw/` altına indirme (`training_setA`, `training_setB`)
3. `load.py`: `.psv` dosyalarını tek bir parquet tabloya dönüştürme (hasta kimliği ve hastane sütunu eklenerek)
4. Etiket kaydırması doğrulaması ve kohort tablosu (dahil/hariç akış diyagramı sayıları)
5. EDA defteri: değişken bazında eksiklik oranı (A ve B ayrı), sınıf dağılımı, A ve B dağılım farkları
