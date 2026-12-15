# Yoğun Bakımda İlk 6 Saatlik Ölçümlerle Sepsis Gelişiminin Erken Tahmini ve Modelin Hastaneler Arası Taşınabilirliği

**Efsane Sinanoğlu** — Veri Madenciliği Uygulamaları (Doktora), 2026 Güz

> Bu çalışma bir araştırma değerlendirmesidir. Geliştirilen modeller klinik karar aracı olarak kullanılmamalıdır.

## Özet
**Amaç.** Yoğun bakıma (YBÜ) yatışın ilk 6 saatindeki rutin ölçümlerle sonraki 48 saatte sepsis gelişiminin tahmin edilip edilemeyeceğini ve modellerin hastaneler arasında taşınıp taşınamayacağını sınamak.

**Yöntem.** PhysioNet/CinC 2019 verisindeki iki hastane sisteminden (A: 19.653, B: 19.697 hasta) landmark kohortu oluşturuldu. Sonuç Sepsis-3'e göre 6 < t ≤ 54. saatte sepsis olarak tanımlandı; oranı A'da %4,6, B'de %2,6'dır. Altı model karşılaştırıldı: SIRS, değiştirilmiş qSOFA, iki lojistik regresyon, LightGBM ve GRU-D. Modeller iç, iki yönlü dış ve birleşik doğrulamayla değerlendirildi. Ayırt edicilik, kalibrasyon ve kaynakta seçilen alarm eşiğinin hedefteki davranışı eşleştirilmiş bootstrap ile ölçüldü. Ayrıca hedef veriyle güncelleme, 10 ablation/duyarlılık analizi, alt grup ve kayma analizleri yapıldı.

**Bulgular.**
- **İç doğrulama:** LightGBM'in AUROC'u ana bölmede A'da 0,743 (%95 GA 0,711–0,773), B'de 0,699 (0,654–0,739) oldu. 10 farklı bölmenin ortalaması A'da 0,726 ± 0,015, B'de 0,717 ± 0,017'dir. Klinik skorlar 0,57–0,62 aralığında kaldı.
- **Taşınabilirlik kaybı iki yönlü:** 10 bölmenin hepsinde, model diğer hastaneye taşındığında AUROC düştü. LightGBM'de kayıp A→B'de 0,055 ± 0,015, B→A'da 0,070 ± 0,012'dir. Ana bölmede görülen belirgin asimetri (A→B −0,014, B→A −0,124) o bölmeye özgüydü: 10 bölmede iki yönün kaybı arasındaki fark yalnızca 0,016 ± 0,022'dir.
- **Kayıp modele bağlı:** Taşınırken basit lojistik regresyon ~0,017, LightGBM ~0,06, GRU-D ~0,09, tüm özellikli lojistik regresyon ~0,11 AUROC kaybetti. LightGBM dış doğrulamada da her bölmede basit lojistik regresyondan iyi kaldı (+0,04–0,05).
- **Ölçüm pratiği kaybın bir kısmını açıklıyor:** Kan gazı A'da hastaların %47'sinde rutin olarak ölçülürken (ölçülenlerde göreli sepsis riski 1,17), B'de yalnızca %1'inde ve seçici biçimde ölçülüyordu (göreli risk 2,89). Yalnızca eksiklik örüntüsüyle kurulan model hastane içinde güçlüydü (A→A 0,701), hastaneler arasında ise rastgeleye yakındı (B→A 0,521). 10 bölmede eksiklik bilgisi her modelde iç başarıyı artırdı ama dışarıya taşınmadı: tüm özellikli lojistik regresyondan eksiklik göstergeleri çıkarıldığında taşınabilirlik kaybı 0,111'den 0,033'e indi, dış başarısı 10 bölmenin hepsinde arttı. LightGBM'de eksiklik bilgisinin dış başarıya etkisi yaklaşık sıfırdı. Hiçbir eksiklik bilgisi içermeyen saf fizyolojik modelde de anlamlı bir açık kaldı (ana bölmede, aynı hastalarda B→A açığı 0,089 yerine 0,056).
- **Kalibrasyon:** Prevalans farkından doğan kesişim kayması (±0,2–0,5) hedefin %2'siyle düzeldi. Eğim düzeltmesi ≥%10 veri gerektirdi. Ayırt edicilik kaybı ise ancak hedef veriyle yeniden eğitimle giderilebildi.
- **Alarm eşiği:** Kaynakta %90 özgüllükle seçilen eşik hedefte 100 hastada 2 ile 13 arasında alarm üretti.

**Sonuç.** İlk 6 saatlik veriler sepsis riskine dair orta düzeyde bilgi taşıyor. Model başka bir hastaneye taşındığında ise iki yönde de ayırt edicilik kaybediyor ve bu kayıp, hastaneye özgü süreç bilgisini çok kullanan modellerde daha büyük. Tek bir bölmede görülen yön asimetrisi tekrarlı bölmede büyük ölçüde kayboldu. Klinisyen davranışını yansıtan "süreç sinyalleri" kaybın bir kısmını açıklıyor, tamamını değil. Bir model başka bir hastanede kullanılmadan önce yerel yeniden kalibrasyon, yerel eşik seçimi ve ölçüm pratiklerinin karşılaştırılması gerekir.

## 1. Giriş
Sepsis, enfeksiyona karşı düzensiz konak yanıtının yol açtığı, yaşamı tehdit eden organ işlev bozukluğudur (Sepsis-3) [1]. Erken tanı, antibiyotik ve sıvı tedavisinin zamanında başlatılmasını sağlar. Bu nedenle yoğun bakım ünitesindeki (YBÜ) rutin ölçümlerden sepsis riskini öngören makine öğrenmesi modelleri son on yılda yoğun ilgi görmüştür [6, 8].

Ancak bu literatürün üç zayıf yanı vardır:
- **Tek merkezli, geriye dönük çalışmalar.** Fleuren vd.'nin meta-analizinde YBÜ modellerinin AUROC değerleri 0,68–0,99 arasında değişir. Farklı sepsis tanımları ve tek merkezli tasarımlar sonuçların birleştirilmesini engeller [6].
- **Dış doğrulamada ciddi düşüş.** Yüzlerce ABD hastanesinde kullanılan Epic Sepsis Model'in dış doğrulamadaki AUROC'u 0,63'tür [4]. Dört uluslararası veri tabanında geliştirilen bir derin öğrenme modelinin AUROC'u iç doğrulamada 0,846 iken dış doğrulamada 0,761'e düşmüş, hedef hastaneden %10 veriyle ince ayar sonrasında 0,807'ye çıkmıştır [3]. COVID-19 döneminde ortaya çıkan veri kaymasının (dataset shift) bir sepsis uyarı sistemini işlevsiz bıraktığı da bildirilmiştir [5].
- **Kalibrasyonun ihmali.** Kalibrasyon, risk tahminine dayalı kararlar için ayırt edicilik kadar önemlidir, ancak nadiren raporlanır [7].

Bu çalışmada **sabit bir erken pencereyi** ele alıyoruz: YBÜ'ye yatışın ilk 6 saati. Literatürdeki modellerin çoğu her saat yeniden tahmin yapar. Sabit pencere ise klinikte yorumlanabilir bir "yatış sonrası erken risk taraması" senaryosuna karşılık gelir. Soru, iki ayrı hastane sisteminde, taşınabilirlik odağında sınanmıştır.

**Araştırma soruları**
- **AS1.** İlk 6 saatteki ölçümlerle sonraki 48 saatte sepsis gelişimi tahmin edilebilir mi?
- **AS2.** Bir hastane sisteminde geliştirilen model diğerinde ayırt ediciliğini ve kalibrasyonunu korur mu? Kayıp nerede ortaya çıkar?
- **AS3.** Ölçüm sıklığı ve eksiklik örüntüsü bilgi taşır mı? Bu bilgi hastaneye özgü müdür?
- **AS4.** Performans yaş, cinsiyet ve ünite tipine göre farklılaşır mı?

**Hipotezler**
- **H1.** Gradyan artırmalı ağaçlar ve zamansal model, iç doğrulamada klinik skorlardan ve basit lojistik regresyondan daha iyidir.
- **H2.** Dış doğrulamada kalibrasyon belirgin biçimde bozulur. Hedeften alınan küçük bir örneklemle yeniden kalibrasyon bunu büyük ölçüde düzeltir, ancak ayırt edicilikteki kaybı gidermez.
- **H3.** Eksiklik özelliklerinin iç doğrulamadaki kazancı dış doğrulamada küçülür.
- **H4.** Karmaşık modellerin basit modellere üstünlüğü dış doğrulamada azalır.

**Önceki gözlemler ve katkılar.** Aynı veride A'da eğitilen modellerin B'ye, B'de eğitilenlerin A'ya göre daha iyi taşındığı iki challenge makalesinde gözlenmiştir [25, 26]. Eksikliğin bilgi taşıdığı ve bunun hastaneye göre değiştiği de bildirilmiştir [27–29]. Ancak bu gözlemler saatlik tahminde, tek bir bölmeyle, alt örneklenmiş verilerle, güven aralığı olmadan ve mekanizması sınanmadan yapılmıştır. Bu çalışmanın katkısı bu gözlemi kontrollü biçimde sınamaktır. Tek bölmede görülen asimetrinin büyük ölçüde bölmeye özgü olduğu, sağlam bulgunun ise iki yönlü ve modele bağlı bir kayıp olduğu gösterilmiştir:
1. Sabit 6 saatlik pencere tasarımında iki yönlü dış doğrulama yapılmıştır. Ayırt edicilik ve kalibrasyon kaybı, aynı test hastaları üzerinde eşleştirilmiş bootstrap ile ayrı ayrı ölçülmüştür.
2. Taşınabilirlik kaybının modele bağlı olduğu ve hastaneye özgü ölçüm bilgisiyle ilişkisi ablation ve kontrol deneyleriyle sınanmıştır. Ölçüm–sonuç ilişkisinin hastaneler arasında tersine döndüğü sayısal olarak gösterilmiştir.
3. Kaynak hastanede seçilen alarm eşiğinin hedef hastanede gerçekleşen yanlış alarm yükü raporlanmıştır.
4. Hedef hastane verisinin ne kadarının gerektiğini gösteren bir güncelleme eğrisi sunulmuştur.
5. Klinik fayda karar eğrisi analiziyle, bulguların bölmeye duyarlılığı 10 tekrarlı bölmeyle ölçülmüştür. Hedefte etiket gerektirmeyen bir eşik seçimi yöntemi sınanmıştır.

## 2. İlgili çalışmalar
| Çalışma | Veri / ortam | Pencere ve ufuk | Yöntem | Dış doğrulama | Bu çalışmayla ilişkisi |
|---|---|---|---|---|---|
| Desautels vd. 2016 [9] | MIMIC-III, YBÜ | Başlangıçta ve 1–4 saat önce | InSight (vital, SpO2, GKS, yaş) | Yok | Az veriyle tahmin; yalnız vital ablation'ı |
| Nemati vd. 2018 [10] | Emory (2 hastane) → MIMIC-III | 4–12 saat önce | AISE (yorumlanabilir, 65 özellik) | MIMIC-III'te doğrulama | Yatıştan sonraki 4 saatte sepsis gelişenleri dışlama; yorumlanabilirlik |
| Reyna vd. 2019 [2] | 3 hastane sistemi | 6 saat önce, saatlik | Challenge (104 takım) | Gizli 3. hastane | Veri kaynağı; gizli hastanede düşüş |
| Zargoush vd. 2021 [12] | **PhysioNet 2019 (A+B birleştirilmiş)** | Gözlem penceresi ve ufuk değişken | BiLSTM + 6 ML yöntemi | Yok (hastaneler karıştırılmış) | Aynı veri; hastaneler arası doğrulama yapılmamış → boşluk; pencere ve ufuk ablation'ı |
| Shashikumar vd. 2021 [11] | 2 sağlık sistemi, YBÜ + acil | Saatlik | COMPOSER (konformal) | Var (zamansal + dış) | Kayma altında "bilmiyorum" yanıtı |
| Wong vd. 2021 [4] | Michigan, servis | Hastane yatışı | Epic Sepsis Model | Bağımsız dış doğrulama | AUROC 0,63; alarm yükü |
| El-Rashidy vd. 2022 [14] | MIMIC-III | **YBÜ'nün ilk 6 saati** → sepsis ve başlangıç zamanı | NSGA-II özellik seçimi + yığılmış topluluk | Yok | Aynı erken pencere; karmaşık yöntem, tek merkez |
| Moor vd. 2023 [3] | 4 veri tabanı, 3 ülke | Saatlik | Derin öğrenme (attention) | Siteler arası | İç/dış düşüş, %10 ince ayar |
| Fu vd. 2019 [25] | PhysioNet 2019, A ve B (alt örneklenmiş) | Saatlik | LightGBM, XGBoost, RF topluluğu | A→B ve B→A, tek bölüm, GA yok | **Aynı asimetri:** A→B AUROC 0,744, B→A 0,602 |
| Nakhashi vd. 2019 [26] | PhysioNet 2019, A ve B | Saatlik | Rastgele orman (vital bulgular) | A→B ve B→A, GA yok | A→B 0,644, B→A 0,621 (B'nin iç CV'si 0,735) |
| Zabihi vd. 2019; Singh vd. 2019; Aguet vd. 2019 [27–29] | PhysioNet 2019, gizli A/B/C | Saatlik | XGBoost; GRU / GRU-D | Gizli hastane C | Eksiklik bilgi taşır; Zabihi: 3 hastanenin 2'sinde. Aguet: GRU-D başka hastaneye genellenememiştir |
| Persson vd. 2024 [13] | İsveç, ileriye dönük RKÇ | 4 saatlik girdi | NAVOY Sepsis | İleriye dönük | Kısa girdi penceresi |
| Yadgarov vd. 2024 [8]; Fleuren vd. 2020 [6] | Meta-analiz | — | — | — | Heterojenlik, boşluk |
| **Bu çalışma** | PhysioNet 2019, A ve B | **İlk 6 saat → 48 saat** | SIRS, qSOFA, LR, LightGBM, GRU-D | **İki yönlü + güncelleme** | — |

## 3. Yöntem
### 3.1 Veri
PhysioNet/Computing in Cardiology Challenge 2019'un açık eğitim verisi kullanılmıştır [2, 24]. Veride iki ayrı hastane sistemi (A: 20.336, B: 20.000 YBÜ kaydı) ve farklı EHR altyapıları vardır. Literatürde bu sistemler Beth Israel Deaconess Medical Center ve Emory University Hospital olarak bildirilmiştir [12]. Her kayıt saatlik ızgarada 8 vital bulgu, 26 laboratuvar değeri ve 6 demografik/yatış değişkeni içerir. Sepsis etiketi Sepsis-3'e göre üretilmiştir: enfeksiyon şüphesi (kültür + intravenöz antibiyotik) ile SOFA'da ≥2 puan artışın birlikte görülmesi. Etiket 6 saat önceye kaydırılmıştır: sepsisli hastada t ≥ t_sepsis − 6 saatlerinde `SepsisLabel` = 1'dir. Bu nedenle başlangıç t_sepsis = (ilk `SepsisLabel`=1 saati) + 6 olarak geri hesaplanmıştır. Veri kimliksizleştirilmiş ve açık lisanslıdır; ek etik onay gerektirmez.

### 3.2 Kohort ve sonuç
Landmark tasarımı kullanılmıştır. Tahmin anı YBÜ'nün 6. saatinin sonudur ve yalnızca `ICULOS` ≤ 6 satırları kullanılır.

**Dahil edilme:** ≥18 yaş; ilk 6 saatte en az bir kayıt satırı; YBÜ kaydı >6 saat.

**Dışlanma:** Sepsis başlangıcı ≤6. saat olanlar ya da etiketi ilk kayıt satırında zaten 1 olanlar (başlangıç belirsiz).

**Sonuç:** 6 < t_sepsis ≤ 54 saat. Bu ufuktan sonra sepsis gelişenler ana analizde negatif sayılmış, duyarlılık analizinde dışlanmıştır. Kohort akışı Tablo 1'dedir.

### 3.3 Özellikler
Yalnızca ilk 6 saatten çıkarılmıştır. Gruplar:
- **Vital istatistikleri:** Her vital için son değer, ortalama, minimum, maksimum, standart sapma ve doğrusal eğim.
- **Laboratuvar:** Son değer.
- **Eksiklik / ölçüm sıklığı:** Her değişken için ölçüm sayısı ve son ölçümden geçen süre; vital ölçülen saat sayısı; ölçülen farklı laboratuvar sayısı.
- **Demografik:** Yaş, cinsiyet, hastane yatışından YBÜ'ye geçen süre.

Ünite göstergeleri (`Unit1`/`Unit2`) hastaneyi ele veren vekil değişken olabileceği için ana modele alınmamış, ablation'da eklenmiştir. B'de ≥90 yaş "100" olarak kodlandığından yaş iki hastanede 90'da kırpılmıştır. Eğitimde hiç ölçülmemiş bir değişken (A'da EtCO2), GRU-D'ye tahmin sırasında da ölçülmemiş olarak verilir. Sızıntı kontrolü birim testleriyle doğrulanmıştır: 6. saat sonrasındaki değerler değiştirildiğinde özellikler değişmez.

### 3.4 Modeller
- **SIRS ve değiştirilmiş qSOFA (B0):** Penceredeki en kötü değerlerle hesaplanır. Veride Glasgow Koma Skalası olmadığı için qSOFA yalnızca solunum hızı ≥22 ve sistolik basınç ≤100 ile hesaplanmıştır. Skorlar, geliştirme verisinde tek değişkenli lojistik regresyonla olasılığa eşlenir.
- **LR-basit (B1):** En kötü vitaller ve 5 temel laboratuvar ile yaş ve cinsiyetten oluşan 14 değişkenli, L2 cezalı lojistik regresyon. Medyan doldurma kullanılır.
- **LR-tam:** Tüm özellikler ve eksiklik göstergeleriyle lojistik regresyon.
- **LightGBM** [21]: Eksik değerleri doğal olarak işler. Ayarları Optuna ile 40 denemede, 5 katlı CV log-kaybıyla seçilmiştir.
- **GRU-D** [20]: Eksik girdi ve gizli durum için öğrenilen zamansal sönümlemeyle 6×34'lük saatlik diziyi işler. Statik değişkenler son gizli duruma eklenir. Ayarları (gizli birim sayısı, dropout, öğrenme hızı, ağırlık azaltma, yığın boyutu) Optuna ile 20 denemede, geliştirme verisinin %20'lik iç doğrulama parçasındaki log-kayıpla seçilmiştir.

Sınıf ağırlıklandırma ve yeniden örnekleme, kalibrasyonu bozmamak için kullanılmamıştır. Eğitilen her model **5 katlı CV topluluğu** olarak kurulmuştur:
- Test tahmini 5 kat modelinin ortalamasıdır.
- Katın dışarıda kalan tahminleri (OOF) yalnızca eşik seçiminde kullanılır.
- Erken durdurma, katın eğitim kısmından ayrılan %10'luk parçayla yapılır.

Ayar araması yalnızca geliştirme verisinde yapılmıştır. Ablation'larda ana ayarlar sabit tutulmuştur.

### 3.5 Deney tasarımı
Hasta düzeyinde ayrım tüm hastalar üzerinde bir kez yapılmıştır: hastane × sepsis tabakalı, %75 geliştirme / %25 test. Tüm deneyler ve kohort varyantları aynı bölümü kullanır.

- **E1 – İç doğrulama:** A→A, B→B.
- **E2 – Dış doğrulama:** A→B, B→A. Model, iç doğrulamadaki modelle aynıdır; değerlendirme hedef hastanenin **aynı test hastalarında** yapılır. Böylece taşınabilirlik farkı eşleştirilmiş bootstrap ile ölçülebilir.
- **E3 – Birleşik:** A+B'nin geliştirme verisiyle eğitim.
- **E4 – Güncelleme:** Hedef hastanenin geliştirme verisinden %2–100 oranında tabakalı örneklem alınır (5 tekrar). Dört yöntem karşılaştırılır: (a) yalnız kesişimin güncellenmesi, (b) lojistik yeniden kalibrasyon (kesişim + eğim) [7], (c) yalnız hedef verisiyle yeniden eğitim, (d) kaynak + hedef verisiyle eğitim. Yeniden eğitimde kaynakta seçilen LightGBM ayarları ve ağaç sayısı kullanılmıştır. Yalnız hedef verisiyle eğitimde `min_child_samples`, örneklem büyüklüğüyle ölçeklenmiştir: min(seçilen değer, max(10, n/100)). Aksi hâlde küçük örneklemlerde ağaçlar hiç bölünmez.
- **E5 – Kayma analizi:**
  - Değişken bazında ölçülme oranı, standartlaştırılmış ortalama farkı (SMD) ve Kolmogorov–Smirnov istatistiği.
  - Özelliklerden hastaneyi tahmin eden bir sınıflandırıcının AUROC'u (hastane sınıflandırıcısı).
  - A ve B modellerinin SHAP [22] önem sıralamalarının uyumu.
- **Ablation ve duyarlılık analizleri:**
  - Özellik grupları: eksiklik özellikleri yok (değerler medyanla doldurulur, böylece LightGBM'in NaN dalı da kapanır); yalnızca eksiklik özellikleri; yalnızca vital bulgular; hastane vekili değişkenler eklenmiş.
  - Kohort varyantları: gözlem penceresi 3 / 12 saat; ufuk 24 saat / tüm yatış; 6 saatlik boşluk; ufuk sonrası sepsislerin dışlanması.
- **Alt gruplar:** Yaş, cinsiyet, ünite, hastaneden YBÜ'ye geçiş süresi.
- **Kontrol deneyleri (ana bölmedeki B→A düşüşünün alternatif açıklamaları):**
  - **K1 – Örneklem büyüklüğü:** A'nın geliştirme verisi, B'nin hasta ve pozitif sayısına (386 pozitif) rastgele indirilir (5 tekrar). LightGBM aynı ayarlarla eğitilir ve tekrarların ortalama tahmini, aynı test hastalarında A ve B modelleriyle karşılaştırılır.
  - **K2 – Saf fizyoloji:** Yalnızca altı temel vitali (HR, O2Sat, SBP, MAP, Resp, Temp) ilk 6 saatte en az bir kez ölçülmüş hastalar kullanılır (her hastanede %85). Özellikler yalnızca bu vitallerin son, ortalama, en düşük ve en yüksek değerleri ile yaş ve cinsiyettir. Hiçbir eksik değer, doldurma ya da ölçüm sayısı yoktur. Bu modelin iç–dış açığı, aynı hastalarda ana modelin açığıyla eşleştirilmiş bootstrap ile karşılaştırılır.
- **Ek analizler:**
  - **D1 – Karar eğrisi analizi** [30]: Riski p_t eşiğinin üstündeki hastaya müdahale edildiğinde net fayda = DP/N − YP/N × p_t/(1 − p_t) olarak hesaplanır. Eşik olasılığı, klinisyenin bir doğru tespit için kaç gereksiz müdahaleyi kabul ettiğini ifade eder: p_t = %5, 19 yanlış alarma karşılık 1 doğru tespiti kabul etmek demektir. Net fayda %0,5–20 aralığında hesaplanır; %2, %5 ve %10 eşiklerinde bootstrap ile %95 GA verilir. Karşılaştırılan stratejiler: iç LightGBM, LR-basit ve SIRS; dış LightGBM; hedef geliştirme verisinin %10'uyla kesişimi güncellenmiş dış LightGBM (5 tekrar); "herkese müdahale" ve "hiç kimseye müdahale".
  - **D2 – Tekrarlı bölme:** Geliştirme/test ayrımı 10 farklı tohumla (1–10) yeniden yapılır. Her bölmede LR'nin C değeri ve LightGBM ayarları (Optuna, 40 deneme) o bölmenin geliştirme verisinde yeniden aranır. GRU-D, ana ayar aramasında seçilen ayarlarla eğitilir. Her bölmede altı model iki hastanede eğitilir ve dört yönde test edilir. Böylece bootstrap güven aralıklarının yansıtmadığı eğitim varyansı ve bölme şansı ölçülür.
  - **D3 – Taşınabilirlik reçetesi:** Kaynak hastanede eğitilen LightGBM'in hedefte üç adımda kullanımı sınanır:
    1. Olduğu gibi, kaynakta %90 özgüllükle seçilen eşikle.
    2. Eşik, hedef hastanenin **etiketsiz** geliştirme verisindeki skor dağılımından seçilir. Kaynakta üretilen alarm yükü (100 hastada ~11) korunur. Bu adım için hedefte hiçbir sonuç etiketi gerekmez.
    3. Ayrıca hedefin %2'siyle (~300 hasta, 8–14 pozitif) kesişim güncellenir (5 tekrar).

    Ana LightGBM, eksiklik özellikleri çıkarılmış LightGBM ile karşılaştırılır. Bu varyant mekanizmaya dayanarak seçilmiştir (Bölüm 4.5). Bulgu ayrıca, hedef hastanenin model eğitiminde hiç kullanılmamış geliştirme hastalarında doğrulanır.

### 3.6 Değerlendirme
- **Ayırt edicilik:** AUROC, PR-AUC.
- **Kalibrasyon:** Brier skoru, kalibrasyon eğimi ve kesişimi (calibration-in-the-large), 10 eşit frekanslı grupla ECE, güvenilirlik eğrileri.
- **Belirli yanlış alarm düzeyinde duyarlılık:** Eşik, kaynak hastanenin OOF tahminlerinde %90 (ve %95) özgüllüğe göre seçilir ve hedefe **aynen** uygulanır. Hedefte gerçekleşen özgüllük, PPV ve 100 hasta başına alarm sayısı raporlanır.
- **Klinik fayda:** Karar eğrisi analiziyle net fayda (D1).
- **Güven aralıkları:** 1000 tekrarlı, hasta düzeyinde bootstrap ile %95 GA. Model farkları ve iç–dış farkları aynı bootstrap örneklemleriyle eşleştirilmiştir. Bölme ve eğitim varyansı ayrıca tekrarlı bölmeyle ölçülmüştür (D2).

## 4. Bulgular
### 4.1 Kohort ve veri kalitesi
**Kohort:**
- 40.336 YBÜ kaydından 39.350'si dahil edildi (A: 19.653, B: 19.697). Dışlananlar: 22 çocuk hasta (B), ilk 6 saatte kaydı olmayan 542 hasta ve sepsis başlangıcı ≤6. saat ya da belirsiz olan 422 hasta.
- Sonuç pozitif: A'da 901 (%4,6), B'de 518 (%2,6). Pozitiflerde başlangıç saati medyanı A'da 22, B'de 25'tir (Tablo 1: `results/tables/eda_table1.csv`).

**Veri kalitesi denetiminde, sonuçları doğrudan etkileyen hastaneye özgü yapılar bulundu:**
1. **Kayıt başlangıcı:** A'daki kayıtların %37'si YBÜ'nün 1. saatinden sonra başlıyor; B'de bu oran %6,5'tir. "İlk 6 saat" A'da kısmen gözlenmemiştir.
2. **Yaş kodlaması:** B'de ≥90 yaş "100" olarak kodlanmış (392 hasta). A'da yaş ondalıklı, en yüksek değer 89. Yaş iki hastanede 90'da kırpıldı.
3. **Kayıt kesilmesi:** Sepsisli hastaların kayıtları başlangıçtan yaklaşık 3 saat sonra, diğerlerininki en geç yaklaşık 60. saatte kesilmiştir. Negatif hastaların izlem süresi bu nedenle sınırlıdır.
4. **Ölçüm pratikleri çok farklı (Şekil 1):** İlk 6 saatte en az bir kez ölçülen hasta oranları:

   | Değişken | A | B |
   |---|---|---|
   | HCO3 | %52 | %0,8 |
   | BaseExcess | %47 | %1 |
   | Klorür | %52 | %5 |
   | FiO2 | %49 | %19 |
   | DBP | %55 | %99 |
   | Troponin I | %1 | %21 |
   | EtCO2 | hiç ölçülmemiş | %11 |

   Ölçülen laboratuvar sayısının medyanı A'da 10, B'de 5'tir.

![Şekil 1](../results/figures/fig1_olcum_oranlari.png)

### 4.2 İç doğrulama (AS1, H1)
**Tablo 2.** Test kümelerinde ayırt edicilik ve kalibrasyon. Parantez içinde %95 GA; tüm tablo: `results/ozet_tablolar.md`.

| Model | A→A AUROC | A→A PR-AUC | B→B AUROC | B→B PR-AUC | Kal. eğimi (A / B) |
|---|---|---|---|---|---|
| SIRS | 0,577 (0,537–0,613) | 0,057 | 0,583 (0,531–0,632) | 0,037 | 0,77 / 0,71 |
| mqSOFA | 0,577 (0,543–0,612) | 0,055 | 0,586 (0,538–0,636) | 0,035 | 1,16 / 1,25 |
| LR-basit | 0,633 (0,593–0,671) | 0,082 | 0,639 (0,590–0,689) | 0,060 | 1,11 / 1,25 |
| LR-tam | 0,736 (0,705–0,767) | 0,145 | 0,652 (0,606–0,696) | 0,064 | 1,12 / 1,02 |
| **LightGBM** | **0,743 (0,711–0,773)** | 0,138 | **0,699 (0,654–0,739)** | **0,079** | 1,09 / 1,12 |
| GRU-D | 0,720 (0,687–0,754) | 0,125 | 0,644 (0,595–0,691) | 0,060 | 0,96 / 0,75 |
| *Prevalans* | | *0,045* | | *0,027* | |

**Model karşılaştırması (H1):**
- LightGBM'in LR-basit'e üstünlüğü her iki hastanede de anlamlıdır: A'da ΔAUROC +0,109 (0,075–0,145), B'de +0,060 (0,007–0,114). Klinik skorlar (SIRS, mqSOFA) LR-basit'ten de anlamlı biçimde kötüdür.
- A'da LR-tam ve GRU-D LightGBM'e yakındır. B'de LR-basit'ten anlamlı biçimde ayrışmazlar.
- **H1 kısmen desteklenmiştir:** Gradyan artırmalı ağaçlar basit modellerden iyidir. Zamansal model (GRU-D) ise ağaç modelini geçmemiştir.

**Kalibrasyon:** İç doğrulamada eğitilen modellerin kalibrasyonu iyidir: eğim 0,75–1,25, kesişim yaklaşık 0.

**Alarm düzeyi:** %90 özgüllükte LightGBM sepsislerin A'da %32'sini, B'de %27'sini yakalar. PPV 0,14 ve 0,07'dir; yani her doğru alarm için A'da yaklaşık 6, B'de yaklaşık 13 yanlış alarm üretilir.

![Şekil 2](../results/figures/fig2_roc_pr_lgbm.png)

### 4.3 Dış doğrulama (AS2, H4)
Dış modelle iç model aynı hedef test hastalarında karşılaştırılmıştır (Tablo 3, Şekil 4). **Ana bölmede taşınabilirlik asimetrik görünür:** A→B'de anlamlı kayıp yoktur, B→A'da kayıp büyüktür. Ancak bu asimetri büyük ölçüde ana bölmeye özgüdür; 10 farklı bölmede iki yönde de benzer büyüklükte kayıp görülür (Bölüm 4.11).

**Tablo 3.** Aynı test hastalarında dış model − iç model (eşleştirilmiş bootstrap).

| Model | B→A ΔAUROC (%95 GA) | B→A kal. eğimi / kesişimi | A→B ΔAUROC (%95 GA) | A→B kal. eğimi / kesişimi |
|---|---|---|---|---|
| SIRS* | 0,000 | 0,58 / +0,45 | 0,000 | 0,93 / −0,48 |
| LR-basit | −0,053 (−0,081, −0,029) | 0,78 / +0,45 | +0,003 (−0,027, +0,033) | 1,23 / −0,41 |
| LR-tam | **−0,206 (−0,250, −0,164)** | 0,18 / +0,49 | −0,012 (−0,067, +0,048) | 0,79 / −0,22 |
| LightGBM | **−0,124 (−0,161, −0,089)** | 0,73 / +0,46 | −0,014 (−0,053, +0,025) | 1,11 / −0,17 |
| GRU-D | **−0,138 (−0,181, −0,097)** | 0,42 / +0,42 | −0,008 (−0,059, +0,040) | 0,77 / −0,15 |

*Skorların sıralaması eğitimden bağımsızdır; yalnızca kalibrasyonları değişir. Bu satır aynı zamanda bir doğruluk kontrolüdür.*

**Kalibrasyon kayması:** Her iki yönde de kesişim kayması iki hastane arasındaki prevalans farkıyla tutarlıdır. B→A riski olduğundan düşük tahmin eder (+0,46), A→B olduğundan yüksek tahmin eder (−0,17 ile −0,53) (Şekil 3). B→A'da eğim de bozulur. Bu bozulma LR-tam'da (0,18) ve GRU-D'de (0,42) en ağır düzeydedir; tahminler aşırı uç değerler alır.

**Karmaşık modellerin üstünlüğü (H4):** Dış doğrulamada karmaşık modellerin üstünlüğü azalır.
- Ana bölmede B→A'da LightGBM ile LR-basit arasındaki fark +0,038'dir (−0,003, +0,076) ve anlamlı değildir. GRU-D, LR-basit ile aynı düzeydedir. LR-tam ise LR-basit'ten anlamlı biçimde kötüdür (−0,051). A→B'de LightGBM'in avantajı sınırdadır: +0,044 (−0,001, +0,086).
- 10 bölmede LightGBM'in LR-basit'e üstünlüğü içeride +0,09'dan dışarıda +0,04–0,05'e iner, ama her bölmede pozitif kalır. LR-tam ve GRU-D ise dışarıda LR-basit'in düzeyine ya da altına düşer (Bölüm 4.11).
- **H4 desteklenmiştir:** Üstünlük dışarıda yaklaşık yarıya iner. LightGBM'de kaybolmaz; LR-tam ve GRU-D'de kaybolur.

**Eşik aktarımı:** A'da %90 özgüllükle seçilen LightGBM eşiği B'de %98 özgüllüğe denk gelir. Duyarlılık 0,09'a düşer (hedefte yerel seçilen eşikle 0,27), 100 hastada yalnızca 2 alarm üretilir. Ters yönde ise eşik A'da %87 özgüllüğe denk gelir ve 100 hastada 13,3 alarm üretir. Kaynakta seçilen eşik, hedefte bambaşka bir alarm yükü oluşturur.

**Birleşik eğitim (E3):** A+B ile eğitilen LightGBM, A'da iç modele yakındır (0,729), B'de ise iç modelden iyidir (0,731 > 0,699). Daha küçük ve düşük prevalanslı B, A verisinden yararlanmaktadır.

![Şekil 3](../results/figures/fig3_kalibrasyon.png)
![Şekil 4](../results/figures/fig4_tasinabilirlik.png)

### 4.4 Hedef veriyle güncelleme (E4, H2)
Şekil 5'te LightGBM için güncelleme sonuçları, beş tekrarın ortalaması olarak gösterilmiştir.

**B→A yönü:**
- **Kesişim güncellemesi:** Hedef verisinin yalnızca %2'si (~14 pozitif) kalibrasyon kesişimini +0,46'dan −0,04'e indirir. Eğim (0,73) aynı kalır.
- **Lojistik yeniden kalibrasyon:** ≥%10 veriyle eğimi 0,91–0,98'e getirir. AUROC değişmez (0,618), çünkü dönüşüm monotondur.
- **Yeniden eğitim:** Ayırt edicilik ancak hedef veriyle yeniden eğitimle iyileşir. Yalnız hedef verisiyle eğitimde AUROC %2'de 0,624, %10'da 0,671, %25'te 0,700'dür. Kaynak + hedef verisiyle eğitimde %10'da 0,680, %25'te 0,699'dur. Hedefin tamamıyla iki yöntem de 0,73'e ulaşır.

**A→B yönü:**
- Dış model zaten iyidir (0,685).
- **Kesişim güncellemesi:** %2 veriyle kesişimi −0,17'den ~0'a getirir.
- **Kaynak + hedef eğitimi:** Her oranda en iyisidir; %10'da 0,704, tüm veriyle 0,732.
- **Yalnız hedef verisiyle eğitim:** Dış modelin düzeyine ancak %50 veriyle ulaşır.

**Küçük örneklemde lojistik yeniden kalibrasyon kararsızdır.** A→B'de %5'lik örneklemde (~19 pozitif) bir tekrarda eğim negatif çıkmış ve risk sıralamasını tersine çevirmiştir. Ortalama AUROC 0,611 ± 0,165'tir.

**H2 desteklenmiştir:** Kalibrasyon küçük bir yerel örneklemle düzeltilebilir. Ayırt edicilik kaybı için yeniden eğitim gerekir. Hangi verinin ekleneceği yöne bağlıdır.

![Şekil 5](../results/figures/fig5_guncelleme.png)

### 4.5 Eksiklik örüntüsü ve kaymanın kaynağı (AS3, H3, E5)
**Tablo 4.** Özellik ablation'ları: ana LightGBM'e göre eşleştirilmiş ΔAUROC (%95 GA).

| Ablation | A→A (iç) | B→B (iç) | A→B (dış) | B→A (dış) |
|---|---|---|---|---|
| Eksiklik özellikleri yok | −0,012 (−0,025, 0,000) | +0,008 (−0,007, +0,023) | +0,012 (−0,009, +0,033) | **+0,023 (+0,008, +0,037)**† |
| Yalnız eksiklik özellikleri | −0,042 → **0,701** | −0,093 → 0,605 | −0,112 → 0,573 | −0,097 → **0,521** |
| Yalnız vital bulgular | −0,024 (−0,040, −0,009) | +0,002 | −0,031 (−0,062, −0,001) | +0,007 |
| + Ünite değişkenleri | +0,003 | +0,003 | +0,008 | +0,004 |
| GRU-D: eksiklik bilgisi yok | **−0,038 (−0,066, −0,013)** | −0,022 | +0,002 | −0,010 |

**Ölçüm örüntüsü hastane içinde güçlü, hastaneler arasında zayıf bir sinyaldir:**
- Hiçbir ölçüm değeri kullanmadan, yalnızca hangi değişkenin ne sıklıkla ve ne zaman ölçüldüğü bilgisiyle A'da AUROC 0,701'e ulaşılır. Bu sinyal B'den A'ya taşındığında 0,521'e, yani rastgeleye iner.
- Eksiklik özellikleri çıkarıldığında A'daki iç başarı sınırda düşer, B→A dış başarısı ise anlamlı biçimde artar. †Bu artış ana bölmeye özgüdür: 10 bölmede LightGBM'in dış başarısı eksiklik bilgisi çıkarılınca değişmez (−0,006; Bölüm 4.11).
- GRU-D'de eksiklik bilgisi iç doğrulamada 0,038 kazandırır, dış doğrulamada hiçbir şey kazandırmaz.
- **H3 desteklenmiştir:** Eksiklik bilgisinin iç kazancı dışarıda kaybolur. 10 bölmede bu, LightGBM'de dış etkinin yaklaşık sıfır olması, LR-tam'da ise dış başarının her bölmede düşmesi biçiminde görülür (Bölüm 4.11).

**Mekanizma — aynı testin iki hastanede farklı anlamı:** Ölçülen hastalarda göreli sepsis riski:

| Test | A'da göreli risk (ölçülme oranı) | B'de göreli risk (ölçülme oranı) |
|---|---|---|
| BaseExcess | 1,17 (%47) | 2,89 (%1) |
| Klorür | 1,04 (%52) | 2,16 (%5) |
| PTT | 1,00 (%40) | 2,02 (%13) |
| pH | 1,18 (%48) | 1,95 (%19) |

A'da rutin olan bu testler B'de seçici olarak, yani ağır hastalarda istenmektedir. B'de eğitilen bir model "kan gazı istendi → yüksek risk" kuralını öğrenebilir. Bu kural, hastaların yarısında kan gazı alınan A'da sıralamayı bozar. Bu örnek B→A yönüne aittir. Tekrarlı bölmede kaybın iki yönde de görülmesi (Bölüm 4.11), A modelinin de A'ya özgü ölçüm örüntülerine dayandığını düşündürür: A modelinin en önemli özellikleri arasında FiO2'nin son değeri ve son ölçümden geçen süre ile laktat yer alır (SHAP, aşağıda). Bu, klinik süreçlerin EHR verisine yansıttığı yanlılıkların [23] ve veri kaymasının [5] somut bir örneğidir. Bu mekanizmanın açığın ne kadarını açıkladığı Bölüm 4.6'daki kontrol deneyleriyle sınanmıştır.

**Hastane sınıflandırıcısı:** Hastane, tüm özelliklerle AUROC 0,999 ile ayırt edilebilir. Ayrıştırma her özellik kümesinde yüksektir:
- Yalnız eksiklik özellikleri: 0,996
- Yalnız temel vital değerleri (demografik ve eksiklik olmadan): 0,960
- Yalnız yaş ve cinsiyet: 0,981. Bu sonuç büyük ölçüde kodlama yapaylığından gelir: A'da yaş ondalıklı, B'de tam sayıdır.

Dolayısıyla iki hastane neredeyse her açıdan ayrıştırılabilir. Sınıflandırıcı tek başına taşınabilirlik kaybını açıklamaz; asıl belirleyici, ölçüm–sonuç ilişkisinin tersine dönmesidir.

**SHAP:** A ve B modellerinin önem sıralamaları arasında orta düzeyde uyum vardır (Spearman ρ = 0,66; ilk 20 özellikten 7'si ortak). A modeli ölçüm pratiğine bağlı özelliklere yaslanır:
- FiO2'nin son değeri (2. sıra)
- Laktatın son değeri (5. sıra)
- FiO2'nin son ölçümden geçen süresi (9. sıra)

B modelinde bu özellikler 47., 68. ve 96. sıradadır. B modeli kalp hızı ve yatıştan YBÜ'ye geçen süre gibi herkeste ölçülen değişkenlere dayanır (Şekil 8).

![Şekil 6](../results/figures/fig6_ablation.png)
![Şekil 8](../results/figures/fig8_shap.png)

### 4.6 Kontrol deneyleri: ana bölmedeki B→A düşüşü
Bu iki deney, ana bölmedeki büyük B→A düşüşünü açıklamak için tasarlanmıştır. Tekrarlı bölme (Bölüm 4.11) bu düşüşün büyük kısmının bölmeye özgü olduğunu göstermiştir; yine de iki deney kaybın kaynakları hakkında bilgi verir.

**K1 – Örneklem büyüklüğü B→A düşüşünü açıklamıyor.** A, B'nin büyüklüğüne indirildiğinde (386 pozitif, 5 tekrar) LightGBM'in başarısı neredeyse değişmez:

| Test | Küçültülmüş A modeli | Tam A modeli | B modeli |
|---|---|---|---|
| A | 0,739 (0,708–0,770) | 0,743 | 0,618 (fark −0,120; −0,155, −0,086) |
| B | 0,691 (0,646–0,734) | 0,685 | 0,699 (fark +0,007; −0,032, +0,045) |

Aynı veri miktarıyla A modeli A'da 0,739'u korur, B'ye de B'nin kendi modeli kadar iyi taşınır. B modelinin A'daki başarısızlığı, daha az veriyle eğitilmesinden kaynaklanmamaktadır.

**K2 – Ölçüm bilgisi açığın bir kısmını açıklıyor, tamamını değil.** Altı temel vitali ölçülmüş hastalarda (%85) karşılaştırma:

| Hedef | Ana model iç → dış (açık) | Saf fizyoloji iç → dış (açık) | Açık farkı |
|---|---|---|---|
| A (B→A) | 0,720 → 0,630 (0,089; 0,053–0,128) | 0,676 → 0,620 (0,056; 0,026–0,087) | 0,033 (−0,002, 0,071); p = 0,08 |
| B (A→B) | 0,682 → 0,692 (−0,010; −0,054–0,034) | 0,637 → 0,623 (0,014; −0,030–0,058) | −0,024 (−0,064, 0,021) |

İki sonuç öne çıkıyor:
- **Ölçüm bilgisi açığın yaklaşık üçte birini açıklıyor.** Ölçüm ve eksiklik bilgisi tamamen çıkarıldığında B→A açığı 0,089'dan 0,056'ya iner (%37). Bu küçülme sınırda anlamlıdır. Saf fizyolojik değerlerle de anlamlı bir açık kalır.
- **Açık, A'nın iç başarısı düştüğü için küçülüyor.** B modelinin A'daki başarısı değişmez (0,630 → 0,620). Yani A'nın kendi içindeki başarısının bir kısmı A'ya özgü ölçüm bilgisinden gelir ve B'de eğitilen bir model bu bilgiyi öğrenemez.

Ayrıca açık, tam gözlenmiş hastalarda tüm hastalara göre daha küçüktür (0,089'a karşı 0,124). Temel vitallerin bir kısmı ilk 6 saatte hiç ölçülmemiş hastalar, açığa orantısız katkı yapmaktadır. A'daki geç başlayan kayıtlar bu hastaların bir bölümünü oluşturur.

### 4.7 Duyarlılık analizleri
**Tablo 5.** Kohort varyantlarında LightGBM AUROC'u.

| Varyant | Pozitif (A / B) | A→A | B→B | A→B | B→A |
|---|---|---|---|---|---|
| Ana (6 s pencere, 48 s ufuk) | 901 / 518 | 0,743 | 0,699 | 0,685 | 0,618 |
| Pencere 3 s | 819 / 483 | 0,685 | 0,680 | 0,643 | 0,612 |
| Pencere 12 s | 794 / 450 | 0,776 | 0,733 | 0,691 | 0,677 |
| Ufuk 24 s | 616 / 304 | 0,728 | 0,675 | 0,694 | 0,627 |
| Ufuk tüm yatış | 1549 / 913 | 0,762 | 0,759 | 0,687 | 0,676 |
| 6 s boşluk (6–12. saat başlangıçları dışlandı) | 721 / 415 | 0,751 | 0,695 | 0,657 | 0,651 |
| Ufuk sonrası sepsisler dışlandı | 901 / 518 | 0,753 | 0,719 | 0,692 | 0,634 |

- **Gözlem penceresi:** Pencere uzadıkça başarı artar: 3 saatte 0,685, 12 saatte 0,776. Bu, erkenlik ile doğruluk arasındaki ödünleşimdir [12].
- **Boşluk analizi:** Başarı ana analizle aynı düzeydedir. Model yalnızca zaten başlamakta olan sepsisi yakalamamaktadır.
- **Geç pozitifler:** Ana analizde ufuk sonrası sepsislerin negatif sayılması başarıyı biraz düşürür. Bu hastalar dışlandığında B→B 0,719'a çıkar.
- **Ana bölmedeki asimetri tüm kohort varyantlarında sürer:** İç modele göre dış kayıp B→A'da (A→A − B→A: 0,07–0,13) her varyantta A→B'den (B→B − A→B: −0,02 ile 0,07) büyüktür. Fark en çok tüm yatış ufkunda daralır (0,086'ya karşı 0,072). Varyantların hepsi aynı bölmeyi kullandığı için bu tutarlılık bölmenin etkisini dışlamaz (Bölüm 4.11).

### 4.8 Alt gruplar (AS4)
- **İç doğrulama:** Yaş, cinsiyet, ünite ve hastaneden YBÜ'ye geçiş süresi gruplarında AUROC'lar güven aralıkları içinde örtüşmektedir (Şekil 7). Bazı gruplarda pozitif sayısı 12–17'dir ve güç sınırlıdır.
- **Dış doğrulama:** B→A'daki düşüş tüm alt gruplarda görülür (0,59–0,70). Bu düşüş belirli bir alt gruptan değil, genel bir kaymadan kaynaklanmaktadır. En zayıf kalibrasyon 65–79 yaş grubundadır (eğim 0,54).

![Şekil 7](../results/figures/fig7_altgruplar.png)

### 4.9 Hata analizi
**Yanlış negatifler (A→A, %90 özgüllük eşiği):** İlk 6 saatte fizyolojik olarak gerçek negatiflerden ayırt edilemez. Ortalama SIRS 1,44'e karşı 1,35; laktat ölçülme oranı %21'e karşı %17; HR maksimum medyanı 92'ye karşı 88. B'de de görünüm aynıdır.

**Yanlış pozitifler:** Gerçek pozitiflere benzer. Ortalama SIRS 2,16; laktat ölçülme oranı %46; HR maksimum medyanı 101. Bunlar ilk saatlerde ağır görünen ama 54. saate kadar Sepsis-3 kriterlerini karşılamayan hastalardır.

**Başlangıç zamanına göre duyarlılık:** A→A'da en yüksek değer 12–18. saatte başlayan sepsislerdedir (0,41). En düşük değer 30–54. saatte başlayanlardadır (0,24). Ancak grup başına 18–59 pozitif olduğundan bu eğilim kesin değildir (Şekil 9).

![Şekil 9](../results/figures/fig9_baslangic_zamani.png)

### 4.10 Klinik fayda: karar eğrisi analizi (D1)
**Tablo 6.** Net fayda × 100: 100 hastada, yanlış alarmların eşiğe göre ağırlıklandırılmış bedeli düşüldükten sonra kalan doğru tespit sayısı. "Hiç kimseye müdahale" = 0.

| Test | Eşik | LightGBM iç | LR-basit iç | SIRS iç | LightGBM dış | Dış + kesişim (%10) | Herkese müdahale |
|---|---|---|---|---|---|---|---|
| A | %2 | **2,85** (2,27–3,48) | 2,54 | 2,54 | 2,31 | 2,47 | 2,54 |
| A | %5 | **1,43** (0,98–1,96) | 0,76 | 0,30 | 0,30 | 0,67 | −0,54 |
| A | %10 | **0,48** (0,17–0,86) | 0,04 | −0,03 | 0,05 | −0,10 | −6,12 |
| B | %2 | 1,07 (0,66–1,50) | 0,84 | 0,64 | 1,08 | 1,05 | 0,69 |
| B | %5 | 0,24 (0,03–0,48) | 0,16 | 0,05 | 0,22 | 0,29 | −2,45 |
| B | %10 | 0,10 (−0,01–0,24) | 0,03 | 0,00 | 0,05 | 0,01 | −8,14 |

*Dış: A için B→A, B için A→B. Tüm GA'lar: `results/ozet_tablolar.md`.*

- **A'da iç LightGBM klinik olarak yararlıdır.** %2–10 eşik aralığında hem varsayılan stratejilerden hem LR-basit'ten iyidir. %5 eşikte net fayda 1,43'tür (0,98–1,96). Bu, 100 hastada hiç yanlış alarm vermeden 1,4 sepsis hastasını yakalamaya eşdeğerdir ve LR-basit'in yaklaşık iki katıdır (fark +0,67; 0,36–1,01).
- **B'de fayda küçüktür.** Prevalans %2,7 olduğundan %5'in üstünde risk alan hasta azdır. %5 eşikte net fayda 0,24'tür (0,03–0,48) ve LR-basit'ten farkı anlamlı değildir (+0,09; −0,11, +0,28). %10 eşikte varsayılan stratejilerden farkı da anlamlı değildir.
- **Taşınabilirlik kaybı net faydaya da yansır.** B→A'da %5 eşikte net fayda 1,43'ten 0,30'a düşer. Hedefin %10'uyla kesişim güncellemesi bunu 0,67'ye çıkarır (+0,37; 0,06–0,77). Kaybın yaklaşık üçte biri kalibrasyondan, kalanı ayırt edicilikten gelmektedir. %10 eşikte güncelleme yarar sağlamaz (−0,14; −0,27, −0,00): yükselen olasılıklar, modelin zaten zayıf olduğu yüksek risk bölgesine daha çok hasta taşır.
- **A→B'de dış model iç modelle aynı faydayı sağlar** (%2 eşikte 1,08'e karşı 1,07). Bu, ana bölmedeki AUROC sonucuyla tutarlıdır. Tekrarlı bölmede A→B'de de ortalama 0,055 AUROC kaybı görüldüğü için bu eşitlik genellenemez.
- **Yorum:** Yararlı eşik aralığı düşüktür (%2–10). Bu nedenle model tek başına tedavi kararı için değil, yakın izlem ya da ek tetkik gibi düşük maliyetli müdahaleleri yönlendirmek için anlam taşır.

![Şekil 10](../results/figures/fig10_karar_egrisi.png)

### 4.11 Sonuçların bölmeye duyarlılığı: tekrarlı bölme (D2)
Ana sonuçların tek bir rastgele bölmeye bağlı olup olmadığını sınamak için hasta düzeyindeki geliştirme/test ayrımı 10 farklı tohumla yeniden yapılmıştır. Tabakalama ve %25 test oranı aynıdır. Her bölmede LR ve LightGBM ayarları yeniden aranmış (LightGBM için Optuna, 40 deneme), GRU-D ayarları ana bölmeden sabit tutulmuştur.

**Tablo 7.** 10 bölmede test AUROC'u (ortalama ± standart sapma). Son satır karşılaştırma için ana bölmedir.

| Model | A→A (iç) | B→B (iç) | A→B (dış) | B→A (dış) |
|---|---|---|---|---|
| SIRS | 0,593 ± 0,017 | 0,615 ± 0,018 | 0,615 ± 0,018 | 0,593 ± 0,017 |
| mqSOFA | 0,574 ± 0,016 | 0,570 ± 0,021 | 0,570 ± 0,021 | 0,574 ± 0,016 |
| LR-basit | 0,631 ± 0,015 | 0,627 ± 0,018 | 0,611 ± 0,017 | 0,614 ± 0,018 |
| LR-tam | 0,719 ± 0,012 | 0,686 ± 0,017 | 0,586 ± 0,021 | 0,596 ± 0,020 |
| **LightGBM** | **0,726 ± 0,015** | **0,717 ± 0,017** | **0,663 ± 0,017** | **0,655 ± 0,021** |
| GRU-D | 0,708 ± 0,015 | 0,670 ± 0,017 | 0,594 ± 0,016 | 0,609 ± 0,026 |
| *LightGBM, ana bölme* | *0,743* | *0,699* | *0,685* | *0,618* |

**Tablo 8.** Taşınabilirlik kaybı: aynı test hastalarında iç AUROC − dış AUROC, 10 bölme. Parantez içinde kaybın görüldüğü bölme sayısı.

| Model | A→B kaybı (hedef B) | B→A kaybı (hedef A) | B→A kaybı − A→B kaybı |
|---|---|---|---|
| LR-basit | 0,017 ± 0,010 (9/10) | 0,017 ± 0,007 (10/10) | 0,001 ± 0,013 |
| LightGBM | 0,055 ± 0,015 (10/10) | 0,070 ± 0,012 (10/10) | 0,016 ± 0,022 |
| GRU-D | 0,076 ± 0,017 (10/10) | 0,098 ± 0,023 (10/10) | 0,022 ± 0,032 |
| LR-tam | 0,099 ± 0,020 (10/10) | 0,123 ± 0,016 (10/10) | 0,024 ± 0,021 |
| *LightGBM, ana bölme* | *0,014* | *0,124* | *0,110* |

- **İç başarı ve model sıralaması sağlamdır.** LightGBM her bölmede LR-basit'ten iyidir: içeride +0,09, dışarıda +0,04–0,05, 10 bölmenin hepsinde. Ana bölmedeki B→B değeri (0,699) bölme ortalamasının (0,717) altındadır.
- **Taşınabilirlik kaybı iki yönlüdür ve her bölmede vardır.** LightGBM 10 bölmenin hepsinde iki yönde de kaybeder: A→B'de 0,055 ± 0,015, B→A'da 0,070 ± 0,012.
- **Ana bölmedeki asimetri büyük ölçüde bölmeye özgüdür.** Ana bölmede B→A kaybı A→B kaybından 0,110 büyüktü; 10 bölmede bu fark 0,016 ± 0,022'dir. Ana bölme iki yönde de uçtadır: A→B kaybı 10 bölmenin hepsinden küçük, B→A kaybı hepsinden büyüktür (Şekil 11, sağ). B→A kaybı 10 bölmenin 9'unda biraz daha büyüktür; zayıf bir yön eğilimi olabilir, ama büyüklüğü ana bölmenin düşündürdüğünün yaklaşık yedide biridir.
- **Kaybın büyüklüğü modele bağlıdır.** İki yönün ortalaması LR-basit'te ~0,017, LightGBM'de ~0,06, GRU-D'de ~0,09, LR-tam'da ~0,11'dir. Hastaneye özgü ölçüm ve eksiklik bilgisini en çok kullanan modeller (LR-tam ve GRU-D) en çok kaybeder ve dışarıda LR-basit'in düzeyine ya da altına iner. Bu, Bölüm 4.5'teki mekanizmayla tutarlıdır ve ana bölmedeki yön asimetrisinden daha sağlam bir bulgudur.

**Eksiklik ablation'ları 10 bölmede.** Mekanizma iddiasının tek (uç) bölmeye dayanmaması için eksiklik ablation'ları da aynı 10 bölmede, her bölmenin kendi ayarlarıyla tekrarlanmıştır.

**Tablo 9.** Eksiklik bilgisinin etkisi, 10 bölme (AUROC ortalaması). Parantez içinde aynı bölmedeki ana modele göre fark.

| Model / varyant | A→A (iç) | B→B (iç) | A→B (dış) | B→A (dış) | Kayıp (iki yön ort.) |
|---|---|---|---|---|---|
| LightGBM, ana | 0,726 | 0,717 | 0,663 | 0,655 | 0,063 |
| LightGBM, eksiklik yok | 0,708 (−0,018) | 0,712 (−0,005) | 0,661 (−0,002) | 0,649 (−0,006) | 0,055 (−0,008) |
| LightGBM, yalnız eksiklik | 0,688 (−0,037) | 0,643 (−0,075) | 0,581 (−0,082) | 0,542 (−0,113) | 0,104 (+0,042) |
| LR-tam, ana | 0,719 | 0,686 | 0,586 | 0,596 | 0,111 |
| LR-tam, eksiklik yok | 0,649 (−0,070) | 0,644 (−0,041) | 0,608 (+0,022) | 0,619 (+0,023) | 0,033 (−0,078) |

- **Eksiklik bilgisi iç başarıyı artırır, ama taşınmaz.** Eksiklik bilgisi çıkarıldığında iç başarı her iki modelde düşer: LightGBM'de A'da 10 bölmenin hepsinde, LR-tam'da iki hastanede de 10 bölmenin hepsinde. Dış başarı ise LightGBM'de değişmez (−0,002 ve −0,006), LR-tam'da 10 bölmenin hepsinde artar (+0,022 ve +0,023). Yani iç doğrulamadaki kazancın bu kısmı hastaneye özgüdür ve iç doğrulama, taşınabilir başarıyı olduğundan iyi gösterir.
- **LR-tam'ın büyük kaybının çoğu eksiklik göstergelerinden gelir.** Göstergeler çıkarıldığında kayıp 0,111'den 0,033'e iner (10 bölmenin hepsinde). LightGBM'de ise eksiklik bilgisi kaybın yalnızca küçük bir kısmını açıklar (0,063 → 0,055; 10 bölmenin 8'inde azalma).
- **Ölçüm örüntüsü tek başına zayıf ve yöne bağlı biçimde taşınır.** Yalnızca eksiklik örüntüsüyle kurulan model içeride orta düzeydedir (A 0,688), dışarıda daha çok kaybeder (iki yön ort. 0,104). B'nin ölçüm örüntüsü A'ya 10 bölmenin hepsinde rastgeleye yakın taşınır (0,542 ± 0,011); ters yönde kayıp daha küçüktür (0,062). Bu, kan gazının B'de seçici, A'da rutin istenmesiyle (Bölüm 4.5) tutarlıdır. Tam modelde ise diğer özellikler bu yön farkını büyük ölçüde dengeler.
- **Ana bölmedeki bir sonuç genellenmez.** Ana bölmede LightGBM'den eksiklik bilgisi çıkarılınca B→A dış başarısı +0,023 artmıştı; 10 bölmede bu artış görülmez.
- **Kalibrasyon kayması da tutarlıdır.** Dış doğrulamada LightGBM'in kalibrasyon kesişimi ortalama A→B'de −0,27, B→A'da +0,36'dır; bu, prevalans farkıyla tutarlıdır. Eğim LightGBM'de 0,88–0,98, LR-tam ve GRU-D'de 0,47–0,58'dir.

![Şekil 11](../results/figures/fig11_tekrarli_bolme.png)

### 4.12 Başka bir hastanede kullanım: taşınabilirlik reçetesi (D3)
**Tablo 10.** Kaynak LightGBM'in hedefte adım adım kullanımı. Alarm yükü, kaynakta %90 özgüllük eşiğinin ürettiği yüke (100 hastada ~11) sabitlenmiştir. Parantez içinde %95 GA.

| Yön | Model | Adım | Alarm / 100 hasta | Duyarlılık | PPV | Kal. kesişimi |
|---|---|---|---|---|---|---|
| A→B | B'nin iç modeli | Referans | 10,1 | 0,27 (0,20–0,35) | 0,072 | +0,08 |
| A→B | Ana LightGBM | 1. Olduğu gibi | 2,0 | 0,09 (0,04–0,14) | 0,120 | −0,17 |
| A→B | Ana LightGBM | 2. Yerel eşik (etiketsiz) | 10,0 | **0,27** (0,20–0,35) | 0,073 | −0,17 |
| A→B | Ana LightGBM | 3. + kesişim (%2) | 10,0 | 0,27 | 0,073 | −0,03 |
| A→B | Eksiklik yok | 2. Yerel eşik (etiketsiz) | 9,8 | 0,27 (0,20–0,35) | 0,074 | −0,24 |
| B→A | A'nın iç modeli | Referans | 10,2 | 0,32 (0,25–0,38) | 0,140 | +0,01 |
| B→A | Ana LightGBM | 1. Olduğu gibi | 13,3 | 0,23 (0,18–0,29) | 0,078 | +0,46 |
| B→A | Ana LightGBM | 2. Yerel eşik (etiketsiz) | 9,9 | 0,18 (0,13–0,23) | 0,080 | +0,46 |
| B→A | Ana LightGBM | 3. + kesişim (%2) | 9,9 | 0,18 | 0,080 | −0,04 |
| B→A | Eksiklik yok | 1. Olduğu gibi | 17,2 | 0,34 (0,28–0,41) | 0,090 | +0,37 |
| B→A | Eksiklik yok | 2. Yerel eşik (etiketsiz) | 10,2 | **0,20** (0,15–0,25) | 0,088 | +0,37 |
| B→A | Eksiklik yok | 3. + kesişim (%2) | 10,2 | 0,20 | 0,088 | −0,04 |

**AUROC (test / hedefin eğitimde kullanılmamış geliştirme hastaları):** A→B ana 0,685 / 0,672, eksiklik yok 0,697 / 0,662; B→A ana 0,618 / 0,626, eksiklik yok 0,642 / 0,645.

- **Yerel eşik, etiket gerektirmeden alarm yükünü düzeltir.** Hedefin etiketsiz skorlarından seçilen eşik iki yönde de alarm yükünü hedeflenen düzeye getirir: 100 hastada 2,0 → 10,0 ve 13,3 → 9,9. Eşik hedefin geliştirme hastalarında yükü tam tutturur (11,0 ve 10,5). Testteki yaklaşık 1 puanlık fark, iki hasta grubu arasındaki örneklem farkıdır.
- **Ana bölmede A→B'de yerel eşik tek başına yeterlidir.** Aynı alarm yükünde A modeli, B'nin kendi modeli kadar sepsis yakalar (0,27'ye karşı 0,27). Duyarlılık, kaynakta seçilen eşikle elde edilen 0,09'dan hedefin kendi modelinin düzeyine çıkar.
- **Ana bölmede B→A'da eşik ayarı yetmez.** Aynı alarm yükünde B modeli sepsislerin %18'ini, A'nın kendi modeli %32'sini yakalar. Kayıp ayırt edicilikten gelir ve ancak yeniden eğitimle kapanır (Bölüm 4.4). Kaynak eşiğiyle görülen daha yüksek duyarlılık (0,23) yalnızca fazladan üretilen alarmlardan gelir.
- **Bu yön farkı genellenemez.** Tekrarlı bölmede iki yönde de benzer ayırt edicilik kaybı görüldüğü için (Bölüm 4.11), "A→B'de yerel eşik yeterli, B→A'da yetmez" ayrımı ana bölmeye özgüdür. Genel ders şudur: yerel eşik alarm yükünü düzeltir, ama ayırt edicilik kaybını gidermez.
- **Ana bölmede eksiklik özelliklerini çıkarmanın kazancı B→A'da tutarlı, A→B'de belirsizdir.** B→A'da AUROC hem testte (0,618 → 0,642) hem bağımsız geliştirme hastalarında (0,626 → 0,645) artar; aynı alarm yükünde duyarlılık 0,18'den 0,20'ye çıkar. A→B'de ise testte artış (0,685 → 0,697), geliştirme hastalarında azalış (0,672 → 0,662) görülür. Tekrarlı bölmede LightGBM için bu B→A kazancı görülmez (Tablo 9); LR-tam'da ise eksiklik göstergelerini çıkarmak dış başarıyı her bölmede artırır.
- **%2 etiketli veri kalibrasyonu düzeltir.** Kesişim B→A'da +0,46'dan −0,04'e, A→B'de −0,17'den −0,03'e iner. Dönüşüm monoton olduğundan alarm kararları değişmez; bu adım yalnızca olasılıkların doğru okunmasını sağlar.

**Önerilen reçete.** Model başka bir hastanede kullanılmadan önce şu adımlar izlenmelidir:
1. Model hedefte bir süre "sessiz modda" çalıştırılır ve skorlar toplanır. Bu adım için sonuç etiketi gerekmez. Eşik, kabul edilebilir alarm yüküne göre bu skorlardan seçilir.
2. Sonucu bilinen küçük bir örneklemle (~%2, 10–15 pozitif) kesişim güncellenir. Örneklem ≥%10'a ulaştığında eğim de güncellenir.
3. İki hastanenin ölçüm oranları karşılaştırılır. Hastaneye özgü test isteme davranışını kodlayan eksiklik özellikleri, ya modelden çıkarılır ya da ayrı raporlanır.
4. Ayırt edicilik kaybı kabul edilemezse model hedef veriyle yeniden eğitilir (Bölüm 4.4).

## 5. Tartışma
**Ana mesajlar:**
1. **İlk 6 saat orta düzeyde bilgi taşır.** AUROC 0,70–0,74 aralığındadır. Bu değer, saatlik kayan tahmin yapan ve başlangıçtan birkaç saat önceyi hedefleyen çalışmalardan düşüktür (ör. Moor vd. iç doğrulamada 0,846 [3]). Ancak bizim görevimiz daha zordur: tek bir erken anda, 48 saate kadar ileriyi tahmin ediyoruz. Sonuç, klinik skorlardan (0,58) belirgin biçimde iyidir. Bu da erken bir "risk sınıflandırması" için sinyal olduğunu gösterir.
2. **Taşınabilirlik kaybı iki yönlüdür; tek bölme yanıltabilir.** Ana bölmede kayıp yalnızca B→A yönünde görünüyordu: A→B'ye bakan bir çalışma modelin "taşındığını", B→A'ya bakan ise "çöktüğünü" raporlardı. Tekrarlı bölme bu asimetrinin büyük ölçüde bölmeye özgü olduğunu gösterdi: 10 bölmede iki yönde de 0,05–0,07 kayıp vardır. Dış doğrulama sonucu yalnızca test örneklemine değil, eğitim–test bölmesine de duyarlıdır. Aynı veride tek bölmeyle asimetri bildiren challenge makaleleri [25, 26] için de benzer bir belirsizlik söz konusu olabilir. Literatürdeki dış doğrulama sonuçlarının tutarsızlığı kısmen bundan kaynaklanıyor olabilir [3, 4, 6].
3. **Kaybın bir kısmı süreç sinyallerinden kaynaklanır.** Test isteme davranışı hastane içinde güçlü bir öngörücüdür, çünkü klinisyenin şüphesini kodlar. Sepsis-3 etiketi de kültür ve antibiyotik gibi süreç olaylarına dayanır. Bu sinyalin anlamı ise hastaneden hastaneye değişir. Esnek modeller (GRU-D, LightGBM) ve çok sayıda eksiklik göstergesi taşıyan LR-tam bu sinyali en çok sömürür ve en çok kaybeder. Tekrarlı bölmede kaybın modele bağlı olması bu yorumu destekler: LR-basit ~0,02, LightGBM ~0,06, GRU-D ~0,09, LR-tam ~0,11 kaybeder. 10 bölmedeki ablation da bunu doğrular: LR-tam'dan eksiklik göstergeleri çıkarıldığında kayıp 0,111'den 0,033'e iner ve dış başarı her bölmede artar. Eksiklik bilgisi iç başarıyı şişirir; iç doğrulama bu yüzden taşınabilir başarıyı olduğundan iyi gösterir. Ancak ana bölmedeki kontrol deneyleri bunun B→A açığının yalnızca yaklaşık üçte birini açıkladığını gösteriyor; saf fizyolojik değerlerle de anlamlı bir açık kalıyor. Kalan açık için olası açıklamalar:
   - hasta popülasyonu ve vaka karışımı farkı,
   - cihaz ve kayıt farkları (ör. DBP A'da hastaların %55'inde, B'de %99'unda kayıtlı),
   - Sepsis-3 etiketinin iki hastanede farklı klinik süreçlerle üretilmesi.

   Bu veride bunlar birbirinden ayrıştırılamıyor. Örneklem büyüklüğü ise bir açıklama değildir (K1). LR-tam'ın en büyük kaybı göstermesinin olası nedeni şudur: doğrusal ağırlıklar dağılım dışı ölçüm oranlarında sınırsız biçimde dışa uzanır, ağaçların tahmini ise eğitim aralığının dışında doygunluğa ulaşır.
4. **Kalibrasyon ve eşik yerel olmalıdır.** Prevalans farkı tek başına ciddi kalibrasyon kayması yaratır. Bu kayma çok küçük bir yerel örneklemle düzeltilebilir. Ancak kaynakta seçilen "%90 özgüllük" eşiği hedefte 100 hastada 2 ile 13 arasında alarm üretmiştir. Epic Sepsis Model'deki alarm yükü sorunu [4] bu mekanizmayla uyumludur. Uygulamadan önce eşik yerel olarak yeniden seçilmelidir. Bunun için etiket gerekmez: hedefin etiketsiz skor dağılımından seçilen eşik, alarm yükünü iki yönde de tutturmuştur (Bölüm 4.12).
5. **AUROC farkı klinik faydaya dönüşür, ama küçük ölçekte.** Karar eğrisi analizi, A'da LightGBM'in %2–10 eşik aralığında varsayılan stratejilerden ve LR-basit'ten yararlı olduğunu gösterir (%5'te 100 hastada 1,4 net doğru tespit). Düşük prevalanslı B'de fayda sınırlıdır. Yararlı eşiklerin düşük olması, modelin yakın izlem gibi düşük maliyetli kararlar için uygun olduğunu düşündürür.

**Pratik öneriler:**
1. Taşınabilirlik hedefleniyorsa süreç/eksiklik özellikleri ayrı raporlanmalıdır. Doğrusal modellerde dışarıda bırakılmaları dış başarıyı artırır; ağaç modellerinde dış başarıyı değiştirmez, ama iç başarıyı şişirdikleri için iç doğrulama sonucu bu özellikler olmadan da raporlanmalıdır.
2. Alarm eşiği hedef hastanenin etiketsiz skorlarından, kabul edilebilir alarm yüküne göre seçilmelidir. Kalibrasyon için hedefte en az %10 civarında (bu çalışmada ~40–70 pozitif) yerel veriyle lojistik yeniden kalibrasyon yapılmalıdır. Daha küçük örneklemlerde yalnız kesişim güncellenmelidir.
3. Ana bölmede küçük ve düşük prevalanslı B, birleşik eğitimden yararlanmıştır (0,699 → 0,731). Bu sonuç tek bölmeye dayanır.
4. Dış doğrulama mümkünse iki yönlü yapılmalıdır.
5. Dış doğrulama tek bir eğitim–test bölmesine dayandırılmamalı, tekrarlı bölmeyle raporlanmalıdır.

**Literatürle ilişki:**
- Zargoush vd. [12] aynı veriyi kullanmış ancak iki hastaneyi birleştirmiştir. Bulgularımız, birleştirilmiş veride hastaneler arası farkların görünmez kaldığını göstermektedir.
- Challenge'da algoritmaların gizli üçüncü hastanede daha kötü performans göstermesi [2] de bu mekanizmayla uyumludur.
- COMPOSER'ın dağılım dışı hastalarda "bilmiyorum" demesi [11], bulduğumuz kaymaya karşı doğal bir savunmadır.

## 6. Sınırlılıklar
1. **Etiketin kendisi süreç olaylarına dayanır.** Sepsis-3 burada kültür ve antibiyotik ile tanımlanmıştır ve hastaneye özgü olabilir [17]. Hastaneler arasındaki etiket farkı ile özellik farkı tamamen ayrıştırılamaz.
2. **Kayıtlar kesilmiştir.** Negatif hastaların izlemi yaklaşık 60 saatle sınırlıdır; ufuk sonrası sepsisler gözlenemeyebilir. A'da kayıtların %37'si 1. saatten sonra başlar.
3. **Yalnızca iki hastane vardır.** İkisi de ABD akademik merkezidir; gizli test hastanesi (C) erişilebilir değildir. A, MIMIC'in kaynağı olan Beth Israel Deaconess olduğu için MIMIC-IV [18] bağımsız bir üçüncü hastane sayılmaz. Çok merkezli eICU-CRD [19] (yaklaşık 200 hastane) doğal bir sonraki adımdır, ancak onaylı (credentialed) erişim gerektirir.
4. **Veride eksik değişkenler vardır.** Müdahale zamanları ve Glasgow Koma Skalası yoktur; qSOFA eksik hesaplanmıştır.
5. **GRU-D'nin ayar araması LightGBM'inkinden küçüktür.** GRU-D için 20 deneme ve tek bir iç ayrım kullanılmıştır, LightGBM için 40 deneme ve 5 katlı CV. Ayar araması GRU-D'nin sonuçlarını değiştirmemiştir (sabit ayarlara göre ±0,01 AUROC).
6. **Ayrıntılı analizler tek bir bölmeye dayanır.** Ana sonuçlar 10 bölmeyle sınanmıştır (Bölüm 4.11). Eksiklik ablation'ları da 10 bölmede tekrarlanmıştır. Ancak diğer ablation'lar, kontrol deneyleri, alt gruplar, güncelleme, karar eğrisi ve reçete yalnızca ana bölmede yapılmıştır. Ana bölme taşınabilirlik açısından uç bir bölme olduğundan, bu analizlerdeki yöne özgü büyüklükler (ör. B→A) dikkatle yorumlanmalıdır. Tekrarlı bölmede GRU-D ayarları ana bölmeden sabit tutulmuştur.
7. **Alt grup analizleri düşük güçlüdür.**
8. **Hastane sınıflandırıcısı şişkindir.** Sonuçları kodlama yapaylıkları (ör. yaş çözünürlüğü) nedeniyle olduğundan yüksektir.
9. **Klinik kullanım için değildir.** Bu çalışma bir araştırma değerlendirmesidir.

## 7. Sonuç
YBÜ'nün ilk 6 saatindeki rutin ölçümler, sonraki 48 saatte sepsis gelişimi hakkında klinik skorların ötesinde bilgi taşır (AUROC ~0,70–0,74). Model başka bir hastaneye taşındığında ise iki yönde de ayırt edicilik kaybeder; LightGBM'de bu kayıp 10 bölmede ortalama 0,055 ve 0,070'tir. Tek bir bölmede görülen belirgin yön asimetrisi tekrarlı bölmede büyük ölçüde kaybolmuştur. Kaybın büyüklüğü modele bağlıdır: hastaneye özgü ölçüm ve süreç bilgisini çok kullanan modeller daha çok kaybeder. Ana bölmedeki kontrol deneylerine göre bu bilgi kaybın yaklaşık üçte birini açıklar; saf fizyolojik değerlerle de anlamlı bir açık sürer. Eksiklik bilgisi iç başarıyı artırır ama başka hastaneye taşınmaz; bu nedenle iç doğrulama, taşınabilir başarıyı olduğundan iyi gösterir. Kalibrasyon kaybı ise çoğunlukla prevalans farkından kaynaklanır ve küçük bir yerel örneklemle düzeltilebilir. Sepsis tahmin modellerinin değerlendirilmesinde şu beş uygulama önerilir:
1. İki yönlü dış doğrulama
2. Eşleştirilmiş taşınabilirlik farkı
3. Kaynakta seçilen eşiğin hedefteki alarm yükünün raporlanması
4. Süreç özelliklerinin ayrı ablation'ı
5. Tekrarlı eğitim–test bölmesi

## 8. Tekrarlanabilirlik
- **Kod ve çıktılar:** Tüm kod `src/sepsis6h/` altındadır. Tüm tablo ve şekiller tek komutla üretilir: `python -I -m sepsis6h.pipeline --stages all` (README). Ayarlar `configs/main.yaml` dosyasında, her aşamanın kaydı `results/experiment_log.csv` dosyasındadır.
- **Testler:** Birim testleri kohort kurallarını, 6. saat sonrasından sızıntı olmadığını ve ölçütleri sınar.
- **Süre:** Ayar araması dizüstü bir CPU'da ~22 dakika sürer (LR ve LightGBM ~8, GRU-D ~14). Geri kalan zincir (kontrol deneyleri dahil) ~18 dakikadır.
- **Tekrar üretim:** GRU-D ayar araması eklenmeden önceki sürüm, ayar araması dahil sıfırdan çalıştırıldığında tüm tablo ve tahminleri birebir aynı üretmiştir (`results/tekrar_uretim_kontrolu.md`). GRU-D ayar aramasının eklendiği son çalıştırmada da LR, LightGBM ve kontrol deneyi sonuçları önceki çalıştırmayla birebir aynıdır.

## Kaynaklar
1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA.* 2016;315(8):801–810.
2. Reyna MA, Josef C, Seyedi S, et al. Early Prediction of Sepsis from Clinical Data: the PhysioNet/Computing in Cardiology Challenge 2019. *Computing in Cardiology.* 2019;46. (Genişletilmiş sürüm: *Crit Care Med.* 2020;48(2):210–217.)
3. Moor M, Bennett N, Plečko D, et al. Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine.* 2023;62:102124.
4. Wong A, Otles E, Donnelly JP, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Intern Med.* 2021;181(8):1065–1070.
5. Finlayson SG, Subbaswamy A, Singh K, et al. The clinician and dataset shift in artificial intelligence. *N Engl J Med.* 2021;385(3):283–286.
6. Fleuren LM, Klausch TLT, Zwager CL, et al. Machine learning for the prediction of sepsis: a systematic review and meta-analysis of diagnostic test accuracy. *Intensive Care Med.* 2020;46:383–400.
7. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Med.* 2019;17:230.
8. Yadgarov MY, Landoni G, Berikashvili LB, et al. Early detection of sepsis using machine learning algorithms: a systematic review and network meta-analysis. *Front Med.* 2024;11:1491358.
9. Desautels T, Calvert J, Hoffman J, et al. Prediction of sepsis in the intensive care unit with minimal electronic health record data: a machine learning approach. *JMIR Med Inform.* 2016;4(3):e28.
10. Nemati S, Holder A, Razmi F, et al. An interpretable machine learning model for accurate prediction of sepsis in the ICU. *Crit Care Med.* 2018;46(4):547–553.
11. Shashikumar SP, Wardi G, Malhotra A, Nemati S. Artificial intelligence sepsis prediction algorithm learns to say "I don't know". *npj Digit Med.* 2021;4:134.
12. Zargoush M, Sameh A, Javadi M, et al. The impact of recency and adequacy of historical information on sepsis predictions using machine learning. *Sci Rep.* 2021;11:20869.
13. Persson I, Macura A, Becedas D, Sjövall F. Early prediction of sepsis in intensive care patients using the machine learning algorithm NAVOY® Sepsis, a prospective randomized clinical validation study. *J Crit Care.* 2024;80:154400.
14. El-Rashidy N, Abuhmed T, Alarabi L, et al. Sepsis prediction in intensive care unit based on genetic feature optimization and stacked deep ensemble learning. *Neural Comput Appl.* 2022;34:3603–3632.
15. Su L, Xu Z, Chang F, et al. Early prediction of mortality, severity, and length of stay in the intensive care unit of sepsis patients based on Sepsis 3.0 by machine learning models. *Front Med.* 2021;8:664966.
16. Shi S, Zhang L, Zhang S, et al. Developing a rapid screening tool for high-risk ICU patients of sepsis: integrating electronic medical records with machine learning methods for mortality prediction in hospitalized patients. *J Transl Med.* 2025;23:97.
17. Johnson AEW, Aboab J, Raffa JD, et al. A comparative analysis of sepsis identification methods in an electronic database. *Crit Care Med.* 2018;46(4):494–499.
18. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Sci Data.* 2023;10:1.
19. Pollard TJ, Johnson AEW, Raffa JD, et al. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Sci Data.* 2018;5:180178.
20. Che Z, Purushotham S, Cho K, Sontag D, Liu Y. Recurrent neural networks for multivariate time series with missing values. *Sci Rep.* 2018;8:6085.
21. Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS.* 2017.
22. Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. *NeurIPS.* 2017.
23. Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ.* 2018;361:k1479.
24. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
25. Fu M, Yuan J, Lu M, Hong P, Zeng M. An ensemble machine learning model for the early detection of sepsis from clinical data. *Computing in Cardiology.* 2019;46. doi:10.22489/CinC.2019.317.
26. Nakhashi M, Toffy A, Achuth PV, Palanichamy L, Vikas CM. Early prediction of sepsis: using state-of-the-art machine learning techniques on vital sign inputs. *Computing in Cardiology.* 2019;46. doi:10.22489/CinC.2019.259.
27. Zabihi M, Kiranyaz S, Gabbouj M. Sepsis prediction in intensive care unit using ensemble of XGboost models. *Computing in Cardiology.* 2019;46. doi:10.22489/CinC.2019.238.
28. Singh J, Oshiro K, Krishnan R, Sato M, Ohkuma T, Kato N. Utilizing informative missingness for early prediction of sepsis. *Computing in Cardiology.* 2019;46. doi:10.22489/CinC.2019.280.
29. Aguet C, Van Zaen J, Lemay M. Sepsis detection using missingness information. *Computing in Cardiology.* 2019;46. doi:10.22489/CinC.2019.392.
30. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making.* 2006;26(6):565–574.
