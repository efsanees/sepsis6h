# Sunum konuşma metni (12 dakika)

Her slayt için **SÖYLE**: sunumda aynen söylenecek metin; **Soru gelirse**: yalnızca soru gelirse kullanılacak ek açıklamalar. Bu metin, sunumdaki konuşmacı notlarıyla aynıdır. Toplam konuşma ~1.200 kelime (~10–11 dakika).

## 1. Yoğun Bakımda İlk 6 Saatlik Ölçümlerle Sepsis Gelişiminin Erken Tahmini ve Hastaneler Arası Taşınabilirlik  (~20 sn)

**SÖYLE:** Merhaba, ben Efsane Sinanoğlu. Projemde, yoğun bakıma yatan bir hastanın ilk 6 saatlik ölçümlerine bakarak sonraki iki günde sepsis gelişip gelişmeyeceğini tahmin ediyorum. Asıl sorum şu: Bir hastanede kurulan model başka bir hastanede de çalışıyor mu? Baştan söyleyeyim, bu bir araştırma değerlendirmesi; klinik karar aracı değil.

## 2. Sepsis modelleri başka hastanede ne kadar başarılı?  (~50 sn)

**SÖYLE:** Sepsis, vücudun bir enfeksiyona kontrolsüz tepki vermesiyle organların zarar görmesi; erken fark edilirse hayat kurtarılıyor. Bu yüzden yoğun bakım verisinden sepsis tahmin eden çok sayıda model var. Kartlardaki sayılar AUROC: modelin sepsise girecek hastayı girmeyecekten ayırma başarısı; 0,5 yazı-tura, 1 kusursuz. Literatürde iki sorun var. Birincisi, sonuçlar çok dağınık: bir meta-analizde bildirilen başarılar 0,68 ile 0,99 arasında. İkincisi, modeller başka hastanede düşüyor: Yüzlerce hastanede kullanılan ticari Epic modeli bağımsız bir testte 0,63’te kaldı; iyi bir derin öğrenme modeli bile kendi hastanelerinde 0,846 iken başka hastanelerde 0,761’e düştü. Ben bu kaybı tek bir erken anda ve iki yönlü ölçüyorum: Kayıp ne kadar, nerede ve neden oluyor?

**Soru gelirse:** Meta-analizdeki dağınıklığın nedeni sepsis tanımlarının ve tasarımların farklı olması; çalışmaların çoğu tek hastanede yapılmış. Epic modeli Michigan Üniversitesi’nde yaklaşık 38 bin yatışta test edildi; sepsislilerin üçte ikisini kaçırırken tüm hastaların yüzde 18’ine alarm verdi. Moor vd. modeli ABD, Hollanda ve İsviçre’deki 4 veri tabanıyla eğitti; hedef hastaneden %10 veriyle ince ayar başarıyı 0,807’ye çıkardı. Bizim sonuçlarımız benzer: LightGBM içeride ~0,72, dışarıda ~0,66. Dış doğrulama, modeli geliştirildiği hastanenin dışındaki bir hastanede test etmek demek.

## 3. Araştırma soruları ve hipotezler  (~35 sn)

**SÖYLE:** Dört sorum var. Birincisi: İlk 6 saatle sonraki 48 saatte sepsis tahmin edilebilir mi? Makine öğrenmesi modellerinin klinik puanlardan ve basit modelden iyi olmasını bekliyorum. İkincisi taşınabilirlik: Öbür hastanede risk yüzdelerinin kaymasını ama az yerel veriyle düzelmesini, karmaşık modellerin avantajının ise azalmasını bekliyorum. Üçüncüsü: Doktorun hangi testi ne sıklıkla istediği bilgi taşıyor mu ve bu bilgi hastaneye özgü mü? Dördüncüsü alt gruplar; bu kısım keşifsel.

**Soru gelirse:** Ayırt edicilik, modelin sepsise girecek hastaya girmeyecek hastadan daha yüksek risk verme başarısı; AUROC ile ölçülüyor. Eksiklik örüntüsü, bir değerin ilk 6 saatte ölçülüp ölçülmediği ve kaç kez ölçüldüğü.

## 4. PhysioNet/CinC 2019: iki hastane sistemi  (~55 sn)

**SÖYLE:** Veri, 2019 PhysioNet sepsis yarışmasının açık verisi: iki ayrı hastane, A ve B. Her hasta için yoğun bakımdaki her saat bir satır ve 40 değişken var: vital bulgular, laboratuvar sonuçları ve yaş gibi bilgiler. Sepsis etiketi Sepsis-3 tanımına göre; veride 6 saat öne kaydırılmıştı, gerçek başlangıcı geri hesapladım. Tasarım şemadaki gibi: İlk 6 saati gözlüyorum, 6. saatin sonunda bir kez tahmin yapıyorum ve 6 ile 54. saat arasında sepsis başlayıp başlamadığını soruyorum. Sepsisi zaten ilk 6 saatte başlamış hastaları çıkardım. Geriye her hastanede yaklaşık 19.700 hasta kaldı. Sepsis oranı A’da yüzde 4,6, B’de 2,6; sepsis ortanca 22. ve 25. saatte başlıyor, yani uyarı tipik olarak 15–20 saat önceden geliyor.

**Soru gelirse:** Hasta sayıları: A 19.653 (901 sepsis), B 19.697 (518 sepsis). Neden 6 saat? Yatıştan kısa süre sonraki erken risk taraması anı; o noktada vitaller ve ilk laboratuvarlar elimizde. 3 saatte AUROC 0,685, 12 saatte 0,776; erkenlik ile doğruluk arasında bir denge. Neden MIMIC değil? Bu veri açık erişimli ve iki ayrı hastane içeriyor; A hastanesi zaten MIMIC’in kaynağı olan Beth Israel, yani MIMIC bağımsız bir üçüncü hastane olmazdı. 986 kayıt neden dışlandı? 422’sinde sepsis ilk 6 saatte başlamış ya da başlangıcı belirsiz, 542’sinin ilk 6 saatte kaydı yok, 22’si çocuk. Sepsis-3: enfeksiyon şüphesi (kültür ve antibiyotik) ile organ hasarı puanında (SOFA) en az 2 puan artış birlikte.

## 5. Modeller ve deney tasarımı  (~50 sn)

**SÖYLE:** Altı model karşılaştırdım: doktorların kullandığı, eğitim gerektirmeyen SIRS ve qSOFA puanları; 14 klinik değişkenli basit bir lojistik regresyon; hangi testin istendiği bilgisi dahil tüm özellikleri kullanan bir lojistik regresyon; karar ağaçlarını birleştiren LightGBM; ve saatlik ölçüm dizisini okuyan bir sinir ağı, GRU-D. Her model önce kendi hastanesinde, sonra öbür hastanede test ediliyor. Eğitim ve test hastaları her zaman ayrı; bu ayırmayı 10 farklı rastgele biçimde tekrarladım. Başarıyı doğruluk yüzdesiyle ölçmedim, çünkü herkese “sepsis yok” diyen bir model bile yüzde 96 doğru çıkar. Onun yerine AUROC, kalibrasyon ve belirli bir yanlış alarm düzeyinde yakalama oranını kullandım.

**Soru gelirse:** Test hastanesi model ve eşik seçiminde hiç kullanılmadı; yalnızca ilk 6 saatin verisi kullanıldı. Lojistik regresyon, değişkenleri ağırlıklandırıp toplayan klasik istatistik modeli; L2 cezası aşırı uyumu önler. LightGBM ayarları Optuna ile 40 denemede, GRU-D ayarları 20 denemede, yalnızca eğitim verisinde seçildi. Her model 5 katlı çapraz doğrulamayla 5 kez eğitilip ortalaması alındı. qSOFA’da Glasgow Koma Skalası veride olmadığı için yalnızca solunum hızı ve tansiyon kullanıldı. Sınıf ağırlığı ya da SMOTE kullanılmadı, çünkü olasılıkları kaydırıp kalibrasyonu bozar. %95 güven aralığı, test hastalarını 1000 kez yeniden örnekleyerek (bootstrap) hesaplandı; iki model aynı hastalar üzerinde karşılaştırıldı (eşleştirilmiş).

## 6. İç doğrulamada ayırt edicilik  (~55 sn)

**SÖYLE:** Ölçütüm AUROC: Rastgele bir sepsisli ve bir sepsissiz hasta seçtiğimizde, modelin sepsisliye daha yüksek risk verme olasılığı; 0,5 yazı-tura, 1 kusursuz. Mavi A, turuncu B hastanesi. Klinik puanlar 0,58 civarında, basit regresyon 0,63. En iyi model LightGBM: A’da 0,743, B’de 0,699; on bölmenin ortalaması 0,72 civarı. Basit modele üstünlüğü A’da 0,109, B’de 0,060 ve ikisi de anlamlı. GRU-D ağaç modelini geçemedi; birinci hipotez kısmen destekleniyor. Pratikte: Sağlam hastaların yüzde 90’ına alarm vermeyen bir eşikle sepsislerin yaklaşık üçte biri yakalanıyor, her doğru alarma yaklaşık 6 yanlış alarm düşüyor. Orta düzey bir başarı; ama görev zor: tek bir erken anda 48 saat ilerisini tahmin ediyoruz.

**Soru gelirse:** Parantezdeki aralıklar %95 güven aralığı; sıfırı içermedikleri için fark anlamlı. 10 bölme ortalaması: A 0,726, B 0,717. AUROC düşük değil mi? Kaba ölçekte 0,7–0,8 kabul edilebilir sayılır. Ek özellikler ve model birleştirme denendi, kazanç olmadı; sınır ilk 6 saatin bilgi içeriğinden geliyor, 12 saatlik pencerede başarı 0,776’ya çıkıyor. 10 bölme ortalaması (A 0,726, B 0,717) bu sonuçların tek bir ayrıma bağlı olmadığını gösteriyor. GRU-D neden kazanmadı? 6 saatlik kısa dizide zamansal yapı sınırlı bilgi taşıyor; ayar araması sonucu yalnızca ±0,01 değiştirdi.

## 7. Dış doğrulamada iki yönde de kayıp  (~55 sn)

**SÖYLE:** Şimdi asıl soru: Model öbür hastaneye götürülünce ne oluyor? Kaybı aynı test hastalarında ölçtüm: Örneğin B’nin hastalarında, B’de eğitilen modelle A’da eğitilen modelin farkı. İlk ayrımda sonuç çarpıcıydı: A’dan B’ye neredeyse hiç kayıp yok, B’den A’ya 0,124 kayıp; literatürde de benzer bir tek yönlü kayıp bildirilmişti. Ama bu, hastaları tek bir rastgele biçimde ayırmanın sonucuydu. Deneyi 10 farklı ayrımla tekrarladığımda tablo değişti: Model iki yönde de kaybediyor, A’dan B’ye ortalama 0,055, B’den A’ya 0,070, ve bu 10 ayrımın hepsinde böyle. İlk ayrım şans eseri iki yönde de uçtaymış. Ders şu: Dış doğrulamayı tek bir ayrıma dayandırırsak yanlış bir hikâye anlatabiliriz.

**Soru gelirse:** Asimetri iddiasını neden değiştirdiniz? İlk bölme şans eseri uç çıktı: A’dan B’ye kaybı 10 bölmenin hepsinden küçük, B’den A’ya kaybı hepsinden büyüktü; bunu raporda açıkça yazdık. Veri miktarı da açıklama değildi: A’yı B’nin büyüklüğüne indirince sonuç değişmedi (ek slayt K1). Her bölmede model ayarları yeniden arandı. Literatürdeki çalışmalar: Fu vd. 2019 ve Nakhashi vd. 2019; ikisi de tek ayrımla ve güven aralığı olmadan.

## 8. Kaybın büyüklüğü modele bağlı  (~40 sn)

**SÖYLE:** Kayıp her modelde aynı değil. Çubuklar, 10 bölmede iki yönün ortalama kaybı. Basit lojistik regresyon neredeyse hiç kaybetmiyor: 0,017. LightGBM 0,06, GRU-D 0,09, tüm özellikleri ve test isteme bilgisini kullanan regresyon 0,11 kaybediyor. Yani model hastaneye özgü bilgiyi ne kadar çok kullanıyorsa o kadar çok kaybediyor. Yine de LightGBM dışarıda da her bölmede basit modelden iyi kalıyor; LR-tam ve GRU-D ise basit modelin düzeyine iniyor. Dördüncü hipotez destekleniyor. Peki bu hastaneye özgü bilgi ne?

**Soru gelirse:** LightGBM’in basit modele avantajı içeride 0,09, dışarıda 0,04–0,05. Kayıp, aynı test hastalarında iç modelin AUROC’undan dış modelin AUROC’unun çıkarılmasıyla hesaplandı; iki yönün (A’dan B’ye ve B’den A’ya) ortalaması alındı. Pratik sonuç: dışarıda kullanılacak bir model seçilirken iç doğrulamadaki küçük avantajlara güvenilmemeli.

## 9. Ölçüm pratikleri ve sepsis riski  (~50 sn)

**SÖYLE:** Cevap, doktorların test isteme alışkanlıkları. Tabloda bir testin ilk 6 saatte istendiği hasta oranı ve test istenen hastalarda sepsis riskinin kaç kat yüksek olduğu var; buna göreli risk diyoruz. Kan gazı, yani BaseExcess: A’da hastaların yüzde 47’sinde isteniyor ve riski neredeyse değiştirmiyor, 1,17. B’de yalnızca yüzde 1’inde isteniyor ve istenenlerde risk 2,89 kat. Yani A’da kan gazı rutin, B’de yalnızca ağır hastalara isteniyor. B’de eğitilen model “kan gazı istendiyse risk yüksek” kuralını öğreniyor; bu kural, hastaların yarısında kan gazı istenen A’da yanlış çalışıyor. Laktat ise iki hastanede de seçici isteniyor ve anlamı korunuyor.

**Soru gelirse:** Klorür, PTT ve pH’ta da aynı örüntü var. Ters yönde A modeli de FiO2 ve laktat ölçümü gibi A’ya özgü örüntülere dayanıyor (SHAP, ek slayt D). Göreli risk = test istenen hastalarda sepsis oranı bölü istenmeyenlerde sepsis oranı. FiO2, hastaya verilen oksijen oranı. Ölçülen laboratuvar sayısının ortancası A’da 10, B’de 5. Bu, Agniel vd. 2018’in “elektronik sağlık kaydındaki süreç yanlılığı” dediği durum: Veri, hastanın durumunu olduğu kadar hastanenin işleyişini de yansıtıyor.

## 10. Eksiklik bilgisinin hastaneler arası aktarımı  (~55 sn)

**SÖYLE:** Bunu ablation ile sınadım, yani bir özellik grubunu çıkarıp sonucun nasıl değiştiğine baktım; yine 10 bölmede. İlk kart: Hiçbir ölçüm değeri olmadan, yalnızca hangi testin ne zaman istendiğiyle bile A’da 0,688 başarı elde ediliyor. İkinci kart: Aynı model B’den A’ya taşınınca her bölmede yazı-turaya yakın, 0,54. Üçüncü kart: Tüm özellikli regresyondan eksiklik bilgisini çıkarınca içerideki başarı düşüyor ama dışarıdaki başarı her bölmede artıyor; kayıp 0,111’den 0,033’e iniyor. Son kart: Eksiklik bilgisi hiç olmayan bir modelde de kayıp kapanmıyor. Sonuç: Eksiklik bilgisinin içerideki kazancı hastaneye özgü ve taşınmıyor; yani iç doğrulama, başka hastanedeki başarıyı olduğundan iyi gösteriyor.

**Soru gelirse:** LightGBM’de eksiklik bilgisi dışarıda ne kazandırıyor ne kaybettiriyor (yaklaşık sıfır). K2 ilk bölmede yapıldı: açık 0,089’dan 0,056’ya (%37) küçüldü. Kalan kayıp nereden geliyor? Hasta popülasyonu, ölçüm cihazı ve kayıt farkları ya da Sepsis-3 etiketinin iki hastanede farklı süreçlerle üretilmesi olabilir; bu veride bunlar ayrıştırılamıyor. Ana bölmede LightGBM’den eksiklik çıkarınca B’den A’ya +0,023 artış görülmüştü; 10 bölmede bu artış tekrarlanmadı, raporda bu açıkça belirtildi.

## 11. Hedef hastane verisiyle güncelleme  (~45 sn)

**SÖYLE:** Model yeni bir hastaneye götürülecekse ne kadar yerel veri gerekir? B’nin modelini A’ya götürüp A’nın verisinden giderek artan miktarlar kullandım. Genel risk düzeyindeki kayma, yani kesişim, sepsis oranı farkından geliyor ve A’nın verisinin yalnızca yüzde 2’si, yaklaşık 14 sepsis vakası, düzeltmeye yetiyor. Risklerin fazla uçlara yayılması, yani eğim, için yüzde 10 civarı veri gerekiyor. Ama hastaları doğru sıralama başarısı, yani AUROC, bu düzeltmelerle değişmiyor; ancak modeli hedef veriyle yeniden eğitince geri geliyor: yüzde 10 veriyle 0,671, yüzde 25 ile 0,70. İkinci hipotez destekleniyor.

**Soru gelirse:** Kesişim +0,46’dan −0,04’e iniyor (ideal 0); eğim 0,73’ten 0,91–0,98’e çıkıyor (ideal 1). Çok az veriyle tam yeniden kalibrasyon tehlikeli; ters yönde yüzde 5 veriyle bir tekrarda eğim negatif çıktı ve sıralama ters döndü (ek slayt). Bu yüzden çok küçük örneklemde yalnızca kesişim güncellenmeli. Yeniden kalibrasyon modelin skorlarını tek yönlü bir dönüşümle değiştirdiği için hastaların sırası, dolayısıyla AUROC değişmez.

## 12. Kaynakta seçilen alarm eşiği hedef hastanede  (~45 sn)

**SÖYLE:** Klinik açıdan en somut sonuç bu. Alarm sistemi için bir eşik gerekir: Risk eşiği geçerse alarm çalar. Eşiği kaynak hastanede, sağlam hastaların yüzde 90’ına alarm vermeyecek şekilde seçip hedefe aynen taşıdım. A’dan B’ye taşınan eşik 100 hastada yalnızca 2 alarm üretiyor ve sepsislerin yüzde 9’unu yakalıyor; ters yönde 100 hastada 13 alarm üretiyor. Aynı kural bir yerde sessiz, öbür yerde gürültülü. Çözüm: Eşiği hedef hastanenin kendi skorlarından seçmek; bunun için sonuç bilgisi bile gerekmiyor ve iki yönde de 100 hastada yaklaşık 10 alarm oluyor.

**Soru gelirse:** Bu durum Epic modelinde görülen alarm yükü sorunuyla uyumlu. Duyarlılık, sepsise giren hastaların ne kadarının alarmla yakalandığı. Özgüllük, sepsise girmeyen hastaların ne kadarına alarm verilmediği. Yerel eşik alarm yükünü düzeltir ama sıralama başarısını düzeltmez: Aynı alarm yükünde B’den A’ya taşınan model sepsislerin yüzde 18’ini, A’nın kendi modeli yüzde 32’sini yakalıyor. Bu sayılar ilk bölmeye ait.

## 13. Kohort varyantları ve alt gruplar  (~30 sn)

**SÖYLE:** Bulguların koşullara dayanıklılığını görmek için tasarımı değiştirdim. Gözlem penceresi uzadıkça başarı artıyor: 3 saatte 0,685, 12 saatte 0,776; yani erken tahmin ile doğru tahmin arasında bir denge var ve 6 saat ikisinin arası. Ufku değiştirmek sonucu fazla değiştirmiyor. 6 ile 12. saatte başlayan sepsisleri çıkarınca da başarı korunuyor; yani model yalnızca zaten başlamakta olan sepsisi yakalamıyor. Alt gruplarda belirgin bir fark görmedim.

**Soru gelirse:** Bu tablo ilk bölmeye ait; tablodaki B’den A’ya düşüş her varyantta görünse de bütün varyantlar aynı bölmeyi kullanıyor, 10 bölmede bu yön farkı büyük ölçüde kayboldu. Ufuk, sepsisin ne kadar ileriye kadar aranacağı. Alt gruplarda bazı gruplarda yalnızca 12–17 sepsis vakası var; bu yüzden “fark yok” değil “fark gösterilemedi” demek doğru (ek slayt C).

## 14. Bulguların geçerlilik koşulları  (~30 sn)

**SÖYLE:** Sınırlılıklar: Sepsis etiketi kültür ve antibiyotik gibi doktor kararlarından üretiliyor; bu yüzden etiket farkını özellik farkından tam ayıramıyorum. Yalnızca iki hastane var. Kayıtlar kesilmiş ve Glasgow Koma Skalası gibi bazı değişkenler yok. Kontrol deneyleri ve alt gruplar yalnızca ilk bölmede yapıldı ve ilk bölme uç bir bölme çıktı. Ve tekrar edeyim: Bu çalışma klinik kullanım için değil.

**Soru gelirse:** İki hastane de ABD akademik merkezi; challenge’ın gizli üçüncü hastanesine erişim yok. Müdahale zamanları da veride yok. Üçüncü hastane için eICU veri tabanı (yaklaşık 200 hastane) doğal bir sonraki adım, ama onaylı erişim gerektiriyor. Kesilmiş kayıt: Veri setinde sepsise girmeyen hastaların kaydı en geç yaklaşık 60. saatte bitiyor, sonrasını bilmiyoruz.

## 15. Hipotezler ve öneriler  (~40 sn)

**SÖYLE:** Özetle: İlk 6 saat sepsis riskine dair orta düzeyde bilgi taşıyor, AUROC yaklaşık 0,72, ve klinik puanlardan belirgin biçimde iyi. Model başka hastaneye taşınınca iki yönde de kaybediyor; ilk bölmedeki tek yönlü kayıp 10 bölmede kayboldu. Sağlam bulgu: Kayıp modele bağlı ve eksiklik bilgisi hastaneler arasında taşınmıyor. Birinci hipotez kısmen, diğer üçü destekleniyor. Sağdaki beş öneri, sepsis modellerini değerlendirenler için bu sonuçlardan çıkıyor. Tüm sonuçlar tek komutla yeniden üretilebiliyor.

**Soru gelirse:** Beş öneri: dış doğrulamayı iki yönlü yapmak; farkı aynı hastalarda ölçmek; sonucu tek ayrıma değil tekrarlı bölmeye dayandırmak; kaynakta seçilen eşiğin hedefte kaç alarm ürettiğini raporlamak; hastaneye özgü ölçüm bilgisinin etkisini ayrıca sınamak. Projenin katkısı yeni bir model değil, taşınabilirliğin kontrollü ölçülmesi: Literatürdeki tek ayrımlı asimetri bulgusunun 10 bölmede tutmadığını ve kaybın modele bağlı olduğunu gösterdik.

## 16. Teşekkürler  (~10 sn)

**SÖYLE:** Dinlediğiniz için teşekkür ederim. Sorularınızı alabilirim.

**Soru gelirse:** Ek slaytlar: A kalibrasyon eğrileri, B güncelleme eğrileri, C alt gruplar, D SHAP önemleri ve hastane sınıflandırıcısı, en sonda K1 örneklem büyüklüğü kontrolü.

*Toplam planlanan süre: ~11 dk 5 sn.*

---

# Ek slaytlar (yalnızca soru gelirse)

## Ek A – Kalibrasyon eğrileri

“Kalibrasyon neden bozuluyor?” Kesişim kayması iki hastanenin sepsis oranı farkından geliyor (test A %4,5, test B %2,7): B modeli A’da riski olduğundan düşük, A modeli B’de olduğundan yüksek tahmin ediyor. Eğim bozulması B→A’da tüm özellikli lojistik regresyonda (0,18) ve GRU-D’de (0,42) en ağır; tahminler aşırı uçlara gidiyor. “Neden SMOTE ya da sınıf ağırlığı kullanmadınız?” İkisi de olasılıkları kaydırıp kalibrasyonu bozar. Dengesizliği PR-AUC ve sabit özgüllükte duyarlılıkla raporladık.

## Ek B – Güncelleme eğrileri

“Yeni hastanede ne kadar veri gerekir?” Kesişim için %2 (~14 pozitif), eğim için en az %10 (~40–70 pozitif), ayırt edicilik için yeniden eğitim. Küçük örneklemde lojistik yeniden kalibrasyon kararsız: A→B’de %5 veriyle bir tekrarda eğim negatif çıktı ve sıralama tersine döndü. Bu yüzden çok küçük örneklemde yalnız kesişimi güncellemeyi öneriyoruz. A→B’de kaynak + hedef verisiyle eğitim her oranda en iyisi.

## Ek C – Alt gruplar

“Alt gruplarda adalet sorunu var mı?” İç doğrulamada alt grupların güven aralıkları örtüşüyor. Ama bazı gruplarda yalnızca 12–17 pozitif var, yani güç düşük: “Fark yok” değil, “fark gösterilemedi” deriz. B→A düşüşü tüm gruplarda görülüyor (0,59–0,70). En zayıf kalibrasyon 65–79 yaş grubunda (eğim 0,54).

## Ek D – SHAP ve hastane sınıflandırıcısı

“Model neye bakıyor?” A modeli FiO2 ve laktat gibi ölçüm pratiğine bağlı özelliklere, B modeli kalp hızı gibi herkeste ölçülen değişkenlere yaslanıyor; sıralama uyumu orta (Spearman 0,66). “Hastane sınıflandırıcısı ne gösteriyor?” İki hastane özelliklerden neredeyse kusursuz ayırt edilebiliyor (0,999). Yaş ve cinsiyet tek başına 0,981 veriyor, ama bu büyük ölçüde kodlama farkı (A’da yaş ondalıklı, B’de tam sayı). “GRU-D neden kazanmadı?” 6 saatlik kısa dizide zamansal yapı sınırlı bilgi taşıyor; ayar araması sonucu yalnızca ±0,01 değiştirdi. Aguet vd. 2019 da GRU-D’nin başka hastaneye genellenemediğini bildirmiş.

## Ek – K1 örneklem büyüklüğü kontrolü

İlk bölmede B’den A’ya büyük bir düşüş görmüştük. Akla gelen ilk açıklama veri miktarıydı: A daha çok pozitif hasta içeriyor. Bunu sınamak için A’yı B’nin büyüklüğüne, 386 pozitife indirdik ve beş kez tekrarladık. Küçültülmüş A modeli A’da yine 0,739 veriyor ve B’ye de B’nin kendi modeli kadar iyi taşınıyor. Demek ki o düşüş veri azlığından kaynaklanmıyordu. Daha sonra yaptığımız tekrarlı bölme ise bu düşüşün büyük kısmının ilk bölmeye özgü olduğunu gösterdi.
