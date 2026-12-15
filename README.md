# Yoğun Bakımda İlk 6 Saatlik Ölçümlerle Sepsis Gelişiminin Erken Tahmini ve Hastaneler Arası Taşınabilirlik

Veri Madenciliği Uygulamaları (Doktora, 2026 Güz) dönem projesi.

> **Uyarı:** Bu çalışma bir araştırma değerlendirmesidir. Klinik karar aracı olarak kullanılmaz.

- Plan: [PROJE_PLANI.md](PROJE_PLANI.md)
- Rapor: [report/rapor.md](report/rapor.md)
- Sonuç tabloları: `results/tables/` · Şekiller: `results/figures/` · Deney günlüğü: `results/experiment_log.csv`

## Soru
Yoğun bakıma yatışın ilk 6 saatindeki vital bulgu ve laboratuvar ölçümleriyle, sonraki 48 saatte (6 < t_sepsis ≤ 54. saat) Sepsis-3'e göre sepsis gelişimi tahmin edilebilir mi? Bir hastane sisteminde geliştirilen model diğerinde ayırt ediciliğini ve kalibrasyonunu korur mu?

## Ana bulgular (ayrıntı: [report/rapor.md](report/rapor.md))
LightGBM AUROC; 10 farklı geliştirme/test bölmesinin ortalaması ± sd (parantez içinde ana bölme):

| | A→A (iç) | B→B (iç) | A→B (dış) | B→A (dış) |
|---|---|---|---|---|
| LightGBM | 0,726 ± 0,015 (0,743) | 0,717 ± 0,017 (0,699) | 0,663 ± 0,017 (0,685) | 0,655 ± 0,021 (0,618) |
| LR-basit | 0,631 ± 0,015 | 0,627 ± 0,018 | 0,611 ± 0,017 | 0,614 ± 0,018 |
| SIRS | 0,593 ± 0,017 | 0,615 ± 0,018 | 0,615 ± 0,018 | 0,593 ± 0,017 |

- İlk 6 saat, klinik skorların ötesinde orta düzeyde bilgi taşıyor.
- Taşınabilirlik kaybı iki yönlü ve her bölmede var: LightGBM A→B'de 0,055 ± 0,015, B→A'da 0,070 ± 0,012 AUROC kaybediyor.
- Ana bölmede görülen belirgin asimetri (A→B −0,014, B→A −0,124) o bölmeye özgüydü; 10 bölmede iki yönün kaybı arasındaki fark 0,016 ± 0,022.
- Kayıp modele bağlı: LR-basit ~0,02, LightGBM ~0,06, GRU-D ~0,09, LR-tam ~0,11. Hastaneye özgü ölçüm ve eksiklik bilgisini en çok kullanan modeller en çok kaybediyor. LightGBM dışarıda da her bölmede LR-basit'ten iyi (+0,04–0,05).
- Hastaneye özgü test isteme davranışı kaybın bir kısmını açıklıyor. Kan gazı A'da hastaların %47'sinde ölçülüyor ve sepsis riskiyle neredeyse ilişkisiz (göreli risk 1,17); B'de yalnızca %1'inde ve seçici olarak ölçülüyor (göreli risk 2,89). Yalnızca eksiklik örüntüsüyle kurulan model A→A'da 0,701, B→A'da 0,521 veriyor (ana bölme). Hiçbir eksiklik bilgisi içermeyen saf fizyolojik modelde de anlamlı bir açık kalıyor (K2).
- Eksiklik bilgisi iç başarıyı artırıyor ama başka hastaneye taşınmıyor (10 bölme): LR-tam'dan eksiklik göstergeleri çıkarılınca taşınabilirlik kaybı 0,111'den 0,033'e iniyor ve dış başarı her bölmede artıyor; LightGBM'de dış etkisi yaklaşık sıfır. Yani iç doğrulama, taşınabilir başarıyı olduğundan iyi gösteriyor.
- Kalibrasyon kayması hedef verinin %2'siyle (kesişim) ya da %10'uyla (eğim) düzeltilebiliyor. Ayırt edicilik ise ancak yeniden eğitimle geri geliyor.

## Veri
PhysioNet/Computing in Cardiology Challenge 2019 eğitim verisi (açık erişim): iki ayrı hastane sistemi, A (20.336 hasta) ve B (20.000 hasta), saatlik 40 değişken. Kaynak: https://physionet.org/content/challenge-2019/1.0.0/

Atıf: Reyna MA, et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Crit Care Med 2020;48(2):210–217. Ayrıca Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 2000;101(23):e215–e220.

Veri depoya eklenmez (`data/` git dışıdır). Aşağıdaki betikle indirilir.

## Kurulum (Windows, Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

## Veriyi indirme (Git Bash)
```bash
bash scripts/download_data.sh
```
Betik yaklaşık 40 bin küçük dosyayı paralel indirir. Yarıda kalırsa yeniden çalıştırın; mevcut dosyalar atlanır.

## Tüm sonuçları üretme
```powershell
.\.venv\Scripts\python.exe -I -m sepsis6h.pipeline --stages all
```
Aşamalar ayrı ayrı da çalıştırılabilir. Her aşama bir öncekinin çıktısını `results/` altından okur:

| Aşama | Ne yapar | Çıktı |
|---|---|---|
| `prepare` | `.psv` → `data/interim/hourly.parquet`, hasta özeti | `data/interim/` |
| `eda` | Kohort akışı, veri kalitesi, Tablo 1 | `tables/cohort_flow.csv`, `eda_*.csv` |
| `tune` | LR (C), LightGBM (Optuna, 40 deneme) ve GRU-D (Optuna, 20 deneme) ayar araması; yalnızca geliştirme verisinde | `tuning.json` |
| `main` | E1 iç / E2 dış / E3 birleşik doğrulama, 6 model, bootstrap GA | `main_results.csv`, `transport_gap.csv` |
| `update` | E4: hedef hastaneden %2–100 veriyle yeniden kalibrasyon ve yeniden eğitim | `update_summary.csv` |
| `ablation` | Eksiklik, laboratuvar, hastane vekili değişkenleri, pencere, ufuk, boşluk | `ablation.csv` |
| `subgroups` | Yaş, cinsiyet, ünite, hastaneden YBÜ'ye geçiş süresi | `subgroups.csv` |
| `shift` | E5: değişken kayması, hastane sınıflandırıcısı, SHAP | `shift_variables.csv`, `domain_classifier.csv`, `shap_*.csv` |
| `errors` | Başlangıç zamanına göre duyarlılık, YN/YP profilleri | `lead_time_sensitivity.csv`, `error_profiles.csv` |
| `controls` | K1 örneklem büyüklüğü, K2 saf fizyoloji kontrol deneyleri | `control_sample_size.csv`, `control_strict.csv` |
| `dca` | D1: karar eğrisi analizi (net fayda) | `dca_curves.csv`, `dca_summary.csv` |
| `transport` | D3: taşınabilirlik reçetesi (yerel etiketsiz eşik, %2 ile kesişim güncelleme) | `transport_recipe.csv` |
| `repeat` | D2: 10 farklı geliştirme/test bölmesi; her bölmede LR ve LightGBM ayarları yeniden aranır (~1 saat) | `repeat_splits.csv`, `repeat_gaps.csv` |
| `repeat_ablation` | D2b: eksiklik ablation'ları (LightGBM, LR-tam) aynı 10 bölmede (~2 dk) | `repeat_ablation_summary.csv` |
| `figures` | Rapor şekilleri | `results/figures/*.png` |

Testler: `.\.venv\Scripts\python.exe -I -m pytest -q` (kohort kuralları, sızıntı, ölçütler).

Tekrar üretim: GRU-D ayar araması eklenmeden önceki sürüm, ayar araması dahil sıfırdan çalıştırıldığında tüm sonuçları birebir aynı üretti ([results/tekrar_uretim_kontrolu.md](results/tekrar_uretim_kontrolu.md)). Son çalıştırmada LR, LightGBM ve kontrol sonuçları yine birebir aynı çıktı. Tüm zincir yaklaşık 40 dakika sürer (ayar araması ~22 dk).

## Tasarım özeti
- **Kohort:** ≥18 yaş; ilk 6 saatte en az bir kayıt; YBÜ kaydı 6 saatten uzun. Sepsis başlangıcı ≤6. saat olanlar ya da başlangıcı belirsiz olanlar (etiket ilk satırda 1) dışlanır. Veride etiket 6 saat önceye kaydırılmıştır: `t_sepsis = ilk SepsisLabel=1 saati + 6`.
- **Ayrım:** Hasta düzeyinde, tüm hastalar üzerinde bir kez yapılır (hastane × sepsis tabakalı, %75 geliştirme / %25 test). Dış test hastanesi model ve eşik seçiminde hiç kullanılmaz.
- **Modeller:** SIRS, değiştirilmiş qSOFA (GKS yok), LR-basit (14 klinik değişken), LR-tam, LightGBM, GRU-D. Eğitilen modeller 5 katlı CV topluluğu olarak kurulur. Katın dışarıda kalan tahminleri (OOF) eşik seçiminde kullanılır; erken durdurma katın içinden ayrılan %10'luk parçayla yapılır.
- **Ölçütler:** AUROC, PR-AUC, Brier, kalibrasyon eğimi ve kesişimi, ECE, kaynakta %90/%95 özgüllükle seçilip hedefe aynen taşınan eşikte duyarlılık / PPV / 100 hastada alarm. Güven aralıkları 1000 tekrarlı, hasta düzeyinde, eşleştirilmiş bootstrap ile hesaplanır.

## Klasör yapısı
```
configs/main.yaml        deney ayarları (tek kaynak)
scripts/download_data.sh veri indirme
src/sepsis6h/            config, data, cohort, features, models, metrics, experiments, eda, plots, pipeline
tests/                   birim testleri
results/                 tablolar, şekiller, günlük (tahmin dosyaları git dışında)
report/                  makale düzeninde rapor
makaleler/               literatür (git dışında)
```
