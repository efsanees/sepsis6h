# Tekrar üretim kontrolü (25 Kasım 2026)

`configs/repro_check.yaml` (main.yaml ile aynı; çıktılar ayrı bir klasöre yazılır) ile tüm zincir sıfırdan çalıştırıldı:
`python -I -m sepsis6h.pipeline --config configs/repro_check.yaml --stages all` (21,8 dk, 12 çekirdekli dizüstü CPU).

Mevcut `results/` ile karşılaştırma sonuçları:

| Çıktı | Sonuç |
|---|---|
| tuning.json (Optuna + LR ayarları) | Birebir aynı |
| main_results, transport_gap, update_summary, subgroups, domain_classifier, shap_importance, lead_time_sensitivity, measurement_outcome_association | Tüm sayısal sütunlarda en büyük fark 0 |
| ablation | En büyük fark 4,4×10⁻¹⁶ (kayan nokta yuvarlaması) |
| Test ve OOF tahminleri (predictions/main.parquet) | En büyük fark 0 |
