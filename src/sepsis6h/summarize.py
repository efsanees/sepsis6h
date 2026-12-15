"""Sonuc CSV'lerinden rapora girecek Markdown tablolari (results/ozet_tablolar.md)."""
from __future__ import annotations

import pandas as pd

from .config import ROOT
from .experiments import MODEL_LABEL

R = ROOT / "results" / "tables"


def ci(r, k, d=3):
    return f"{r[k]:.{d}f} ({r[k + '_lo']:.{d}f}–{r[k + '_hi']:.{d}f})"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def t_main() -> str:
    r = pd.read_csv(R / "main_results.csv")
    out = []
    for h in ("A", "B"):
        s = r[r.test == h].copy()
        s["Eğitim"] = s.egitim.map(lambda x: f"{x}" + (" (iç)" if x == h else (" (birleşik)" if x == "AB" else " (dış)")))
        s["Model"] = s.model.map(MODEL_LABEL)
        s["AUROC"] = s.apply(lambda x: ci(x, "auroc"), axis=1)
        s["PR-AUC"] = s.apply(lambda x: ci(x, "auprc"), axis=1)
        s["Brier"] = s.brier.map(lambda v: f"{v:.4f}")
        s["Kal. eğimi"] = s.apply(lambda x: ci(x, "cal_slope", 2), axis=1)
        s["Kal. kesişimi"] = s.apply(lambda x: ci(x, "cal_intercept", 2), axis=1)
        s["Duyarlılık @%90 öz.*"] = s.apply(lambda x: f"{x['sens@spec90']:.2f} (öz. {x['spec@spec90']:.2f})", axis=1)
        s["PPV"] = s["ppv@spec90"].map(lambda v: f"{v:.3f}")
        s["Alarm/100"] = s["alarm_per_100@spec90"].map(lambda v: f"{v:.1f}")
        out.append(f"**Test: Hastane {h}** (n={int(s.n.iloc[0])}, pozitif={int(s.n_pos.iloc[0])}, "
                   f"prevalans=%{100 * s.prev.iloc[0]:.1f})\n\n"
                   + md(s[["Eğitim", "Model", "AUROC", "PR-AUC", "Brier", "Kal. eğimi", "Kal. kesişimi",
                           "Duyarlılık @%90 öz.*", "PPV", "Alarm/100"]]))
    out.append("*Eşik, eğitim kümesinin OOF tahminlerinde %90 özgüllüğe göre seçilip test hastanesine aynen uygulanmıştır; "
               "parantez içinde testte gerçekleşen özgüllük.*")
    return "\n\n".join(out)


def t_gap() -> str:
    g = pd.read_csv(R / "transport_gap.csv")
    g = g[g.karsilastirma == "dis"].copy()
    g["Yön"] = g.kaynak + "→" + g.hedef
    g["Model"] = g.model.map(MODEL_LABEL)
    g["AUROC iç → dış"] = g.apply(lambda x: f"{x.auroc_ic:.3f} → {x.auroc:.3f}", axis=1)
    g["ΔAUROC (%95 GA)"] = g.apply(lambda x: f"{x.d_auroc:+.3f} ({x.d_auroc_lo:+.3f}, {x.d_auroc_hi:+.3f})", axis=1)
    g["PR-AUC iç → dış"] = g.apply(lambda x: f"{x.auprc_ic:.3f} → {x.auprc:.3f}", axis=1)
    g["ΔPR-AUC (%95 GA)"] = g.apply(lambda x: f"{x.d_auprc:+.3f} ({x.d_auprc_lo:+.3f}, {x.d_auprc_hi:+.3f})", axis=1)
    g["Kal. eğimi iç → dış"] = g.apply(lambda x: f"{x.cal_slope_ic:.2f} → {x.cal_slope:.2f}", axis=1)
    g["Kal. kesişimi iç → dış"] = g.apply(lambda x: f"{x.cal_intercept_ic:+.2f} → {x.cal_intercept:+.2f}", axis=1)
    return md(g[["Yön", "Model", "AUROC iç → dış", "ΔAUROC (%95 GA)", "PR-AUC iç → dış", "ΔPR-AUC (%95 GA)",
                 "Kal. eğimi iç → dış", "Kal. kesişimi iç → dış"]])


def t_update() -> str:
    u = pd.read_csv(R / "update_summary.csv")
    u = u[(u.model == "lgbm") & (u.oran.isin([0.0, 0.05, 0.10, 0.25, 1.0]))].copy()
    u["Yön"] = u.kaynak + "→" + u.hedef
    u["Hedef verisi"] = u.oran.map(lambda v: f"%{100 * v:.0f}")
    u["AUROC"] = u.apply(lambda x: f"{x.auroc_mean:.3f}" + (f" ± {x.auroc_std:.3f}" if pd.notna(x.auroc_std) else ""), axis=1)
    u["Kal. eğimi"] = u.apply(lambda x: f"{x.cal_slope_mean:.2f}", axis=1)
    u["Kal. kesişimi"] = u.apply(lambda x: f"{x.cal_intercept_mean:+.2f}", axis=1)
    u["Brier"] = u.brier_mean.map(lambda v: f"{v:.4f}")
    names = {"guncellemesiz": "Güncellemesiz", "hedefte_ic_model": "Hedefte iç model (referans)",
             "yeniden_kalibrasyon_kesisim": "Kesişim güncelleme", "yeniden_kalibrasyon_lojistik": "Lojistik yeniden kal.",
             "yalniz_hedef_egitim": "Yalnız hedefle eğitim", "kaynak+hedef_egitim": "Kaynak + hedef eğitim"}
    u["Yöntem"] = u.yontem.map(names)
    u = u.sort_values(["Yön", "yontem", "oran"])
    return md(u[["Yön", "Yöntem", "Hedef verisi", "AUROC", "Kal. eğimi", "Kal. kesişimi", "Brier"]])


def t_ablation() -> str:
    a = pd.read_csv(R / "ablation.csv")
    a["Yön"] = a.egitim + "→" + a.test
    a["AUROC"] = a.apply(lambda x: ci(x, "auroc"), axis=1)
    piv = a.pivot_table(index=["ablation", "model"], columns="Yön", values="AUROC", aggfunc="first").reset_index()
    piv["model"] = piv.model.map(MODEL_LABEL)
    order = list(dict.fromkeys(a.ablation))
    piv["_o"] = piv.ablation.map(order.index)
    piv = piv.sort_values(["_o", "model"]).drop(columns="_o")
    n = a.groupby("ablation").apply(lambda x: f"{int(x.n.iloc[0])}/{int(x.n_pos.iloc[0])}") if "n" in a else None
    return md(piv[["ablation", "model", "A→A", "A→B", "B→B", "B→A"]])


def t_domain() -> str:
    return md(pd.read_csv(R / "domain_classifier.csv").round(3))


def t_flow() -> str:
    return md(pd.read_csv(R / "cohort_flow.csv"))


def t_table1() -> str:
    return md(pd.read_csv(R / "eda_table1.csv"))


def t_subgroups(model="lgbm") -> str:
    s = pd.read_csv(R / "subgroups.csv")
    s = s[s.model == model].copy()
    s["Yön"] = s.egitim + "→" + s.test
    s["v"] = s.apply(lambda x: f"{x.auroc:.3f} ({x.auroc_lo:.3f}–{x.auroc_hi:.3f}); eğim {x.cal_slope:.2f}", axis=1)
    piv = s.pivot_table(index=["degisken", "grup"], columns="Yön", values="v", aggfunc="first").reset_index()
    return md(piv)


def t_lead() -> str:
    l = pd.read_csv(R / "lead_time_sensitivity.csv")
    l = l[l.model == "lgbm"].copy()
    l["Yön"] = l.egitim + "→" + l.test
    l["v"] = l.apply(lambda x: f"{x['duyarlilik@spec90']:.2f} (n+={x.n_pozitif})", axis=1)
    t = l.pivot_table(index="baslangic_saat", columns="Yön", values="v", aggfunc="first").reset_index()
    t["_o"] = t.baslangic_saat.str.split("-").str[0].astype(int)
    return md(t.sort_values("_o").drop(columns="_o"))


def t_controls() -> str:
    k1 = pd.read_csv(R / "control_sample_size.csv")
    k1["AUROC"] = k1.apply(lambda x: ci(x, "auroc"), axis=1)
    k1["Fark (küçültülmüş A'ya göre)"] = k1.apply(
        lambda x: "-" if pd.isna(x.d_auroc_vs_A_kucultulmus)
        else f"{x.d_auroc_vs_A_kucultulmus:+.3f} ({x.d_auroc_lo:+.3f}, {x.d_auroc_hi:+.3f})", axis=1)
    k2 = pd.read_csv(R / "control_strict.csv")
    k2["Yön"] = k2.kaynak + "→" + k2.hedef
    k2["Ana: iç → dış (açık)"] = k2.apply(lambda x: f"{x.ana_ic:.3f} → {x.ana_dis:.3f} ({x.ana_acik:.3f}; {x.ana_acik_lo:.3f}–{x.ana_acik_hi:.3f})", axis=1)
    k2["Saf fizyoloji: iç → dış (açık)"] = k2.apply(lambda x: f"{x.kati_ic:.3f} → {x.kati_dis:.3f} ({x.kati_acik:.3f}; {x.kati_acik_lo:.3f}–{x.kati_acik_hi:.3f})", axis=1)
    k2["Açık farkı"] = k2.apply(lambda x: f"{x.acik_farki:+.3f} ({x.acik_farki_lo:+.3f}, {x.acik_farki_hi:+.3f}); p={x.acik_farki_p:.2f}", axis=1)
    return ("**K1 – Örneklem büyüklüğü** (A, B'nin hasta/pozitif sayısına indirildi; 5 tekrarın ortalama tahmini)\n\n"
            + md(k1[["test", "model", "AUROC", "Fark (küçültülmüş A'ya göre)"]])
            + "\n\n**K2 – Saf fizyoloji** (6 temel vitali ölçülmüş hastalar; yalnızca değerler, eksiklik bilgisi yok)\n\n"
            + md(k2[["Yön", "tam_gozlenen_orani", "Ana: iç → dış (açık)", "Saf fizyoloji: iç → dış (açık)", "Açık farkı"]].round(3)))


def _nb(r, k):
    return f"{100 * r[k]:.2f} ({100 * r[k + '_lo']:.2f}, {100 * r[k + '_hi']:.2f})"


def t_dca() -> str:
    s = pd.read_csv(R / "dca_summary.csv")
    s["Test"] = s.hedef + " (dış: " + s.kaynak + "→" + s.hedef + ")"
    s["Eşik"] = s.esik.map(lambda v: f"%{100 * v:.0f}")
    cols = {"nf_lgbm_ic": "LightGBM iç", "nf_lr_simple_ic": "LR-basit iç", "nf_sirs_ic": "SIRS iç",
            "nf_lgbm_dis": "LightGBM dış", "nf_lgbm_dis_kesisim": "LightGBM dış + kesişim (%10)",
            "nf_herkese": "Herkese müdahale", "d_lgbm_ic_vs_varsayilan": "Δ LightGBM iç − en iyi varsayılan",
            "d_lgbm_ic_vs_lr_basit": "Δ LightGBM iç − LR-basit iç", "d_kesisim_vs_dis": "Δ kesişim güncelleme − dış"}
    for k, v in cols.items():
        s[v] = s.apply(lambda r: _nb(r, k), axis=1)
    return ("*Net fayda × 100 = 100 hastada, yanlış alarmların eşiğe göre ağırlıklandırılmış bedeli düşüldükten sonra "
            "kalan doğru tespit sayısı (%95 GA). Hiç kimseye müdahale = 0.*\n\n" + md(s[["Test", "Eşik", *cols.values()]]))


def t_transport() -> str:
    t = pd.read_csv(R / "transport_recipe.csv")
    t["Yön"] = t.kaynak + "→" + t.hedef
    t["Model"] = t.varyant.map({"ic_model": "Hedefin iç modeli", "ana": "Ana LightGBM", "eksiklik_yok": "Eksiklik özellikleri yok"})
    t["Adım"] = t.adim.map({"0_hedefte_ic_model": "Referans", "1_oldugu_gibi": "1. Olduğu gibi (kaynak eşiği)",
                            "2_yerel_esik": "2. Yerel eşik (etiketsiz)", "3_yerel_esik+kesisim": "3. + kesişim (%2 etiketli)"})
    t["AUROC test"] = t.apply(lambda x: ci(x, "auroc"), axis=1)
    t["AUROC hedef dev"] = t.auroc_hedef_dev.map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    t["Alarm/100 (hedef)"] = t.apply(lambda x: f"{x.alarm_per_100:.1f} ({x.alarm_per_100_lo:.1f}–{x.alarm_per_100_hi:.1f}) [{x.hedef_alarm_per_100:.1f}]", axis=1)
    t["Duyarlılık"] = t.apply(lambda x: ci(x, "sens", 2), axis=1)
    t["PPV"] = t.ppv.map(lambda v: f"{v:.3f}")
    t["Kal. kesişimi"] = t.cal_intercept.map(lambda v: f"{v:+.2f}")
    return ("*Alarm/100: testte gerçekleşen (%95 GA) [köşeli parantez: kaynakta %90 özgüllük eşiğinin ürettiği alarm yükü = hedeflenen]. "
            "AUROC hedef dev: hedef hastanenin model eğitiminde hiç kullanılmamış geliştirme hastalarında.*\n\n"
            + md(t[["Yön", "Model", "Adım", "AUROC test", "AUROC hedef dev", "Alarm/100 (hedef)", "Duyarlılık", "PPV", "Kal. kesişimi"]]))


def t_repeat() -> str:
    a = pd.read_csv(R / "repeat_splits.csv")
    a["Yön"] = a.egitim + "→" + a.test + a.ayar.map({"ic": " (iç)", "dis": " (dış)"})
    a["Model"] = a.model.map(MODEL_LABEL)
    a["AUROC ort. ± sd [min–maks]"] = a.apply(lambda x: f"{x.auroc_mean:.3f} ± {x.auroc_std:.3f} [{x.auroc_min:.3f}–{x.auroc_max:.3f}]", axis=1)
    a["Ana bölme"] = a.auroc_ana_bolme.map(lambda v: f"{v:.3f}")
    a["Kal. eğimi ort."] = a.cal_slope_mean.map(lambda v: f"{v:.2f}")
    piv = a.pivot_table(index="Model", columns="Yön", values="AUROC ort. ± sd [min–maks]", aggfunc="first")
    piv = piv.reindex([MODEL_LABEL[m] for m in MODEL_LABEL if MODEL_LABEL[m] in piv.index])
    g = pd.read_csv(R / "repeat_gaps.csv")
    g["Model"] = g.model.map(MODEL_LABEL)
    g["Ortalama ± sd [min–maks]"] = g.apply(lambda x: f"{x.ortalama:+.3f} ± {x.sd:.3f} [{x['min']:+.3f}, {x.maks:+.3f}]", axis=1)
    g["Negatif olan bölme"] = g.apply(lambda x: f"{x.n_negatif}/{x.n_bolme}", axis=1)
    g = g[g.model.isin(["lr_simple", "lr_full", "lgbm", "grud"])]
    return (f"**{int(a.n_bolme.max())} farklı dev/test bölmesinde AUROC** (her bölmede LR ve LightGBM ayarları yeniden aranmıştır)\n\n"
            + piv.reset_index().to_markdown(index=False)
            + "\n\n**Bölme başına taşınabilirlik açığı, asimetri ve LR-basit'e göre fark**\n\n"
            + md(g[["Model", "olcu", "Ortalama ± sd [min–maks]", "Negatif olan bölme"]]))


def t_repeat_ablation() -> str:
    a = pd.read_csv(R / "repeat_ablation_summary.csv")
    vl = {"ana": "Ana", "eksiklik_yok": "Eksiklik yok", "yalniz_eksiklik": "Yalnız eksiklik"}
    a["Model / varyant"] = a.model.map(MODEL_LABEL) + " · " + a.varyant.map(vl)
    a["v"] = a.apply(lambda x: f"{x.ortalama:.3f} ± {x.sd:.3f}" + (
        "" if pd.isna(x.get("fark_vs_ana_ort")) else
        f" (Δ {x.fark_vs_ana_ort:+.3f}; {int(x.fark_pozitif_bolme)}/{int(x.n_bolme)} bölmede +)"), axis=1)
    piv = a.pivot_table(index="Model / varyant", columns="olcu", values="v", aggfunc="first").reset_index()
    cols = ["Model / varyant", "A->A (ic)", "B->B (ic)", "A->B (dis)", "B->A (dis)", "kayip (iki yon ort.)"]
    return ("**10 bölmede eksiklik ablation'ları** (AUROC ort. ± sd; Δ: aynı bölmede ana modele göre fark, "
            "kayıp = iç − dış aynı test hastalarında)\n\n" + md(piv[[c for c in cols if c in piv.columns]]))


def write_all():
    parts = [("Kohort akışı", t_flow), ("Tablo 1", t_table1), ("Ana sonuçlar", t_main),
             ("Taşınabilirlik farkı", t_gap), ("Güncelleme (LightGBM)", t_update), ("Ablation (AUROC, %95 GA)", t_ablation),
             ("Hastane sınıflandırıcısı", t_domain), ("Kontrol deneyleri", t_controls), ("Alt gruplar (LightGBM)", t_subgroups),
             ("Başlangıç zamanına göre duyarlılık (LightGBM)", t_lead), ("Karar eğrisi analizi (net fayda × 100)", t_dca),
             ("Taşınabilirlik reçetesi (LightGBM, %90 özgüllük alarm yükü)", t_transport),
             ("Tekrarlı bölme (sağlamlık)", t_repeat), ("Tekrarlı bölmede eksiklik ablation'ları", t_repeat_ablation)]
    txt = []
    for title, f in parts:
        try:
            txt.append(f"## {title}\n\n{f()}\n")
        except FileNotFoundError:
            txt.append(f"## {title}\n\n(henüz üretilmedi)\n")
    (ROOT / "results" / "ozet_tablolar.md").write_text("\n".join(txt), encoding="utf8")
    print("results/ozet_tablolar.md yazildi")


if __name__ == "__main__":
    write_all()
