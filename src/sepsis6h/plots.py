"""Rapor sekilleri (results/figures)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .experiments import MODEL_LABEL

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
C_INT, C_EXT, C_POOL = "#2a6f97", "#c44536", "#7a7a7a"
HOSP_C = {"A": "#2a6f97", "B": "#e09f3e"}


def _save(fig, res, name):
    fig.tight_layout()
    fig.savefig(res / "figures" / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig_missingness(res):
    s = pd.read_csv(res / "tables" / "shift_variables.csv")
    s = s[s.tur != "demografik"].sort_values("olculme_orani_A")
    fig, ax = plt.subplots(figsize=(6.5, 7))
    y = np.arange(len(s))
    ax.barh(y - 0.2, 100 * s.olculme_orani_A, 0.4, color=HOSP_C["A"], label="Hastane A")
    ax.barh(y + 0.2, 100 * s.olculme_orani_B, 0.4, color=HOSP_C["B"], label="Hastane B")
    ax.set_yticks(y, s.degisken)
    ax.set_xlabel("İlk 6 saatte en az bir kez ölçülen hasta (%)")
    ax.legend(loc="lower right")
    ax.set_title("Ölçüm sıklığı hastaneler arasında farklı")
    _save(fig, res, "fig1_olcum_oranlari")


def _curves(ax_roc, ax_pr, preds, model, target):
    src = "B" if target == "A" else "A"
    for ts, col, lab in ((target, C_INT, f"İç ({target}→{target})"), (src, C_EXT, f"Dış ({src}→{target})"),
                         ("AB", C_POOL, f"Birleşik (AB→{target})")):
        s = preds.query("split=='test' and hospital==@target and train_set==@ts and model==@model")
        fpr, tpr, _ = roc_curve(s.y, s.p)
        pr, rc, _ = precision_recall_curve(s.y, s.p)
        ls = "--" if ts == "AB" else "-"
        ax_roc.plot(fpr, tpr, color=col, ls=ls, label=lab)
        ax_pr.plot(rc, pr, color=col, ls=ls, label=lab)
    ax_roc.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
    ax_pr.axhline(s.y.mean(), color="k", lw=0.6, ls=":")
    ax_roc.set(xlabel="1 − özgüllük", ylabel="Duyarlılık", title=f"ROC — test: Hastane {target}")
    ax_pr.set(xlabel="Duyarlılık", ylabel="PPV", title=f"PR — test: Hastane {target}")
    ax_roc.legend(loc="lower right")


def fig_roc_pr(res, model="lgbm"):
    preds = pd.read_parquet(res / "predictions" / "main.parquet")
    fig, ax = plt.subplots(2, 2, figsize=(8, 7))
    for i, t in enumerate(("A", "B")):
        _curves(ax[i, 0], ax[i, 1], preds, model, t)
    fig.suptitle(f"{MODEL_LABEL[model]}: iç, dış ve birleşik doğrulama", y=1.01)
    _save(fig, res, f"fig2_roc_pr_{model}")


def _reliability(ax, y, p, color, label, bins=10):
    order = np.argsort(p)
    xs, ys = [], []
    for ch in np.array_split(order, bins):
        xs.append(p[ch].mean())
        ys.append(y[ch].mean())
    ax.plot(xs, ys, "o-", color=color, ms=3, label=label)


def fig_calibration(res):
    preds = pd.read_parquet(res / "predictions" / "main.parquet")
    models = ["lr_simple", "lgbm", "grud"]
    fig, ax = plt.subplots(2, len(models), figsize=(10, 6.4))
    for i, t in enumerate(("A", "B")):
        src = "B" if t == "A" else "A"
        for j, m in enumerate(models):
            a = ax[i, j]
            lim = 0
            for ts, col, lab in ((t, C_INT, f"İç ({t}→{t})"), (src, C_EXT, f"Dış ({src}→{t})")):
                s = preds.query("split=='test' and hospital==@t and train_set==@ts and model==@m")
                _reliability(a, s.y.to_numpy(), s.p.to_numpy(), col, lab)
                lim = max(lim, np.quantile(s.p, 0.99), s.y.mean() * 4)
            lim = min(1, lim * 1.1)
            a.plot([0, lim], [0, lim], "k:", lw=0.7)
            a.set(xlim=(0, lim), ylim=(0, lim), title=f"{MODEL_LABEL[m]} — test {t}",
                  xlabel="Tahmin edilen risk", ylabel="Gözlenen oran")
            a.legend(loc="upper left")
    _save(fig, res, "fig3_kalibrasyon")


def fig_transport(res):
    r = pd.read_csv(res / "tables" / "main_results.csv")
    r = r[r.egitim != "AB"]
    models = [m for m in MODEL_LABEL if m in set(r.model)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, metric in enumerate(("auroc", "auprc")):
        a = ax[k]
        for i, t in enumerate(("A", "B")):
            for j, m in enumerate(models):
                for setting, col, off in (("ic", C_INT, -0.12), ("dis", C_EXT, 0.12)):
                    row = r[(r.test == t) & (r.model == m) & (r.ayar == setting)]
                    if row.empty:
                        continue
                    row = row.iloc[0]
                    x = j + off + i * (len(models) + 1)
                    a.errorbar(x, row[metric], yerr=[[row[metric] - row[f"{metric}_lo"]], [row[f"{metric}_hi"] - row[metric]]],
                               fmt="o", color=col, ms=4, capsize=2,
                               label=("İç doğrulama" if setting == "ic" else "Dış doğrulama") if (i == 0 and j == 0) else None)
        ticks = [j + i * (len(models) + 1) for i in range(2) for j in range(len(models))]
        a.set_xticks(ticks, [MODEL_LABEL[m] for _ in range(2) for m in models], rotation=60)
        a.set_title(f"{'AUROC' if metric == 'auroc' else 'PR-AUC'} (sol: test A, sağ: test B)")
        if metric == "auprc":
            for i, t in enumerate(("A", "B")):
                prev = r[r.test == t].prev.iloc[0]
                a.hlines(prev, i * (len(models) + 1) - 0.4, i * (len(models) + 1) + len(models) - 0.6,
                         colors="k", linestyles=":", lw=0.8)
            a.text(0, r[r.test == "A"].prev.iloc[0] * 1.08, "prevalans", fontsize=7)
        else:
            a.axhline(0.5, color="k", lw=0.6, ls=":")
    ax[0].legend()
    _save(fig, res, "fig4_tasinabilirlik")


def fig_update(res):
    u = pd.read_csv(res / "tables" / "update_summary.csv")
    u = u[u.model == "lgbm"]
    methods = {"yeniden_kalibrasyon_kesisim": "Kesişim güncelleme", "yeniden_kalibrasyon_lojistik": "Lojistik yeniden kalibrasyon",
               "yalniz_hedef_egitim": "Yalnız hedef verisiyle eğitim", "kaynak+hedef_egitim": "Kaynak + hedef eğitim"}
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    for i, (src, tgt) in enumerate((("A", "B"), ("B", "A"))):
        s = u[(u.kaynak == src) & (u.hedef == tgt)]
        for j, metric in enumerate(("auroc", "cal_slope")):
            a = ax[i, j]
            base = s[s.yontem == "guncellemesiz"][f"{metric}_mean"].item()
            intl = s[s.yontem == "hedefte_ic_model"][f"{metric}_mean"].item()
            a.axhline(base, color=C_EXT, ls=":", label="Güncellemesiz dış model")
            a.axhline(intl, color=C_INT, ls="--", label="Hedefte iç model (tüm veri)")
            for mth, lab in methods.items():
                ss = s[s.yontem == mth].sort_values("oran")
                a.errorbar(100 * ss.oran, ss[f"{metric}_mean"], yerr=ss[f"{metric}_std"].fillna(0), marker="o", ms=3,
                           capsize=2, label=lab)
            a.set_xscale("log")
            a.set_xticks([2, 5, 10, 25, 50, 100], ["2", "5", "10", "25", "50", "100"])
            a.set(xlabel=f"Kullanılan hedef ({tgt}) geliştirme verisi (%)",
                  ylabel="AUROC" if metric == "auroc" else "Kalibrasyon eğimi", title=f"{src}→{tgt}")
            if metric == "cal_slope":
                a.axhline(1, color="k", lw=0.6)
                a.set_ylim(-1, 2.5)
    ax[0, 0].legend(fontsize=7)
    _save(fig, res, "fig5_guncelleme")


ABL_LABEL = {"ana": "Ana model", "eksiklik_yok": "Eksiklik yok", "yalniz_eksiklik": "Yalnız eksiklik",
             "yalniz_vital": "Yalnız vital", "hastane_vekili_ekli": "+ Ünite (vekil)", "pencere_3s": "Pencere 3 s",
             "pencere_12s": "Pencere 12 s", "ufuk_24s": "Ufuk 24 s", "ufuk_tum_yatis": "Ufuk tüm yatış",
             "bosluk_6s": "6 s boşluk", "gec_sepsis_dislanir": "Geç sepsis dışlanır"}


def fig_ablation(res):
    a = pd.read_csv(res / "tables" / "ablation.csv")
    a = a[a.model == "lgbm"]
    order = list(dict.fromkeys(a.ablation))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for i, t in enumerate(("A", "B")):
        src = "B" if t == "A" else "A"
        for k, (ts, col, lab) in enumerate(((t, C_INT, f"İç ({t}→{t})"), (src, C_EXT, f"Dış ({src}→{t})"))):
            s_ = a[(a.test == t) & (a.egitim == ts)].set_index("ablation").reindex(order)
            x = np.arange(len(order)) + (k - 0.5) * 0.3
            ax[i].errorbar(x, s_.auroc, yerr=[s_.auroc - s_.auroc_lo, s_.auroc_hi - s_.auroc], fmt="o", color=col,
                           capsize=2, ms=4, label=lab)
        ax[i].axhline(a[(a.ablation == "ana") & (a.test == t) & (a.egitim == t)].auroc.item(), color=C_INT, lw=0.6, ls="--")
        ax[i].axhline(a[(a.ablation == "ana") & (a.test == t) & (a.egitim == src)].auroc.item(), color=C_EXT, lw=0.6, ls="--")
        ax[i].set_xticks(np.arange(len(order)), [ABL_LABEL.get(o, o) for o in order], rotation=40, ha="right")
        ax[i].set_title(f"Test: Hastane {t}")
        ax[i].legend(loc="lower left")
    ax[0].set_ylabel("AUROC (%95 GA)")
    fig.suptitle("LightGBM ablation ve duyarlılık analizleri (kesikli çizgi: ana model)", y=1.02)
    _save(fig, res, "fig6_ablation")


def fig_subgroups(res, model="lgbm"):
    s = pd.read_csv(res / "tables" / "subgroups.csv")
    s = s[s.model == model]
    s["etiket"] = s.degisken + ": " + s.grup.astype(str)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
    for i, t in enumerate(("A", "B")):
        a = ax[i]
        labels = list(dict.fromkeys(s[s.test == t].etiket))
        for setting, col, off in (("ic", C_INT, -0.15), ("dis", C_EXT, 0.15)):
            ss = s[(s.test == t) & (s.ayar == setting)].set_index("etiket").reindex(labels)
            y = np.arange(len(labels)) + off
            a.errorbar(ss.auroc, y, xerr=[ss.auroc - ss.auroc_lo, ss.auroc_hi - ss.auroc], fmt="o", color=col,
                       ms=3, capsize=2, label="İç" if setting == "ic" else "Dış")
        a.set_yticks(np.arange(len(labels)), [f"{l} (n+={int(n)})" for l, n in
                                              zip(labels, s[(s.test == t) & (s.ayar == 'ic')].set_index('etiket').reindex(labels).n_pos)])
        a.set_title(f"{MODEL_LABEL[model]} — test: Hastane {t}")
        a.set_xlabel("AUROC (%95 GA)")
        a.invert_yaxis()
    ax[0].legend()
    _save(fig, res, "fig7_altgruplar")


def fig_shap(res, top=20):
    s = pd.read_csv(res / "tables" / "shap_importance.csv")
    s["max"] = s[["shap_A", "shap_B"]].max(1)
    s = s.nlargest(top, "max").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s.shap_A, 0.4, color=HOSP_C["A"], label="A'da eğitilen model")
    ax.barh(y - 0.2, s.shap_B, 0.4, color=HOSP_C["B"], label="B'de eğitilen model")
    ax.set_yticks(y, s.ozellik)
    ax.set_xlabel("Ortalama |SHAP|")
    ax.legend(loc="lower right")
    ax.set_title("En önemli özellikler: A ve B modelleri")
    _save(fig, res, "fig8_shap")


def fig_lead(res):
    l = pd.read_csv(res / "tables" / "lead_time_sensitivity.csv")
    l = l[l.model == "lgbm"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = list(dict.fromkeys(l.baslangic_saat))
    for k, (ts, t) in enumerate((("A", "A"), ("A", "B"), ("B", "B"), ("B", "A"))):
        s = l[(l.egitim == ts) & (l.test == t)].set_index("baslangic_saat").reindex(bins)
        ax.plot(np.arange(len(bins)), s["duyarlilik@spec90"], "o-", label=f"{ts}→{t}",
                color=C_INT if ts == t else C_EXT, ls="-" if t == "A" else "--")
    ax.set_xticks(np.arange(len(bins)), [f"{b}. saat" for b in bins])
    ax.set_ylabel("Duyarlılık (kaynakta %90 özgüllük eşiği)")
    ax.set_xlabel("Sepsis başlangıcı")
    ax.legend()
    ax.set_title("LightGBM: sepsis başlangıç zamanına göre duyarlılık (grup başına 18–59 pozitif)")
    _save(fig, res, "fig9_baslangic_zamani")


C_LR = HOSP_C["B"]
DCA_STYLE = {  # strateji: (etiket, renk, cizgi turu, kalinlik)
    "lgbm_ic": ("LightGBM (iç)", C_INT, "-", 2.0),
    "lr_simple_ic": ("LR-basit (iç)", C_LR, "-", 2.0),
    "lgbm_dis": ("LightGBM (dış)", C_EXT, "-", 2.0),
    "lgbm_dis_kesisim": ("LightGBM (dış + %10 hedefle kesişim güncelleme)", C_EXT, "--", 2.0),
    "herkese": ("Herkese müdahale", C_POOL, ":", 1.5),
}


def fig_dca(res):
    c = pd.read_csv(res / "tables" / "dca_curves.csv")
    sm = pd.read_csv(res / "tables" / "dca_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for i, t in enumerate(("A", "B")):
        a, s = ax[i], c[c.hedef == t]
        src = s.kaynak.iloc[0]
        top = 100 * s[s.strateji == "lgbm_ic"].net_fayda.max()
        for k, (lab, col, ls, lw) in DCA_STYLE.items():
            ss = s[s.strateji == k]
            lab = lab.replace("(iç)", f"(iç, {t}→{t})").replace("(dış", f"(dış, {src}→{t}")
            a.plot(100 * ss.esik, 100 * ss.net_fayda, color=col, ls=ls, lw=lw, label=lab)
        a.axhline(0, color="k", lw=0.8, label="Hiç kimseye müdahale")
        a.set_ylim(-0.15 * top, 1.1 * top)
        a.set_xlim(0, 20)
        prev = sm[sm.hedef == t].prevalans.iloc[0]
        a.set(xlabel="Eşik olasılığı (%): bu riskin üstündeki hastaya müdahale",
              ylabel="Net fayda (100 hastada net doğru tespit)", title=f"Test: Hastane {t} (prevalans %{100 * prev:.1f})")
    ax[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Karar eğrisi analizi: model, varsayılan stratejilerden ne kadar yararlı?", y=1.02)
    _save(fig, res, "fig10_karar_egrisi")


def fig_repeat(res):
    raw = pd.read_csv(res / "tables" / "repeat_splits_raw.csv")
    main = pd.read_csv(res / "tables" / "main_results.csv")
    dirs = [("A", "A"), ("B", "B"), ("A", "B"), ("B", "A")]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    for j, (m, col) in enumerate((("lgbm", C_INT), ("lr_simple", C_LR))):
        for k, (e, t) in enumerate(dirs):
            v = raw[(raw.model == m) & (raw.egitim == e) & (raw.test == t)].auroc
            x = k + (j - 0.5) * 0.32
            jit = np.linspace(-0.07, 0.07, len(v))
            a.scatter(x + jit, v, s=14, color=col, alpha=0.55, lw=0, label=MODEL_LABEL[m] + " (10 bölme)" if k == 0 else None)
            a.hlines(v.mean(), x - 0.12, x + 0.12, color=col, lw=2)
            mv = main[(main.model == m) & (main.egitim == e) & (main.test == t)].auroc.item()
            a.scatter(x, mv, marker="D", s=30, facecolor="white", edgecolor=col, lw=1.5, zorder=3,
                      label="Ana bölme (raporlanan)" if (k == 0 and j == 0) else None)
    a.set_xticks(range(4), [f"{e}→{t}\n({'iç' if e == t else 'dış'})" for e, t in dirs])
    a.axhline(0.5, color="k", lw=0.6, ls=":")
    a.set(ylabel="Test AUROC", title="Bölmeye göre AUROC (çizgi: 10 bölmenin ortalaması)")
    a.legend(fontsize=7, loc="lower left")
    b = ax[1]
    w = raw[raw.model == "lgbm"].pivot_table(index="bolme_tohumu", columns=["egitim", "test"], values="auroc")
    g_ab, g_ba = w[("A", "B")] - w[("B", "B")], w[("B", "A")] - w[("A", "A")]
    for s in w.index:
        b.plot([0, 1], [g_ab[s], g_ba[s]], color=C_POOL, lw=1, alpha=0.7, marker="o", ms=4)
    mm = main[main.model == "lgbm"].set_index(["egitim", "test"]).auroc
    b.plot([0, 1], [mm["A", "B"] - mm["B", "B"], mm["B", "A"] - mm["A", "A"]], color=C_EXT, lw=2, marker="D", ms=6,
           label="Ana bölme")
    b.axhline(0, color="k", lw=0.8)
    b.set_xticks([0, 1], ["A→B açığı\n(hedef B)", "B→A açığı\n(hedef A)"])
    b.set_xlim(-0.3, 1.3)
    b.set(ylabel="ΔAUROC (dış − iç, aynı test hastaları)", title="LightGBM: taşınabilirlik açığı, bölme başına")
    b.legend(fontsize=7, loc="lower left")
    _save(fig, res, "fig11_tekrarli_bolme")


def all_figures(res):
    for f in (fig_missingness, fig_roc_pr, fig_calibration, fig_transport, fig_update, fig_ablation,
              fig_subgroups, fig_shap, fig_lead, fig_dca, fig_repeat):
        try:
            f(res)
            print(f"[fig] {f.__name__} tamam")
        except FileNotFoundError as e:
            print(f"[fig] {f.__name__} atlandi: {e}")
