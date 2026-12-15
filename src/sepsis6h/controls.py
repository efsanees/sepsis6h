"""Kontrol deneyleri (savunmada sorulabilecek alternatif aciklamalar icin).

K1 - Orneklem buyuklugu: B'nin gelistirme verisinde A'dakinden cok daha az pozitif var.
     A'yi B'nin hasta ve pozitif sayisina indirip (5 tekrar) ayni karsilastirma yapilir.
     B->A dususu yalnizca az veriden kaynaklaniyorsa, kucultulmus A modeli de B modeli gibi
     zayif olmalidir.
K2 - Eksiklik bilgisi tamamen disarida: yalnizca alti temel vitali (HR, O2Sat, SBP, MAP,
     Resp, Temp) ilk 6 saatte en az bir kez olculmus hastalar; ozellikler yalnizca bu
     vitallerin son/ortalama/min/maks degerleri + yas + cinsiyet. Hicbir eksik deger, doldurma
     veya olcum sayisi yoktur. Ic-dis farki (tasinabilirlik acigi) ana modelle ayni hastalarda
     eslestirilmis bootstrap ile karsilastirilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as mt
from .config import HOSPITALS
from .experiments import Context, factory, log_run, save_table, sets
from .models import CVEnsemble, LGBMModel

CORE_VITALS = ["HR", "O2Sat", "SBP", "MAP", "Resp", "Temp"]
STRICT_COLS = [f"{v}__{s}" for v in CORE_VITALS for s in ("last", "mean", "min", "max")] + ["Age", "Gender"]


def _lgbm_params(tuned_ts: dict) -> dict:
    return {k: v for k, v in tuned_ts["lgbm"].items() if k not in ("best_iter", "cv_logloss")}


def _main_lgbm_test(ctx: Context) -> pd.DataFrame:
    p = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    return p[(p.split == "test") & (p.model == "lgbm")]


def control_sample_size(ctx: Context, tuned: dict, reps: int = 5) -> pd.DataFrame:
    d, _ = ctx.data()
    dev, test = sets(d)
    fcfg, nb, seed = ctx.cfg["features"], ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"]
    A, yA = dev["A"], dev["A"].y
    npos_B, n_B = int(dev["B"].y.sum()), len(dev["B"])
    preds = {h: [] for h in HOSPITALS}
    per_rep = []
    for rep in range(reps):
        rng = np.random.default_rng(100 + rep)
        pos = rng.choice(np.flatnonzero(yA == 1), npos_B, replace=False)
        neg_all = np.flatnonzero(yA == 0)
        neg = rng.choice(neg_all, min(len(neg_all), n_B - npos_B), replace=False)
        sub = A.subset(np.sort(np.concatenate([pos, neg])))
        ens = CVEnsemble(factory("lgbm", ctx.cfg, fcfg, tuned["A"], d.groups), ctx.cfg["cv_folds"], seed + rep).fit(sub)
        for h in HOSPITALS:
            p = ens.predict(test[h])
            preds[h].append(p)
            per_rep.append({"tekrar": rep, "test": h, "n_egitim": len(sub), "pozitif_egitim": int(sub.y.sum()),
                            "auroc": mt.auroc(test[h].y, p), "auprc": mt.auprc(test[h].y, p)})
    save_table(ctx, pd.DataFrame(per_rep), "control_sample_size_reps")
    main = _main_lgbm_test(ctx)
    rows = []
    for h in HOSPITALS:
        m = main[main.hospital == h].pivot(index="patient_id", columns="train_set", values="p").loc[test[h].meta.index]
        P = {"A_kucultulmus": np.mean(preds[h], 0), "A_tam": m["A"].to_numpy(), "B": m["B"].to_numpy()}
        r = mt.bootstrap(test[h].y, P, nb, seed, ref="A_kucultulmus")
        r.insert(0, "test", h)
        rows.append(r)
    res = pd.concat(rows, ignore_index=True)
    keep = ["test", "model", "n", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi",
            "d_auroc_vs_A_kucultulmus", "d_auroc_lo", "d_auroc_hi", "d_auroc_p"]
    res = res[keep]
    save_table(ctx, res, "control_sample_size")
    print(pd.DataFrame(per_rep).groupby("test")[["auroc", "auprc"]].agg(["mean", "std"]).round(3))
    print(res.round(3).to_string(index=False))
    return res


def _paired_gap(y, p_int, p_ext, q_int, q_ext, n_boot, seed):
    """Ayni hastalarda: ana model acigi g1 = AUROC(ic) - AUROC(dis), kati model acigi g2, ve g1 - g2."""
    rng = np.random.default_rng(seed)
    N, g1, g2 = len(y), [], []
    for _ in range(n_boot):
        i = rng.integers(0, N, N)
        yb = y[i]
        if yb.sum() == 0:
            continue
        g1.append(mt.auroc(yb, p_int[i]) - mt.auroc(yb, p_ext[i]))
        g2.append(mt.auroc(yb, q_int[i]) - mt.auroc(yb, q_ext[i]))
    g1, g2 = np.array(g1), np.array(g2)
    ci = lambda a: np.nanpercentile(a, [2.5, 97.5])
    return ci(g1), ci(g2), ci(g1 - g2), min(1.0, 2 * min(((g1 - g2) <= 0).mean(), ((g1 - g2) >= 0).mean()))


def control_strict(ctx: Context, tuned: dict) -> pd.DataFrame:
    d, _ = ctx.data()
    tab = d.tab
    cc = np.all([(tab[f"{v}__count"] > 0).to_numpy() for v in CORE_VITALS], axis=0)
    dcc = d.where(cc)
    assert not dcc.tab[STRICT_COLS].isna().any().any(), "kati ozelliklerde eksik deger olmamali"
    dev, test = sets(dcc)
    nb, seed, es = ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"], ctx.cfg["early_stop_frac"]
    strict = {}
    for ts in HOSPITALS:
        p = _lgbm_params(tuned[ts])
        ens = CVEnsemble(lambda s, p=p: LGBMModel(STRICT_COLS, p, early_stop_frac=es, seed=s),
                         ctx.cfg["cv_folds"], seed).fit(dev[ts])
        for h in HOSPITALS:
            strict[(ts, h)] = ens.predict(test[h])
    main = _main_lgbm_test(ctx)
    rows = []
    for h in HOSPITALS:
        src = "B" if h == "A" else "A"
        ids = test[h].meta.index
        y = test[h].y
        m = main[main.hospital == h].pivot(index="patient_id", columns="train_set", values="p").loc[ids]
        mi, me = m[h].to_numpy(), m[src].to_numpy()
        si, se = strict[(h, h)], strict[(src, h)]
        c1, c2, cd, pval = _paired_gap(y, mi, me, si, se, nb, seed)
        a = lambda p: mt.auroc(y, p)
        rows.append({"hedef": h, "kaynak": src, "tam_gozlenen_orani": cc[(d.meta.hospital == h).to_numpy()].mean(),
                     "n_test": len(y), "pozitif_test": int(y.sum()),
                     "ana_ic": a(mi), "ana_dis": a(me), "ana_acik": a(mi) - a(me), "ana_acik_lo": c1[0], "ana_acik_hi": c1[1],
                     "kati_ic": a(si), "kati_dis": a(se), "kati_acik": a(si) - a(se), "kati_acik_lo": c2[0], "kati_acik_hi": c2[1],
                     "acik_farki": (a(mi) - a(me)) - (a(si) - a(se)), "acik_farki_lo": cd[0], "acik_farki_hi": cd[1],
                     "acik_farki_p": pval})
    res = pd.DataFrame(rows)
    save_table(ctx, res, "control_strict")
    print(res.round(3).T.to_string())
    return res


def stage_controls(ctx: Context, tuned: dict):
    k1 = control_sample_size(ctx, tuned)
    k2 = control_strict(ctx, tuned)
    log_run(ctx, "controls", {
        "K1_Akucuk_testA": k1.query("test=='A' and model=='A_kucultulmus'").auroc.item(),
        "K2_kati_acik_hedefA": k2.query("hedef=='A'").kati_acik.item()})
