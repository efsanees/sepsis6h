"""Ek analizler: karar egrisi (klinik fayda), tekrarli bolme (saglamlik), tasinabilirlik receti.

D1 - Karar egrisi analizi: ana test tahminlerinden net fayda; ic model, dis model ve
     hedefin %10'uyla kesisimi guncellenmis dis model, "herkese / hic kimseye mudahale"
     stratejileriyle karsilastirilir.
D2 - Tekrarli bolme: dev/test bolmesi farkli tohumlarla yeniden yapilir. Her bolmede LR ve
     LightGBM ayarlari o bolmenin dev verisinde yeniden aranir (GRU-D ayarlari ana aramadan
     sabit). Ana bulgularin (ic AUROC, iki yondeki tasinabilirlik acigi, asimetri) tek bir
     bolmeye bagli olup olmadigini gosterir; bootstrap GA'larinin yansitmadigi egitim
     varyansini da icerir.
D3 - Tasinabilirlik receti: kaynak modelin hedefte nasil kullanilacagi adim adim sinanir:
     (1) oldugu gibi, kaynak esigiyle; (2) esik hedefin ETIKETSIZ skor dagilimindan, kaynaktaki
     alarm yukunu koruyacak sekilde secilir; (3) ayrica hedefin %2'siyle kesisim guncellenir.
     Ana model ile eksiklik ozellikleri cikarilmis model karsilastirilir. Eksiklik-yok
     varyanti onceden, mekanizmaya dayanarak (hastaneye ozgu test isteme davranisi) secilmistir;
     test sonucuna ek olarak hedef hastanenin hic kullanilmamis dev hastalarinda da raporlanir.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import metrics as mt
from .cohort import split_dev_test
from .config import HOSPITALS
from .experiments import MODELS, Context, _recal, factory, log_run, save_table, sets
from .features import SIMPLE_CLINICAL, Data, select_columns
from .models import CVEnsemble, tune_lgbm, tune_lr

OTHER = {"A": "B", "B": "A"}


def _strat_sample(y, frac, rng):
    return np.concatenate([rng.choice(np.flatnonzero(y == c), max(2, int(round(frac * (y == c).sum()))), replace=False)
                           for c in (0, 1)])


def _get(preds, train_set, model, split, hospital, ids):
    s = preds[(preds.train_set == train_set) & (preds.model == model) & (preds.split == split) & (preds.hospital == hospital)]
    return s.set_index("patient_id").loc[ids, "p"].to_numpy()


# ============================================================================ D1 karar egrisi
DCA_LABEL = {"lgbm_ic": "LightGBM (iç)", "lgbm_dis": "LightGBM (dış)",
             "lgbm_dis_kesisim": "LightGBM (dış + kesişim güncelleme)", "lr_simple_ic": "LR-basit (iç)",
             "sirs_ic": "SIRS (iç)", "herkese": "Herkese müdahale", "hic": "Hiç kimseye müdahale"}


def stage_dca(ctx: Context):
    dc = ctx.cfg.get("dca", {})
    lo, hi, step = dc.get("thresholds", [0.005, 0.20, 0.005])
    pts = np.round(np.arange(lo, hi + 1e-9, step), 4)
    key = np.array(dc.get("key_thresholds", [0.02, 0.05, 0.10]))
    frac, reps = dc.get("recal_frac", 0.10), dc.get("recal_reps", 5)
    nb, seed = ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"]
    preds = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    d, _ = ctx.data()
    dev, test = sets(d)
    curves, summ = [], []
    for tgt in HOSPITALS:
        src, ids, y = OTHER[tgt], test[tgt].meta.index, test[tgt].y
        P = {"lgbm_ic": _get(preds, tgt, "lgbm", "test", tgt, ids), "lgbm_dis": _get(preds, src, "lgbm", "test", tgt, ids),
             "lr_simple_ic": _get(preds, tgt, "lr_simple", "test", tgt, ids), "sirs_ic": _get(preds, tgt, "sirs", "test", tgt, ids)}
        p_dev, yd = _get(preds, src, "lgbm", "dev", tgt, dev[tgt].meta.index), dev[tgt].y
        recal = []
        for rep in range(reps):
            idx = _strat_sample(yd, frac, np.random.default_rng(1000 * rep + int(frac * 100)))
            recal.append(_recal(yd[idx], p_dev[idx], P["lgbm_dis"], "kesisim"))

        def nbs(yy, ii, t):
            out = {k: mt.net_benefit(yy, v[ii], t) for k, v in P.items()}
            out["lgbm_dis_kesisim"] = np.mean([mt.net_benefit(yy, r[ii], t) for r in recal], 0)
            out["herkese"], out["hic"] = mt.net_benefit_treat_all(yy, t), np.zeros(len(t))
            return out

        allidx = np.arange(len(y))
        for k, v in nbs(y, allidx, pts).items():
            curves.append(pd.DataFrame({"hedef": tgt, "kaynak": src, "strateji": k, "esik": pts, "net_fayda": v}))
        rng = np.random.default_rng(seed)
        B = []
        for _ in range(nb):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0:
                continue
            B.append(nbs(y[i], i, key))
        point = nbs(y, allidx, key)
        default = np.maximum(point["herkese"], point["hic"])
        for j, t in enumerate(key):
            row = {"hedef": tgt, "kaynak": src, "esik": t, "prevalans": y.mean()}
            for k in list(P) + ["lgbm_dis_kesisim", "herkese"]:
                bs = np.array([b[k][j] for b in B])
                row[f"nf_{k}"], (row[f"nf_{k}_lo"], row[f"nf_{k}_hi"]) = point[k][j], np.percentile(bs, [2.5, 97.5])
            for a, b_, name in (("lgbm_ic", None, "d_lgbm_ic_vs_varsayilan"), ("lgbm_ic", "lr_simple_ic", "d_lgbm_ic_vs_lr_basit"),
                                ("lgbm_dis_kesisim", "lgbm_dis", "d_kesisim_vs_dis")):
                if b_ is None:
                    diff = np.array([bb[a][j] - max(bb["herkese"][j], 0.0) for bb in B])
                    row[name] = point[a][j] - default[j]
                else:
                    diff = np.array([bb[a][j] - bb[b_][j] for bb in B])
                    row[name] = point[a][j] - point[b_][j]
                row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(diff, [2.5, 97.5])
            summ.append(row)
    cur = pd.concat(curves, ignore_index=True)
    save_table(ctx, cur, "dca_curves")
    sm = pd.DataFrame(summ)
    save_table(ctx, sm, "dca_summary")
    # Ic LightGBM'in varsayilan stratejilerden (herkese / hic) daha yararli oldugu esik araligi
    for tgt in HOSPITALS:
        c = cur[cur.hedef == tgt].pivot(index="esik", columns="strateji", values="net_fayda")
        better = c.index[(c.lgbm_ic > np.maximum(c.herkese, c.hic) + 0.001)]   # en az 0,1 / 100 hasta
        print(f"[dca] hedef {tgt}: ic LightGBM varsayilandan >=0,1/100 hasta yararli esik araligi {better.min():.3f}-{better.max():.3f}")
    print(sm[["hedef", "esik", "nf_lgbm_ic", "nf_lgbm_dis", "nf_lgbm_dis_kesisim", "nf_lr_simple_ic", "nf_herkese",
              "d_lgbm_ic_vs_varsayilan", "d_lgbm_ic_vs_lr_basit"]].round(4).to_string(index=False))
    log_run(ctx, "dca", {"nf_lgbm_ic_A_5": sm.query("hedef=='A' and esik==0.05").nf_lgbm_ic.item()})


# ============================================================================ D2 tekrarli bolme
def _split_data(ctx: Context, d: Data, seed: int) -> Data:
    part = split_dev_test(ctx.summary, ctx.cfg["split"]["test_frac"], seed)
    meta = d.meta.copy()
    meta["part"] = part.loc[meta.index].to_numpy()
    return Data(meta, d.tab, d.X, d.groups)


def stage_repeat(ctx: Context, tuned: dict):
    rc = ctx.cfg.get("repeat", {})
    seeds = list(range(rc.get("seed_start", 1), rc.get("seed_start", 1) + rc.get("n_splits", 10)))
    models = rc.get("models", MODELS)
    cfg, fcfg = ctx.cfg, ctx.cfg["features"]
    raw_f, tun_f = ctx.res / "tables" / "repeat_splits_raw.csv", ctx.res / "repeat_tuning.json"
    raw = pd.read_csv(raw_f) if raw_f.exists() else pd.DataFrame()
    tun = json.loads(tun_f.read_text()) if tun_f.exists() else {}
    d, _ = ctx.data()
    cols = select_columns(d.groups, fcfg)
    for s in seeds:
        if len(raw) and s in set(raw.bolme_tohumu):
            continue
        t0 = time.time()
        ds = _split_data(ctx, d, s)
        dev, test = sets(ds)
        rows = []
        for ts in HOSPITALS:
            tt = {"lr_simple": {"C": tune_lr(dev[ts], SIMPLE_CLINICAL, cfg["tuning"]["lr_C_grid"], False, cfg["seed"])},
                  "lr_full": {"C": tune_lr(dev[ts], cols, cfg["tuning"]["lr_C_grid"], True, cfg["seed"])},
                  "lgbm": tune_lgbm(dev[ts], cols, False, rc.get("lgbm_trials", cfg["tuning"]["lgbm_trials"]), cfg["seed"]),
                  "grud": tuned[ts]["grud"]}          # GRU-D: ana ayar aramasindan sabit
            tun[f"{s}|{ts}"] = tt
            for m in models:
                ens = CVEnsemble(factory(m, cfg, fcfg, tt, d.groups), cfg["cv_folds"], cfg["seed"]).fit(dev[ts])
                for h in HOSPITALS:
                    pm = mt.point_metrics(test[h].y, ens.predict(test[h]))
                    rows.append({"bolme_tohumu": s, "egitim": ts, "test": h, "ayar": "ic" if ts == h else "dis", "model": m,
                                 **{k: pm[k] for k in ("n", "n_pos", "auroc", "auprc", "brier", "cal_slope", "cal_intercept")}})
        raw = pd.concat([raw, pd.DataFrame(rows)], ignore_index=True)
        raw.to_csv(raw_f, index=False)
        tun_f.write_text(json.dumps(tun, indent=2))
        r = pd.DataFrame(rows).query("model=='lgbm'").set_index(["egitim", "test"]).auroc
        print(f"[repeat] bolme {s}: LightGBM A->A {r['A', 'A']:.3f}  B->B {r['B', 'B']:.3f}  "
              f"A->B {r['A', 'B']:.3f}  B->A {r['B', 'A']:.3f}  ({time.time() - t0:.0f} sn)", flush=True)
    raw = raw[raw.bolme_tohumu.isin(seeds)]
    summarize_repeat(ctx, raw)
    log_run(ctx, "repeat", {"n_bolme": raw.bolme_tohumu.nunique()})


def summarize_repeat(ctx: Context, raw: pd.DataFrame):
    main = pd.read_csv(ctx.res / "tables" / "main_results.csv")
    main = main[main.egitim != "AB"].set_index(["egitim", "test", "model"])
    g = raw.groupby(["egitim", "test", "ayar", "model"])
    agg = g[["auroc", "auprc", "cal_slope", "cal_intercept"]].agg(["mean", "std", "min", "max"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg.insert(4, "n_bolme", g.size().to_numpy())
    agg["auroc_ana_bolme"] = [main.loc[(e, t, m), "auroc"] for e, t, m in zip(agg.egitim, agg.test, agg.model)]
    save_table(ctx, agg, "repeat_splits")
    # Bolme basina: tasinabilirlik acigi (ayni hedef test kumesinde dis - ic), asimetri, LR-basit'e gore fark
    w = raw.pivot_table(index=["bolme_tohumu", "model"], columns=["egitim", "test"], values="auroc")
    w.columns = [f"{e}{t}" for e, t in w.columns]
    w = w.reset_index()
    w["acik_A->B"] = w["AB"] - w["BB"]
    w["acik_B->A"] = w["BA"] - w["AA"]
    w["asimetri"] = w["acik_B->A"] - w["acik_A->B"]
    ref = w[w.model == "lr_simple"].set_index("bolme_tohumu")
    rows = []
    for m, s in w.groupby("model"):
        s = s.set_index("bolme_tohumu")
        olcu = {"acik_A->B": s["acik_A->B"], "acik_B->A": s["acik_B->A"], "asimetri (B->A acigi - A->B acigi)": s["asimetri"]}
        if m != "lr_simple":
            for k in ("AA", "BB", "AB", "BA"):
                olcu[f"fark_vs_lr_basit_{k[0]}->{k[1]}"] = s[k] - ref.loc[s.index, k]
        for name, v in olcu.items():
            rows.append({"model": m, "olcu": name, "ortalama": v.mean(), "sd": v.std(), "min": v.min(), "maks": v.max(),
                         "n_bolme": len(v), "n_negatif": int((v < 0).sum())})
    gaps = pd.DataFrame(rows)
    save_table(ctx, gaps, "repeat_gaps")
    print(agg[["egitim", "test", "model", "n_bolme", "auroc_mean", "auroc_std", "auroc_min", "auroc_max", "auroc_ana_bolme"]]
          .round(3).to_string(index=False))
    print(gaps[gaps.olcu.str.startswith(("acik", "asimetri"))].round(3).to_string(index=False))


# ============================================================================ D3 tasinabilirlik receti
TRANSPORT_VARIANTS = {"ana": ("main.parquet", "lgbm"), "eksiklik_yok": ("ablation_eksiklik_yok.parquet", "lgbm")}
STEP_LABEL = {"0_hedefte_ic_model": "Hedefte iç model (referans)", "1_oldugu_gibi": "1. Olduğu gibi (kaynak eşiği)",
              "2_yerel_esik": "2. Yerel eşik (etiketsiz hedef verisi)", "3_yerel_esik+kesisim": "3. + kesişim güncelleme (%2 etiketli)"}


def _op_boot(y, p, thr, n_boot, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        op = mt.operating_point(y[i], p[i], thr)
        out.append([mt.auroc(y[i], p[i]), op["sens"], op["ppv"], op["alarm_per_100"]])
    return np.nanpercentile(np.array(out), [2.5, 97.5], axis=0)


def stage_transport(ctx: Context):
    tc = ctx.cfg.get("transport", {})
    frac, reps, spec = tc.get("recal_frac", 0.02), tc.get("recal_reps", 5), tc.get("specificity", 0.90)
    nb, seed = ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"]
    d, _ = ctx.data()
    dev, test = sets(d)
    P = {v: pd.read_parquet(ctx.res / "predictions" / f) for v, (f, _) in TRANSPORT_VARIANTS.items()}
    rows = []

    def add(src, tgt, var, step, y, p, thr, budget, extra=None):
        op = mt.operating_point(y, p, thr)
        slope, citl = mt.calibration_slope_intercept(y, p)
        ci = _op_boot(y, p, thr, nb, seed)
        rows.append({"kaynak": src, "hedef": tgt, "varyant": var, "adim": step, "n": len(y), "n_pos": int(y.sum()),
                     "auroc": mt.auroc(y, p), "auroc_lo": ci[0, 0], "auroc_hi": ci[1, 0],
                     "cal_slope": slope, "cal_intercept": citl, "esik": thr, "hedef_alarm_per_100": 100 * budget,
                     "alarm_per_100": op["alarm_per_100"], "alarm_per_100_lo": ci[0, 3], "alarm_per_100_hi": ci[1, 3],
                     "sens": op["sens"], "sens_lo": ci[0, 1], "sens_hi": ci[1, 1],
                     "ppv": op["ppv"], "ppv_lo": ci[0, 2], "ppv_hi": ci[1, 2], "spec": op["spec"], **(extra or {})})

    for src, tgt in (("A", "B"), ("B", "A")):
        ids_t, y_t = test[tgt].meta.index, test[tgt].y
        ids_d, y_d = dev[tgt].meta.index, dev[tgt].y
        for var, (_, m) in TRANSPORT_VARIANTS.items():
            pr = P[var]
            # Kaynak esigi: kaynak OOF tahminlerinde %90 ozgulluk; alarm yuku = kaynakta bu esigin ustundeki oran
            oof = pr[(pr.split == "oof") & (pr.train_set == src) & (pr.model == m)]
            thr_src = mt.threshold_at_specificity(oof.y.to_numpy(), oof.p.to_numpy(), spec)
            budget = float((oof.p.to_numpy() > thr_src).mean())
            if var == "ana":   # referans: hedefte gelistirilen ic model, kendi OOF esigiyle
                oof_t = pr[(pr.split == "oof") & (pr.train_set == tgt) & (pr.model == m)]
                thr_t = mt.threshold_at_specificity(oof_t.y.to_numpy(), oof_t.p.to_numpy(), spec)
                add(src, tgt, "ic_model", "0_hedefte_ic_model", y_t, _get(pr, tgt, m, "test", tgt, ids_t), thr_t,
                    float((oof_t.p.to_numpy() > thr_t).mean()))
            p_t = _get(pr, src, m, "test", tgt, ids_t)
            p_d = _get(pr, src, m, "dev", tgt, ids_d)          # hedef dev: model egitiminde hic kullanilmadi
            extra = {"auroc_hedef_dev": mt.auroc(y_d, p_d)}
            add(src, tgt, var, "1_oldugu_gibi", y_t, p_t, thr_src, budget, extra)
            # 2: esik, hedefin etiketsiz dev skorlarinin (1 - alarm yuku) kantili -> ayni alarm yuku
            thr_loc = float(np.quantile(p_d, 1 - budget))
            add(src, tgt, var, "2_yerel_esik", y_t, p_t, thr_loc, budget, extra)
            # 3: kesisim guncelleme (%2 etiketli hedef dev); monoton donusum oldugu icin esik de donusturulur
            sub = []
            for rep in range(reps):
                idx = _strat_sample(y_d, frac, np.random.default_rng(1000 * rep + int(frac * 100)))
                pr_t = _recal(y_d[idx], p_d[idx], p_t, "kesisim")
                pr_thr = float(_recal(y_d[idx], p_d[idx], np.array([thr_loc]), "kesisim")[0])
                s_, c_ = mt.calibration_slope_intercept(y_t, pr_t)
                sub.append((pr_t, pr_thr, s_, c_, len(idx), int(y_d[idx].sum())))
            pr_t, pr_thr = sub[0][0], sub[0][1]
            add(src, tgt, var, "3_yerel_esik+kesisim", y_t, pr_t, pr_thr, budget,
                {**extra, "kesisim_ornek_n": sub[0][4], "kesisim_ornek_pozitif": sub[0][5]})
            rows[-1]["cal_intercept"] = float(np.mean([x[3] for x in sub]))   # 5 tekrarin ortalamasi
            rows[-1]["cal_slope"] = float(np.mean([x[2] for x in sub]))
            rows[-1]["cal_intercept_sd"] = float(np.std([x[3] for x in sub]))
    res = pd.DataFrame(rows)
    save_table(ctx, res, "transport_recipe")
    print(res[["kaynak", "hedef", "varyant", "adim", "auroc", "auroc_hedef_dev", "cal_intercept", "hedef_alarm_per_100",
               "alarm_per_100", "sens", "ppv"]].round(3).to_string(index=False))
    log_run(ctx, "transport", {"satir": len(res)})


# ============================================================================ D2b tekrarli bolmede eksiklik ablation'lari
REPEAT_ABLATIONS = {
    # varyant: (ozellik degisikligi, modeller)
    "eksiklik_yok": ({"use_missingness": False}, ["lgbm", "lr_full"]),
    "yalniz_eksiklik": ({"only_missingness": True}, ["lgbm"]),
}


def stage_repeat_ablation(ctx: Context):
    """Eksiklik ablation'larini tekrarli bolmenin 10 bolmesinde tekrarlar.

    Her bolmede o bolmenin ayarlari (repeat_tuning.json) kullanilir; ana model sonuclari
    repeat_splits_raw.csv'den alinir. Boylece eksiklik bilgisinin ic/dis etkisi tek bir
    (uc) bolmeye degil 10 bolmeye dayanir.
    """
    from .config import deep_update
    rc = ctx.cfg.get("repeat", {})
    seeds = list(range(rc.get("seed_start", 1), rc.get("seed_start", 1) + rc.get("n_splits", 10)))
    cfg = ctx.cfg
    raw_f = ctx.res / "tables" / "repeat_ablation_raw.csv"
    raw = pd.read_csv(raw_f) if raw_f.exists() else pd.DataFrame()
    tun = json.loads((ctx.res / "repeat_tuning.json").read_text())
    d, _ = ctx.data()
    for s in seeds:
        if len(raw) and s in set(raw.bolme_tohumu):
            continue
        t0 = time.time()
        dev, test = sets(_split_data(ctx, d, s))
        rows = []
        for ts in HOSPITALS:
            tt = tun[f"{s}|{ts}"]
            for var, (fupd, models) in REPEAT_ABLATIONS.items():
                fcfg = deep_update(cfg["features"], fupd)
                for m in models:
                    ens = CVEnsemble(factory(m, cfg, fcfg, tt, d.groups), cfg["cv_folds"], cfg["seed"]).fit(dev[ts])
                    for h in HOSPITALS:
                        p = ens.predict(test[h])
                        rows.append({"bolme_tohumu": s, "varyant": var, "model": m, "egitim": ts, "test": h,
                                     "auroc": mt.auroc(test[h].y, p), "auprc": mt.auprc(test[h].y, p)})
        raw = pd.concat([raw, pd.DataFrame(rows)], ignore_index=True)
        raw.to_csv(raw_f, index=False)
        q = pd.DataFrame(rows).query("model=='lgbm'").set_index(["varyant", "egitim", "test"]).auroc
        print(f"[repeat_abl] bolme {s}: eksiklik_yok A->A {q['eksiklik_yok', 'A', 'A']:.3f} B->A {q['eksiklik_yok', 'B', 'A']:.3f} | "
              f"yalniz_eksiklik A->A {q['yalniz_eksiklik', 'A', 'A']:.3f} B->A {q['yalniz_eksiklik', 'B', 'A']:.3f}  "
              f"({time.time() - t0:.0f} sn)", flush=True)
    summarize_repeat_ablation(ctx, raw[raw.bolme_tohumu.isin(seeds)])
    log_run(ctx, "repeat_ablation", {"n_bolme": raw.bolme_tohumu.nunique()})


def summarize_repeat_ablation(ctx: Context, raw: pd.DataFrame):
    base = pd.read_csv(ctx.res / "tables" / "repeat_splits_raw.csv")
    base = base[base.model.isin(["lgbm", "lr_full"]) & base.bolme_tohumu.isin(raw.bolme_tohumu.unique())]
    base = base.assign(varyant="ana")[["bolme_tohumu", "varyant", "model", "egitim", "test", "auroc", "auprc"]]
    allr = pd.concat([base, raw], ignore_index=True)
    w = allr.pivot_table(index=["bolme_tohumu", "model", "varyant"], columns=["egitim", "test"], values="auroc")
    w.columns = [f"{e}{t}" for e, t in w.columns]
    w = w.reset_index()
    w["kayip_A->B"] = w["BB"] - w["AB"]          # ayni test hastalarinda ic - dis (pozitif = kayip)
    w["kayip_B->A"] = w["AA"] - w["BA"]
    w["kayip_ort"] = (w["kayip_A->B"] + w["kayip_B->A"]) / 2
    save_table(ctx, w, "repeat_ablation_wide")
    olcu = {"AA": "A->A (ic)", "BB": "B->B (ic)", "AB": "A->B (dis)", "BA": "B->A (dis)",
            "kayip_A->B": "kayip A->B", "kayip_B->A": "kayip B->A", "kayip_ort": "kayip (iki yon ort.)"}
    rows = []
    for (m, v), s in w.groupby(["model", "varyant"]):
        s = s.set_index("bolme_tohumu")
        ref = w[(w.model == m) & (w.varyant == "ana")].set_index("bolme_tohumu").loc[s.index]
        for k, name in olcu.items():
            r = {"model": m, "varyant": v, "olcu": name, "ortalama": s[k].mean(), "sd": s[k].std(),
                 "n_bolme": len(s)}
            if v != "ana":
                diff = s[k] - ref[k]
                r.update({"fark_vs_ana_ort": diff.mean(), "fark_vs_ana_sd": diff.std(),
                          "fark_pozitif_bolme": int((diff > 0).sum())})
            rows.append(r)
    out = pd.DataFrame(rows)
    save_table(ctx, out, "repeat_ablation_summary")
    print(out.round(3).to_string(index=False))
