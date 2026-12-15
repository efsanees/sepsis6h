"""Deneyler: E1 ic, E2 dis, E3 birlesik dogrulama; E4 guncelleme; E5 kayma analizi;
ablation, alt grup ve hata analizi. Her asama sonuclarini results/ altina yazar."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import metrics as mt
from .cohort import build_cohort, patient_summary, split_dev_test
from .config import HOSPITALS, LABS, ROOT, TIME_VARS, VITALS, config_hash, deep_update, path
from .data import build_hourly
from .features import SIMPLE_CLINICAL, Data, build_data, select_columns, seq_var_index
from .models import (CVEnsemble, GRUDModel, LGBMModel, LRModel, ScoreModel, tune_grud, tune_lgbm, tune_lr)

MODELS = ["sirs", "mqsofa", "lr_simple", "lr_full", "lgbm", "grud"]
MODEL_LABEL = {"sirs": "SIRS", "mqsofa": "mqSOFA", "lr_simple": "LR-basit", "lr_full": "LR-tam",
               "lgbm": "LightGBM", "grud": "GRU-D"}
TRAIN_SETS = ["A", "B", "AB"]


# ============================================================================ baglam
class Context:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.res = path(cfg, "results")
        for sub in ("tables", "figures", "predictions", "cache"):
            (self.res / sub).mkdir(parents=True, exist_ok=True)
        self.hourly = build_hourly(cfg)
        sp = path(cfg, "interim") / "summary.parquet"
        if sp.exists():
            self.summary = pd.read_parquet(sp)
        else:
            self.summary = patient_summary(self.hourly)
            self.summary.to_parquet(sp)
        self.summary["part"] = split_dev_test(self.summary, cfg["split"]["test_frac"], cfg["seed"])
        self._data_cache = {}

    def data(self, ccfg: dict | None = None) -> tuple[Data, pd.DataFrame]:
        ccfg = ccfg or self.cfg["cohort"]
        key = json.dumps(ccfg, sort_keys=True)
        if key not in self._data_cache:
            cohort, flow = build_cohort(self.summary, ccfg)
            cohort["part"] = self.summary.loc[cohort.index, "part"]
            self._data_cache[key] = (build_data(self.hourly, cohort, ccfg["window_h"]), flow)
        return self._data_cache[key]


def sets(d: Data) -> tuple[dict, dict]:
    m = d.meta
    dev = {h: d.where((m.hospital == h) & (m.part == "dev")) for h in HOSPITALS}
    test = {h: d.where((m.hospital == h) & (m.part == "test")) for h in HOSPITALS}
    dev["AB"] = d.where(m.part == "dev")
    return dev, test


def log_run(ctx: Context, stage: str, info: dict):
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip() or "commit-yok"
    except Exception:
        commit = "git-yok"
    row = {"zaman": datetime.now().isoformat(timespec="seconds"), "asama": stage,
           "config_hash": config_hash(ctx.cfg), "git": commit, **info}
    f = ctx.res / "experiment_log.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


def save_table(ctx: Context, df: pd.DataFrame, name: str):
    df.to_csv(ctx.res / "tables" / f"{name}.csv", index=False)


# ============================================================================ model fabrikasi
def factory(name: str, cfg: dict, fcfg: dict, tuned: dict, groups: dict):
    es = cfg["early_stop_frac"]
    if name == "sirs":
        return lambda s: ScoreModel("SIRS")
    if name == "mqsofa":
        return lambda s: ScoreModel("mqSOFA")
    if name == "lr_simple":
        return lambda s: LRModel(SIMPLE_CLINICAL, C=tuned["lr_simple"]["C"], indicator=False, seed=s)
    cols = select_columns(groups, fcfg)
    use_miss = fcfg.get("use_missingness", True) or fcfg.get("only_missingness", False)
    if name == "lr_full":
        return lambda s: LRModel(cols, C=tuned["lr_full"]["C"], indicator=use_miss, seed=s)
    if name == "lgbm":
        p = {k: v for k, v in tuned["lgbm"].items() if k not in ("best_iter", "cv_logloss")}
        return lambda s: LGBMModel(cols, p, impute=not use_miss, early_stop_frac=es, seed=s)
    if name == "grud":
        # Ayar aramasi yapildiysa secilen ayarlar sabit ayarlarin uzerine yazilir
        g = {**cfg["grud"], **{k: v for k, v in tuned.get("grud", {}).items() if k != "val_logloss"}}
        return lambda s: GRUDModel(seq_var_index(fcfg), use_missing=fcfg.get("use_missingness", True),
                                   early_stop_frac=es, seed=s, **g)
    raise ValueError(name)


# ============================================================================ ayar arama
def stage_tune(ctx: Context, force=False) -> dict:
    f = ctx.res / "tuning.json"
    tuned = json.loads(f.read_text()) if f.exists() and not force else {}
    d, _ = ctx.data()
    dev, _ = sets(d)
    cfg, fcfg = ctx.cfg, ctx.cfg["features"]
    cols = select_columns(d.groups, fcfg)
    for ts in TRAIN_SETS:
        if ts in tuned and "grud" in tuned[ts]:
            continue
        t0 = time.time()
        if ts in tuned:   # LR/LightGBM ayarlari var; yalnizca GRU-D ayar aramasi eksik
            tuned[ts]["grud"] = tune_grud(dev[ts], seq_var_index(fcfg), cfg["grud"], cfg["tuning"]["grud_trials"], cfg["seed"])
            f.write_text(json.dumps(tuned, indent=2))
            print(f"[tune] {ts} GRU-D: {tuned[ts]['grud']}  ({time.time() - t0:.0f} sn)")
            log_run(ctx, f"tune_grud_{ts}", {"sure_sn": round(time.time() - t0), "grud_val_logloss": tuned[ts]["grud"]["val_logloss"]})
            continue
        r = {"lr_simple": {"C": tune_lr(dev[ts], SIMPLE_CLINICAL, cfg["tuning"]["lr_C_grid"], False, cfg["seed"])},
             "lr_full": {"C": tune_lr(dev[ts], cols, cfg["tuning"]["lr_C_grid"], True, cfg["seed"])},
             "lgbm": tune_lgbm(dev[ts], cols, False, cfg["tuning"]["lgbm_trials"], cfg["seed"]),
             "grud": tune_grud(dev[ts], seq_var_index(fcfg), cfg["grud"], cfg["tuning"]["grud_trials"], cfg["seed"])}
        tuned[ts] = r
        f.write_text(json.dumps(tuned, indent=2))
        print(f"[tune] {ts}: {r}  ({time.time() - t0:.0f} sn)")
        log_run(ctx, f"tune_{ts}", {"sure_sn": round(time.time() - t0), "lgbm_cv_logloss": r["lgbm"]["cv_logloss"]})
    return tuned


# ============================================================================ egitim + tahmin
def train_predict(ctx: Context, d: Data, fcfg: dict, models: list[str], tuned: dict,
                  train_sets=TRAIN_SETS, tag="main") -> tuple[pd.DataFrame, dict]:
    """Her egitim kumesi x model icin CV toplulugu kurar; OOF, tum dev ve test tahminlerini dondurur."""
    dev, test = sets(d)
    rows, thr = [], {}
    for ts in train_sets:
        for m in models:
            t0 = time.time()
            ens = CVEnsemble(factory(m, ctx.cfg, fcfg, tuned[ts], d.groups), ctx.cfg["cv_folds"],
                             ctx.cfg["seed"]).fit(dev[ts])
            y_dev = dev[ts].y
            thr[f"{m}|{ts}"] = {f"spec{int(s * 100)}": mt.threshold_at_specificity(y_dev, ens.oof, s)
                                for s in ctx.cfg["evaluation"]["specificities"]}
            rows.append(pd.DataFrame({"patient_id": dev[ts].meta.index.to_numpy(),
                                      "hospital": dev[ts].meta.hospital.to_numpy(),
                                      "split": "oof", "train_set": ts, "model": m, "y": y_dev, "p": ens.oof}))
            for h in HOSPITALS:
                for part, dd in (("test", test[h]), ("dev", dev[h])):
                    if part == "dev" and h in ts:   # dev tahmini yalnizca dis hastane icin (E4)
                        continue
                    p_hat = ens.predict(dd)
                    if not np.isfinite(p_hat).all():
                        raise ValueError(f"{m} (egitim={ts}) hastane {h} {part} icin sonlu olmayan tahmin uretti")
                    rows.append(pd.DataFrame({"patient_id": dd.meta.index.to_numpy(), "hospital": h, "split": part,
                                              "train_set": ts, "model": m, "y": dd.y, "p": p_hat}))
            print(f"[{tag}] {m:9s} egitim={ts:2s}  OOF AUROC={mt.auroc(y_dev, ens.oof):.3f}  ({time.time() - t0:.0f} sn)")
    return pd.concat(rows, ignore_index=True), thr


def stage_main(ctx: Context, tuned: dict):
    d, flow = ctx.data()
    save_table(ctx, flow, "cohort_flow")
    preds, thr = train_predict(ctx, d, ctx.cfg["features"], MODELS, tuned)
    preds.to_parquet(ctx.res / "predictions" / "main.parquet", index=False)
    (ctx.res / "thresholds.json").write_text(json.dumps(thr, indent=2))
    evaluate_main(ctx, preds, thr)


def evaluate_main(ctx: Context, preds: pd.DataFrame, thr: dict):
    nb, seed = ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"]
    test = preds[preds.split == "test"]
    out = []
    for ts in TRAIN_SETS:
        for h in HOSPITALS:
            sub = test[(test.train_set == ts) & (test.hospital == h)]
            wide = sub.pivot(index="patient_id", columns="model", values="p")
            y = sub.groupby("patient_id")["y"].first().loc[wide.index].to_numpy()
            P = {m: wide[m].to_numpy() for m in MODELS if m in wide}
            T = {m: thr[f"{m}|{ts}"] for m in P}
            r = mt.bootstrap(y, P, nb, seed, T, ref="lr_simple")
            setting = "ic" if ts == h else ("birlesik" if ts == "AB" else "dis")
            r.insert(0, "test", h)
            r.insert(0, "egitim", ts)
            r.insert(2, "ayar", setting)
            out.append(r)
            print(f"[eval] egitim={ts} test={h}: " + ", ".join(f"{m}={v:.3f}" for m, v in zip(r.model, r.auroc)))
    res = pd.concat(out, ignore_index=True)
    save_table(ctx, res, "main_results")
    # Tasinabilirlik farki: ayni hedef test kumesinde dis model - ic model (eslestirilmis bootstrap)
    gap = []
    for h in HOSPITALS:
        src = [x for x in HOSPITALS if x != h][0]
        sub = test[test.hospital == h]
        for m in MODELS:
            a = sub[(sub.model == m)].pivot(index="patient_id", columns="train_set", values="p")
            y = sub[sub.model == m].groupby("patient_id")["y"].first().loc[a.index].to_numpy()
            r = mt.bootstrap(y, {"ic": a[h].to_numpy(), "dis": a[src].to_numpy(), "birlesik": a["AB"].to_numpy()},
                             nb, seed, ref="ic")
            for _, rr in r[r.model != "ic"].iterrows():
                gap.append({"hedef": h, "kaynak": src if rr.model == "dis" else "AB", "model": m,
                            "karsilastirma": rr.model, "auroc_ic": r.loc[r.model == "ic", "auroc"].item(),
                            "auroc": rr.auroc, "d_auroc": rr.d_auroc_vs_ic, "d_auroc_lo": rr.d_auroc_lo,
                            "d_auroc_hi": rr.d_auroc_hi, "d_auroc_p": rr.d_auroc_p,
                            "auprc_ic": r.loc[r.model == "ic", "auprc"].item(), "auprc": rr.auprc,
                            "d_auprc": rr.d_auprc_vs_ic, "d_auprc_lo": rr.d_auprc_lo, "d_auprc_hi": rr.d_auprc_hi,
                            "cal_slope_ic": r.loc[r.model == "ic", "cal_slope"].item(), "cal_slope": rr.cal_slope,
                            "cal_intercept_ic": r.loc[r.model == "ic", "cal_intercept"].item(),
                            "cal_intercept": rr.cal_intercept})
    save_table(ctx, pd.DataFrame(gap), "transport_gap")
    log_run(ctx, "main", {"lgbm_auroc_A_A": res.query("egitim=='A' and test=='A' and model=='lgbm'").auroc.item(),
                          "lgbm_auroc_A_B": res.query("egitim=='A' and test=='B' and model=='lgbm'").auroc.item()})
    return res


# ============================================================================ E4 guncelleme
def _recal(y_sub, p_sub, p_test, kind):
    lp_s, lp_t = mt.logit(p_sub), mt.logit(p_test)
    if kind == "kesisim":
        a = mt._newton_logistic(y_sub, np.ones((len(y_sub), 1)), offset=lp_s)[0]
        return 1 / (1 + np.exp(-(lp_t + a)))
    a, b = mt._newton_logistic(y_sub, np.column_stack([np.ones_like(lp_s), lp_s]))
    return 1 / (1 + np.exp(-(a + b * lp_t)))


def stage_update(ctx: Context, tuned: dict, fracs=(0.02, 0.05, 0.10, 0.25, 0.50, 1.0), reps=5):
    preds = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    d, _ = ctx.data()
    dev, test = sets(d)
    fcfg = ctx.cfg["features"]
    cols = select_columns(d.groups, fcfg)
    rows = []
    for src, tgt in (("A", "B"), ("B", "A")):
        ytest = test[tgt].y
        p_int = preds.query("split=='test' and hospital==@tgt and train_set==@tgt").pivot(
            index="patient_id", columns="model", values="p").loc[test[tgt].meta.index]
        for m in ("lr_simple", "lgbm", "grud"):
            ps = preds.query("train_set==@src and model==@m and hospital==@tgt")
            p_dev = ps[ps.split == "dev"].set_index("patient_id").loc[dev[tgt].meta.index, "p"].to_numpy()
            p_tst = ps[ps.split == "test"].set_index("patient_id").loc[test[tgt].meta.index, "p"].to_numpy()
            base = {"kaynak": src, "hedef": tgt, "model": m}
            rows.append({**base, "yontem": "guncellemesiz", "oran": 0.0, "tekrar": 0, **mt.point_metrics(ytest, p_tst)})
            rows.append({**base, "yontem": "hedefte_ic_model", "oran": 1.0, "tekrar": 0,
                         **mt.point_metrics(ytest, p_int[m].to_numpy())})
            for frac in fracs:
                for rep in range(reps if frac < 1 else 1):
                    rng = np.random.default_rng(1000 * rep + int(frac * 100))
                    yd = dev[tgt].y
                    idx = np.concatenate([rng.choice(np.flatnonzero(yd == c), max(2, int(round(frac * (yd == c).sum()))),
                                                     replace=False) for c in (0, 1)])
                    for kind in ("kesisim", "lojistik"):
                        rows.append({**base, "yontem": f"yeniden_kalibrasyon_{kind}", "oran": frac, "tekrar": rep,
                                     **mt.point_metrics(ytest, _recal(yd[idx], p_dev[idx], p_tst, kind))})
                    if m == "lgbm":
                        p = {k: v for k, v in tuned[src]["lgbm"].items() if k not in ("best_iter", "cv_logloss")}
                        nest = tuned[src]["lgbm"]["best_iter"]
                        sub = dev[tgt].subset(idx)
                        # Kaynakta secilen min_child_samples (or. 300) kucuk hedef orneklemde hic bolunmeye
                        # izin vermez ve sabit tahmin uretir; yaprak alt siniri orneklem boyutuna gore olceklenir.
                        p_small = {**p, "min_child_samples": int(min(p["min_child_samples"], max(10, len(idx) // 100)))}
                        mdl = LGBMModel(cols, p_small, n_estimators=nest, seed=rep).fit(sub)
                        rows.append({**base, "yontem": "yalniz_hedef_egitim", "oran": frac, "tekrar": rep,
                                     **mt.point_metrics(ytest, mdl.predict(test[tgt]))})
                        mdl = LGBMModel(cols, p, n_estimators=nest, seed=rep).fit(Data.concat([dev[src], sub]))
                        rows.append({**base, "yontem": "kaynak+hedef_egitim", "oran": frac, "tekrar": rep,
                                     **mt.point_metrics(ytest, mdl.predict(test[tgt]))})
            print(f"[update] {src}->{tgt} {m} tamam")
    res = pd.DataFrame(rows)
    save_table(ctx, res, "update_raw")
    agg = res.groupby(["kaynak", "hedef", "model", "yontem", "oran"])[
        ["auroc", "auprc", "brier", "cal_slope", "cal_intercept", "ece"]].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    save_table(ctx, agg, "update_summary")
    log_run(ctx, "update", {"satir": len(res)})


# ============================================================================ ablation
ABLATIONS = {
    # ad: (ozellik degisikligi, kohort degisikligi, modeller)
    "ana": ({}, {}, ["lr_simple", "lgbm", "grud"]),
    "eksiklik_yok": ({"use_missingness": False}, {}, ["lgbm", "grud"]),
    "yalniz_eksiklik": ({"only_missingness": True}, {}, ["lgbm"]),
    "yalniz_vital": ({"use_labs": False}, {}, ["lgbm", "grud"]),
    "hastane_vekili_ekli": ({"use_site_proxies": True}, {}, ["lgbm"]),
    "pencere_3s": ({}, {"window_h": 3}, ["lr_simple", "lgbm"]),
    "pencere_12s": ({}, {"window_h": 12}, ["lr_simple", "lgbm"]),
    "ufuk_24s": ({}, {"horizon_h": 24}, ["lr_simple", "lgbm"]),
    "ufuk_tum_yatis": ({}, {"horizon_h": 100000}, ["lr_simple", "lgbm"]),
    "bosluk_6s": ({}, {"gap_h": 6}, ["lr_simple", "lgbm"]),
    "gec_sepsis_dislanir": ({}, {"late_sepsis": "exclude"}, ["lr_simple", "lgbm"]),
}


def stage_ablation(ctx: Context, tuned: dict, only: list[str] | None = None):
    out_f = ctx.res / "tables" / "ablation.csv"
    done = pd.read_csv(out_f) if out_f.exists() else pd.DataFrame()
    nb = min(500, ctx.cfg["evaluation"]["bootstrap"])
    for name, (fupd, cupd, models) in ABLATIONS.items():
        if only and name not in only:
            continue
        if len(done) and name in set(done.ablation):
            continue
        fcfg = deep_update(ctx.cfg["features"], fupd)
        ccfg = deep_update(ctx.cfg["cohort"], cupd)
        d, flow = ctx.data(ccfg)
        save_table(ctx, flow, f"cohort_flow_{name}")
        if name == "ana":
            preds = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
            preds = preds[preds.model.isin(models) & preds.train_set.isin(HOSPITALS)]
            thr = json.loads((ctx.res / "thresholds.json").read_text())
        else:
            preds, thr = train_predict(ctx, d, fcfg, models, tuned, train_sets=HOSPITALS, tag=name)
            preds.to_parquet(ctx.res / "predictions" / f"ablation_{name}.parquet", index=False)
        rows = []
        for ts in HOSPITALS:
            for h in HOSPITALS:
                sub = preds[(preds.split == "test") & (preds.train_set == ts) & (preds.hospital == h)]
                wide = sub.pivot(index="patient_id", columns="model", values="p")
                y = sub.groupby("patient_id")["y"].first().loc[wide.index].to_numpy()
                P = {m: wide[m].to_numpy() for m in models}
                r = mt.bootstrap(y, P, nb, ctx.cfg["seed"], {m: thr[f"{m}|{ts}"] for m in models})
                r.insert(0, "ayar", "ic" if ts == h else "dis")
                r.insert(0, "test", h)
                r.insert(0, "egitim", ts)
                r.insert(0, "ablation", name)
                rows.append(r)
        new = pd.concat(rows, ignore_index=True)
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(out_f, index=False)
        print(f"[ablation] {name}: " + ", ".join(f"{a.egitim}->{a.test} {a.model}={a.auroc:.3f}" for a in new.itertuples()))
        log_run(ctx, f"ablation_{name}", {"n": len(d)})


# ============================================================================ alt gruplar
def subgroup_labels(meta: pd.DataFrame) -> dict[str, pd.Series]:
    age = pd.cut(meta["age"], [17, 44, 64, 79, 200], labels=["18-44", "45-64", "65-79", "80+"])
    return {"Yas": age.astype(str),
            "Cinsiyet": meta["gender"].map({0: "Kadin", 1: "Erkek"}).fillna("Bilinmiyor"),
            "Unite": meta["unit"],
            "Hastaneden YBU'ye": np.where(meta["hosp_adm_time"] >= -24, "<=24 saat", ">24 saat")}


def stage_subgroups(ctx: Context):
    preds = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    thr = json.loads((ctx.res / "thresholds.json").read_text())
    d, _ = ctx.data()
    rows = []
    for ts in HOSPITALS:
        for h in HOSPITALS:
            sub = preds[(preds.split == "test") & (preds.train_set == ts) & (preds.hospital == h)]
            wide = sub.pivot(index="patient_id", columns="model", values="p")
            meta = d.meta.loc[wide.index]
            y = meta["y"].to_numpy()
            for var, lab in subgroup_labels(meta).items():
                lab = np.asarray(lab)
                for g in sorted(set(lab)):
                    mask = lab == g
                    if y[mask].sum() < 5:
                        continue
                    for m in ("lr_simple", "lgbm", "grud"):
                        r = mt.bootstrap(y[mask], {m: wide[m].to_numpy()[mask]}, 500, ctx.cfg["seed"],
                                         {m: thr[f"{m}|{ts}"]}).iloc[0].to_dict()
                        rows.append({"egitim": ts, "test": h, "ayar": "ic" if ts == h else "dis",
                                     "degisken": var, "grup": g, **r})
    res = pd.DataFrame(rows)
    save_table(ctx, res, "subgroups")
    log_run(ctx, "subgroups", {"satir": len(res)})


# ============================================================================ E5 kayma + SHAP
def stage_shift(ctx: Context, tuned: dict):
    d, _ = ctx.data()
    m, tab = d.meta, d.tab
    isA, isB = (m.hospital == "A").to_numpy(), (m.hospital == "B").to_numpy()
    rows = []
    for v in TIME_VARS:
        cnt = tab[f"{v}__count"]
        val = tab[f"{v}__last"]
        a, b = val[isA].dropna(), val[isB].dropna()
        sd = np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        rows.append({"degisken": v, "tur": "vital" if v in VITALS else "lab",
                     "olculme_orani_A": (cnt[isA] > 0).mean(), "olculme_orani_B": (cnt[isB] > 0).mean(),
                     "ort_olcum_sayisi_A": cnt[isA].mean(), "ort_olcum_sayisi_B": cnt[isB].mean(),
                     "medyan_A": a.median(), "medyan_B": b.median(),
                     "smd": (a.mean() - b.mean()) / sd if sd and sd > 0 else np.nan,
                     "ks": ks_2samp(a, b).statistic if len(a) > 10 and len(b) > 10 else np.nan})
    for c in ["Age", "Gender", "HospAdmTime", "Unit1", "Unit2"]:
        a, b = tab.loc[isA, c], tab.loc[isB, c]
        rows.append({"degisken": c, "tur": "demografik", "olculme_orani_A": a.notna().mean(),
                     "olculme_orani_B": b.notna().mean(), "medyan_A": a.median(), "medyan_B": b.median(),
                     "smd": (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)})
    save_table(ctx, pd.DataFrame(rows), "shift_variables")

    # Olculme -> sonuc iliskisi hastaneye gore farkli mi? (surec sinyali; Agniel vd. 2018)
    y = m["y"].to_numpy()
    assoc = []
    for v in TIME_VARS:
        meas = (tab[f"{v}__count"] > 0).to_numpy()
        for h, msk in (("A", isA), ("B", isB)):
            a_, b_ = meas & msk, ~meas & msk
            if a_.sum() < 20 or b_.sum() < 20:
                continue
            r1, r0 = y[a_].mean(), y[b_].mean()
            assoc.append({"degisken": v, "hastane": h, "olculen_n": int(a_.sum()), "olculme_orani": a_.sum() / msk.sum(),
                          "sepsis_orani_olculen": r1, "sepsis_orani_olculmeyen": r0,
                          "goreli_risk": r1 / r0 if r0 > 0 else np.nan})
    assoc = pd.DataFrame(assoc)
    save_table(ctx, assoc, "measurement_outcome_association")

    # Hastane siniflandiricisi: ozelliklerden hastane tahmin edilebiliyor mu?
    yh = isB.astype(int)
    fcfg = ctx.cfg["features"]
    core = [f"{v}__{s}" for v in ("HR", "O2Sat", "SBP", "MAP", "Resp", "Temp") for s in ("mean", "min", "max")]
    sets_ = {"tum_ozellikler": (select_columns(d.groups, fcfg), False),
             "yalniz_degerler (medyan doldurma)": (select_columns(d.groups, {**fcfg, "use_missingness": False}), True),
             "yalniz_eksiklik": (select_columns(d.groups, {**fcfg, "only_missingness": True}), False),
             "yalniz_demografik": (d.groups["demo"], False),
             "yalniz_yas_cinsiyet": (["Age", "Gender"], False),
             "temel_vital_degerleri (HR,O2Sat,SBP,MAP,Resp,Temp; demografik yok)": (core, True)}
    dc = []
    skf = StratifiedKFold(5, shuffle=True, random_state=ctx.cfg["seed"])
    for name, (cols, imp) in sets_.items():
        X = tab[cols]
        X = X.fillna(X.median()) if imp else X
        p = cross_val_predict(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1),
                              X, yh, cv=skf, method="predict_proba")[:, 1]
        dc.append({"ozellik_kumesi": name, "n_ozellik": len(cols), "hastane_ayirt_auroc": mt.auroc(yh, p)})
    save_table(ctx, pd.DataFrame(dc), "domain_classifier")
    print(pd.DataFrame(dc))

    # SHAP: A ve B'de egitilen LightGBM modellerinin onem siralamasi
    import shap
    dev, test = sets(d)
    cols = select_columns(d.groups, fcfg)
    imp = {}
    for ts in HOSPITALS:
        p = {k: v for k, v in tuned[ts]["lgbm"].items() if k not in ("best_iter", "cv_logloss")}
        mdl = LGBMModel(cols, p, n_estimators=tuned[ts]["lgbm"]["best_iter"], seed=ctx.cfg["seed"]).fit(dev[ts])
        Xt = test[ts].tab[cols]
        sv = shap.TreeExplainer(mdl.m).shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else sv
        imp[ts] = pd.Series(np.abs(sv).mean(0), index=cols)
        np.save(ctx.res / "cache" / f"shap_{ts}.npy", sv)
        Xt.to_parquet(ctx.res / "cache" / f"shap_X_{ts}.parquet")
    imp_df = pd.DataFrame({"ozellik": cols, "shap_A": imp["A"].values, "shap_B": imp["B"].values})
    imp_df["sira_A"] = imp_df.shap_A.rank(ascending=False)
    imp_df["sira_B"] = imp_df.shap_B.rank(ascending=False)
    imp_df = imp_df.sort_values("shap_A", ascending=False)
    save_table(ctx, imp_df, "shap_importance")
    rho = spearmanr(imp_df.shap_A, imp_df.shap_B).statistic
    top = set(imp_df.nsmallest(20, "sira_A").ozellik) & set(imp_df.nsmallest(20, "sira_B").ozellik)
    pd.DataFrame([{"spearman_tum": rho, "ilk20_ortak": len(top)}]).to_csv(ctx.res / "tables" / "shap_agreement.csv", index=False)
    log_run(ctx, "shift", {"shap_spearman": rho})


# ============================================================================ hata analizi
def stage_errors(ctx: Context):
    preds = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    thr = json.loads((ctx.res / "thresholds.json").read_text())
    d, _ = ctx.data()
    W = ctx.cfg["cohort"]["window_h"]
    lead_rows, prof_rows = [], []
    bins = [0, 6, 12, 24, 48]
    for ts in HOSPITALS:
        for h in HOSPITALS:
            for mname in ("lr_simple", "lgbm", "grud"):
                sub = preds.query("split=='test' and train_set==@ts and hospital==@h and model==@mname").set_index("patient_id")
                meta, tab = d.meta.loc[sub.index], d.tab.loc[sub.index]
                y, p = sub.y.to_numpy(), sub.p.to_numpy()
                t90 = thr[f"{mname}|{ts}"]["spec90"]
                lead = meta["lead_time_h"].to_numpy()
                for lo, hi in zip(bins[:-1], bins[1:]):
                    msk = (y == 1) & (lead > lo) & (lead <= hi)
                    if msk.sum() == 0:
                        continue
                    sel = msk | (y == 0)
                    lead_rows.append({"egitim": ts, "test": h, "model": mname, "baslangic_saat": f"{W + lo}-{W + hi}",
                                      "n_pozitif": int(msk.sum()), "duyarlilik@spec90": (p[msk] > t90).mean(),
                                      "auroc_vs_tum_negatifler": mt.auroc(y[sel], p[sel])})
                if mname != "lgbm":
                    continue
                alarm = p > t90
                grp = np.select([(y == 1) & alarm, (y == 1) & ~alarm, (y == 0) & alarm], ["DP", "YN", "YP"], "DN")
                prof = pd.DataFrame({"grup": grp, "yas": meta.age.values, "SIRS": tab.SIRS.values,
                                     "laktat_olculdu": (tab["Lactate__count"] > 0).values,
                                     "olculen_lab_sayisi": tab["n_labs_measured"].values,
                                     "vital_olculen_saat": tab["hours_with_vitals"].values,
                                     "HR_max": tab["HR__max"].values, "Resp_max": tab["Resp__max"].values,
                                     "Temp_max": tab["Temp__max"].values, "MAP_min": tab["MAP__min"].values,
                                     "baslangic_saat": meta.t_sepsis.values, "olasilik": p})
                agg = prof.groupby("grup").agg(n=("yas", "size"), yas_medyan=("yas", "median"),
                                               SIRS_ort=("SIRS", "mean"), laktat_olculdu=("laktat_olculdu", "mean"),
                                               lab_sayisi_medyan=("olculen_lab_sayisi", "median"),
                                               vital_saat_medyan=("vital_olculen_saat", "median"),
                                               HR_max_medyan=("HR_max", "median"), Resp_max_medyan=("Resp_max", "median"),
                                               Temp_max_medyan=("Temp_max", "median"), MAP_min_medyan=("MAP_min", "median"),
                                               baslangic_medyan=("baslangic_saat", "median"),
                                               olasilik_medyan=("olasilik", "median")).reset_index()
                agg.insert(0, "test", h)
                agg.insert(0, "egitim", ts)
                prof_rows.append(agg)
    save_table(ctx, pd.DataFrame(lead_rows), "lead_time_sensitivity")
    save_table(ctx, pd.concat(prof_rows), "error_profiles")
    log_run(ctx, "errors", {})


FEATURE_ABLATIONS = ["eksiklik_yok", "yalniz_eksiklik", "yalniz_vital", "hastane_vekili_ekli"]


def stage_ablation_paired(ctx: Context):
    """Ayni kohortta ozellik ablation'i - ana model farki, eslestirilmis bootstrap ile (H3)."""
    main = pd.read_parquet(ctx.res / "predictions" / "main.parquet")
    main = main[main.split == "test"]
    rows = []
    for name in FEATURE_ABLATIONS:
        f = ctx.res / "predictions" / f"ablation_{name}.parquet"
        if not f.exists():
            continue
        ab = pd.read_parquet(f)
        ab = ab[ab.split == "test"]
        for m in sorted(set(ab.model)):
            for ts in HOSPITALS:
                for h in HOSPITALS:
                    a = main.query("model==@m and train_set==@ts and hospital==@h").set_index("patient_id")
                    b = ab.query("model==@m and train_set==@ts and hospital==@h").set_index("patient_id").loc[a.index]
                    r = mt.bootstrap(a.y.to_numpy(), {"ana": a.p.to_numpy(), name: b.p.to_numpy()},
                                     ctx.cfg["evaluation"]["bootstrap"], ctx.cfg["seed"], ref="ana")
                    rr = r[r.model == name].iloc[0]
                    rows.append({"ablation": name, "model": m, "egitim": ts, "test": h,
                                 "ayar": "ic" if ts == h else "dis", "auroc_ana": r[r.model == "ana"].auroc.item(),
                                 "auroc_ablation": rr.auroc, "d_auroc": rr.d_auroc_vs_ana, "d_auroc_lo": rr.d_auroc_lo,
                                 "d_auroc_hi": rr.d_auroc_hi, "d_auroc_p": rr.d_auroc_p})
    res = pd.DataFrame(rows)
    save_table(ctx, res, "ablation_paired")
    print(res.round(3).to_string(index=False))
