"""Degerlendirme olcutleri ve hasta duzeyinde bootstrap guven araliklari."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def auroc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    return average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan


def _newton_logistic(y, X, offset=None, iters=25):
    """Kucuk boyutlu lojistik regresyon (kalibrasyon egimi/kesisimi icin)."""
    beta = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu) + 1e-9
        g = X.T @ (y - mu)
        Hm = (X * w[:, None]).T @ X
        try:
            step = np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def calibration_slope_intercept(y, p):
    """Egim: y ~ a + b*logit(p). Kesisim (calibration-in-the-large): y ~ a + offset(logit(p))."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan
    lp = logit(p)
    slope = _newton_logistic(y, np.column_stack([np.ones_like(lp), lp]))[1]
    citl = _newton_logistic(y, np.ones((len(y), 1)), offset=lp)[0]
    return slope, citl


def ece(y, p, bins=10):
    """Esit frekansli 10 grupla beklenen kalibrasyon hatasi."""
    order = np.argsort(p)
    err = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            err += len(chunk) * abs(y[chunk].mean() - p[chunk].mean())
    return err / len(y)


def threshold_at_specificity(y, p, spec):
    """Negatiflerin `spec` kantili: bu esigin ustu alarm."""
    return float(np.quantile(p[y == 0], spec))


def operating_point(y, p, thr):
    alarm = p > thr
    tp, fp = (alarm & (y == 1)).sum(), (alarm & (y == 0)).sum()
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return {"sens": tp / n1 if n1 else np.nan, "spec": 1 - fp / n0 if n0 else np.nan,
            "ppv": tp / (tp + fp) if (tp + fp) else np.nan, "alarm_per_100": 100 * alarm.mean()}


def net_benefit(y, p, pts) -> np.ndarray:
    """Karar egrisi analizi (Vickers ve Elkin 2006): p >= pt olan hastaya mudahale edilirse
    net fayda = DP/N - YP/N * pt / (1 - pt). Esik olasiligi pt, klinisyenin bir dogru tespit
    icin kac gereksiz mudahaleyi kabul ettigini kodlar (pt=0,05 -> 19 yanlis alarma 1 dogru)."""
    y, p, pts = np.asarray(y), np.asarray(p), np.atleast_1d(np.asarray(pts, dtype=float))
    treat = p[None, :] >= pts[:, None]
    tp = (treat & (y[None, :] == 1)).sum(1) / len(y)
    fp = (treat & (y[None, :] == 0)).sum(1) / len(y)
    return tp - fp * pts / (1 - pts)


def net_benefit_treat_all(y, pts) -> np.ndarray:
    prev, pts = np.mean(y), np.atleast_1d(np.asarray(pts, dtype=float))
    return prev - (1 - prev) * pts / (1 - pts)


def point_metrics(y, p, thresholds: dict | None = None) -> dict:
    slope, citl = calibration_slope_intercept(y, p)
    out = {"n": len(y), "n_pos": int(y.sum()), "prev": y.mean(), "auroc": auroc(y, p),
           "auprc": auprc(y, p), "brier": np.mean((p - y) ** 2), "cal_slope": slope,
           "cal_intercept": citl, "ece": ece(y, p), "mean_p": p.mean()}
    for name, thr in (thresholds or {}).items():   # kaynakta secilen esik hedefe aynen tasinir
        for k, v in operating_point(y, p, thr).items():
            out[f"{k}@{name}"] = v
    for spec in (0.90, 0.95):                      # hedefte "kahin" esik (yalnizca karsilastirma)
        out[f"sens@oracle_spec{int(spec * 100)}"] = operating_point(y, p, threshold_at_specificity(y, p, spec))["sens"]
    return out


BOOT_KEYS = ["auroc", "auprc", "brier", "cal_slope", "cal_intercept", "ece"]


def bootstrap(y, preds: dict, n_boot=1000, seed=0, thresholds: dict | None = None,
              ref: str | None = None) -> pd.DataFrame:
    """Ayni bootstrap orneklemleri tum modellere uygulanir (eslestirilmis karsilastirma)."""
    rng = np.random.default_rng(seed)
    N = len(y)
    names = list(preds)
    boots = {m: [] for m in names}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        yb = y[idx]
        if yb.sum() == 0:
            continue
        for m in names:
            pb = preds[m][idx]
            s, c = calibration_slope_intercept(yb, pb)
            row = {"auroc": auroc(yb, pb), "auprc": auprc(yb, pb), "brier": np.mean((pb - yb) ** 2),
                   "cal_slope": s, "cal_intercept": c, "ece": ece(yb, pb)}
            for tn, thr in (thresholds or {}).get(m, {}).items():
                row[f"sens@{tn}"] = operating_point(yb, pb, thr)["sens"]
            boots[m].append(row)
    rows = []
    for m in names:
        pm = point_metrics(y, preds[m], (thresholds or {}).get(m))
        B = pd.DataFrame(boots[m])
        r = {"model": m, **pm}
        for k in B.columns:
            r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(B[k], [2.5, 97.5])
        if ref and m != ref:
            R = pd.DataFrame(boots[ref])
            for k in ("auroc", "auprc"):
                diff = B[k].to_numpy() - R[k].to_numpy()
                r[f"d_{k}_vs_{ref}"] = pm[k] - point_metrics(y, preds[ref])[k]
                r[f"d_{k}_lo"], r[f"d_{k}_hi"] = np.nanpercentile(diff, [2.5, 97.5])
                r[f"d_{k}_p"] = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def fmt_ci(row, k, digits=3):
    return f"{row[k]:.{digits}f} ({row[k + '_lo']:.{digits}f}–{row[k + '_hi']:.{digits}f})"
