"""Ilk W saatten ozellik cikarimi (tablo ozellikleri + GRU-D icin saatlik tensor).

Sizinti kurali: yalnizca ICULOS <= W satirlari kullanilir; SepsisLabel hicbir ozellige girmez.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEMO, LABS, SITE_PROXY, TIME_VARS, VITALS

VITAL_STATS = ["last", "mean", "min", "max", "std", "slope"]
SIMPLE_CLINICAL = [  # B1: basit klinik model (en kotu vitaller + temel lablar)
    "HR__max", "SBP__min", "MAP__min", "Resp__max", "Temp__max", "Temp__min", "O2Sat__min",
    "Lactate__last", "WBC__last", "Creatinine__last", "Platelets__last", "Bilirubin_total__last",
    "Age", "Gender",
]


def build_tensor(hourly: pd.DataFrame, ids: pd.Index, W: int) -> np.ndarray:
    """(N, W, D) saatlik tensor; olculmeyen saat/degisken NaN."""
    h = hourly[(hourly["ICULOS"] >= 1) & (hourly["ICULOS"] <= W)]
    h = h[h["patient_id"].isin(ids)]
    i = ids.get_indexer(h["patient_id"])
    t = h["ICULOS"].to_numpy() - 1
    X = np.full((len(ids), W, len(TIME_VARS)), np.nan, dtype=np.float32)
    X[i, t, :] = h[TIME_VARS].to_numpy(dtype=np.float32)
    return X


def _last_index(M: np.ndarray) -> np.ndarray:
    W = M.shape[1]
    return np.where(M, np.arange(W)[None, :, None], -1).max(axis=1)


def tabular_features(X: np.ndarray, static: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    N, W, D = X.shape
    M = ~np.isnan(X)
    t = np.arange(W, dtype=np.float32)[None, :, None]
    last_idx = _last_index(M)
    last = np.take_along_axis(X, np.clip(last_idx, 0, None)[:, None, :], axis=1)[:, 0, :]
    last[last_idx < 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, mn, mx = np.nanmean(X, 1), np.nanmin(X, 1), np.nanmax(X, 1)
        std = np.nanstd(X, 1)
    n = M.sum(1).astype(np.float32)
    Xz = np.where(M, X, 0.0)
    St, Sv = (M * t).sum(1), Xz.sum(1)
    Stv, Stt = (Xz * t).sum(1), (M * t * t).sum(1)
    denom = n * Stt - St**2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((n >= 2) & (denom > 0), (n * Stv - St * Sv) / denom, np.nan)
    std = np.where(n >= 2, std, np.nan)
    tsl = np.where(last_idx >= 0, (W - 1) - last_idx, np.nan).astype(np.float32)

    cols, groups = {}, {"vital_stats": [], "lab_values": [], "miss_vital": [], "miss_lab": [],
                        "demo": list(DEMO), "site": list(SITE_PROXY), "scores": ["SIRS", "mqSOFA"]}
    stat_arr = {"last": last, "mean": mean, "min": mn, "max": mx, "std": std, "slope": slope}
    for d, v in enumerate(TIME_VARS):
        if v in VITALS:
            for s in VITAL_STATS:
                cols[f"{v}__{s}"] = stat_arr[s][:, d]
                groups["vital_stats"].append(f"{v}__{s}")
            g = "miss_vital"
        else:
            cols[f"{v}__last"] = last[:, d]
            cols[f"{v}__min"] = mn[:, d]   # yalnizca skorlar/B1 icin; model ozelligi degil
            cols[f"{v}__max"] = mx[:, d]
            groups["lab_values"].append(f"{v}__last")
            g = "miss_lab"
        cols[f"{v}__count"] = n[:, d]
        cols[f"{v}__tsl"] = tsl[:, d]
        groups[g] += [f"{v}__count", f"{v}__tsl"]
    vit_idx = [TIME_VARS.index(v) for v in VITALS if v != "EtCO2"]
    cols["hours_with_vitals"] = M[:, :, vit_idx].any(2).sum(1).astype(np.float32)
    cols["n_labs_measured"] = (n[:, [TIME_VARS.index(v) for v in LABS]] > 0).sum(1).astype(np.float32)
    groups["miss_vital"].append("hours_with_vitals")
    groups["miss_lab"].append("n_labs_measured")

    df = pd.DataFrame(cols, index=static.index)
    for c in DEMO + SITE_PROXY:
        df[c] = static[c].to_numpy(dtype=np.float32)
    # B0 klinik skorlar (pencere icindeki en kotu degerlerle; olculmeyen kriter "yok" sayilir)
    gt = lambda c, x: (df[c] > x).fillna(False)
    lt = lambda c, x: (df[c] < x).fillna(False)
    df["SIRS"] = ((gt("Temp__max", 38) | lt("Temp__min", 36)).astype(int) + gt("HR__max", 90).astype(int)
                  + (gt("Resp__max", 20) | lt("PaCO2__min", 32)).astype(int)
                  + (gt("WBC__max", 12) | lt("WBC__min", 4)).astype(int)).astype(np.float32)
    df["mqSOFA"] = ((df["Resp__max"] >= 22).fillna(False).astype(int)
                    + (df["SBP__min"] <= 100).fillna(False).astype(int)).astype(np.float32)
    return df, groups


def select_columns(groups: dict, fcfg: dict) -> list[str]:
    if fcfg.get("only_missingness"):
        cols = groups["miss_vital"] + (groups["miss_lab"] if fcfg.get("use_labs", True) else [])
        return cols
    cols = groups["vital_stats"] + groups["demo"]
    if fcfg.get("use_labs", True):
        cols += groups["lab_values"]
    if fcfg.get("use_missingness", True):
        cols += groups["miss_vital"] + (groups["miss_lab"] if fcfg.get("use_labs", True) else [])
    if fcfg.get("use_site_proxies", False):
        cols += groups["site"]
    return cols


def seq_var_index(fcfg: dict) -> list[int]:
    vars_ = TIME_VARS if fcfg.get("use_labs", True) else VITALS
    return [TIME_VARS.index(v) for v in vars_]


@dataclass
class Data:
    meta: pd.DataFrame            # kohort satirlari (index = patient_id)
    tab: pd.DataFrame             # tum tablo ozellikleri
    X: np.ndarray                 # (N, W, D) ham saatlik tensor
    groups: dict = field(default_factory=dict)

    @property
    def y(self) -> np.ndarray:
        return self.meta["y"].to_numpy()

    def __len__(self) -> int:
        return len(self.meta)

    def subset(self, idx) -> "Data":
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return Data(self.meta.iloc[idx], self.tab.iloc[idx], self.X[idx], self.groups)

    def where(self, mask: pd.Series | np.ndarray) -> "Data":
        return self.subset(np.asarray(mask, dtype=bool))

    @staticmethod
    def concat(parts: list["Data"]) -> "Data":
        return Data(pd.concat([p.meta for p in parts]), pd.concat([p.tab for p in parts]),
                    np.concatenate([p.X for p in parts]), parts[0].groups)


def build_data(hourly: pd.DataFrame, cohort: pd.DataFrame, W: int) -> Data:
    ids = pd.Index(cohort.index)
    X = build_tensor(hourly, ids, W)
    # Uyumlastirma: B'de >=90 yas "100" olarak kodlanmis, A'da en yuksek 89 -> iki hastanede 90'da kirpilir
    static = pd.DataFrame({"Age": cohort["age"].clip(upper=90), "Gender": cohort["gender"],
                           "HospAdmTime": cohort["hosp_adm_time"],
                           "Unit1": cohort["unit1"], "Unit2": cohort["unit2"]}, index=ids)
    tab, groups = tabular_features(X, static)
    return Data(cohort, tab, X, groups)
