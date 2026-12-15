"""Kesifsel veri analizi ve veri kalitesi raporu (ders 5. hafta kaniti)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TIME_VARS, VITALS


def _iqr(s: pd.Series, d=1) -> str:
    s = s.dropna()
    return f"{s.median():.{d}f} [{s.quantile(.25):.{d}f}–{s.quantile(.75):.{d}f}]" if len(s) else "-"


def data_checks(hourly: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    dup = hourly.duplicated(["patient_id", "ICULOS"]).sum()
    g = hourly.sort_values(["patient_id", "ICULOS"]).groupby("patient_id")["ICULOS"]
    gaps = (g.diff().dropna() != 1).sum()
    rows = []
    for h, s in summary.groupby("hospital"):
        sep = s[s.ever_septic == 1]
        rows.append({
            "hastane": h, "hasta": len(s), "satir": int(s.n_rows.sum()),
            "ICULOS_ilk_satir_1_orani": (s.first_iculos == 1).mean(),
            "ICULOS_ilk_satir_maks": int(s.first_iculos.max()),
            "YBU_sure_saat_medyan": s.last_iculos.median(),
            "sepsisli_hasta": len(sep), "sepsis_orani": s.ever_septic.mean(),
            "etiket_ilk_satirda_1": int(sep.label_at_first_row.sum()),
            "etiketi_0a_donen_hasta": int((s.label_reverts > 0).sum()),
            "t_sepsis_medyan": sep.t_sepsis.median(),
            "yas_min": s.age.min(), "yas_maks": s.age.max(),
            "Unit_bilinmiyor_orani": (s.unit == "Bilinmiyor").mean(),
        })
    df = pd.DataFrame(rows)
    df["tekrarlayan_ICULOS_satiri(tum)"] = int(dup)
    df["ardisik_olmayan_ICULOS(tum)"] = int(gaps)
    return df


def table1(cohort: pd.DataFrame, tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(f"Hastane {h}", cohort.hospital == h) for h in ("A", "B")]
    groups += [(f"Hastane {h}, sonuc+", (cohort.hospital == h) & (cohort.y == 1)) for h in ("A", "B")]
    for name, m in groups:
        c, t = cohort[m], tab.loc[cohort.index[m]]
        rows.append({
            "grup": name, "n": len(c), "sepsis (48 s) n (%)": f"{c.y.sum()} ({100 * c.y.mean():.1f})",
            "yas": _iqr(c.age), "erkek %": f"{100 * c.gender.mean():.1f}",
            "MICU / SICU / bilinmiyor %": " / ".join(f"{100 * (c.unit == u).mean():.0f}" for u in ("MICU", "SICU", "Bilinmiyor")),
            "hastane→YBU saat": _iqr(-c.hosp_adm_time),
            "YBU kaydi saat": _iqr(c.last_iculos, 0),
            "baslangic saati (pozitif)": _iqr(c.t_sepsis[c.y == 1], 0),
            "HR maks": _iqr(t["HR__max"]), "SBP min": _iqr(t["SBP__min"]), "Resp maks": _iqr(t["Resp__max"]),
            "Temp maks": _iqr(t["Temp__max"]), "SIRS>=2 %": f"{100 * (t.SIRS >= 2).mean():.1f}",
            "laktat olculmus %": f"{100 * (t['Lactate__count'] > 0).mean():.1f}",
            "olculen lab sayisi": _iqr(t["n_labs_measured"], 0),
        })
    return pd.DataFrame(rows).set_index("grup").T.reset_index().rename(columns={"index": "ozellik"})


def window_quality(X: np.ndarray, cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, v in enumerate(TIME_VARS):
        for h in ("A", "B"):
            m = (cohort.hospital == h).to_numpy()
            x = X[m, :, d]
            obs = x[~np.isnan(x)]
            rows.append({"degisken": v, "tur": "vital" if v in VITALS else "lab", "hastane": h,
                         "hucre_eksik_orani": np.isnan(x).mean(),
                         "hastada_hic_olculmemis_orani": np.isnan(x).all(1).mean(),
                         "p0.5": np.percentile(obs, 0.5) if len(obs) else np.nan,
                         "medyan": np.median(obs) if len(obs) else np.nan,
                         "p99.5": np.percentile(obs, 99.5) if len(obs) else np.nan,
                         "min": obs.min() if len(obs) else np.nan, "maks": obs.max() if len(obs) else np.nan})
    return pd.DataFrame(rows)
