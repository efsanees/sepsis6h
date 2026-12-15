"""Hasta ozeti, sepsis baslangic zamani ve landmark kohortu.

Veri sayfasina gore sepsisli hastada SepsisLabel, t >= t_sepsis - 6 saatlerinde 1'dir.
Bu nedenle t_sepsis = (SepsisLabel'in ilk 1 oldugu ICULOS) + 6.
Etiket ilk kayit satirinda zaten 1 ise gercek baslangic belirsizdir (<= ilk satir + 6):
bu hastalar "pencerede/oncesinde sepsis" olarak dislanir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_SHIFT_H = 6


def patient_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.sort_values(["patient_id", "ICULOS"])
    g = h.groupby("patient_id", sort=True, observed=True)
    s = pd.DataFrame({
        "hospital": g["hospital"].first().astype(str),
        "age": g["Age"].first(),
        "gender": g["Gender"].first(),
        "unit1": g["Unit1"].max(),
        "unit2": g["Unit2"].max(),
        "hosp_adm_time": g["HospAdmTime"].first(),
        "first_iculos": g["ICULOS"].min(),
        "last_iculos": g["ICULOS"].max(),
        "n_rows": g.size(),
        "ever_septic": g["SepsisLabel"].max().astype(int),
    })
    pos = h.loc[h["SepsisLabel"] == 1]
    s["first_label_iculos"] = pos.groupby("patient_id")["ICULOS"].min()
    # Etiket monotonik mi? (1 olduktan sonra 0'a donen satir sayisi)
    after = h.merge(s[["first_label_iculos"]], left_on="patient_id", right_index=True)
    bad = after[(after["ICULOS"] >= after["first_label_iculos"]) & (after["SepsisLabel"] == 0)]
    s["label_reverts"] = bad.groupby("patient_id").size().reindex(s.index).fillna(0).astype(int)
    s["label_at_first_row"] = s["first_label_iculos"].eq(s["first_iculos"])
    s["t_sepsis"] = s["first_label_iculos"] + LABEL_SHIFT_H
    s["unit"] = np.select([s["unit1"] == 1, s["unit2"] == 1], ["MICU", "SICU"], default="Bilinmiyor")
    return s


def build_cohort(summary: pd.DataFrame, ccfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Landmark kohortu ve dahil/haric akis tablosunu dondurur."""
    W, H = ccfg["window_h"], ccfg["horizon_h"]
    gap, late = ccfg.get("gap_h", 0), ccfg.get("late_sepsis", "negative")
    s = summary.copy()
    septic = s["ever_septic"] == 1
    steps = [
        ("Tum YBU kayitlari", pd.Series(True, index=s.index)),
        (f"Yas >= {ccfg['min_age']}", s["age"] >= ccfg["min_age"]),
        (f"Ilk {W} saatte en az bir kayit satiri", s["first_iculos"] <= W),
        (f"YBU kaydi > {W} saat (landmark sonrasi izlem var)", s["last_iculos"] >= W + 1),
        (f"Sepsis baslangici <= {W}. saat veya belirsiz degil",
         ~(septic & (s["label_at_first_row"] | (s["t_sepsis"] <= W)))),
    ]
    if gap > 0:
        steps.append((f"Sepsis baslangici {W}-{W + gap}. saat arasinda degil (bosluk)",
                      ~(septic & (s["t_sepsis"] > W) & (s["t_sepsis"] <= W + gap))))
    if late == "exclude":
        steps.append((f"Sepsis baslangici {W + H}. saatten sonra degil",
                      ~(septic & (s["t_sepsis"] > W + H))))
    keep = pd.Series(True, index=s.index)
    flow = []
    for name, cond in steps:
        keep &= cond.fillna(False)
        sub = s[keep]
        flow.append({"adim": name, "A": int((sub.hospital == "A").sum()),
                     "B": int((sub.hospital == "B").sum()), "toplam": int(keep.sum())})
    c = s[keep].copy()
    c["y"] = (septic[keep] & (c["t_sepsis"] > W) & (c["t_sepsis"] <= W + H)).astype(int)
    c["lead_time_h"] = np.where(c["y"] == 1, c["t_sepsis"] - W, np.nan)
    flow_df = pd.DataFrame(flow)
    pos = c.groupby("hospital")["y"].agg(["sum", "mean"]).reindex(["A", "B"]).fillna(0)
    flow_df.loc[len(flow_df)] = {"adim": f"Sonuc pozitif ({W} < t_sepsis <= {W + H})",
                                 "A": int(pos.loc["A", "sum"]), "B": int(pos.loc["B", "sum"]),
                                 "toplam": int(c["y"].sum())}
    return c, flow_df


def split_dev_test(summary: pd.DataFrame, test_frac: float, seed: int) -> pd.Series:
    """Hasta duzeyinde dev/test ayrimi, TUM hastalar uzerinde bir kez yapilir.

    Hastane x sepsis (ever_septic) icinde tabakalidir. Kohort varyantlari (farkli pencere,
    ufuk) ayni bolumu miras alir; boylece bir hasta hicbir deneyde hem dev hem testte olmaz.
    """
    rng = np.random.default_rng(seed)
    part = pd.Series("dev", index=summary.index)
    for _, idx in summary.groupby(["hospital", "ever_septic"]).groups.items():
        idx = np.array(sorted(idx))
        n_test = int(round(len(idx) * test_frac))
        part.loc[rng.choice(idx, n_test, replace=False)] = "test"
    return part
