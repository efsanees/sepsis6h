"""Kohort kurallari, sizinti ve olcut testleri (sentetik veriyle; gercek veri gerektirmez)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsis6h import metrics as mt
from sepsis6h.cohort import build_cohort, patient_summary, split_dev_test
from sepsis6h.config import TIME_VARS
from sepsis6h.features import build_data

CCFG = {"window_h": 6, "horizon_h": 48, "gap_h": 0, "min_age": 18, "late_sepsis": "negative"}


def make_patient(pid, hosp, n_hours, first_label=None, age=60, start=1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(start, start + n_hours)
    df = pd.DataFrame({v: rng.normal(100, 10, len(t)) for v in TIME_VARS})
    df["Age"], df["Gender"], df["Unit1"], df["Unit2"], df["HospAdmTime"] = age, 1, 1, 0, -2.0
    df["ICULOS"] = t
    df["SepsisLabel"] = 0 if first_label is None else (t >= first_label).astype(int)
    df.insert(0, "patient_id", pid)
    df.insert(1, "hospital", hosp)
    return df


def hourly_fixture():
    return pd.concat([
        make_patient("p1", "A", 30),                       # sepsis yok -> y=0
        make_patient("p2", "A", 30, first_label=1),        # etiket ilk satirda -> dislanir
        make_patient("p3", "A", 30, first_label=3),        # t_sepsis=9 -> y=1
        make_patient("p4", "B", 80, first_label=60),       # t_sepsis=66 > 54 -> y=0 (gec)
        make_patient("p5", "B", 5),                        # YBU <= 6 saat -> dislanir
        make_patient("p6", "B", 30, age=16),               # cocuk -> dislanir
        make_patient("p7", "B", 30, start=8),              # ilk 6 saatte satir yok -> dislanir
        make_patient("p8", "B", 60, first_label=48),       # t_sepsis=54 -> y=1 (ufuk siniri dahil)
    ], ignore_index=True)


def test_label_shift_and_cohort():
    s = patient_summary(hourly_fixture())
    assert s.loc["p3", "t_sepsis"] == 9
    assert bool(s.loc["p2", "label_at_first_row"])
    c, flow = build_cohort(s, CCFG)
    assert set(c.index) == {"p1", "p3", "p4", "p8"}
    assert c.loc["p3", "y"] == 1 and c.loc["p8", "y"] == 1
    assert c.loc["p4", "y"] == 0 and c.loc["p1", "y"] == 0
    assert flow.iloc[-1]["toplam"] == 2


def test_late_sepsis_exclusion_and_gap():
    s = patient_summary(hourly_fixture())
    c, _ = build_cohort(s, {**CCFG, "late_sepsis": "exclude"})
    assert "p4" not in c.index
    c, _ = build_cohort(s, {**CCFG, "gap_h": 6})     # 6 < t_sepsis <= 12 dislanir
    assert "p3" not in c.index and "p8" in c.index


def test_no_leakage_after_window():
    h = hourly_fixture()
    s = patient_summary(h)
    c, _ = build_cohort(s, CCFG)
    d1 = build_data(h, c, 6)
    h2 = h.copy()
    late = h2["ICULOS"] > 6
    h2.loc[late, TIME_VARS] = 9999.0                   # pencere sonrasini boz
    d2 = build_data(h2, c, 6)
    pd.testing.assert_frame_equal(d1.tab, d2.tab)
    assert np.array_equal(np.isnan(d1.X), np.isnan(d2.X))
    assert not any("SepsisLabel" in col for col in d1.tab.columns)


def test_split_is_patient_level():
    s = patient_summary(hourly_fixture())
    part = split_dev_test(s, 0.5, 0)
    assert part.index.is_unique and set(part) <= {"dev", "test"}


def test_metrics():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.6, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)    # mukemmel kalibre
    assert abs(mt.auroc(y, p) - roc_auc_score(y, p)) < 1e-9
    slope, citl = mt.calibration_slope_intercept(y, p)
    assert abs(slope - 1) < 0.08 and abs(citl) < 0.05
    slope2, _ = mt.calibration_slope_intercept(y, 1 / (1 + np.exp(-2 * mt.logit(p))))  # asiri guvenli
    assert slope2 < 0.6
    thr = mt.threshold_at_specificity(y, p, 0.9)
    assert abs(mt.operating_point(y, p, thr)["spec"] - 0.9) < 0.01


def test_net_benefit():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    pts = np.array([0.05, 0.2, 0.5])
    # Herkese mudahale: p=1 her hastada -> formulle ayni
    assert np.allclose(mt.net_benefit(y, np.ones(10), pts), mt.net_benefit_treat_all(y, pts))
    # Kusursuz model: yanlis alarm yok -> net fayda = prevalans, esikten bagimsiz
    assert np.allclose(mt.net_benefit(y, y.astype(float), pts), 0.2)
    # Hic kimseye: 0
    assert np.allclose(mt.net_benefit(y, np.zeros(10), pts), 0.0)
    # El hesabi: pt=0,25'te 1 DP + 1 YP -> 0,1 - 0,1 * (0,25 / 0,75)
    p = np.array([0.9, 0.1, 0.9, 0, 0, 0, 0, 0, 0, 0])
    assert np.isclose(mt.net_benefit(y, p, 0.25)[0], 0.1 - 0.1 / 3)
