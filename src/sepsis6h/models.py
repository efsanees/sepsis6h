"""Modeller: klinik skorlar (B0), lojistik regresyon (B1, LR-tam), LightGBM, GRU-D.

Tum modeller ayni arayuzu kullanir: fit(Data) ve predict(Data) -> olasilik.
Egitilen modeller 5 katli CV toplulugu olarak kurulur: her kat modeli kendi disarida
kalan katini tahmin eder (OOF; esik secimi ve yeniden kalibrasyon icin), test tahmini
5 kat modelinin ortalamasidir. Erken durdurma, katin egitim kisminden ayrilan ic
dogrulama parcasiyla yapilir; boylece OOF tahminleri temiz kalir.
"""
from __future__ import annotations

import copy
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .features import Data

warnings.filterwarnings("ignore", message=".*Skipping features without any observed values.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------- yardimcilar
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lo: float = 0.5, hi: float = 99.5):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo_ = np.nanpercentile(X, self.lo, axis=0)
            self.hi_ = np.nanpercentile(X, self.hi, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def _strat_split(n_or_y, frac, seed):
    y = np.asarray(n_or_y)
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=frac, stratify=y, random_state=seed)


# ----------------------------------------------------------------------------- B0 / LR
class ScoreModel:
    """Tek bir klinik skoru (SIRS, mqSOFA) gelistirme verisinde olasiliga esler."""

    def __init__(self, score: str, **_):
        self.score = score

    def fit(self, d: Data):
        self.m = LogisticRegression().fit(d.tab[[self.score]].to_numpy(), d.y)
        return self

    def predict(self, d: Data) -> np.ndarray:
        return self.m.predict_proba(d.tab[[self.score]].to_numpy())[:, 1]


class LRModel:
    def __init__(self, cols, C: float = 1.0, indicator: bool = True, seed: int = 0, **_):
        self.cols, self.C, self.indicator = list(cols), C, indicator

    def _pipe(self):
        return make_pipeline(Winsorizer(), SimpleImputer(strategy="median", add_indicator=self.indicator),
                             StandardScaler(), LogisticRegression(C=self.C, max_iter=5000))

    def fit(self, d: Data):
        self.m = self._pipe().fit(d.tab[self.cols].to_numpy(dtype=float), d.y)
        return self

    def predict(self, d: Data) -> np.ndarray:
        return self.m.predict_proba(d.tab[self.cols].to_numpy(dtype=float))[:, 1]


def tune_lr(d: Data, cols, C_grid, indicator: bool, seed: int) -> float:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best, best_C = np.inf, C_grid[0]
    for C in C_grid:
        losses = []
        for tr, va in skf.split(np.zeros(len(d)), d.y):
            m = LRModel(cols, C, indicator).fit(d.subset(tr))
            losses.append(log_loss(d.y[va], m.predict(d.subset(va))))
        if np.mean(losses) < best:
            best, best_C = np.mean(losses), C
    return best_C


# ----------------------------------------------------------------------------- LightGBM
BASE_LGBM = dict(objective="binary", verbose=-1, bagging_freq=1, n_jobs=-1)


class LGBMModel:
    def __init__(self, cols, params: dict, impute: bool = False, n_estimators: int | None = None,
                 early_stop_frac: float = 0.1, seed: int = 0, **_):
        self.cols, self.params, self.impute = list(cols), dict(params), impute
        self.n_estimators, self.es_frac, self.seed = n_estimators, early_stop_frac, seed

    def _X(self, d: Data):
        X = d.tab[self.cols]
        return X.fillna(self.med_) if self.impute else X

    def fit(self, d: Data):
        self.med_ = d.tab[self.cols].median()
        X, y = self._X(d), d.y
        p = {**BASE_LGBM, **self.params, "random_state": self.seed}
        if self.n_estimators:
            self.m = lgb.LGBMClassifier(n_estimators=self.n_estimators, **p).fit(X, y)
        else:
            tr, va = _strat_split(y, self.es_frac, self.seed)
            self.m = lgb.LGBMClassifier(n_estimators=3000, **p)
            self.m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])],
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict(self, d: Data) -> np.ndarray:
        return self.m.predict_proba(self._X(d))[:, 1]


def tune_lgbm(d: Data, cols, impute: bool, n_trials: int, seed: int) -> dict:
    X = d.tab[cols]
    if impute:
        X = X.fillna(X.median())
    dset = lgb.Dataset(X, d.y, free_raw_data=False)

    def objective(trial):
        p = {**BASE_LGBM,
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             "num_leaves": trial.suggest_int("num_leaves", 7, 63),
             "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
             "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
             "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
             "seed": seed}
        res = lgb.cv(p, dset, num_boost_round=3000, nfold=5, stratified=True, seed=seed,
                     callbacks=[lgb.early_stopping(100, verbose=False)])
        key = [k for k in res if k.endswith("binary_logloss-mean")][0]
        trial.set_user_attr("best_iter", len(res[key]))
        return float(res[key][-1])

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["best_iter"] = study.best_trial.user_attrs["best_iter"]
    best["cv_logloss"] = study.best_value
    return best


# ----------------------------------------------------------------------------- GRU-D
class _GRUDNet(nn.Module):
    """GRU-D (Che vd. 2018): eksik girdi ve gizli durum icin ogrenilen zamansal sonumleme."""

    def __init__(self, D: int, S: int, hidden: int, dropout: float, use_missing: bool):
        super().__init__()
        self.use_missing = use_missing
        self.w_x = nn.Parameter(torch.zeros(D))
        self.b_x = nn.Parameter(torch.zeros(D))
        self.gamma_h = nn.Linear(D, hidden)
        self.cell = nn.GRUCell(2 * D if use_missing else D, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden + S, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))
        self.hidden = hidden

    def forward(self, x, m, delta, xff, static):
        N, T, D = x.shape
        h = x.new_zeros(N, self.hidden)
        x_last = x.new_zeros(N, D)          # standartlastirilmis uzayda egitim ortalamasi = 0
        for t in range(T):
            if self.use_missing:
                mt, dt = m[:, t], delta[:, t]
                gx = torch.exp(-torch.relu(self.w_x * dt + self.b_x))
                x_hat = mt * x[:, t] + (1 - mt) * (gx * x_last)
                x_last = torch.where(mt > 0, x[:, t], x_last)
                h = torch.exp(-torch.relu(self.gamma_h(dt))) * h
                inp = torch.cat([x_hat, mt], 1)
            else:                            # ablation: ileri doldurma + ortalama, eksiklik bilgisi yok
                inp = xff[:, t]
            h = self.cell(inp, h)
        return self.head(torch.cat([self.drop(h), static], 1)).squeeze(1)


class GRUDModel:
    def __init__(self, var_idx, hidden=64, dropout=0.2, lr=1e-3, weight_decay=1e-5, batch_size=256,
                 max_epochs=60, patience=6, use_missing=True, early_stop_frac=0.1, seed=0, **_):
        self.var_idx = list(var_idx)
        self.hp = dict(hidden=hidden, dropout=dropout, lr=lr, weight_decay=weight_decay,
                       batch_size=batch_size, max_epochs=max_epochs, patience=patience)
        self.use_missing, self.es_frac, self.seed = use_missing, early_stop_frac, seed

    # -- girdi hazirlama (istatistikler yalnizca egitim verisinden)
    def _fit_stats(self, d: Data):
        X = d.X[:, :, self.var_idx].astype(np.float64)
        flat = X.reshape(-1, X.shape[2])
        # Egitimde hic olculmemis degisken (or. A'da EtCO2) tahminde de "olculmemis" sayilir
        self.obs_ = (~np.isnan(flat)).any(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo_, self.hi_ = np.nanpercentile(flat, 0.5, 0), np.nanpercentile(flat, 99.5, 0)
            clipped = np.clip(flat, self.lo_, self.hi_)
            self.mu_, self.sd_ = np.nanmean(clipped, 0), np.nanstd(clipped, 0)
        self.mu_ = np.nan_to_num(self.mu_)
        self.sd_ = np.where(np.nan_to_num(self.sd_) > 0, np.nan_to_num(self.sd_), 1.0)
        st = d.tab[["Age", "Gender", "HospAdmTime"]].to_numpy(dtype=np.float64)
        st[:, 2] = np.clip(st[:, 2], -500, 0)
        self.st_mu_, self.st_sd_ = np.nanmean(st, 0), np.nanstd(st, 0) + 1e-6

    def _tensors(self, d: Data):
        X = d.X[:, :, self.var_idx].astype(np.float64)
        M = ~np.isnan(X) & self.obs_[None, None, :]
        with np.errstate(invalid="ignore"):
            Z = np.where(M, (np.clip(X, self.lo_, self.hi_) - self.mu_) / self.sd_, 0.0)
        N, T, D = Z.shape
        delta = np.zeros_like(Z)
        for t in range(1, T):
            delta[:, t] = np.where(M[:, t - 1], 1.0, 1.0 + delta[:, t - 1])
        delta /= T
        # ileri doldurma (ablation icin)
        xff = Z.copy()
        last = np.zeros((N, D))
        for t in range(T):
            last = np.where(M[:, t], Z[:, t], last)
            xff[:, t] = last
        st = d.tab[["Age", "Gender", "HospAdmTime"]].to_numpy(dtype=np.float64)
        st[:, 2] = np.clip(st[:, 2], -500, 0)
        st = np.nan_to_num((st - self.st_mu_) / self.st_sd_)
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        return f(Z), f(M.astype(np.float32)), f(delta), f(xff), f(st)

    def fit(self, d: Data):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._fit_stats(d)
        tr, va = _strat_split(d.y, self.es_frac, self.seed)
        Ttr, Tva = self._tensors(d.subset(tr)), self._tensors(d.subset(va))
        ytr = torch.tensor(d.y[tr], dtype=torch.float32)
        yva = torch.tensor(d.y[va], dtype=torch.float32)
        D, S = Ttr[0].shape[2], Ttr[4].shape[1]
        self.net = _GRUDNet(D, S, self.hp["hidden"], self.hp["dropout"], self.use_missing)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr"], weight_decay=self.hp["weight_decay"])
        lossf = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(self.hp["max_epochs"]):
            self.net.train()
            perm = torch.randperm(len(ytr), generator=g)
            for s in range(0, len(perm), self.hp["batch_size"]):
                b = perm[s:s + self.hp["batch_size"]]
                opt.zero_grad()
                loss = lossf(self.net(*(a[b] for a in Ttr)), ytr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = lossf(self.net(*Tva), yva).item()
            if vl < best - 1e-5:
                best, best_state, wait = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.hp["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_ = epoch + 1
        return self

    def predict(self, d: Data) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(*self._tensors(d))).numpy().astype(float)


def tune_grud(d: Data, var_idx, base: dict, n_trials: int, seed: int) -> dict:
    """GRU-D ayar aramasi: gelistirme verisinin %80'inde egitim, %20'sinde log-kayip (Optuna TPE)."""
    tr, va = _strat_split(d.y, 0.2, seed)
    dtr, dva = d.subset(tr), d.subset(va)

    def objective(trial):
        hp = {**base,
              "hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
              "dropout": trial.suggest_float("dropout", 0.0, 0.5),
              "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
              "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
              "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512])}
        m = GRUDModel(var_idx, seed=seed, **hp).fit(dtr)
        return float(log_loss(dva.y, np.clip(m.predict(dva), 1e-7, 1 - 1e-7)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["val_logloss"] = study.best_value
    return best


# ----------------------------------------------------------------------------- CV toplulugu
class CVEnsemble:
    def __init__(self, factory, n_folds: int = 5, seed: int = 0):
        self.factory, self.n_folds, self.seed = factory, n_folds, seed

    def fit(self, d: Data):
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        self.models, self.oof = [], np.zeros(len(d))
        for k, (tr, va) in enumerate(skf.split(np.zeros(len(d)), d.y)):
            m = self.factory(self.seed + k).fit(d.subset(tr))
            self.oof[va] = m.predict(d.subset(va))
            self.models.append(m)
        self.oof_ids = d.meta.index.to_numpy()
        return self

    def predict(self, d: Data) -> np.ndarray:
        return np.mean([m.predict(d) for m in self.models], axis=0)
