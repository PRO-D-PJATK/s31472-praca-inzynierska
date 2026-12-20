import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class Cols(BaseEstimator, TransformerMixin):
    """Picks feature columns, log(1 + x) for the columns in `log`."""

    def __init__(self, cols, log=()):
        self.cols, self.log = cols, log

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X[list(self.cols)].astype(float).copy()
        for c in self.log:
            X[c] = np.log1p(X[c])
        return X.to_numpy()


class RatingRule(BaseEstimator, ClassifierMixin):
    """Score = median B2 of clean training accounts in the same rating band minus B2 of the account."""

    def __init__(self, width=100, min_n=5):
        self.width, self.min_n = width, min_n

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        c = X[y == 0]
        self.band_ = np.floor(c[:, 1] / self.width).astype(int)
        self.b2_ = c[:, 0]
        self.classes_ = np.array([0, 1])
        return self

    def _median(self, band):
        # widen the band until it has at least min_n clean accounts
        r = 0
        while True:
            v = self.b2_[np.abs(self.band_ - band) <= r]
            if len(v) >= self.min_n or r > 50:
                return np.median(v)
            r += 1

    def decision_function(self, X):
        X = np.asarray(X, float)
        bands = np.floor(X[:, 1] / self.width).astype(int)
        cache = {b: self._median(b) for b in np.unique(bands)}
        return np.array([cache[b] for b in bands]) - X[:, 0]


def make(spec, params, seed, mcfg):
    kind = spec["model"]
    cols = mcfg["feature_sets"][spec.get("features", "B")]
    if kind == "rule":
        r = mcfg["rule"]
        return Pipeline([("cols", Cols(["B2", "B3"])), ("m", RatingRule(r["band_width"], r["min_clean"]))])
    if kind == "lr":
        log = [c for c in mcfg["lr_log"] if c in cols]
        return Pipeline([("cols", Cols(cols, log)), ("sc", StandardScaler()),
                         ("m", LogisticRegression(C=params.get("C", 1.0), max_iter=mcfg["lr_max_iter"]))])
    if kind == "lgbm":
        return Pipeline([("cols", Cols(cols)),
                         ("m", LGBMClassifier(random_state=seed, **mcfg["lgbm_fixed"], **params))])
    raise ValueError(f"unknown model: {kind}")


def grid(spec, mcfg):
    """Settings checked in the inner cross-validation. Without tune: library defaults (C = 1 for LR)."""
    if not spec.get("tune") or spec["model"] == "rule":
        return [{}]
    return list(ParameterGrid(mcfg["lr_grid"] if spec["model"] == "lr" else mcfg["lgbm_grid"]))


def score(model, X):
    m = model.steps[-1][1]
    return model.decision_function(X) if hasattr(m, "decision_function") else model.predict_proba(X)[:, 1]
