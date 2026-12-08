"""Stage 4: reliability-aware surrogates.

A mixed-effects random forest separates a source offset from the composition effect, and a one-sided
conformal lower bound is calibrated by leave-one-source-out residuals, so that it targets a *new source*.
``double_loso_lower_bound`` removes the remaining circularity: the quantile used for source s comes from
models that never saw s.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut


class MixedEffectsForest:
    """y = f(x) + u(source) + e, f a random forest, u a source intercept shrunk towards zero (BLUP-like).

    A new source receives u = 0. ``std(X)`` is the spread of the individual trees plus ``offset``, a cheap
    local scale for normalised conformal scores.
    """

    def __init__(self, n_estimators: int = 300, min_samples_leaf: int = 2, n_iter: int = 6, offset: float = 1.0,
                 random_state: int = 42, n_jobs: int = -1):
        self.n_estimators, self.min_samples_leaf, self.n_iter = n_estimators, min_samples_leaf, n_iter
        self.offset, self.random_state, self.n_jobs = offset, random_state, n_jobs

    def fit(self, X, y, groups):
        X, y = np.asarray(X, float), np.asarray(y, float)
        g = pd.factorize(np.asarray(groups))[0]   # integer codes in order of appearance: label-type invariant
        u = {s: 0.0 for s in np.unique(g)}
        for _ in range(self.n_iter):
            ycur = y - np.array([u[s] for s in g])
            self.f_ = RandomForestRegressor(self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                            oob_score=True, random_state=self.random_state,
                                            n_jobs=self.n_jobs).fit(X, ycur)
            r = y - self.f_.oob_prediction_
            se2 = np.var(r - np.array([u[s] for s in g])) + 1e-6
            means = {s: r[g == s].mean() for s in u}
            n = {s: (g == s).sum() for s in u}
            su2 = max(np.var(list(means.values())) - se2 / np.mean(list(n.values())), 1e-6)
            u = {s: means[s] * n[s] * su2 / (n[s] * su2 + se2) for s in u}
        self.u_, self.sigma_source_, self.sigma_resid_ = u, float(np.sqrt(su2)), float(np.sqrt(se2))
        return self

    def predict(self, X):
        return self.f_.predict(np.asarray(X, float))

    def std(self, X):
        X = np.asarray(X, float)
        return np.std([t.predict(X) for t in self.f_.estimators_], axis=0) + self.offset


def _default_factory():
    return MixedEffectsForest()


def loso_predictions(X, y, groups, factory: Callable = _default_factory):
    """Leave-one-source-out point predictions and local scales for every row."""
    X, y, g = np.asarray(X, float), np.asarray(y, float), np.asarray(groups)
    p, s = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, groups=g):
        m = factory().fit(X[tr], y[tr], g[tr])
        p[te], s[te] = m.predict(X[te]), m.std(X[te])
    return p, s


def _quantile(scores, alpha):
    r = np.sort(scores)
    k = int(np.ceil((len(r) + 1) * (1 - alpha)))
    return r[min(k, len(r)) - 1]


def loso_lower_bound(X, y, groups, alpha: float = 0.2, factory: Callable = _default_factory):
    """Single-level LOSO conformal lower bound; q for each source is computed from the *other* sources' residuals.

    Returns a DataFrame with prediction, scale, q and lower bound per row. Cheap, but the models that produced
    the other sources' residuals did see source s; use ``double_loso_lower_bound`` for full nesting.
    """
    y, g = np.asarray(y, float), np.asarray(groups)
    p, s = loso_predictions(X, y, g, factory)
    sc = (p - y) / s
    q = np.empty(len(y))
    for gg in np.unique(g):
        m = g == gg
        q[m] = _quantile(sc[~m], alpha)
    return pd.DataFrame({"pred": p, "scale": s, "q": q, "lower": p - q * s, "y": y, "group": g})


def double_loso_lower_bound(X, y, groups, alpha: float = 0.2, factory: Callable = _default_factory,
                            n_jobs: int = 1):
    """Fully nested (double leave-one-source-out) conformal lower bound.

    For each source s the surrogate is refitted by LOSO on the data without s; the resulting residuals of the
    other sources set q_s, and the bound for the rows of s uses their ordinary LOSO prediction. Cost: about
    (number of sources)^2 model fits.
    """
    X, y, g = np.asarray(X, float), np.asarray(y, float), np.asarray(groups)
    p0, s0 = loso_predictions(X, y, g, factory)

    def inner(gg):
        idx = np.where(g != gg)[0]
        p, s = loso_predictions(X[idx], y[idx], g[idx], factory)
        return gg, _quantile((p - y[idx]) / s, alpha)

    qs = dict(Parallel(n_jobs=n_jobs)(delayed(inner)(gg) for gg in np.unique(g)))
    q = np.array([qs[gg] for gg in g])
    return pd.DataFrame({"pred": p0, "scale": s0, "q": q, "lower": p0 - q * s0, "y": y, "group": g})


def _wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def coverage_report(bound: pd.DataFrame, top_frac: float = 0.10) -> dict:
    """Coverage pooled (Wilson CI), per source, source-weighted, and among the rows with the highest bound
    (exact binomial CI) - the subset a designer would act on."""
    cov = bound.y.values >= bound.lower.values
    lo, hi = _wilson(cov.sum(), len(cov))
    per = bound.assign(covered=cov).groupby("group").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                                         q=("q", "first")).sort_values("n", ascending=False)
    k = int(np.ceil(top_frac * len(bound)))
    top = np.argsort(-bound.lower.values)[:k]
    hits = int(cov[top].sum())
    ci = binomtest(hits, k).proportion_ci(method="exact")
    return {"pooled": float(cov.mean()), "pooled_ci": (float(lo), float(hi)),
            "source_weighted": float(per.coverage.mean()), "per_source": per,
            "n_sources_below_half": int((per.coverage < 0.5).sum()),
            "top_k": k, "top_hits": hits, "top_ci": (float(ci.low), float(ci.high))}
