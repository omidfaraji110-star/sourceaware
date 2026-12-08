"""Stage 5: design support - applicability domain, an evaluator the optimiser never sees, hypervolume."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import NearestNeighbors


class ApplicabilityDomain:
    """Standardised nearest-neighbour distance to the training data, thresholded at a percentile of the same
    distance for held-out sources: a design may be as novel as a typical new laboratory, and no more."""

    def __init__(self, percentile: float = 90):
        self.percentile = percentile

    def fit(self, X, groups):
        X, g = np.asarray(X, float), np.asarray(groups)
        self.sd_ = X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = X / self.sd_
        d = np.empty(len(X))
        for tr, te in LeaveOneGroupOut().split(Z, groups=g):
            d[te] = NearestNeighbors(n_neighbors=1).fit(Z[tr]).kneighbors(Z[te])[0][:, 0]
        self.loso_dist_ = d
        self.tau_ = float(np.percentile(d, self.percentile))
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(Z)
        return self

    def distance(self, X):
        return self.nn_.kneighbors(np.atleast_2d(X) / self.sd_)[0][:, 0]

    def inside(self, X):
        return self.distance(X) <= self.tau_


class AnchorEvaluator:
    """Judges designs by the measured property of their k nearest recorded samples (standardised space).

    It never enters the optimisation, so comparing formulations with it is not circular. It measures closeness
    to recorded evidence, not the property a design would reach; report the anchor distance alongside.
    """

    def __init__(self, k: int = 3):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.sd_ = X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.y_ = np.asarray(y, float)
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(X / self.sd_)
        return self

    def __call__(self, X):
        dist, idx = self.nn_.kneighbors(np.atleast_2d(X) / self.sd_)
        return self.y_[idx].mean(1), dist.mean(1)


def hypervolume_mc(points, ref, maximise, n: int = 200_000, seed: int = 0) -> float:
    """Monte-Carlo hypervolume (fraction of the reference box dominated by ``points``).

    ``ref``: for each objective, (worst, best) bounds of the box; ``maximise``: booleans per objective.
    """
    P = np.atleast_2d(np.asarray(points, float))
    if P.size == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    lo = np.array([min(a, b) for a, b in ref])
    hi = np.array([max(a, b) for a, b in ref])
    S = lo + rng.random((n, len(ref))) * (hi - lo)
    dom = np.zeros(n, bool)
    for p in P:
        ok = np.ones(n, bool)
        for j, mx in enumerate(maximise):
            ok &= (S[:, j] <= p[j]) if mx else (S[:, j] >= p[j])
        dom |= ok
    return float(dom.mean())
