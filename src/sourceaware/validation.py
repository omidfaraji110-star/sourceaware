"""Stage 2: source-aware validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, cross_val_predict, train_test_split


def split_lottery(model, X, y, n_splits: int = 100, test_size: float = 0.2, seed: int = 0) -> np.ndarray:
    """Test R2 over ``n_splits`` random train/test splits: how much a single reported split can vary."""
    X, y = np.asarray(X), np.asarray(y)
    out = np.empty(n_splits)
    for i in range(n_splits):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed + i)
        out[i] = r2_score(yte, clone(model).fit(Xtr, ytr).predict(Xte))
    return out


def _recipe_ids(X):
    return pd.DataFrame(np.asarray(X)).round(8).astype(str).agg("|".join, axis=1).factorize()[0]


def compare_schemes(models: dict, X, y, groups, n_folds: int = 10, seed: int = 0) -> pd.DataFrame:
    """Cross-validated R2 of each model under random k-fold, leave-recipe-out and leave-one-source-out.

    Identical recipes (same input row) are kept together in the leave-recipe-out scheme.
    """
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    recipes = _recipe_ids(X)
    schemes = {
        "random": (KFold(n_folds, shuffle=True, random_state=seed), None),
        "leave-recipe-out": (GroupKFold(min(n_folds, len(np.unique(recipes)))), recipes),
        "LOSO": (LeaveOneGroupOut(), groups),
    }
    rows = []
    for name, m in models.items():
        for s, (cv, grp) in schemes.items():
            p = cross_val_predict(clone(m), X, y, cv=cv, groups=grp)
            rows.append({"model": name, "scheme": s, "R2": r2_score(y, p)})
    return pd.DataFrame(rows).pivot(index="model", columns="scheme", values="R2")[list(schemes)]


def mean_baseline_loso(y, groups) -> float:
    """R2 of predicting, for each held-out source, the mean of all training rows. The baseline to beat."""
    y, groups = np.asarray(y, float), np.asarray(groups)
    p = np.empty_like(y)
    for gg in np.unique(groups):
        m = groups == gg
        p[m] = y[~m].mean()
    return float(r2_score(y, p))
