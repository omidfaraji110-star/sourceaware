"""Stage 1: database audit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def group_summary(groups, X=None) -> pd.DataFrame:
    """Rows per source and, if ``X`` is given, distinct recipes per source.

    Returns one row per group with columns ``group``, ``n_rows`` and ``n_unique_rows``.
    """
    g = pd.Series(np.asarray(groups), name="group")
    out = g.value_counts().rename("n_rows").to_frame()
    if X is not None:
        Xa = pd.DataFrame(np.asarray(X)).round(8)
        out["n_unique_rows"] = Xa.assign(_g=g.values).drop_duplicates().groupby("_g").size()
    return out.reset_index().rename(columns={"index": "group"}).sort_values("n_rows", ascending=False,
                                                                           ignore_index=True)


def deterministic_target(X, y, tol: float = 1e-4) -> dict:
    """Check whether ``y`` is (almost) an exact linear function of ``X``.

    A target that is a formula of the inputs (e.g. an emission inventory) should be computed, not learned.
    Returns the R2 of an ordinary least-squares fit without intercept, the coefficients, and a flag.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    lr = LinearRegression(fit_intercept=False).fit(X, y)
    r2 = lr.score(X, y)
    return {"r2": float(r2), "coef": lr.coef_, "is_deterministic": bool(1 - r2 < tol)}


def closure(X, densities, lo: float = 0.85, hi: float = 1.10) -> pd.DataFrame:
    """Volume closure of mass recipes: sum(mass_i / density_i) per row.

    ``X`` holds masses per unit volume (kg/m3); ``densities`` the particle densities (kg/m3) in the same column
    order. Rows outside ``[lo, hi]`` probably omit a constituent or contain a unit error.
    """
    v = np.asarray(X, float) @ (1.0 / np.asarray(densities, float))
    return pd.DataFrame({"volume": v, "closes": (v >= lo) & (v <= hi)})
