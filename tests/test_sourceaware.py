import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

import sourceaware as sa


@pytest.fixture(scope="module")
def data():
    """Synthetic multi-source data: strong source offsets, weak within-source composition signal."""
    rng = np.random.default_rng(1)
    n_src, per = 12, 8
    g = np.repeat(np.arange(n_src), per)
    off = rng.normal(0, 10, n_src)
    X = rng.normal(size=(len(g), 4)) + off[g, None] * 0.05     # sources differ slightly in composition
    y = 40 + off[g] + 2 * X[:, 0] + rng.normal(0, 2, len(g))
    return X, y, g


def small_factory():
    return sa.MixedEffectsForest(n_estimators=40, n_iter=3, n_jobs=1)


def test_audit(data):
    X, y, g = data
    gs = sa.group_summary(g, X)
    assert gs.n_rows.sum() == len(y) and len(gs) == 12
    assert sa.deterministic_target(X, X @ [1, 2, 3, 4])["is_deterministic"]
    assert not sa.deterministic_target(X, y)["is_deterministic"]
    c = sa.closure(np.array([[1000, 0], [500, 0]]), [1000, 2000])
    assert list(c.closes) == [True, False]


def test_validation(data):
    X, y, g = data
    rf = {"RF": RandomForestRegressor(50, random_state=0)}
    t = sa.compare_schemes(rf, X, y, g, n_folds=5)
    assert t.loc["RF", "LOSO"] < t.loc["RF", "random"]           # source offsets cannot transfer
    assert sa.mean_baseline_loso(y, g) < 0
    assert len(sa.split_lottery(rf["RF"], X, y, n_splits=5)) == 5


def test_selection_between_source_only(data):
    X, y, g = data
    src_mean = pd.Series(y).groupby(g).transform("mean").values
    r = sa.selection_test(src_mean, y, g, n_perm=300)              # a score that only knows the source
    assert r.p_global < 0.05 and r.p_within_source > 0.2          # gain is between-source only
    assert r.summary()["k"] == int(np.ceil(0.1 * len(y)))
    r2 = sa.selection_test(X[:, 0], y, g, n_perm=300)
    assert r2.p_within_source < 0.2                                # genuine within-source ranking


def test_conformal(data):
    X, y, g = data
    b = sa.loso_lower_bound(X, y, g, alpha=0.2, factory=small_factory)
    rep = sa.coverage_report(b)
    assert 0.5 < rep["pooled"] <= 1.0 and rep["top_k"] == int(np.ceil(0.1 * len(y)))
    assert set(rep["per_source"].index) == set(np.unique(g))
    d = sa.double_loso_lower_bound(X[:48], y[:48], g[:48], factory=small_factory)
    assert np.isfinite(d.lower).all()


def test_design(data):
    X, y, g = data
    ad = sa.ApplicabilityDomain(90).fit(X, g)
    assert ad.inside(X).mean() > 0.9 and not ad.inside(X[:1] + 100).any()
    a, dist = sa.AnchorEvaluator(3).fit(X, y)(X[:5])
    assert a.shape == (5,) and (dist >= 0).all()
    hv = sa.hypervolume_mc([[1.0, 0.0]], ref=[(0, 1), (1, 0)], maximise=[True, False], n=20000)
    assert hv == pytest.approx(1.0)
    assert sa.hypervolume_mc([[0.5, 0.5]], ref=[(0, 1), (1, 0)], maximise=[True, False], n=20000) == pytest.approx(0.25, abs=0.02)


def test_case_study_regression():
    """Numbers reported in the paper (bundled database of Schossler et al. 2025, CC BY 4.0)."""
    import pathlib
    f = pathlib.Path(__file__).parents[1] / "examples" / "data" / "schossler2025_3dcp.csv"
    d = pd.read_csv(f)
    F = ["C", "W", "FineAgg", "FA", "SF", "SP", "S", "Admix", "F"]
    X, y, g = d[F].values, d.CS.values, d.ref.values
    assert sa.mean_baseline_loso(y, g) == pytest.approx(-0.184, abs=1e-3)
    wb = -X[:, 1] / (X[:, 0] + X[:, 3] + X[:, 4] + X[:, 6])
    r = sa.selection_test(wb, y, g, n_perm=2000, seed=0)
    assert r.gain == pytest.approx(17.71, abs=0.01)
    assert r.p_global < 0.01 and r.p_within_source > 0.5
    assert r.loo_range == pytest.approx((9.34, 29.92), abs=0.01)
    assert sa.deterministic_target(X, d.CF.values)["is_deterministic"]
    assert sa.ApplicabilityDomain(90).fit(X, g).tau_ == pytest.approx(3.71, abs=0.01)
