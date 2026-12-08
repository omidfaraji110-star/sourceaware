"""Case study of the paper: the public 3DCP database of Schossler et al. (2025), run end to end with sourceaware.

Usage:  python case_study_3dcp.py path/to/dataset_enriched.csv [--double]
The CSV needs the nine constituent columns, CS (MPa) and a source label column ``ref``.
``--double`` adds the fully nested (double LOSO) calibration, about (sources)^2 forest fits (tens of minutes).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

import sourceaware as sa

FEATS = ["C", "W", "FineAgg", "FA", "SF", "SP", "S", "Admix", "F"]
DENS = [3150, 1000, 2650, 2200, 2200, 1100, 2900, 1100, 2500]   # assumed particle densities, kg/m3

d = pd.read_csv(sys.argv[1])
X, y, g = d[FEATS].values, d.CS.values, d.ref.values

print("== Stage 1: audit")
print(sa.group_summary(g, X).head(), "\n", f"{len(np.unique(g))} sources, {len(d)} mixes")
print("volume closure passed:", int(sa.closure(X, DENS).closes.sum()), "of", len(d))
if "CF" in d:
    print("CF deterministic in the inputs:", sa.deterministic_target(X, d.CF.values)["is_deterministic"])

print("== Stage 2: validation")
models = {"GBR": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                           random_state=42),
          "RF": RandomForestRegressor(300, max_depth=8, random_state=42, n_jobs=-1)}
print(sa.compare_schemes(models, X, y, g).round(2))
print("mean predictor, LOSO R2:", round(sa.mean_baseline_loso(y, g), 3))

print("== Stage 3: selection test (top 10%)")
binder = X[:, 0] + X[:, 3] + X[:, 4] + X[:, 6]
wb_rule = -X[:, 1] / binder
r = sa.selection_test(wb_rule, y, g, n_perm=5000, seed=0)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.summary().items()})

print("== Stage 4: source-calibrated conformal lower bound (80%)")
bound = sa.loso_lower_bound(X, y, g, alpha=0.2)
rep = sa.coverage_report(bound)
print({k: v for k, v in rep.items() if k != "per_source"})
if "--double" in sys.argv:
    rep2 = sa.coverage_report(sa.double_loso_lower_bound(X, y, g, alpha=0.2, n_jobs=2))
    print("double LOSO:", {k: v for k, v in rep2.items() if k != "per_source"})

print("== Stage 5: applicability domain and anchor evaluator")
ad = sa.ApplicabilityDomain(90).fit(X, g)
print("AD threshold tau:", round(ad.tau_, 2))
anchor = sa.AnchorEvaluator(3).fit(X, y)
cs, dist = anchor(X[:3])
print("anchor CS of the first three recorded mixes:", cs.round(1), "distance:", dist.round(2))
