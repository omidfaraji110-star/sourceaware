"""Stage 3: selection test.

Asks, with no optimiser in the loop, whether scores (leave-source-out predictions, or a physical rule) pick
samples whose *measured* property beats the database mean, and whether any gain comes from ranking samples
within a source or merely from choosing stronger sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd


@dataclass
class SelectionResult:
    gain: float                    # mean measured value of the picks minus the mean of all rows
    k: int                         # number of picks
    p_global: float                # share of random k-subsets with gain >= observed
    p_within_source: float         # share of within-source score shuffles with gain >= observed
    loo_gain: pd.Series = field(repr=False)   # gain with each source deleted in turn
    pick_sources: pd.Series = field(repr=False)  # how many picks each source contributed

    @property
    def loo_range(self):
        return float(self.loo_gain.min()), float(self.loo_gain.max())

    @property
    def most_influential(self):
        return (self.loo_gain - self.gain).abs().idxmax()

    def summary(self) -> dict:
        lo, hi = self.loo_range
        return {"gain": self.gain, "k": self.k, "p_global": self.p_global, "p_within_source": self.p_within_source,
                "loo_min": lo, "loo_max": hi, "most_influential": self.most_influential,
                "n_sources_in_picks": len(self.pick_sources),
                "top_source_share": float(self.pick_sources.iloc[0] / self.k),
                "top_source": self.pick_sources.index[0]}


def _gain(scores, y, idx, frac):
    k = int(np.ceil(frac * len(idx)))
    top = idx[np.argsort(-scores[idx], kind="stable")[:k]]
    return y[top].mean() - y[idx].mean(), top


def selection_test(scores, y, groups, frac: float = 0.10, n_perm: int = 5000, seed: int = 0,
                   rescore: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> SelectionResult:
    """Selection test with two permutation nulls and leave-one-source-out influence.

    Parameters
    ----------
    scores : higher = predicted better. Use leave-source-out predictions for learned models.
    y      : measured property.
    groups : source label of every row.
    frac   : share of rows selected (top ``frac`` by score).
    rescore: optional callable ``keep_mask -> scores`` that refits a learned selector without the deleted
             source; if omitted, the given scores are reused (exact for fixed rules).
    """
    s, y, g = np.asarray(scores, float), np.asarray(y, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    allidx = np.arange(len(y))
    g0, top = _gain(s, y, allidx, frac)
    k = len(top)
    glob = np.array([y[rng.choice(len(y), k, replace=False)].mean() - y.mean() for _ in range(n_perm)])
    ug = np.unique(g)
    masks = [g == gg for gg in ug]
    strat = np.empty(n_perm)
    for b in range(n_perm):
        sp = s.copy()
        for m in masks:
            sp[m] = rng.permutation(s[m])
        strat[b] = _gain(sp, y, allidx, frac)[0]
    loo = {}
    for gg, m in zip(ug, masks):
        keep = ~m
        s2 = rescore(keep) if rescore is not None else s
        loo[gg] = _gain(s2, y, np.where(keep)[0], frac)[0]
    return SelectionResult(gain=float(g0), k=k, p_global=float((glob >= g0).mean()),
                           p_within_source=float((strat >= g0).mean()), loo_gain=pd.Series(loo),
                           pick_sources=pd.Series(g[top]).value_counts())
