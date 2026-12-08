"""sourceaware: source-aware validation and reliability-checked design for machine-learning models
trained on literature-compiled (multi-source) materials databases.

Five stages, one module each:

1. ``audit``       - group structure, deterministic targets, physical closure checks
2. ``validation``  - random vs grouped vs leave-one-source-out scores, split lottery, mean baseline
3. ``selection``   - can predictions pick better samples? global and within-source permutation nulls,
                     leave-one-source-out influence
4. ``conformal``   - mixed-effects forest, source-calibrated (double LOSO) conformal lower bound,
                     coverage per source and after selection
5. ``design``      - applicability domain, anchor evaluator independent of the optimiser, hypervolume
"""
from .audit import closure, deterministic_target, group_summary
from .conformal import (MixedEffectsForest, coverage_report, double_loso_lower_bound, loso_lower_bound,
                        loso_predictions)
from .design import AnchorEvaluator, ApplicabilityDomain, hypervolume_mc
from .selection import SelectionResult, selection_test
from .validation import compare_schemes, mean_baseline_loso, split_lottery

__version__ = "0.1.0"
__all__ = [
    "group_summary", "deterministic_target", "closure",
    "split_lottery", "compare_schemes", "mean_baseline_loso",
    "selection_test", "SelectionResult",
    "MixedEffectsForest", "loso_predictions", "loso_lower_bound", "double_loso_lower_bound", "coverage_report",
    "ApplicabilityDomain", "AnchorEvaluator", "hypervolume_mc",
]
