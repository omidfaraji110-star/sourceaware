# sourceaware

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25005746.svg)](https://doi.org/10.5281/zenodo.25005746)
[![PyPI](https://img.shields.io/pypi/v/sourceaware.svg)](https://pypi.org/project/sourceaware/)
[![tests](https://github.com/omidfaraji110-star/sourceaware/actions/workflows/tests.yml/badge.svg)](https://github.com/omidfaraji110-star/sourceaware/actions/workflows/tests.yml)

Source-aware validation, selection tests and source-calibrated conformal bounds for machine-learning models
trained on **literature-compiled, multi-source databases** (concrete mixes, alloys, catalysts and the like).

Random train/test splits treat every row as independent. In a database compiled from many papers, rows from
the same laboratory share cement, curing, specimens and test protocol. Random-split accuracy therefore
overstates what a new laboratory can expect, and an optimiser built on such a model will exploit its errors.
`sourceaware` checks this in five stages:

| Stage | Module | What it answers |
|---|---|---|
| 1 Audit | `audit` | How many sources and distinct recipes? Is a target just a formula of the inputs? Do recipes close in volume? |
| 2 Validation | `validation` | Random vs leave-recipe-out vs leave-one-source-out (LOSO) scores, the split lottery, and the mean-predictor baseline |
| 3 Selection | `selection` | Do the predictions pick better samples in unseen sources? Is the gain from ranking within a source, or only from picking stronger sources (within-source permutation null)? Leave-one-source-out influence for every claim |
| 4 Reliability | `conformal` | Mixed-effects forest; LOSO and double-LOSO conformal lower bound; coverage per source and among the top-ranked samples |
| 5 Design | `design` | Applicability domain; an anchor evaluator the optimiser never sees; Monte-Carlo hypervolume |

## Install

```bash
pip install sourceaware
# or from the repository
pip install -e .
```

## Quick start

```python
import sourceaware as sa

# X: inputs, y: measured property, g: source label of each row
print(sa.mean_baseline_loso(y, g))                     # the LOSO score any model must beat
print(sa.compare_schemes({"RF": rf}, X, y, g))         # random / leave-recipe-out / LOSO R2

res = sa.selection_test(scores, y, g)                  # scores: LOSO predictions or a physical rule
print(res.summary())                                   # gain, p_global, p_within_source, LOSO influence

bound = sa.loso_lower_bound(X, y, g, alpha=0.2)        # or double_loso_lower_bound for full nesting
print(sa.coverage_report(bound))                       # pooled, per source, and among the top 10%

ad = sa.ApplicabilityDomain(90).fit(X, g)
anchor = sa.AnchorEvaluator(k=3).fit(X, y)             # judge optimised designs without circularity
```

`examples/case_study_3dcp.py` runs all five stages on the public 3D-printed-concrete database of
Schossler et al. (2025, *AI in Civil Engineering* 4:1; CC BY 4.0), which is bundled in `examples/data/`. It
reproduces the numbers in the accompanying paper. `tests/` checks them.

## Notes

- `MixedEffectsForest` encodes source labels in order of first appearance, so results do not depend on the
  label type. Forest predictions are still sensitive to tie-breaking at the level of about one percentage point
  of coverage.
- The anchor evaluator measures closeness to recorded evidence. It does not measure the property a design
  would reach, so report the anchor distance alongside it.

## Citation

If you use this package, please cite the accompanying paper and the software (see `CITATION.cff`).

## License

MIT
