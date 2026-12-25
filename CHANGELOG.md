# Changelog

All notable changes to spatial-gene-corr are documented here.

## [1.0.0] - 2026-12-25

### Added
- Exact two-sided Student-t p-values (regularized incomplete beta) replacing the ad-hoc approximation.
- Global BH / Holm / Bonferroni multiple-testing correction instead of chunked 200,000-row correction.
- 52-case regression test suite (`tests/test_correlation_accuracy.py`) against SciPy/statsmodels.
- Standardized project metadata under `pyproject.toml` (v1.0.0, LiangClub URLs).

### Changed
- Removed nested Numba `prange`/`parallel=True` inner loops; method-aware non-Numba fallback.
- Vectorized significant-pair extraction, chunked CSV output, and heatmap annotation.
- Process-unique shared-memory prefixes to avoid concurrent-run collisions.
