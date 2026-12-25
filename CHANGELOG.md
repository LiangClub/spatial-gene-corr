# Changelog

All notable changes to spatial-gene-corr are documented here.

## [1.0.0] - 2026-12-25

### Added
- Exact two-sided Student-t p-values (regularized incomplete beta) replacing the ad-hoc approximation.
- Global BH / Holm / Bonferroni multiple-testing correction instead of chunked 200,000-row correction.
- 52-case regression test suite (`tests/test_correlation_accuracy.py`) against SciPy/statsmodels.
- Standardized project metadata under `pyproject.toml` (v1.0.0, LiangClub URLs).

### Added (open-source readiness)
- CI workflow (`.github/workflows/ci.yml`, Python 3.8–3.12 + package build), release workflow, issue/PR templates.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, `.editorconfig`, `.gitattributes`.
- Visualization test suite (`tests/test_plot.py`) and runnable synthetic demo (`examples/run_ultra.py`).
- Rewritten `README.md`, `docs/API_REFERENCE.md` and `docs/PLOT_USAGE.md` to match the real API.

### Fixed
- Numba kernels no longer use `fastmath` (which broke NaN handling) and `pearson_numba_ultra` filters NaN pairs; `tests/test_spearman_consistency.py` is now a real pytest module importing the package (previously a standalone script with a duplicated kernel that failed on NaN).
- Top-level exports: `from gene_correlation_ultra import gene_correlation_ultra, GeneCorrelationUltra` now works (previously the submodule shadowed the function).
- `max_memory_mb` is now enforced by capping batch sizes; `stats["max_memory_mb"]` stores the configured budget and `stats["peak_memory_mb"]` the observed peak; `n_workers` sets the Numba thread count and restores it afterwards.
- Plotting helpers accept the standard `sig_pairs` columns (`target_gene`/`de_gene`), no longer depend on undeclared scikit-learn, and handle fewer pairs than grid slots.
- LICENSE copyright holder placeholder filled in; `requirements.txt` limited to runtime dependencies (optional deps moved to extras).

### Changed
- Removed nested Numba `prange`/`parallel=True` inner loops; method-aware non-Numba fallback.
- Vectorized significant-pair extraction, chunked CSV output, and heatmap annotation.
- Process-unique shared-memory prefixes to avoid concurrent-run collisions.
