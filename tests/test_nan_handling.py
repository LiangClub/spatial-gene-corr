"""NaN and edge-case regression tests for the Numba correlation kernels.

These guard against the historical ``fastmath=True`` bug where LLVM was allowed
to assume NaN-free inputs, which silently broke pairwise NaN filtering.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr, t as tdist

from gene_correlation_ultra import (
    GeneCorrelationUltra,
    compute_correlation_numba,
)
from gene_correlation_ultra.gene_correlation_ultra import (
    pearson_numba_ultra,
    spearman_numba_ultra,
)

pytest.importorskip("numba")


def _t_pvalue(r, n):
    """Two-sided Student-t p-value from a correlation coefficient."""
    if abs(r) >= 1.0 or n <= 2:
        return 0.0
    t_stat = r * np.sqrt((n - 2) / (1.0 - r * r))
    return 2.0 * tdist.sf(abs(t_stat), n - 2)


@pytest.mark.parametrize("nan_x,nan_y", [(2, -1), (0, 3), (-1, -1), (4, 4)])
def test_spearman_pairwise_nan(nan_x, nan_y):
    rng = np.random.default_rng(11)
    x = rng.normal(size=15).astype("float32")
    y = (0.6 * x + rng.normal(size=15)).astype("float32")
    if nan_x >= 0:
        x[nan_x] = np.nan
    if nan_y >= 0:
        y[nan_y] = np.nan
    mask = ~(np.isnan(x) | np.isnan(y))
    r_ref, _ = spearmanr(x[mask], y[mask])
    r, p = spearman_numba_ultra(x, y)
    n = int(mask.sum())
    assert abs(float(r) - r_ref) < 1e-5
    assert abs(float(p) - _t_pvalue(float(r), n)) < 1e-5


@pytest.mark.parametrize("nan_x,nan_y", [(2, -1), (0, 3), (-1, -1), (4, 4)])
def test_pearson_pairwise_nan(nan_x, nan_y):
    rng = np.random.default_rng(12)
    x = rng.normal(size=15).astype("float32")
    y = (0.6 * x + rng.normal(size=15)).astype("float32")
    if nan_x >= 0:
        x[nan_x] = np.nan
    if nan_y >= 0:
        y[nan_y] = np.nan
    mask = ~(np.isnan(x) | np.isnan(y))
    r_ref, _ = pearsonr(x[mask], y[mask])
    r, p = pearson_numba_ultra(x, y)
    n = int(mask.sum())
    assert abs(float(r) - r_ref) < 1e-5
    assert abs(float(p) - _t_pvalue(float(r), n)) < 1e-5


@pytest.mark.parametrize("method", [0, 1])
def test_kernel_handles_nan(method):
    x = np.array([1, 2, np.nan, 4, 5, 7, 8], dtype=np.float32)
    y = np.array([2, 4, 6, 8, 10, 14, 16], dtype=np.float32)
    r, p = compute_correlation_numba(x, y, 3, method)
    assert abs(float(r) - 1.0) < 1e-6
    assert float(p) == 0.0


@pytest.mark.parametrize("fn", [spearman_numba_ultra, pearson_numba_ultra])
def test_constant_and_all_nan_return_nan(fn):
    y = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    r, p = fn(np.ones(5, dtype=np.float32), y)
    assert np.isnan(r) and float(p) == 1.0
    r, p = fn(np.full(5, np.nan, dtype=np.float32), y)
    assert np.isnan(r) and float(p) == 1.0


@pytest.mark.parametrize("fn", [spearman_numba_ultra, pearson_numba_ultra])
def test_too_few_valid_samples(fn):
    x = np.array([1.0, 2.0, np.nan, np.nan, np.nan], dtype=np.float32)
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32)
    r, p = fn(x, y)
    assert np.isnan(r) and float(p) == 1.0


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_compute_with_nan_dataframe(method, tmp_path):
    rng = np.random.default_rng(5)
    mat = rng.negative_binomial(3, 0.4, size=(16, 40)).astype("float32")
    mat[0, 5] = np.nan
    mat[1, 10] = np.nan
    mat[1, 5] = np.nan
    expr = pd.DataFrame(mat, index=[f"G{i}" for i in range(16)])
    analyzer = GeneCorrelationUltra(
        method=method, p_adjust=None, verbose=False,
        log_dir=str(tmp_path / "logs"),
    )
    corr, pval, _ = analyzer.compute(
        expr, ["G0", "G1"], [f"G{i}" for i in range(2, 16)]
    )
    fn = pearsonr if method == "pearson" else spearmanr
    for i, t in enumerate(["G0", "G1"]):
        for j, d in enumerate([f"G{i}" for i in range(2, 16)]):
            x = expr.loc[t].to_numpy()
            y = expr.loc[d].to_numpy()
            mask = ~(np.isnan(x) | np.isnan(y))
            r_ref, _ = fn(x[mask], y[mask])
            assert abs(float(corr.iloc[i, j]) - r_ref) < 1e-5
    assert np.isfinite(pval.to_numpy()).all()
