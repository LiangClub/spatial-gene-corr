"""Consistency tests: Numba Spearman kernel vs SciPy (including ties and NaN).

This replaces the previous ad-hoc script that duplicated the kernel code and
failed on NaN input.
"""
import numpy as np
import pytest
from scipy.stats import spearmanr

from gene_correlation_ultra import GeneCorrelationUltra

pytest.importorskip("numba")
from gene_correlation_ultra.gene_correlation_ultra import spearman_numba_ultra

CASES = [
    ("linear_positive", np.array([1, 2, 3, 4, 5], dtype=np.float32),
     np.array([2, 4, 6, 8, 10], dtype=np.float32)),
    ("linear_negative", np.array([1, 2, 3, 4, 5], dtype=np.float32),
     np.array([10, 8, 6, 4, 2], dtype=np.float32)),
    ("ties", np.array([1, 2, 2, 4, 5], dtype=np.float32),
     np.array([1, 3, 3, 5, 7], dtype=np.float32)),
    ("with_nan", np.array([1, 2, np.nan, 4, 5], dtype=np.float32),
     np.array([2, 4, 6, 8, 10], dtype=np.float32)),
    ("random", np.array([3, 1, 4, 1, 5, 9, 2, 6], dtype=np.float32),
     np.array([2, 7, 1, 8, 2, 8, 1, 8], dtype=np.float32)),
    ("small_sample", np.array([1.0, 2.0, 3.0], dtype=np.float32),
     np.array([2.0, 4.0, 6.0], dtype=np.float32)),
]


@pytest.mark.parametrize("name,x,y", CASES, ids=[c[0] for c in CASES])
def test_spearman_matches_scipy(name, x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    r_ref, _ = spearmanr(x[mask], y[mask])
    r, _ = spearman_numba_ultra(x, y)
    assert abs(float(r) - float(r_ref)) < 1e-6


def test_nan_case_uses_pairwise_omission(tmp_path):
    """The NaN case used to return 0.82078 because fastmath dropped the mask."""
    x = np.array([1, 2, np.nan, 4, 5], dtype=np.float32)
    y = np.array([2, 4, 6, 8, 10], dtype=np.float32)
    r, p = spearman_numba_ultra(x, y)
    assert abs(float(r) - 1.0) < 1e-6
    assert float(p) == 0.0


def test_end_to_end_consistent_with_kernel(tmp_path):
    rng = np.random.default_rng(0)
    mat = rng.negative_binomial(3, 0.4, size=(10, 60)).astype("float32")
    expr = __import__("pandas").DataFrame(mat, index=[f"G{i}" for i in range(10)])
    analyzer = GeneCorrelationUltra(
        method="spearman", p_adjust=None, verbose=False, log_dir=str(tmp_path)
    )
    corr, _, _ = analyzer.compute(expr, ["G0"], ["G1", "G2"])
    for j, d in enumerate(["G1", "G2"]):
        r, _ = spearman_numba_ultra(mat[0], mat[int(d[1:])])
        assert abs(float(corr.iloc[0, j]) - float(r)) < 1e-5
