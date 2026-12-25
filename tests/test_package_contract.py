"""Packaging / API contract tests for spatial-gene-corr."""
import logging

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

import gene_correlation_ultra as pkg
from gene_correlation_ultra import (
    GeneCorrelationUltra,
    compute_correlation_numba,
    gene_correlation_ultra,
    load_matrices_from_csv_gz,
    load_matrices_from_npz,
)

try:
    from numba import get_num_threads
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False


def _small_expr(n_genes=12, n_spots=40, seed=3):
    rng = np.random.default_rng(seed)
    mat = rng.negative_binomial(3, 0.4, size=(n_genes, n_spots)).astype("float32")
    return pd.DataFrame(mat, index=[f"G{i}" for i in range(n_genes)])


def test_version_is_1_0_0():
    assert pkg.__version__ == "1.0.0"


def test_top_level_api_is_callable():
    assert callable(gene_correlation_ultra)
    assert callable(compute_correlation_numba)
    assert callable(load_matrices_from_npz)
    assert callable(load_matrices_from_csv_gz)
    for name in pkg.__all__:
        assert hasattr(pkg, name)


def test_top_level_function_smoke(tmp_path):
    expr = _small_expr()
    corr, pval, sig = gene_correlation_ultra(
        expr, ["G0", "G1"], [f"G{i}" for i in range(2, 8)],
        method="spearman", p_adjust="fdr_bh", batch_size=1,
        output_dir=str(tmp_path / "out"), verbose=False,
    )
    assert corr.shape == (2, 6)
    assert pval.shape == (2, 6)
    if not sig.empty:
        assert list(sig.columns)[:4] == [
            "target_gene", "de_gene", "correlation", "p_value"
        ]
    assert (tmp_path / "out").exists()


def test_method_is_case_insensitive_and_uses_numba(tmp_path):
    analyzer = GeneCorrelationUltra(
        method="Pearson", verbose=False, log_dir=str(tmp_path)
    )
    assert analyzer.method == "pearson"
    assert analyzer.enable_numba is True


def test_n_workers_restores_threads_and_stats(tmp_path):
    expr = _small_expr()
    analyzer = GeneCorrelationUltra(
        method="pearson", p_adjust="fdr_bh", verbose=False,
        n_workers=2, max_memory_mb=1, batch_size=50, log_dir=str(tmp_path),
    )
    before = get_num_threads() if NUMBA_AVAILABLE else None
    corr, pval, _ = analyzer.compute(expr, [f"G{i}" for i in range(4)],
                                     [f"G{i}" for i in range(4, 12)])
    if NUMBA_AVAILABLE:
        assert get_num_threads() == before
    assert corr.shape == (4, 8)
    assert analyzer.stats["max_memory_mb"] == 1
    assert analyzer.stats["peak_memory_mb"] > 0
    assert analyzer.stats["n_workers"] == 2


def test_memory_budget_shrinks_batch_size(tmp_path):
    # 5000 spots -> 20 KB per row; 1 MB budget -> 26 rows per batch (< batch_size 50)
    expr = _small_expr(n_genes=12, n_spots=5000)
    analyzer = GeneCorrelationUltra(
        method="pearson", p_adjust=None, verbose=False,
        max_memory_mb=1, batch_size=50, log_dir=str(tmp_path),
    )
    messages = []

    class _Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    analyzer.logger.addHandler(_Capture())
    corr, pval, _ = analyzer.compute(expr, [f"G{i}" for i in range(2)],
                                     [f"G{i}" for i in range(2, 12)])
    assert any("26" in m and "50" in m for m in messages), messages[:8]
    r_ref, _ = pearsonr(expr.loc["G0"], expr.loc["G2"])
    assert abs(float(corr.iloc[0, 0]) - r_ref) < 1e-5


def test_disable_numba_fallback_matches_scipy(tmp_path):
    expr = _small_expr()
    analyzer = GeneCorrelationUltra(
        method="pearson", p_adjust=None, verbose=False,
        enable_numba=False, log_dir=str(tmp_path),
    )
    assert analyzer.enable_numba is False
    corr, _, _ = analyzer.compute(expr, ["G0", "G1"], ["G2", "G3", "G4"])
    for i, t in enumerate(["G0", "G1"]):
        for j, d in enumerate(["G2", "G3", "G4"]):
            r_ref, _ = pearsonr(expr.loc[t], expr.loc[d])
            assert abs(float(corr.iloc[i, j]) - r_ref) < 1e-5


def test_shared_memory_prefix_is_unique(tmp_path):
    a = GeneCorrelationUltra(verbose=False, log_dir=str(tmp_path))
    b = GeneCorrelationUltra(verbose=False, log_dir=str(tmp_path))
    assert a.shm_manager.prefix != b.shm_manager.prefix
