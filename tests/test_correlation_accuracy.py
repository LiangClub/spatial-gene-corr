"""Regression tests for exact p-values and global multiple-testing correction."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr, t as tdist
from statsmodels.stats.multitest import multipletests

from gene_correlation_ultra.gene_correlation_ultra import (
    GeneCorrelationUltra,
    _t_pvalue_two_sided,
)


@pytest.mark.parametrize("df", [2, 3, 10, 50, 298, 50000])
@pytest.mark.parametrize("r", [0.0, 0.05, 0.3, 0.6, 0.9, 0.999, -0.4, -0.85])
def test_exact_student_t_pvalue(df, r):
    t_stat = r * np.sqrt(df / (1.0 - r * r))
    expected = 2.0 * tdist.sf(abs(t_stat), df)
    assert abs(_t_pvalue_two_sided(t_stat, float(df)) - expected) < 1e-11


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation_and_pvalue_match_scipy(method, tmp_path):
    rng = np.random.default_rng(7)
    mat = rng.negative_binomial(3, 0.4, size=(20, 300)).astype("float32")
    mat[:4] += mat[4:8] * 0.6
    expr = pd.DataFrame(mat, index=[f"G{i}" for i in range(20)])
    targets = [f"G{i}" for i in range(4)]
    de_genes = [f"G{i}" for i in range(4, 20)]

    analyzer = GeneCorrelationUltra(
        method=method, p_adjust=None, verbose=False,
        log_dir=str(tmp_path / "logs")
    )
    corr, pval, _ = analyzer.compute(expr, targets, de_genes)
    fn = pearsonr if method == "pearson" else spearmanr
    for i, t in enumerate(targets):
        for j, d in enumerate(de_genes):
            r_ref, p_ref = fn(expr.loc[t], expr.loc[d])
            assert abs(corr.iloc[i, j] - r_ref) < 1e-5
            assert abs(pval.iloc[i, j] - p_ref) < 1e-5


@pytest.mark.parametrize("adj", ["fdr_bh", "bonferroni"])
def test_global_multiple_testing_correction(adj, tmp_path):
    analyzer = GeneCorrelationUltra(
        p_adjust=adj, verbose=False, log_dir=str(tmp_path / "logs")
    )
    pvals = np.array(
        [0.001, 0.008, 0.02, 0.04, 0.3, 0.5, 0.9, 0.99, 0.02, 0.001],
        dtype=np.float32,
    )
    shm = analyzer.shm_manager.create_shared_array("t", (2, 5), np.float32)
    shm[:] = pvals.reshape(2, 5)
    analyzer._adjust_p_values_streaming(shm)
    expected = multipletests(pvals, method=adj)[1]
    assert np.max(np.abs(shm.ravel() - expected)) < 1e-6
    analyzer.shm_manager.cleanup()
