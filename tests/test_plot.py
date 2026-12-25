# -*- coding: utf-8 -*-
"""Visualization tests for gene_correlation_ultra.gene_correlation_plot."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

import matplotlib.pyplot as plt  # noqa: E402

from gene_correlation_ultra.gene_correlation_plot import (  # noqa: E402
    CorrelationVisualizer,
    plot_correlation,
    plot_correlation_heatmap,
)


@pytest.fixture(scope="module")
def expr_df():
    rng = np.random.default_rng(0)
    n = 150
    x = rng.normal(size=n)
    data = {
        "G1": x,
        "G2": 0.9 * x + rng.normal(scale=0.3, size=n),
        "G3": -0.8 * x + rng.normal(scale=0.4, size=n),
        "G4": rng.normal(size=n),
        "G5": rng.normal(size=n),
    }
    return pd.DataFrame(data, columns=["G1", "G2", "G3", "G4", "G5"])


@pytest.fixture()
def visualizer(expr_df, tmp_path):
    return CorrelationVisualizer(st_expr_matrix=expr_df, output_dir=str(tmp_path / "plots"))


@pytest.fixture()
def sig_pairs():
    return pd.DataFrame({
        "target_gene": ["G1", "G3"],
        "de_gene": ["G2", "G1"],
        "correlation": [0.9, -0.8],
        "p_value": [1e-10, 1e-8],
        "abs_correlation": [0.9, 0.8],
        "correlation_strength": ["very_strong", "very_strong"],
        "correlation_type": ["positive", "negative"],
        "significance_level": ["***", "***"],
        "is_significant": [True, True],
    })


class TestPairColumns:
    def test_standard_columns(self, sig_pairs):
        assert CorrelationVisualizer._pair_columns(sig_pairs) == ("target_gene", "de_gene")

    @pytest.mark.parametrize("c1,c2", [("gene1", "gene2"), ("gene_x", "gene_y")])
    def test_legacy_columns(self, c1, c2):
        df = pd.DataFrame({c1: ["A"], c2: ["B"], "correlation": [0.5]})
        assert CorrelationVisualizer._pair_columns(df) == (c1, c2)

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError):
            CorrelationVisualizer._pair_columns(pd.DataFrame({"foo": [1], "bar": [2]}))


class TestCorrelationVisualizer:
    def test_single_pair_scatter(self, visualizer, tmp_path):
        fig, ax = visualizer.plot_single_pair_scatter("G1", "G2", method="spearman", dpi=50)
        assert fig is not None and ax is not None
        assert (tmp_path / "plots" / "scatter_G1_G2.png").exists()
        plt.close(fig)

    def test_single_pair_scatter_lowercase_gene_name(self, visualizer):
        fig, ax = visualizer.plot_single_pair_scatter("g1", "g2", method="pearson", dpi=50)
        assert ax is not None
        plt.close(fig)

    def test_top_pairs_grid_with_standard_columns(self, visualizer, sig_pairs, tmp_path):
        fig = visualizer.plot_top_pairs_scatter_grid(sig_pairs, top_n=2, n_cols=2, method="pearson", dpi=50)
        assert fig is not None
        assert (tmp_path / "plots" / "scatter_grid_top2.png").exists()
        plt.close(fig)

    def test_top_pairs_grid_with_more_slots_than_pairs(self, visualizer, sig_pairs):
        fig = visualizer.plot_top_pairs_scatter_grid(sig_pairs, top_n=4, n_cols=2, dpi=50)
        assert fig is not None
        plt.close(fig)

    def test_multiple_pairs_heatmap_from_sig_pairs(self, visualizer, sig_pairs, tmp_path):
        fig = visualizer.plot_multiple_pairs_heatmap(
            [("G1", "G2"), ("G3", "G1")], sig_pairs_df=sig_pairs, figsize=(5, 4), dpi=50
        )
        assert fig is not None
        assert (tmp_path / "plots" / "heatmap_gene_pairs.png").exists()
        plt.close(fig)

    def test_multiple_pairs_heatmap_live_compute(self, visualizer):
        fig = visualizer.plot_multiple_pairs_heatmap([("G1", "G2")], method="spearman", figsize=(5, 4), dpi=50)
        assert fig is not None
        plt.close(fig)

    def test_correlation_matrix_heatmap(self, visualizer, tmp_path):
        corr_df = pd.DataFrame(
            [[1.0, 0.9, -0.8], [0.9, 1.0, -0.7], [-0.8, -0.7, 1.0]],
            index=["G1", "G2", "G3"],
            columns=["G1", "G2", "G3"],
        )
        fig = visualizer.plot_correlation_matrix_heatmap(["G1", "G2", "G3"], corr_df=corr_df, figsize=(5, 4), dpi=50)
        assert fig is not None
        assert (tmp_path / "plots" / "heatmap_correlation_matrix.png").exists()
        plt.close(fig)

    def test_missing_gene_raises(self, visualizer):
        with pytest.raises(ValueError):
            visualizer.plot_single_pair_scatter("G1", "NOT_A_GENE")


class TestStandalonePlotFunctions:
    def test_plot_correlation(self, tmp_path):
        rng = np.random.default_rng(1)
        x = rng.normal(size=80)
        y = 0.7 * x + rng.normal(scale=0.5, size=80)
        save = tmp_path / "scatter.png"
        fig, ax = plot_correlation(x, y, xlabel="X", ylabel="Y", method="spearman",
                                   show_ci=False, save_path=str(save), dpi=50)
        assert ax is not None and save.exists()
        plt.close(fig)

    def test_plot_correlation_rejects_bad_input(self):
        with pytest.raises(ValueError):
            plot_correlation([1, 2, 3], [1, 2])
        with pytest.raises(ValueError):
            plot_correlation([1, 2, 3], [1, 2, 3], method="bad")

    def test_plot_correlation_heatmap(self, tmp_path):
        corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["A", "B"], columns=["A", "B"])
        pval = pd.DataFrame([[0.0, 0.01], [0.01, 0.0]], index=["A", "B"], columns=["A", "B"])
        save = tmp_path / "heatmap.png"
        fig = plot_correlation_heatmap(corr, pval, threshold_p=0.05, save_path=str(save), dpi=50)
        assert fig is not None and save.exists()
        plt.close(fig)
