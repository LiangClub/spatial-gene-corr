#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""spatial-gene-corr 快速示例。

默认构造一份合成表达矩阵（基因 × spot）直接运行完整流程，无需外部数据：

    python examples/run_ultra.py

也可以传入真实数据（需安装 scanpy）：

    python examples/run_ultra.py --input your_data.h5ad \
        --target-genes target_genes.txt --de-genes de_genes.txt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    from gene_correlation_ultra import gene_correlation_ultra
except ImportError:  # 未安装时允许从仓库根目录直接运行
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from gene_correlation_ultra import gene_correlation_ultra


def build_demo_matrix(n_spots=1200, n_targets=10, n_de=50, seed=42):
    """构造带相关结构的合成表达矩阵（DataFrame: 基因 × spot）。"""
    rng = np.random.default_rng(seed)
    targets = ["TARGET_%d" % i for i in range(n_targets)]
    de_genes = ["DE_%d" % i for i in range(n_de)]
    genes = targets + de_genes
    data = rng.normal(5.0, 1.0, size=(len(genes), n_spots))
    # 前 8 个 DE 基因与对应 TARGET 基因强相关，其余为噪声
    for i in range(min(8, n_targets, n_de)):
        data[n_targets + i] = 0.85 * data[i] + rng.normal(0, 0.5, size=n_spots)
    return pd.DataFrame(data, index=genes, columns=["spot_%d" % j for j in range(n_spots)])


def read_gene_list(path):
    if path is None:
        return None
    if path.lower().endswith((".tsv", ".txt")):
        return [line.strip().split()[0] for line in open(path) if line.strip()]
    return pd.read_csv(path)["Gene"].tolist()


def main():
    parser = argparse.ArgumentParser(description="spatial-gene-corr 示例")
    parser.add_argument("--input", default=None, help="真实数据 .h5ad（可选，需安装 scanpy）")
    parser.add_argument("--target-genes", default=None, help="目标基因列表文件（可选）")
    parser.add_argument("--de-genes", default=None, help="差异基因列表文件（可选）")
    parser.add_argument("--method", default="spearman", choices=["pearson", "spearman", "kendall"])
    parser.add_argument("--output-dir", default="results_ultra")
    args = parser.parse_args()

    if args.input:
        import scanpy as sc

        adata = sc.read_h5ad(args.input)
        target_genes = read_gene_list(args.target_genes) or [str(g) for g in adata.var_names[:10]]
        de_genes = read_gene_list(args.de_genes) or [str(g) for g in adata.var_names[10:60]]
        st_expr_matrix = adata
    else:
        st_expr_matrix = build_demo_matrix()
        target_genes = [g for g in st_expr_matrix.index if g.startswith("TARGET_")]
        de_genes = [g for g in st_expr_matrix.index if g.startswith("DE_")]

    corr_df, pval_df, sig_pairs = gene_correlation_ultra(
        st_expr_matrix=st_expr_matrix,
        target_genes=target_genes,
        de_genes=de_genes,
        method=args.method,
        p_adjust="fdr_bh",
        threshold_p=0.05,
        min_corr_threshold=0.3,
        max_memory_mb=512,
        n_workers=2,
        enable_numba=True,
        batch_size=200,
        output_dir=args.output_dir,
        verbose=True,
        save_full_matrices=True,
        matrix_format="npz",
    )

    print("\n找到 %d 个显著相关对" % len(sig_pairs))
    if len(sig_pairs):
        cols = [c for c in ["target_gene", "de_gene", "correlation", "p_value",
                            "correlation_strength", "significance_level"] if c in sig_pairs.columns]
        print(sig_pairs[cols].head(10).to_string(index=False))
    print("结果已保存到: %s" % os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
