# 可视化使用指南

`gene_correlation_ultra.gene_correlation_plot` 提供相关性分析结果的可视化工具：

- `CorrelationVisualizer`：面向分析结果的高层封装（单对散点图、Top N 网格、基因对热图、相关性矩阵热图）
- `plot_correlation`：带相关系数/P 值标注、趋势线与置信区间的散点图
- `plot_correlation_heatmap`：带显著性 `*` 标注的相关性矩阵热图

> 需要安装可视化依赖：`pip install -e ".[plot]"`（matplotlib、seaborn）。

## 1. 初始化

```python
from gene_correlation_ultra.gene_correlation_plot import CorrelationVisualizer

visualizer = CorrelationVisualizer(
    st_expr_matrix=adata,          # AnnData / DataFrame / ndarray（基因 × spot）
    output_dir="correlation_plots" # 图片输出目录（自动创建）
)
```

`CorrelationVisualizer` 在初始化时会把 AnnData 的 `.X` 转置为 基因 × spot，并将基因名统一转为大写。

## 2. 单基因对散点图

```python
fig, ax = visualizer.plot_single_pair_scatter(
    gene1="COL1A1",
    gene2="POSTN",
    method="spearman",    # pearson | spearman | kendall
    sample_size=None,     # 大样本时可下采样，如 5000
    show_plot=False,      # True 时交互显示
    dpi=300
)
```

- 自动计算并标注相关系数与 P 值
- 输出文件：`output_dir/scatter_{gene1}_{gene2}.png`
- 返回 `(fig, ax)`，可继续自定义绘图

## 3. Top N 基因对网格图

```python
fig = visualizer.plot_top_pairs_scatter_grid(
    sig_pairs_df=sig_pairs,   # 显著相关对（需含 target_gene / de_gene 列）
    top_n=9,                  # 展示前 N 对（默认 9）
    n_cols=3,                 # 每行子图数（默认 3）
    method="spearman",
    sample_size=None,
    dpi=300
)
```

- `sig_pairs_df` 取 `gene_correlation_ultra()` 返回的 `sig_pairs` 即可（按 `abs_correlation` 降序）
- 每张子图含散点、线性趋势线、相关系数与 P 值标注
- 输出文件：`output_dir/scatter_grid_top{top_n}.png`

## 4. 多基因对热图

```python
fig = visualizer.plot_multiple_pairs_heatmap(
    gene_pairs=[("COL1A1", "POSTN"), ("DCN", "SPP1"), ("FAP", "IL6")],
    sig_pairs_df=sig_pairs,    # 可选：优先从显著对表读取相关系数
    corr_df=corr_df,           # 可选：或从相关性矩阵读取
    method="spearman",         # 前两者都未提供时实时计算
    figsize=(10, 8),
    dpi=300
)
```

- 输出文件：`output_dir/heatmap_gene_pairs.png`

## 5. 相关性矩阵热图

```python
fig = visualizer.plot_correlation_matrix_heatmap(
    genes=["COL1A1", "DCN", "FAP", "POSTN", "SPP1"],
    corr_df=corr_df,           # 可选：不传则实时计算
    method="pearson",
    figsize=(10, 8),
    dpi=300
)
```

- 显著单元格（`P < 0.05`）带 `*` 标注
- 输出文件：`output_dir/heatmap_correlation_matrix.png`

## 6. 独立绘图函数

```python
from gene_correlation_ultra.gene_correlation_plot import plot_correlation, plot_correlation_heatmap

fig, ax = plot_correlation(
    x=expr1, y=expr2,
    xlabel="COL1A1", ylabel="POSTN",
    method="spearman",
    show_trendline=True, show_ci=True,
    save_path="plots/col1a1_postn.png", dpi=300
)

fig = plot_correlation_heatmap(
    corr_matrix=corr_df, pval_matrix=pval_df,
    threshold_p=0.05, figsize=(10, 8),
    save_path="plots/heatmap.png", dpi=300
)
```

## 7. 端到端示例

```python
from gene_correlation_ultra import gene_correlation_ultra
from gene_correlation_ultra.gene_correlation_plot import CorrelationVisualizer

corr_df, pval_df, sig_pairs = gene_correlation_ultra(
    st_expr_matrix=adata,
    target_genes=["COL1A1", "DCN", "FAP"],
    de_genes=["POSTN", "SPP1", "IL6", "CCL2"],
    method="spearman",
    min_corr_threshold=0.3,
    output_dir="results",
)

visualizer = CorrelationVisualizer(st_expr_matrix=adata, output_dir="correlation_plots")
visualizer.plot_single_pair_scatter("COL1A1", "POSTN", method="spearman")
visualizer.plot_top_pairs_scatter_grid(sig_pairs, top_n=9, n_cols=3, method="spearman")
visualizer.plot_multiple_pairs_heatmap([("COL1A1", "POSTN")], sig_pairs_df=sig_pairs)
visualizer.plot_correlation_matrix_heatmap(["COL1A1", "DCN", "POSTN"], corr_df=corr_df)
```

## 8. 常见问题

| 问题 | 处理 |
|------|------|
| `ModuleNotFoundError: matplotlib/seaborn` | `pip install -e ".[plot]"` |
| `ValueError: 基因 'X' 不在表达矩阵中` | 基因名不区分大小写，但需存在于 `adata.var_names`（或 DataFrame 索引） |
| `ValueError: sig_pairs_df 需要包含 target_gene/de_gene` | 传入 `gene_correlation_ultra()` 返回的 `sig_pairs`，或把列重命名为 `target_gene` / `de_gene` |
| 图片太大 / 保存慢 | 降低 `dpi`（如 150）或使用 `sample_size` 下采样 |
