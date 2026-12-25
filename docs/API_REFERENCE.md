# API 参考文档

本文档提供 `gene_correlation_ultra` 包（spatial-gene-corr）的 API 参考。所有公开接口均从包顶层导出：

```python
from gene_correlation_ultra import (
    gene_correlation_ultra,        # 函数式入口
    GeneCorrelationUltra,          # 面向对象入口
    compute_correlation_numba,     # 单对基因内核
    load_matrices_from_npz,
    load_matrices_from_csv_gz,
    __version__,
)
```

## 函数式入口：`gene_correlation_ultra`

```python
def gene_correlation_ultra(
    st_expr_matrix: Union[pd.DataFrame, sp.spmatrix, np.ndarray, AnnData],
    target_genes: List[str],
    de_genes: List[str],
    method: str = "pearson",
    p_adjust: str = "fdr_bh",
    threshold_p: float = 0.05,
    min_corr_threshold: float = 0.0,
    max_memory_mb: int = 512,
    n_workers: Optional[int] = None,
    enable_numba: bool = True,
    sample_spots: Optional[int] = None,
    batch_size: int = 500,
    output_dir: str = "correlation_ultra",
    verbose: bool = True,
    save_full_matrices: bool = False,
    matrix_format: str = "npz"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
```

**参数**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `st_expr_matrix` | AnnData / DataFrame / sparse / ndarray | 必需 | 表达矩阵；AnnData 为 spot × gene，DataFrame 为 gene × spot |
| `target_genes` | List[str] | 必需 | 目标基因列表（大小写不敏感） |
| `de_genes` | List[str] | 必需 | 差异表达基因列表（大小写不敏感） |
| `method` | str | `"pearson"` | 相关性方法：`pearson`、`spearman`、`kendall` |
| `p_adjust` | str | `"fdr_bh"` | 多重检验校正：`fdr_bh`、`bonferroni`、`holm`、`none` |
| `threshold_p` | float | `0.05` | 显著性阈值（校正后 P 值） |
| `min_corr_threshold` | float | `0.0` | 最小相关性阈值，按 `abs(r)` 判断，保留负相关 |
| `max_memory_mb` | int | `512` | 内存预算（MB），用于自动约束每批处理的基因对数量 |
| `n_workers` | Optional[int] | `None` | Numba 线程数；`None` 时为 `min(16, CPU 核心数)`，结束后恢复原值 |
| `enable_numba` | bool | `True` | 是否使用 Numba 内核；`False` 时回退 SciPy |
| `sample_spots` | Optional[int] | `None` | 随机采样 spot 数（加速用，无固定随机种子） |
| `batch_size` | int | `500` | 每批处理的 DE 基因数（会被 `max_memory_mb` 进一步限制） |
| `output_dir` | str | `"correlation_ultra"` | 结果输出目录 |
| `verbose` | bool | `True` | 是否输出进度与详细信息 |
| `save_full_matrices` | bool | `False` | 是否保存完整相关/P 值矩阵 |
| `matrix_format` | str | `"npz"` | 矩阵格式：`npz`、`csv`、`csv.gz` |

**返回值**：

- `corr_df`：`pd.DataFrame`，相关性矩阵（target × DE）
- `pval_df`：`pd.DataFrame`，P 值矩阵（target × DE；已按 `p_adjust` 校正）
- `sig_pairs`：`pd.DataFrame`，显著相关对（按 `abs_correlation` 降序）

**`sig_pairs` 列说明**：

| 列名 | 说明 |
|------|------|
| `target_gene` | 目标基因 |
| `de_gene` | 差异表达基因 |
| `correlation` | 相关系数（带符号） |
| `p_value` | 校正后的 P 值 |
| `abs_correlation` | 相关系数绝对值 |
| `correlation_strength` | `very_strong` / `strong` / `moderate` / `weak` / `very_weak` |
| `correlation_type` | `positive` / `negative` |
| `significance_level` | `***` / `**` / `*` / `ns` |
| `is_significant` | 是否显著（True） |

**示例**：

```python
corr_df, pval_df, sig_pairs = gene_correlation_ultra(
    st_expr_matrix=adata,
    target_genes=["COL1A1", "DCN", "FAP"],
    de_genes=["POSTN", "SPP1", "IL6"],
    method="spearman",
    p_adjust="fdr_bh",
    output_dir="results",
    save_full_matrices=True,
)
```

## 面向对象入口：`GeneCorrelationUltra`

```python
class GeneCorrelationUltra:
    def __init__(
        self,
        method: str = "pearson",
        p_adjust: str = "fdr_bh",
        threshold_p: float = 0.05,
        min_corr_threshold: float = 0.0,
        drop_zeros: bool = True,
        min_valid_samples: int = 3,
        max_memory_mb: int = 512,
        use_dtype: str = "float32",
        n_workers: Optional[int] = None,
        enable_numba: bool = True,
        sample_spots: Optional[int] = None,
        batch_size: int = 500,
        verbose: bool = True,
        log_dir: str = "correlation_logs",
    )
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `method` | `"pearson"` | 相关性方法（大小写不敏感） |
| `p_adjust` | `"fdr_bh"` | 多重检验校正方法 |
| `threshold_p` | `0.05` | 显著性阈值 |
| `min_corr_threshold` | `0.0` | 最小 \|r\| 阈值 |
| `drop_zeros` | `True` | 保留参数（兼容旧版；当前按 `min_valid_samples` 过滤） |
| `min_valid_samples` | `3` | 每个基因对最少有效样本数，不足时返回 NaN |
| `max_memory_mb` | `512` | 内存预算（MB） |
| `use_dtype` | `"float32"` | 载入表达向量时使用的浮点精度 |
| `n_workers` | `None` | Numba 线程数 |
| `enable_numba` | `True` | 是否使用 Numba（仅 pearson/spearman 生效） |
| `sample_spots` | `None` | 随机采样 spot 数 |
| `batch_size` | `500` | 每批处理的 DE 基因数 |
| `verbose` | `True` | 日志级别（DEBUG/INFO） |
| `log_dir` | `"correlation_logs"` | 日志输出目录（`gene_correlation_ultra.log`） |

### `compute`

```python
corr_df, pval_df, sig_pairs = analyzer.compute(
    st_expr_matrix=adata,
    target_genes=target_genes,
    de_genes=de_genes,
)
```

执行完整流程：数据准备 → 基因筛选 → 数据加载 → 流式相关性计算（受 `n_workers` / `max_memory_mb` 约束）→ 全局 P 值校正 → 显著对提取。

### `save_results`

```python
analyzer.save_results(
    corr_df=corr_df,
    pval_df=pval_df,
    sig_pairs=sig_pairs,
    stats=analyzer.stats,
    output_dir="results",
    save_full_matrices=True,
    matrix_format="npz",   # "npz" | "csv" | "csv.gz"
)
```

### `stats`

`analyzer.stats` 包含：`computation_time`、`method`、`p_adjust`、`threshold_p`、`significant_pairs_count`、`max_memory_mb`（配置上限）、`peak_memory_mb`（运行峰值）、`n_workers`、`batch_size`；当存在显著对时还包含 `positive_correlations`、`negative_correlations`、`mean_correlation`。

## 矩阵加载函数

```python
corr_df, pval_df = load_matrices_from_npz("results")       # 读取 matrices.npz + matrices_meta.json
corr_df, pval_df = load_matrices_from_csv_gz("results")    # 读取 correlation_matrix.csv.gz 等
```

## 低层内核

```python
from gene_correlation_ultra import compute_correlation_numba

r, p = compute_correlation_numba(x, y, 3, 0)
```

| 参数 | 说明 |
|------|------|
| `x`, `y` | 一维表达向量（可含 NaN，按对剔除） |
| `min_samples` | 最小有效样本数 |
| `method` | `0` = Pearson，`1` = Spearman |

返回 `(correlation, pvalue)`（float32）：相关系数与精确双侧 Student-t P 值（`df = n_valid - 2`）。有效样本不足时返回 `(nan, 1.0)`。

## 可视化 API

```python
from gene_correlation_ultra.gene_correlation_plot import (
    CorrelationVisualizer,
    plot_correlation,
    plot_correlation_heatmap,
)
```

### `CorrelationVisualizer`

```python
class CorrelationVisualizer:
    def __init__(
        self,
        st_expr_matrix: Union[pd.DataFrame, np.ndarray, AnnData],
        output_dir: str = "correlation_plots",
        logger: Optional[logging.Logger] = None,
    )
```

- `st_expr_matrix`：AnnData、DataFrame 或 ndarray（基因名统一转为大写）
- `output_dir`：图片输出目录（自动创建）

#### `plot_single_pair_scatter`

```python
fig, ax = visualizer.plot_single_pair_scatter(
    gene1="COL1A1",
    gene2="POSTN",
    method="spearman",     # pearson | spearman | kendall
    sample_size=None,      # 大样本时可下采样
    show_plot=False,
    dpi=300,
)
```

保存为 `output_dir/scatter_{gene1}_{gene2}.png`，返回 `(fig, ax)`。

#### `plot_top_pairs_scatter_grid`

```python
fig = visualizer.plot_top_pairs_scatter_grid(
    sig_pairs_df=sig_pairs,   # 需含 target_gene / de_gene（或 gene1 / gene2）列
    top_n=9,
    n_cols=3,
    method="spearman",
    sample_size=None,
    dpi=300,
)
```

保存为 `output_dir/scatter_grid_top{top_n}.png`。

#### `plot_multiple_pairs_heatmap`

```python
fig = visualizer.plot_multiple_pairs_heatmap(
    gene_pairs=[("COL1A1", "POSTN"), ("DCN", "SPP1")],
    sig_pairs_df=sig_pairs,    # 可选：优先从中读取相关系数
    corr_df=corr_df,           # 可选：或从相关性矩阵读取
    method="spearman",
    figsize=(10, 8),
    dpi=300,
)
```

保存为 `output_dir/heatmap_gene_pairs.png`。

#### `plot_correlation_matrix_heatmap`

```python
fig = visualizer.plot_correlation_matrix_heatmap(
    genes=["COL1A1", "DCN", "POSTN"],
    corr_df=corr_df,           # 可选：不传则实时计算
    method="pearson",
    figsize=(10, 8),
    dpi=300,
)
```

保存为 `output_dir/heatmap_correlation_matrix.png`。

### 独立绘图函数

```python
fig, ax = plot_correlation(x, y, xlabel="X", ylabel="Y", method="pearson",
                           save_path=None, dpi=300, show_trendline=True, show_ci=True)

fig = plot_correlation_heatmap(corr_matrix, pval_matrix, threshold_p=0.05,
                               figsize=(10, 8), save_path=None, dpi=300)
```

`plot_correlation` 会计算并标注相关系数与 P 值，可选回归趋势线与 95% 置信区间；`plot_correlation_heatmap` 对 `P < threshold_p` 的单元格加 `*` 标注。

## 数据格式说明

### 输入数据要求

- `AnnData`：`.X` 为 spot × gene（稀疏矩阵会自动转密集），基因名在 `.var_names`
- `DataFrame`：行为基因、列为 spot
- 稀疏矩阵 / `ndarray`：基因 × spot

### 输出文件格式

#### `significant_pairs.csv`

```csv
target_gene,de_gene,correlation,p_value,abs_correlation,correlation_strength,correlation_type,significance_level,is_significant
COL1A1,POSTN,0.72,0.0003,0.72,strong,positive,***,True
```

#### `matrices.npz`

包含 `correlation` 与 `pvalue` 两个数组；基因名与元数据保存在 `matrices_meta.json`，推荐用 `load_matrices_from_npz(output_dir)` 读取：

```python
from gene_correlation_ultra import load_matrices_from_npz

corr_df, pval_df = load_matrices_from_npz("results")
```

## 性能与内存建议

- 大规模数据（>1000 基因）：适当降低 `batch_size`（如 300）与 `max_memory_mb`（如 256），或启用 `sample_spots`
- 多核：`n_workers` 控制 Numba 线程数（默认 `min(16, CPU 核心数)`）
- 可视化：`dpi=150` 可降低图片体积并加快保存

## 异常处理

| 异常 | 原因 | 处理 |
|------|------|------|
| `ValueError` | 基因都不在矩阵中，或 `sig_pairs_df` 缺少基因列 | 检查基因名（大小写不敏感）与列名 |
| `TypeError` | `st_expr_matrix` 类型不支持 | 使用 AnnData / DataFrame / sparse / ndarray |
| `MemoryError` | 数据过大 | 减小 `batch_size`、`max_memory_mb` 或启用 `sample_spots` |

## 版本信息

- **版本**: 1.0.0
- **最低 Python 版本**: 3.8
- **最低 Numba 版本**: 0.56.0

## 更多信息

- [可视化使用指南](PLOT_USAGE.md)
- [项目主页](../README.md)
