# spatial-gene-corr: 空间转录组基因相关性分析工具

[![Version](https://img.shields.io/badge/Version-1.0.0-blue.svg)](https://github.com/LiangClub/spatial-gene-corr/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/LiangClub/spatial-gene-corr/actions/workflows/ci.yml/badge.svg)](https://github.com/LiangClub/spatial-gene-corr/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-99%20passed-brightgreen.svg)](tests/)

面向空间转录组（Spatial Transcriptomics）的基因相关性分析工具：计算目标基因（target genes）与差异表达基因（DE genes）之间的相关性，输出精确 P 值、全局多重检验校正结果、显著相关对以及可视化图表。

## ✨ 特性

- ⚡ **Numba JIT 加速**：Pearson / Spearman 批量计算内核，线程数由 `n_workers` 控制
- 💾 **流式分块 + 共享内存**：批大小受 `max_memory_mb` 约束，大矩阵不必一次性读入内存
- 📊 **多种方法**：支持 Pearson、Spearman（tie-aware 平均秩）、Kendall（SciPy 实现）
- 🔬 **统计正确**：精确双侧 Student-t P 值（正则化不完全 Beta 函数），BH / Bonferroni / Holm 校正在全部有效基因对上**全局**执行，NaN 按基因对剔除
- 📦 **灵活保存**：支持 NPZ、CSV、CSV.GZ 多种矩阵格式
- 🎯 **完整流程**：P 值校正、显著相关对提取（含相关强度/显著性等级）、结果可视化
- ✅ **可验证**：52 例统计精度回归测试（对照 SciPy / statsmodels）+ NaN / 打包 / 一致性测试

## 📁 项目结构

```
spatial-gene-corr/
├── src/
│   └── gene_correlation_ultra/
│       ├── __init__.py                # 包导出（gene_correlation_ultra、GeneCorrelationUltra 等）
│       ├── gene_correlation_ultra.py  # 核心分析模块（Numba 内核、流式计算、FDR 校正、保存/加载）
│       └── gene_correlation_plot.py   # 可视化模块（散点图、网格图、热图）
├── tests/
│   ├── test_correlation_accuracy.py   # 52 例统计精度回归测试（对照 SciPy/statsmodels）
│   ├── test_nan_handling.py           # NaN 处理回归测试
│   ├── test_spearman_consistency.py   # Spearman 与 SciPy 一致性测试（pytest）
│   └── test_package_contract.py       # 打包 / 导出 / 线程与内存约束契约测试
├── examples/
│   ├── run_ultra.py                   # 可直接运行的示例（合成数据 / 真实 .h5ad）
│   └── Tutorials.ipynb                # 完整教程（Jupyter Notebook）
├── docs/
│   ├── API_REFERENCE.md               # API 参考文档
│   └── PLOT_USAGE.md                  # 可视化使用指南
├── data/
│   └── geneList                       # 示例基因列表
├── .github/                           # CI 工作流与 Issue/PR 模板
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CITATION.cff
├── LICENSE                            # MIT 许可证
├── pyproject.toml                     # 构建与工具配置
├── requirements.txt                   # 运行时依赖
├── MANIFEST.in                        # sdist 清单
└── .gitignore
```

## 🚀 快速开始

### 安装

要求 Python >= 3.8。项目尚未发布到 PyPI，请从源码安装：

```bash
git clone https://github.com/LiangClub/spatial-gene-corr.git
cd spatial-gene-corr

# 安装（可编辑模式）
pip install -e .

# 需要可视化 / 教程 / 开发工具时
pip install -e ".[plot]"
pip install -e ".[jupyter]"
pip install -e ".[dev]"
```

### 基本使用

```python
from gene_correlation_ultra import gene_correlation_ultra
import scanpy as sc

# 1. 加载数据（支持 AnnData / DataFrame / 稀疏矩阵 / ndarray）
adata = sc.read_h5ad("your_data.h5ad")

# 2. 定义基因列表
target_genes = ["GENE1", "GENE2", "GENE3"]
de_genes = ["DEG1", "DEG2", "DEG3", "DEG4", "DEG5"]

# 3. 执行分析
corr_df, pval_df, sig_pairs = gene_correlation_ultra(
    st_expr_matrix=adata,
    target_genes=target_genes,
    de_genes=de_genes,
    method="spearman",          # 方法: pearson, spearman, kendall
    p_adjust="fdr_bh",          # P值校正: fdr_bh, bonferroni, holm, none
    threshold_p=0.05,           # P值阈值
    min_corr_threshold=0.3,     # 最小相关性阈值（按 |r| 判断）
    n_workers=8,                # Numba 线程数
    batch_size=500,             # 每批处理的 DE 基因数
    max_memory_mb=512,          # 内存预算（MB），用于自动约束批大小
    output_dir="results",       # 输出目录
    save_full_matrices=True,    # 保存完整矩阵
    matrix_format="npz",        # 矩阵格式: npz, csv, csv.gz
    verbose=True                # 显示进度
)

# 4. 查看结果
print(f"找到 {len(sig_pairs)} 个显著相关对")
print(sig_pairs.head(10))
```

### 输入数据

`st_expr_matrix` 支持以下类型，基因名会统一转为大写后再匹配：

| 类型 | 约定 |
|------|------|
| `AnnData` | 行为 spot、列为基因（`adata.X` 会自动转置为 基因 × spot） |
| `pandas.DataFrame` | 行为基因、列为 spot |
| `scipy.sparse` 矩阵 | 基因 × spot，自动转密集 |
| `numpy.ndarray` | 基因 × spot |

> 基因名大小写不敏感；目标基因或差异基因列表中不存在的基因会被自动跳过并在日志中提示。

### 直接运行示例

```bash
# 合成数据演示（无需外部数据，几秒内完成）
python examples/run_ultra.py

# 真实数据（需要 scanpy）
python examples/run_ultra.py --input your_data.h5ad \
    --target-genes target_genes.txt --de-genes de_genes.txt
```

## 📈 分析方法

### Pearson 相关性
- 线性相关性，适用于近似正态分布的数据
- 实现：Numba JIT 内核（`pearson_numba_ultra`）

### Spearman 相关性
- 秩相关性（tie-aware 平均秩），适用于非线性关系、异常值
- 实现：Numba JIT 内核（`spearman_numba_ultra`），与 SciPy `spearmanr` 数值一致（见 `tests/test_spearman_consistency.py`）

### Kendall 相关性
- 秩相关性（基于一致对），适用于小样本
- 实现：SciPy `kendalltau` 回退（无 Numba 加速）

### 统计细节（1.0.0 起）

- **P 值**：由 t 统计量与自由度 `df = n_valid - 2` 通过正则化不完全 Beta 函数精确计算双侧 Student-t P 值（不再使用早期的分段近似公式）
- **多重检验校正**：对全部有效基因对一次性执行 BH (`fdr_bh`) / Bonferroni / Holm 校正（不再按 200,000 行分块分别校正）
- **NaN 处理**：逐基因对剔除任一侧为 NaN 的 spot；有效样本数少于 `min_valid_samples`（默认 3）时返回 NaN，P 值记为 1
- **稀疏矩阵**：自动转密集后按 spot 分批读取

## 🎨 可视化

详细说明见 [docs/PLOT_USAGE.md](docs/PLOT_USAGE.md)。

```python
from gene_correlation_ultra.gene_correlation_plot import CorrelationVisualizer

visualizer = CorrelationVisualizer(st_expr_matrix=adata, output_dir="correlation_plots")

# 1. 单基因对散点图（返回 fig, ax）
fig, ax = visualizer.plot_single_pair_scatter("COL1A1", "POSTN", method="spearman")

# 2. Top N 基因对网格图（sig_pairs 需包含 target_gene / de_gene 列）
fig = visualizer.plot_top_pairs_scatter_grid(sig_pairs, top_n=9, n_cols=3, method="spearman")

# 3. 多基因对热图
fig = visualizer.plot_multiple_pairs_heatmap(
    [("COL1A1", "POSTN"), ("DCN", "SPP1")], sig_pairs_df=sig_pairs, method="spearman"
)

# 4. 相关性矩阵热图
fig = visualizer.plot_correlation_matrix_heatmap(["COL1A1", "DCN", "POSTN"], corr_df=corr_df)
```

> 可视化依赖 `matplotlib` 与 `seaborn`，请先 `pip install -e ".[plot]"`。

## 🔬 精度验证

```bash
# 运行全部测试
pytest

# 仅统计精度回归（52 例，对照 SciPy / statsmodels）
pytest tests/test_correlation_accuracy.py
```

测试覆盖：

- ✅ Pearson / Spearman 相关系数与精确 Student-t P 值（6 个自由度 × 8 个相关系数 = 48 例）
- ✅ BH / Bonferroni 校正与 statsmodels 一致（2 例）
- ✅ NaN 逐对剔除、常量基因、全 NaN、有效样本不足
- ✅ Spearman 内核与 SciPy `spearmanr` 一致（含并列值、负相关、小样本、随机数据、含 NaN）
- ✅ 打包契约：版本号、顶层导出、CLI/参数归一化、线程数恢复、内存预算、共享内存前缀唯一

## 📦 输出文件

### 核心结果

| 文件 | 说明 |
|------|------|
| `significant_pairs.csv` | 显著相关对表格（始终生成，无显著对时为空文件带表头） |
| `statistics.json` | 分析统计信息（耗时、参数、显著对数量、峰值内存等） |
| `correlation_logs/gene_correlation_ultra.log` | 详细分析日志（`log_dir` 默认 `correlation_logs`） |

`significant_pairs.csv` 列：

| 列 | 说明 |
|----|------|
| `target_gene` / `de_gene` | 目标基因 / 差异基因 |
| `correlation` | 相关系数（保留符号） |
| `p_value` | 校正后的 P 值（`p_adjust="none"` 时为原始 P 值） |
| `abs_correlation` | 相关系数绝对值 |
| `correlation_strength` | 强度分级：`very_strong` (>=0.8) / `strong` (>=0.6) / `moderate` (>=0.4) / `weak` (>=0.2) / `very_weak` |
| `correlation_type` | `positive` / `negative` |
| `significance_level` | `***` (P<0.001) / `**` (P<0.01) / `*` (P<0.05) / `ns` |
| `is_significant` | 是否显著（均为 True） |

### 可选矩阵文件（`save_full_matrices=True`）

| 文件 | 格式 | 说明 |
|------|------|------|
| `matrices.npz` | NPZ | 二进制压缩格式（推荐，`matrix_format="npz"`） |
| `matrices_meta.json` | JSON | 矩阵元数据（形状、基因列表、方法等） |
| `correlation_matrix.csv.gz` / `pvalue_matrix.csv.gz` | CSV.GZ | 压缩 CSV（`matrix_format="csv.gz"`） |
| `correlation_matrix.csv` / `pvalue_matrix.csv` | CSV | 纯文本 CSV（`matrix_format="csv"`） |

加载方式：

```python
from gene_correlation_ultra import load_matrices_from_npz, load_matrices_from_csv_gz

corr_df, pval_df = load_matrices_from_npz("results")
corr_df, pval_df = load_matrices_from_csv_gz("results")
```

### 可视化输出

| 文件 | 说明 |
|------|------|
| `scatter_GENE1_GENE2.png` | 单基因对散点图 |
| `scatter_grid_topN.png` | Top N 基因对网格图 |
| `heatmap_gene_pairs.png` | 多基因对热图 |
| `heatmap_correlation_matrix.png` | 完整矩阵热图 |

## ⚙️ 高级配置

### 内存控制

```python
gene_correlation_ultra(
    ...,
    max_memory_mb=256,      # 内存预算（默认 512MB）
    batch_size=300,         # 每批处理的 DE 基因数（默认 500）
    sample_spots=50000,     # 随机采样 spot（可选；采样无固定随机种子）
)
```

`max_memory_mb` 会按 `n_spots × 4 bytes` 估算单行矩阵内存，把每批处理的基因对数量限制在预算的 50% 以内；当 `batch_size` 超出该上限时会自动下调并在日志中提示。

### P 值校正

支持 `fdr_bh`（Benjamini-Hochberg，默认）、`bonferroni`、`holm`、`none`（不校正）：

```python
gene_correlation_ultra(
    ...,
    p_adjust="bonferroni",  # 更严格的校正
    threshold_p=0.01,       # 更严格的阈值
)
```

### 线程与回退

```python
gene_correlation_ultra(
    ...,
    n_workers=16,        # Numba 线程数（默认 min(16, CPU 核心数)），结束后恢复原值
    enable_numba=True,   # False 时回退到 SciPy（Pearson / Spearman / Kendall）
)
```

## 📊 性能说明

计算复杂度约为 `O(n_target × n_DE × n_spots log n_spots)`（Spearman 需排序）。在 3000 spots × 5 个目标基因 × 25 个 DE 基因的随机数据上（8 核 CPU、Numba 缓存已生成）：

| 方法 | 耗时 |
|------|------|
| Pearson（Numba） | ~0.1 s |
| Spearman（Numba） | ~0.2 s |

> 性能取决于 CPU 核心数、数据规模与 Numba 首次编译（JIT 编译结果会缓存到 `__pycache__`，首次运行较慢）。

## 🔧 故障排查

### Numba 编译 / 缓存

Numba 的 `cache=True` 会把编译产物写到源码旁的 `__pycache__` 目录。若怀疑缓存损坏，可清理：

```bash
find . -name "*.nbi" -o -name "*.nbc" | xargs -r rm -f
```

也可以通过环境变量 `NUMBA_CACHE_DIR=/path/to/cache` 指定缓存目录。

### 内存不足

```python
# 降低批处理大小与内存预算
gene_correlation_ultra(..., batch_size=200, max_memory_mb=256)

# 启用采样
gene_correlation_ultra(..., sample_spots=20000)
```

### 共享内存失败

共享内存名称带进程/实例唯一前缀，可安全并发运行；共享内存不可用时会自动回退到临时内存映射文件，无需手动处理。

### 可视化报错 `ModuleNotFoundError: matplotlib`

```bash
pip install -e ".[plot]"
```

## 📝 示例脚本

- `python examples/run_ultra.py`：合成数据端到端演示（或 `--input` 指定真实 `.h5ad`）
- `pytest`：运行全部测试
- `examples/Tutorials.ipynb`：完整教程（数据准备、全部样本 / 分组 / 单样本分析、可视化）

## 📄 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！提交前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)；安全问题请按 [SECURITY.md](SECURITY.md) 反馈。

## 引用

```bibtex
@software{spatial_gene_corr,
  title   = {spatial-gene-corr: Gene Correlation Analysis for Spatial Transcriptomics},
  author  = {LiangClub},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/LiangClub/spatial-gene-corr}
}
```

更多信息见 [CITATION.cff](CITATION.cff)。

## 📧 依赖

运行时依赖（`pyproject.toml`）：

- numpy >= 1.20
- pandas >= 1.3
- scipy >= 1.7
- statsmodels >= 0.13
- numba >= 0.56
- tqdm >= 4.60
- psutil >= 5.8
- typing-extensions >= 4.0

可选依赖：`plot`（matplotlib >= 3.5, seaborn >= 0.11）、`dev`（pytest, black, flake8, mypy）、`jupyter`（jupyter, scanpy）。

## 📚 参考资料

- Spearman rank correlation: https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
- Numba documentation: https://numba.readthedocs.io/
- Scanpy documentation: https://scanpy.readthedocs.io/

## 📞 联系

- 项目主页: https://github.com/LiangClub/spatial-gene-corr
- 问题反馈: https://github.com/LiangClub/spatial-gene-corr/issues
