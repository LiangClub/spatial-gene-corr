"""
空间转录组基因相关性分析

核心技术:
1. 共享内存 - 零拷贝结果缓冲区, 命名带进程/实例唯一前缀, 支持并发调用
2. 分批流式处理 - 按 max_memory_mb 自动限制批次大小, 内存占用可控
3. Numba向量化加速 - Pearson/Spearman 批量计算, 线程数由 n_workers 控制
4. 内存映射 - 共享内存不可用时自动回退到临时文件映射
5. 精确Student-t双侧P值 - 正则化不完全Beta函数 (Numba加速), 与 SciPy 一致
6. 全局精确多重检验校正 - BH/Bonferroni/Holm 等在全量P值上一次性完成
"""

import math
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr, kendalltau, pearsonr
from typing import Union, List, Tuple, Dict, Optional, Any
from statsmodels.stats.multitest import multipletests
import warnings
import os
import time
import gc
import logging
import json
import tempfile
import mmap
import gzip
from pathlib import Path
from multiprocessing import shared_memory

warnings.filterwarnings("ignore")

# 尝试导入可选依赖
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

try:
    from numba import (njit, prange, float32, int32,
                       get_num_threads, set_num_threads)
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # 创建无装饰器的njit占位符
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(x):
        return range(x)
    def get_num_threads():
        return 1
    def set_num_threads(n):
        return None

# ========== 配置 ==========
# 内存限制配置
MAX_MEMORY_MB = 512  # 限制最大内存使用
BATCH_SIZE = 500     # 每批处理500个基因对
_CACHE_DIR = None


def _get_cache_dir():
    """Lazily create the fallback cache directory (never at import time)."""
    global _CACHE_DIR
    if _CACHE_DIR is None:
        _CACHE_DIR = tempfile.mkdtemp(prefix="correlation_cache_")
    return _CACHE_DIR

# ========== 精确 Student-t 双侧 P 值 (Numba 兼容) ==========
_BETA_EPS = 3e-14
_BETA_FPMIN = 1e-300
_BETA_MAXIT = 200


@njit(cache=True)
def _betacf(a: float, b: float, x: float) -> float:
    """不完全 Beta 函数的连分式 (Lentz 法)"""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETA_FPMIN:
        d = _BETA_FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _BETA_MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_FPMIN:
            d = _BETA_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_FPMIN:
            c = _BETA_FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_FPMIN:
            d = _BETA_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_FPMIN:
            c = _BETA_FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _BETA_EPS:
            break
    return h


@njit(cache=True)
def _regularized_betainc(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 函数 I_x(a, b)，精度约 1e-12"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = np.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * np.log(x) + b * np.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


@njit(cache=True)
def _t_pvalue_two_sided(t_stat: float, df: float) -> float:
    """精确 Student-t 双侧 P 值: I_{df/(df+t^2)}(df/2, 1/2)"""
    at = abs(t_stat)
    if df <= 0.0 or at == 0.0:
        return 1.0
    if at > 1e150:
        return 0.0
    x = df / (df + at * at)
    p = _regularized_betainc(0.5 * df, 0.5, x)
    if p > 1.0:
        p = 1.0
    return p


@njit(cache=True)
def _correlation_pvalue(r: float, n_valid: int) -> float:
    if abs(r) >= 1.0 or n_valid <= 2:
        return 0.0
    t_stat = r * np.sqrt((n_valid - 2) / (1.0 - r * r))
    return _t_pvalue_two_sided(t_stat, float(n_valid - 2))


# ========== Numba ==========
if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _get_ranks(values: np.ndarray) -> np.ndarray:
        """Numba的秩计算 (用于Spearman)"""
        n = len(values)
        ranks = np.empty(n, dtype=np.float64)
        
        # 排序获取秩
        sorted_indices = np.argsort(values)
        
        # 处理并列值
        i = 0
        while i < n:
            j = i
            while j < n and values[sorted_indices[j]] == values[sorted_indices[i]]:
                j += 1
            
            # 平均秩 (使用 float64 提高精度)
            avg_rank = (i + j - 1) / 2.0 + 1.0
            for k in range(i, j):
                ranks[sorted_indices[k]] = avg_rank
            
            i = j
        
        return ranks
    
    @njit(cache=True)
    def spearman_numba_ultra(x: np.ndarray, y: np.ndarray) -> Tuple[float32, float32]:
        """Numba Spearman计算"""
        n = len(x)
        if n < 3:
            return np.float32(np.nan), np.float32(1.0)
        
        # 过滤NaN并获取有效数据
        valid_mask = ~np.isnan(x) & ~np.isnan(y)
        n_valid = valid_mask.sum()
        
        if n_valid < 3:
            return np.float32(np.nan), np.float32(1.0)
        
        # 提取有效数据
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]
        
        # 计算秩
        x_ranks = _get_ranks(x_valid)
        y_ranks = _get_ranks(y_valid)
        
        # 计算Pearson相关系数 (基于秩)
        x_sum = 0.0
        y_sum = 0.0
        for i in range(n_valid):
            x_sum += x_ranks[i]
            y_sum += y_ranks[i]
        
        x_mean = x_sum / n_valid
        y_mean = y_sum / n_valid
        
        # 计算协方差和方差
        cov = 0.0
        var_x = 0.0
        var_y = 0.0
        for i in range(n_valid):
            dx = x_ranks[i] - x_mean
            dy = y_ranks[i] - y_mean
            cov += dx * dy
            var_x += dx * dx
            var_y += dy * dy
        
        # 防止除零
        if var_x == 0 or var_y == 0:
            return np.float32(np.nan), np.float32(1.0)
        
        # 计算相关系数
        r = cov / np.sqrt(var_x * var_y)
        if r > 1.0: r = 1.0
        if r < -1.0: r = -1.0
        
        p = _correlation_pvalue(r, n_valid)
        
        return np.float32(r), np.float32(p)
    
    @njit(cache=True)
    def pearson_numba_ultra(x: np.ndarray, y: np.ndarray) -> Tuple[float32, float32]:
        """Numba Pearson correlation with pairwise NaN filtering."""
        n = len(x)
        valid_mask = ~np.isnan(x) & ~np.isnan(y)
        n_valid = 0
        for i in range(n):
            if valid_mask[i]:
                n_valid += 1
        if n_valid < 3:
            return np.float32(np.nan), np.float32(1.0)

        x_sum = 0.0
        y_sum = 0.0
        for i in range(n):
            if valid_mask[i]:
                x_sum += x[i]
                y_sum += y[i]

        x_mean = x_sum / n_valid
        y_mean = y_sum / n_valid

        cov = 0.0
        var_x = 0.0
        var_y = 0.0
        for i in range(n):
            if valid_mask[i]:
                dx = x[i] - x_mean
                dy = y[i] - y_mean
                cov += dx * dy
                var_x += dx * dx
                var_y += dy * dy

        if var_x == 0 or var_y == 0:
            return np.float32(np.nan), np.float32(1.0)

        r = cov / np.sqrt(var_x * var_y)
        if r > 1.0:
            r = 1.0
        if r < -1.0:
            r = -1.0

        p = _correlation_pvalue(r, n_valid)
        return np.float32(r), np.float32(p)

    @njit(cache=True)
    def compute_correlation_numba(x: np.ndarray, y: np.ndarray, min_samples: int32, method: int) -> Tuple[float32, float32]:
        """
        Numba版本的相关性计算 - 处理NaN值
        
        参数:
            x: 第一个基因表达向量
            y: 第二个基因表达向量
            min_samples: 最小有效样本数
            method: 0=pearson, 1=spearman
            
        返回:
            (correlation, pvalue)
        """
        n = len(x)
        if n < min_samples:
            return np.float32(np.nan), np.float32(1.0)
        
        # 计算有效样本数
        valid_count = 0
        for i in range(n):
            if not np.isnan(x[i]) and not np.isnan(y[i]):
                valid_count += 1
        
        if valid_count < min_samples:
            return np.float32(np.nan), np.float32(1.0)
        
        # 提取有效数据 (使用 float64 提高计算精度)
        x_valid = np.empty(valid_count, dtype=np.float64)
        y_valid = np.empty(valid_count, dtype=np.float64)
        idx = 0
        for i in range(n):
            if not np.isnan(x[i]) and not np.isnan(y[i]):
                x_valid[idx] = x[i]
                y_valid[idx] = y[i]
                idx += 1
        
        # Spearman: 先转换为秩
        if method == 1:
            x_valid = _get_ranks(x_valid)
            y_valid = _get_ranks(y_valid)
        
        # 计算均值 (使用 double 精度)
        x_sum = 0.0
        y_sum = 0.0
        for i in range(valid_count):
            x_sum += x_valid[i]
            y_sum += y_valid[i]
        
        x_mean = x_sum / valid_count
        y_mean = y_sum / valid_count
        
        # 计算协方差和方差 (使用 double 精度)
        cov = 0.0
        var_x = 0.0
        var_y = 0.0
        for i in range(valid_count):
            dx = x_valid[i] - x_mean
            dy = y_valid[i] - y_mean
            cov += dx * dy
            var_x += dx * dx
            var_y += dy * dy
        
        # 防止除零
        if var_x == 0 or var_y == 0:
            return np.float32(np.nan), np.float32(1.0)
        
        # 计算相关系数
        r = cov / np.sqrt(var_x * var_y)
        if r > 1.0: r = 1.0
        if r < -1.0: r = -1.0
        
        p = _correlation_pvalue(r, valid_count)
        
        return np.float32(r), np.float32(p)
    
    @njit(cache=True, parallel=True)
    def batch_correlations(target_data: np.ndarray, de_data_batch: np.ndarray,
                          start_idx: int, batch_size: int, method: int, min_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """批量计算相关性 - 向量化加速(修复多维索引问题)"""
        # method: 0=pearson, 1=spearman
        n_de = de_data_batch.shape[0]
        corr_batch = np.full((batch_size, n_de), np.nan, dtype=np.float32)
        pval_batch = np.ones((batch_size, n_de), dtype=np.float32)

        # 假设target_data是2D数组 (batch_size, n_features)
        # 直接索引,不使用条件表达式
        for i in prange(batch_size):
            x = target_data[i, :]

            for j in range(n_de):
                y = de_data_batch[j, :]

                # 使用改进的计算函数(避免布尔索引),传递method参数
                r, p = compute_correlation_numba(x, y, min_samples, method)
                corr_batch[i, j] = r
                pval_batch[i, j] = p

        return corr_batch, pval_batch
else:
    # Numba不可用时使用numpy
    def batch_correlations(target_data, de_data_batch, start_idx, batch_size, method, min_samples):
        n_de = de_data_batch.shape[0]
        corr_batch = np.full((batch_size, n_de), np.nan, dtype=np.float32)
        pval_batch = np.ones((batch_size, n_de), dtype=np.float32)

        # 确保target_data是2D数组
        if len(target_data.shape) == 1:
            target_data = target_data.reshape(1, -1)

        for i in range(batch_size):
            x = target_data[i]
            for j in range(n_de):
                y = de_data_batch[j]
                valid_mask = ~(np.isnan(x) | np.isnan(y))
                if valid_mask.sum() < min_samples:
                    continue
                if method == 0:
                    corr, pval = pearsonr(x[valid_mask], y[valid_mask])
                elif method == 1:
                    corr, pval = spearmanr(x[valid_mask], y[valid_mask])
                else:
                    corr, pval = kendalltau(x[valid_mask], y[valid_mask])
                corr_batch[i, j] = corr
                pval_batch[i, j] = pval

        return corr_batch, pval_batch


# ========== 共享内存管理 ==========
class SharedMemoryManager:
    """管理共享内存"""
    
    def __init__(self, prefix: Optional[str] = None):
        self.prefix = prefix or f"sgc_{os.getpid()}_{id(self):x}"
        self.shared_arrays = {}
        self.temp_files = {}
    
    def create_shared_array(self, name: str, shape: tuple, dtype: np.dtype):
        """创建共享数组"""
        size = int(np.prod(shape) * np.dtype(dtype).itemsize)
        
        try:
            # 尝试使用系统共享内存
            shm_name = f"{self.prefix}_{name}"
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=size)
            array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            self.shared_arrays[name] = (shm, array, shape, dtype)
            return array
        except Exception as e:
            # 回退: 使用内存映射文件
            self.logger.warning(f"共享内存失败,使用内存映射: {e}")
            temp_file = os.path.join(_get_cache_dir(), f"{self.prefix}_{name}.dat")
            self.temp_files[name] = temp_file
            
            with open(temp_file, 'wb') as f:
                f.truncate(size)
            
            with open(temp_file, 'r+b') as f:
                mm = mmap.mmap(f.fileno(), size)
                array = np.ndarray(shape, dtype=dtype, buffer=mm)
                self.shared_arrays[name] = (mm, array, shape, dtype, temp_file)
                return array
    
    def cleanup(self):
        """清理所有共享内存"""
        for name, data in self.shared_arrays.items():
            if len(data) == 4:  # 系统共享内存
                shm, _, _, _ = data
                shm.close()
                shm.unlink()
            else:  # 内存映射
                mm, _, _, _, _ = data
                mm.close()
        
        # 清理临时文件
        for temp_file in self.temp_files.values():
            try:
                os.unlink(temp_file)
            except:
                pass
        
        # 清理缓存目录


# ========== 分析器 ==========
class GeneCorrelationUltra:
    """基因相关性分析器"""
    
    def __init__(
        self,
        method: str = "pearson",
        p_adjust: str = "fdr_bh",
        threshold_p: float = 0.05,
        min_corr_threshold: float = 0.0,
        drop_zeros: bool = True,
        min_valid_samples: int = 3,
        max_memory_mb: int = MAX_MEMORY_MB,
        use_dtype: str = "float32",
        n_workers: Optional[int] = None,
        enable_numba: bool = True,
        sample_spots: Optional[int] = None,
        batch_size: int = BATCH_SIZE,
        verbose: bool = True,
        log_dir: str = "correlation_logs"
    ):
        """
        初始化参数
        
        新增参数:
            max_memory_mb: 最大内存限制(MB)
            batch_size: 每批处理的基因对数
        """
        self.method = method.lower()
        self.p_adjust = p_adjust
        self.threshold_p = threshold_p
        self.min_corr_threshold = min_corr_threshold
        self.drop_zeros = drop_zeros
        self.min_valid_samples = min_valid_samples
        self.max_memory_mb = max_memory_mb
        self.use_dtype = use_dtype
        self.sample_spots = sample_spots
        self.batch_size = batch_size
        self.enable_numba = enable_numba and self.method in ['pearson', 'spearman'] and NUMBA_AVAILABLE
        self.verbose = verbose
        
        # 设置日志
        self.logger = self._setup_logger(log_dir, verbose)
        self.logger.info(f"[初始化] 启动,内存限制: {max_memory_mb}MB")
        
        # 设置工作进程数
        self.n_workers = n_workers or min(16, os.cpu_count() or 1)
        
        # 共享内存管理器
        self.shm_manager = SharedMemoryManager()
        self.shm_manager.logger = self.logger
        
        # 统计信息
        self.stats = {}
        self.computation_time = 0
    
    def _setup_logger(self, log_dir: str, verbose: bool) -> logging.Logger:
        """配置日志系统"""
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "gene_correlation_ultra.log")
        
        logger = logging.getLogger("GeneCorrelationUltra")
        logger.setLevel(logging.DEBUG if verbose else logging.INFO)
        logger.handlers.clear()
        
        # 文件处理器
        class FlushFileHandler(logging.FileHandler):
            def emit(self, record):
                super().emit(record)
                self.flush()
        
        fh = FlushFileHandler(log_file, mode='w', encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(fh)
        
        # 控制台处理器
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO if verbose else logging.WARNING)
        ch.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        logger.addHandler(ch)
        
        return logger
    
    def _prepare_expression_matrix(
        self, 
        st_expr_matrix: Union[pd.DataFrame, sp.spmatrix, np.ndarray, "AnnData"]
    ) -> pd.DataFrame:
        """
        准备表达矩阵 - 转换为DataFrame格式
        
        支持:
        - pandas DataFrame
        - scipy sparse matrix
        - numpy ndarray
        - AnnData对象
        """
        # 检查是否为AnnData对象
        if hasattr(st_expr_matrix, 'obs_names') and hasattr(st_expr_matrix, 'var_names'):
            self.logger.info("[数据准备] 检测到AnnData对象")
            # 获取表达矩阵
            if sp.issparse(st_expr_matrix.X):
                expr = st_expr_matrix.X.toarray()
            else:
                expr = st_expr_matrix.X
            
            # 转换为DataFrame
            expr_df = pd.DataFrame(
                expr.T,  # 转置: genes×spots
                index=[str(g).upper() for g in st_expr_matrix.var_names],
                columns=st_expr_matrix.obs_names
            )
        elif isinstance(st_expr_matrix, pd.DataFrame):
            self.logger.info("[数据准备] 检测到pandas DataFrame")
            expr_df = st_expr_matrix.copy()
            if expr_df.index.dtype != str:
                expr_df.index = expr_df.index.astype(str).str.upper()
        elif sp.issparse(st_expr_matrix):
            self.logger.info("[数据准备] 检测到稀疏矩阵")
            expr = st_expr_matrix.toarray()
            expr_df = pd.DataFrame(expr)
        elif isinstance(st_expr_matrix, np.ndarray):
            self.logger.info("[数据准备] 检测到numpy数组")
            expr_df = pd.DataFrame(st_expr_matrix)
        else:
            raise TypeError(f"不支持的数据类型: {type(st_expr_matrix)}")
        
        # 采样
        if self.sample_spots and expr_df.shape[1] > self.sample_spots:
            self.logger.info(f"[数据准备] 从 {expr_df.shape[1]} 个spots采样 {self.sample_spots} 个")
            sampled_cols = np.random.choice(expr_df.columns, self.sample_spots, replace=False)
            expr_df = expr_df[sampled_cols]
        
        self.logger.info(f"[数据准备] 最终数据形状: {expr_df.shape[0]} 基因 × {expr_df.shape[1]} spots")
        
        return expr_df
    
    def _filter_genes(self, expr_df: pd.DataFrame, genes: List[str]) -> List[str]:
        """
        过滤基因,返回存在的基因
        
        参数:
            expr_df: 表达矩阵
            genes: 待筛选的基因列表
            
        返回:
            存在于矩阵中的基因列表
        """
        # 确保基因名为大写
        genes_upper = [str(g).upper() for g in genes]
        existing = set(str(idx).upper() for idx in expr_df.index)
        found = [g for g in genes_upper if g in existing]
        
        self.logger.info(f"[基因筛选] {len(found)}/{len(genes)} 个基因存在于数据中")
        
        if not found:
            raise ValueError("没有基因存在于表达矩阵中!")
        
        return found
    
    def _prepare_data_memory_efficient(
        self,
        expr_df: pd.DataFrame,
        target_genes: List[str],
        de_genes: List[str]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """数据准备"""
        self.logger.info("[数据准备] 准备数据...")
        
        # 检查是否为稀疏矩阵 - 更健壮的检测方式
        try:
            sample_series = expr_df.iloc[0]
            is_sparse = isinstance(sample_series.dtype, pd.SparseDtype) or hasattr(sample_series, 'sparse')
        except:
            is_sparse = False
        
        self.logger.info(f"[数据准备] 稀疏矩阵: {is_sparse}")
        
        # 分批加载,避免内存峰值
        target_data = []
        de_data = []
        
        # 加载目标基因数据
        self.logger.info(f"[数据加载] 加载 {len(target_genes)} 个目标基因...")
        for i, gene in enumerate(target_genes):
            if i % 10 == 0 and self.verbose:
                self.logger.info(f"  进度: {i}/{len(target_genes)}")
            
            try:
                gene_series = expr_df.loc[gene]
                if is_sparse:
                    data = gene_series.sparse.to_dense().values.astype(self.use_dtype)
                else:
                    data = gene_series.values.astype(self.use_dtype)
                target_data.append(data)
            except KeyError:
                self.logger.warning(f"基因 {gene} 不在表达矩阵中,跳过")
        
        # 加载差异基因数据
        self.logger.info(f"[数据加载] 加载 {len(de_genes)} 个差异基因...")
        for i, gene in enumerate(de_genes):
            if i % 100 == 0 and self.verbose:
                self.logger.info(f"  进度: {i}/{len(de_genes)}")
            
            try:
                gene_series = expr_df.loc[gene]
                if is_sparse:
                    data = gene_series.sparse.to_dense().values.astype(self.use_dtype)
                else:
                    data = gene_series.values.astype(self.use_dtype)
                de_data.append(data)
            except KeyError:
                self.logger.warning(f"基因 {gene} 不在表达矩阵中,跳过")
        
        self.logger.info(f"[数据加载] 加载完成: 目标基因 {len(target_data)} 个, 差异基因 {len(de_data)} 个")
        
        return target_data, de_data
    
    def _calculate_correlation_streaming(
        self,
        target_data: List[np.ndarray],
        de_data: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        流式计算相关性
        
        核心策略:
        1. 分批次处理目标基因(避免一次性加载所有结果)
        2. 每批次内分块处理差异基因(矩阵分块)
        3. 使用共享内存存储结果
        """
        n_target = len(target_data)
        n_de = len(de_data)
        
        # 按 max_memory_mb 限制单个批次的基因数 (每个基因一行 float32)
        n_spots = max((len(x) for x in target_data), default=0)
        bytes_per_row = max(1, n_spots * 4)
        budget_bytes = max(1, int(self.max_memory_mb)) * 1024 * 1024
        max_rows = max(1, int(budget_bytes * 0.5 // bytes_per_row))
        effective_batch = max(1, min(self.batch_size, max_rows))
        de_chunk_size = max(1, min(500, max_rows))
        if effective_batch < self.batch_size:
            self.logger.info(
                f"[相关性计算] 内存预算 {self.max_memory_mb}MB -> 批大小调整为 {effective_batch} (原 {self.batch_size})"
            )
        
        self.logger.info(f"[相关性计算] 流式计算 ({n_target}×{n_de} = {n_target*n_de:,} 个基因对)")
        self.logger.info(f"[相关性计算] 使用 {self.n_workers} 个Numba线程, 每批 {effective_batch} 个目标基因")
        self.logger.info(f"[相关性计算] 预计内存占用: <{self.max_memory_mb}MB")
        
        # 创建共享内存存储结果
        corr_shm = self.shm_manager.create_shared_array(
            "correlation", (n_target, n_de), np.float32
        )
        pval_shm = self.shm_manager.create_shared_array(
            "pvalue", (n_target, n_de), np.float32
        )
        
        # 初始化
        corr_shm.fill(np.nan)
        pval_shm.fill(1.0)
        
        # 计算批次
        n_batches = (n_target + effective_batch - 1) // effective_batch
        
        with tqdm(total=n_batches, desc="相关性计算", unit="批",
                 disable=not self.verbose or not TQDM_AVAILABLE) as pbar:
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * effective_batch
                end_idx = min(start_idx + effective_batch, n_target)
                batch_size_actual = end_idx - start_idx
                
                # 准备批次数据
                target_batch = target_data[start_idx:end_idx]
                
                # 分块处理差异基因 (块大小受内存预算约束)
                n_de_chunks = (n_de + de_chunk_size - 1) // de_chunk_size
                
                for de_chunk_idx in range(n_de_chunks):
                    de_start = de_chunk_idx * de_chunk_size
                    de_end = min(de_start + de_chunk_size, n_de)
                    de_chunk_data = np.array(de_data[de_start:de_end])
                    
                    # 计算当前块
                    if self.enable_numba and NUMBA_AVAILABLE:
                        # 使用Numba批处理 - 确保target_data是2D数组
                        target_array = np.array(target_batch, dtype=np.float32)
                        if len(target_array.shape) == 1:
                            # 如果只有一个元素,重塑为2D (1, n_features)
                            target_array = target_array.reshape(1, -1)
                        corr_chunk, pval_chunk = batch_correlations(
                            target_array, de_chunk_data,
                            batch_idx, batch_size_actual,
                            0 if self.method == "pearson" else 1,
                            self.min_valid_samples
                        )
                    else:
                        # 回退到Python循环
                        corr_chunk, pval_chunk = self._compute_batch_fallback(
                            target_batch, de_chunk_data, batch_idx
                        )
                    
                    # 写入共享内存
                    corr_shm[start_idx:end_idx, de_start:de_end] = corr_chunk
                    pval_shm[start_idx:end_idx, de_start:de_end] = pval_chunk
                    
                    # 强制释放内存
                    del corr_chunk, pval_chunk
                
                pbar.update(1)
                pbar.set_postfix({
                    '进度': f"{end_idx}/{n_target}",
                    '内存': f"{self._get_memory_usage():.0f}MB"
                })
                
                # 每批次后GC
                gc.collect()
        
        self.logger.info(f"[相关性计算] 计算完成")
        
        return corr_shm, pval_shm
    
    def _compute_batch_fallback(
        self,
        target_batch: List[np.ndarray],
        de_chunk_data: np.ndarray,
        batch_idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Numba不可用时的回退实现
        
        参数:
            target_batch: 目标基因数据批次
            de_chunk_data: 差异基因数据块
            batch_idx: 批次索引
            
        返回:
            (corr_chunk, pval_chunk) 相关性和P值块
        """
        batch_size = len(target_batch)
        n_de = de_chunk_data.shape[0]
        corr_chunk = np.full((batch_size, n_de), np.nan, dtype=np.float32)
        pval_chunk = np.ones((batch_size, n_de), dtype=np.float32)
        
        for i in range(batch_size):
            x = target_batch[i]
            for j in range(n_de):
                y = de_chunk_data[j]
                valid_mask = ~(np.isnan(x) | np.isnan(y))
                
                if valid_mask.sum() < self.min_valid_samples:
                    continue
                
                x_valid = x[valid_mask]
                y_valid = y[valid_mask]
                
                try:
                    if self.method == "pearson":
                        corr, pval = pearsonr(x_valid, y_valid)
                    elif self.method == "spearman":
                        corr, pval = spearmanr(x_valid, y_valid)
                    else:  # kendall
                        corr, pval = kendalltau(x_valid, y_valid)
                    
                    corr_chunk[i, j] = corr
                    pval_chunk[i, j] = pval
                except Exception:
                    # 忽略计算错误,保留NaN/1.0默认值
                    continue
        
        return corr_chunk, pval_chunk
    
    def _adjust_p_values_streaming(self, pval_shm: np.ndarray) -> np.ndarray:
        """在全体验证 P 值上一次性执行多重检验校正（修复分块 BH 的统计错误）"""
        if self.p_adjust is None:
            self.logger.info("[P值] 跳过校正")
            return pval_shm

        self.logger.info(f"[P值] 应用 {self.p_adjust} 校正...")

        pval_flat = pval_shm.ravel()
        valid_mask = ~np.isnan(pval_flat)
        n_valid = int(valid_mask.sum())
        self.logger.info(f"[P值] 处理 {n_valid:,} 个有效 P 值...")

        if n_valid == 0:
            return pval_shm

        valid_positions = np.flatnonzero(valid_mask)
        pvals = pval_flat[valid_positions].astype(np.float64)

        if self.p_adjust == "fdr_bh":
            order = np.argsort(pvals, kind="mergesort")
            ranked = pvals[order]
            n = ranked.size
            adjusted_sorted = np.empty(n, dtype=np.float64)
            running_min = 1.0
            for k in range(n - 1, -1, -1):
                val = ranked[k] * n / (k + 1)
                if val < running_min:
                    running_min = val
                adjusted_sorted[k] = running_min
            adjusted = np.empty(n, dtype=np.float64)
            adjusted[order] = np.minimum(adjusted_sorted, 1.0)
        else:
            _, adjusted, _, _ = multipletests(pvals, method=self.p_adjust, alpha=self.threshold_p)
            adjusted = adjusted.astype(np.float64)

        pval_flat[valid_positions] = adjusted.astype(np.float32)
        pval_shm[...] = pval_flat.reshape(pval_shm.shape)
        self.logger.info("[P值] 校正完成")
        return pval_shm

    def _extract_significant_pairs_efficient(
        self,
        corr_shm: np.ndarray,
        pval_shm: np.ndarray,
        target_genes: List[str],
        de_genes: List[str]
    ) -> pd.DataFrame:
        """
        高效提取显著对 - 向量化
        
        重要: 正确处理负相关系数
        - 使用 np.abs(corr_shm) 检查相关性强度
        - 保留 corr < 0 的负相关结果
        - correlation_type 字段标识 positive/negative
        """
        self.logger.info("[显著对提取] 提取显著相关对...")
        
        n_target, n_de = corr_shm.shape
        
        # 向量化过滤 - 同时考虑正相关和负相关
        valid_mask = ~(np.isnan(corr_shm) | np.isnan(pval_shm))
        sig_mask = (pval_shm < self.threshold_p) & (np.abs(corr_shm) >= self.min_corr_threshold) & valid_mask
        
        # 统计正负相关
        n_positive = ((corr_shm > 0) & sig_mask).sum()
        n_negative = ((corr_shm < 0) & sig_mask).sum()
        n_sig = sig_mask.sum()
        
        self.logger.info(f"[显著对提取] 找到 {n_sig:,} 个显著相关对")
        self.logger.info(f"[显著对提取]   - 正相关: {n_positive:,} 个")
        self.logger.info(f"[显著对提取]   - 负相关: {n_negative:,} 个")
        self.logger.info(f"[显著对提取]   - 相关性阈值: r >= {self.min_corr_threshold} 或 r <= -{self.min_corr_threshold}")
        
        if n_sig == 0:
            self.logger.warning("[显著对提取] 未找到显著相关对")
            return pd.DataFrame()
        
        # 获取索引
        target_indices, de_indices = np.where(sig_mask)
        corr_vals = corr_shm[target_indices, de_indices].astype(np.float32)
        pval_vals = pval_shm[target_indices, de_indices].astype(np.float32)
        abs_corr = np.abs(corr_vals)

        strength = np.select(
            [abs_corr >= 0.8, abs_corr >= 0.6, abs_corr >= 0.4, abs_corr >= 0.2],
            ["very_strong", "strong", "moderate", "weak"],
            default="very_weak"
        )
        sig_level = np.select(
            [pval_vals < 0.001, pval_vals < 0.01, pval_vals < 0.05],
            ["***", "**", "*"],
            default="ns"
        )
        corr_type = np.where(corr_vals > 0, "positive", "negative")

        tgt = np.asarray(target_genes, dtype=object)[target_indices]
        deg = np.asarray(de_genes, dtype=object)[de_indices]

        sig_pairs = pd.DataFrame({
            "target_gene": tgt,
            "de_gene": deg,
            "correlation": corr_vals,
            "p_value": pval_vals,
            "abs_correlation": abs_corr,
            "correlation_strength": strength,
            "correlation_type": corr_type,
            "significance_level": sig_level,
            "is_significant": True,
        })
        if not sig_pairs.empty:
            sig_pairs = sig_pairs.sort_values("abs_correlation", ascending=False)
        self.logger.info("[显著对] 整理完成")
        return sig_pairs

    def _get_memory_usage(self) -> float:
        """获取当前内存使用(MB)"""
        try:
            import psutil
            return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
        except:
            return 0.0
    
    def save_results(
        self,
        corr_df: pd.DataFrame,
        pval_df: pd.DataFrame,
        sig_pairs: pd.DataFrame,
        stats: Dict[str, Any],
        output_dir: str,
        save_full_matrices: bool = False,
        matrix_format: str = "npz"
    ):
        """
        保存分析结果

        参数:
            save_full_matrices: 是否保存完整的相关性/P值矩阵 (大型数据建议False)
            matrix_format: 矩阵保存格式 ("npz", "csv", 或 "csv.gz")
                - npz: 高效二进制格式,内存占用低 (推荐)
                - csv: 文本格式,兼容性好但内存占用高
                - csv.gz: 压缩CSV格式,节省80-90%空间 (推荐如果需要CSV)
        """
        os.makedirs(output_dir, exist_ok=True)

        self.logger.info(f"[结果保存] 保存结果到 {output_dir}...")
        self.logger.info(f"[结果保存] 矩阵格式: {matrix_format}, 保存完整矩阵: {save_full_matrices}")

        # 保存显著对 (始终保存,通常数据量不大)
        if not sig_pairs.empty:
            sig_file = os.path.join(output_dir, "significant_pairs.csv")
            sig_pairs.to_csv(sig_file, index=False)
            self.logger.info(f"[结果保存] 显著相关对: {sig_file} ({len(sig_pairs):,} 条)")
        else:
            self.logger.warning("[结果保存] 显著相关对为空,跳过保存")

        # 保存统计信息 (转换numpy类型为Python原生类型)
        stats_file = os.path.join(output_dir, "statistics.json")
        stats_json = self._convert_stats_to_json_serializable(stats)
        with open(stats_file, 'w') as f:
            json.dump(stats_json, f, indent=2)
        self.logger.info(f"[结果保存] 统计信息: {stats_file}")

        # 保存矩阵 (仅在要求或数据量较小时保存)
        if save_full_matrices:
            matrix_size = corr_df.shape[0] * corr_df.shape[1]
            size_mb = matrix_size * 8 / 1024 / 1024  # float64

            if size_mb > 1000:
                self.logger.warning(f"[结果保存] 矩阵过大 ({size_mb:.1f}MB),建议使用NPZ格式或跳过完整矩阵")
                if matrix_format == "csv":
                    self.logger.warning("[结果保存] CSV格式可能导致内存溢出,自动切换为CSV.GZ格式")
                    matrix_format = "csv.gz"

            if matrix_format == "npz":
                self._save_matrices_npz(corr_df, pval_df, output_dir)
            elif matrix_format == "csv.gz":
                self._save_matrices_csv_gz(corr_df, pval_df, output_dir)
            else:
                self._save_matrices_csv(corr_df, pval_df, output_dir)
        else:
            self.logger.info("[结果保存] 跳过保存完整矩阵 (save_full_matrices=False)")
            self.logger.info("[结果保存] 如需完整矩阵,请设置 save_full_matrices=True")

        self.logger.info(f"[结果保存] 保存完成!")

    def _save_matrices_npz(
        self,
        corr_df: pd.DataFrame,
        pval_df: pd.DataFrame,
        output_dir: str
    ):
        """使用NPZ格式保存矩阵 (高效)"""
        npz_file = os.path.join(output_dir, "matrices.npz")

        # 保存为npz格式 (压缩的numpy格式)
        np.savez_compressed(
            npz_file,
            correlation=corr_df.values,
            pvalue=pval_df.values,
            target_genes=corr_df.index.values,
            de_genes=corr_df.columns.values
        )

        file_size_mb = os.path.getsize(npz_file) / 1024 / 1024
        self.logger.info(f"[结果保存] 矩阵 (NPZ): {npz_file} ({file_size_mb:.1f}MB)")

        # 保存元数据JSON以便读取
        meta_file = os.path.join(output_dir, "matrices_meta.json")
        meta = {
            "format": "npz",
            "npz_file": "matrices.npz",
            "shape": {
                "correlation": corr_df.shape,
                "pvalue": pval_df.shape
            },
            "target_genes": list(corr_df.index),
            "de_genes": list(corr_df.columns)
        }
        with open(meta_file, 'w') as f:
            json.dump(meta, f, indent=2)

    def _save_matrices_csv(
        self,
        corr_df: pd.DataFrame,
        pval_df: pd.DataFrame,
        output_dir: str
    ):
        """使用CSV格式保存矩阵 (分块,避免内存溢出)"""
        # 分块保存相关性矩阵
        corr_file = os.path.join(output_dir, "correlation_matrix.csv")
        self._save_dataframe_chunked(corr_df, corr_file, "相关性矩阵", compress=False)

        # 分块保存P值矩阵
        pval_file = os.path.join(output_dir, "pvalue_matrix.csv")
        self._save_dataframe_chunked(pval_df, pval_file, "P值矩阵", compress=False)

    def _save_matrices_csv_gz(
        self,
        corr_df: pd.DataFrame,
        pval_df: pd.DataFrame,
        output_dir: str
    ):
        """使用CSV.GZ格式保存矩阵 (压缩,节省80-90%空间)"""
        # 分块保存相关性矩阵
        corr_file = os.path.join(output_dir, "correlation_matrix.csv.gz")
        self._save_dataframe_chunked(corr_df, corr_file, "相关性矩阵", compress=True)

        # 分块保存P值矩阵
        pval_file = os.path.join(output_dir, "pvalue_matrix.csv.gz")
        self._save_dataframe_chunked(pval_df, pval_file, "P值矩阵", compress=True)

    def _save_dataframe_chunked(
        self,
        df: pd.DataFrame,
        filepath: str,
        name: str,
        compress: bool = False
    ):
        """
        分块保存DataFrame,避免内存溢出

        参数:
            compress: 是否使用gzip压缩 (节省80-90%空间)
        """
        self.logger.info(f"[结果保存] {name}: {filepath} ({df.shape[0]}×{df.shape[1]})")

        chunk_size = 5000  # 每块5000行
        total_rows = df.shape[0]

        # 根据是否压缩选择打开模式
        if compress:
            open_func = gzip.open
            mode = 'wt'  # 文本写入模式
            ext = '.csv.gz'
        else:
            open_func = open
            mode = 'w'
            ext = '.csv'

        # 直接写入，不使用追加模式
        # 追加模式在Jupyter中容易导致内核崩溃
        with open_func(filepath, mode, encoding='utf-8') as f:
            header_line = ','.join([''] + [str(c) for c in df.columns])
            f.write(header_line + '\n')
            id_index = df.index.to_numpy()
            values = df.to_numpy(dtype=np.float64)
            for start_idx in range(0, total_rows, chunk_size):
                end_idx = min(start_idx + chunk_size, total_rows)
                chunk_ids = id_index[start_idx:end_idx]
                chunk_vals = values[start_idx:end_idx]
                lines = [
                    ','.join([str(name)] + [f'{v:.6g}' if np.isfinite(v) else '' for v in row])
                    for name, row in zip(chunk_ids, chunk_vals)
                ]
                f.write('\n'.join(lines) + '\n')
                if end_idx % 10000 == 0:
                    f.flush()

        file_size_mb = os.path.getsize(filepath) / 1024 / 1024
        compression_info = f" (压缩后)" if compress else ""
        self.logger.info(f"[结果保存] {name} 保存完成{compression_info} ({file_size_mb:.1f}MB)")

    def _convert_stats_to_json_serializable(self, stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        转换统计信息为JSON可序列化格式

        处理numpy类型、float32等不可JSON序列化的类型
        """
        result = {}
        for key, value in stats.items():
            if isinstance(value, dict):
                result[key] = self._convert_stats_to_json_serializable(value)
            elif isinstance(value, (np.integer, np.int64, np.int32)):
                result[key] = int(value)
            elif isinstance(value, (np.floating, np.float64, np.float32)):
                result[key] = float(value)
            elif isinstance(value, (np.ndarray,)):
                result[key] = value.tolist()
            elif isinstance(value, (list, tuple)):
                result[key] = list(value)
            else:
                result[key] = value
        return result
    
    def compute(
        self,
        st_expr_matrix: Union[pd.DataFrame, sp.spmatrix, np.ndarray, "AnnData"],
        target_genes: List[str],
        de_genes: List[str]
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """计算基因相关性矩阵"""
        start_time = time.time()
        self.logger.info("="*70)
        self.logger.info("[启动] 基因相关性分析")
        self.logger.info(f"[配置] 内存限制: {self.max_memory_mb}MB, 工作进程: {self.n_workers}")
        
        try:
            # 1. 准备数据
            self.logger.info("[步骤1/6] 数据预处理...")
            expr_df = self._prepare_expression_matrix(st_expr_matrix)
            
            # 2. 筛选基因
            self.logger.info("[步骤2/6] 基因筛选...")
            target_genes_in = self._filter_genes(expr_df, target_genes)
            de_genes_in = self._filter_genes(expr_df, de_genes)
            
            # 3. 准备数据
            self.logger.info("[步骤3/6] 加载数据...")
            target_data, de_data = self._prepare_data_memory_efficient(
                expr_df, target_genes_in, de_genes_in
            )
            
            # 4. 计算相关性(流式)
            self.logger.info("[步骤4/6] 计算相关性(流式计算)...")
            prev_threads = None
            if self.enable_numba and NUMBA_AVAILABLE:
                prev_threads = get_num_threads()
                set_num_threads(max(1, min(int(self.n_workers), prev_threads)))
            try:
                corr_shm, pval_shm = self._calculate_correlation_streaming(
                    target_data, de_data
                )
            finally:
                if prev_threads is not None:
                    set_num_threads(prev_threads)
            
            # 5. P值校正
            self.logger.info("[步骤5/6] P值校正...")
            pval_shm = self._adjust_p_values_streaming(pval_shm)
            
            # 6. 提取显著对
            self.logger.info("[步骤6/6] 提取显著相关对...")
            sig_pairs = self._extract_significant_pairs_efficient(
                corr_shm, pval_shm, target_genes_in, de_genes_in
            )
            
            # 转换为DataFrame (从共享内存复制,避免后续访问问题)
            self.logger.info("[完成] 构建最终结果...")
            # 先复制为普通numpy数组,再构建DataFrame
            corr_array = corr_shm.copy()
            pval_array = pval_shm.copy()
            corr_df = pd.DataFrame(corr_array, index=target_genes_in, columns=de_genes_in)
            pval_df = pd.DataFrame(pval_array, index=target_genes_in, columns=de_genes_in)
            
            # 统计信息
            self.computation_time = time.time() - start_time
            self.stats.update({
                'computation_time': self.computation_time,
                'method': self.method,
                'p_adjust': self.p_adjust,
                'threshold_p': self.threshold_p,
                'significant_pairs_count': len(sig_pairs),
                'max_memory_mb': self.max_memory_mb,
                'peak_memory_mb': self._get_memory_usage(),
                'n_workers': self.n_workers,
                'batch_size': self.batch_size
            })
            
            if not sig_pairs.empty:
                self.stats['positive_correlations'] = len(sig_pairs[sig_pairs['correlation'] > 0])
                self.stats['negative_correlations'] = len(sig_pairs[sig_pairs['correlation'] < 0])
                self.stats['mean_correlation'] = sig_pairs['correlation'].mean()
            
            self.logger.info("="*70)
            self.logger.info(f"[完成] 分析完成! 耗时: {self.computation_time:.2f}秒")
            self.logger.info(f"[完成] 找到 {len(sig_pairs)} 个显著相关对")
            self.logger.info(f"[完成] 峰值内存: {self._get_memory_usage():.1f}MB")
            
            return corr_df, pval_df, sig_pairs

        except Exception as e:
            self.logger.error(f"分析失败: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            raise
        finally:
            # 清理共享内存
            self.logger.info("[清理] 释放共享内存...")
            self.shm_manager.cleanup()
            gc.collect()


# ========== 便捷函数 ==========
def gene_correlation_ultra(
    st_expr_matrix: Union[pd.DataFrame, sp.spmatrix, np.ndarray, "AnnData"],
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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    基因相关性分析（函数式入口，等价于 GeneCorrelationUltra(...).compute(...) + save_results(...)）

    特点:
    - 流式分块计算，批大小受 max_memory_mb 约束，峰值内存可控
    - Numba JIT 批量内核（Pearson / Spearman），线程数由 n_workers 控制
    - 精确双侧 Student-t P 值 + 全局多重检验校正

    参数:
        max_memory_mb: 最大内存限制 (默认512MB)
        batch_size: 每批处理的基因对数 (默认500)
        save_full_matrices: 是否保存完整的相关性/P值矩阵 (大型数据建议False)
        matrix_format: 矩阵保存格式 ("npz", "csv", 或 "csv.gz", 默认npz)
            - npz: 高效二进制格式,内存占用低 (推荐)
            - csv: 文本格式,兼容性好但内存占用高
            - csv.gz: 压缩CSV格式,节省80-90%空间 (推荐如果需要CSV)

    返回:
        corr_df: 相关性矩阵 (仅在save_full_matrices=True或数据量小时有效)
        pval_df: P值矩阵 (仅在save_full_matrices=True或数据量小时有效)
        sig_pairs: 显著相关对
    """
    analyzer = GeneCorrelationUltra(
        method=method,
        p_adjust=p_adjust,
        threshold_p=threshold_p,
        min_corr_threshold=min_corr_threshold,
        max_memory_mb=max_memory_mb,
        n_workers=n_workers,
        enable_numba=enable_numba,
        sample_spots=sample_spots,
        batch_size=batch_size,
        verbose=verbose
    )

    corr_df, pval_df, sig_pairs = analyzer.compute(
        st_expr_matrix=st_expr_matrix,
        target_genes=target_genes,
        de_genes=de_genes
    )

    # 保存结果
    analyzer.save_results(corr_df, pval_df, sig_pairs, analyzer.stats, output_dir,
                         save_full_matrices=save_full_matrices, matrix_format=matrix_format)

    return corr_df, pval_df, sig_pairs


def load_matrices_from_npz(output_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    从NPZ文件加载相关性矩阵

    参数:
        output_dir: 结果输出目录

    返回:
        corr_df: 相关性矩阵DataFrame
        pval_df: P值矩阵DataFrame
    """
    npz_file = os.path.join(output_dir, "matrices.npz")
    meta_file = os.path.join(output_dir, "matrices_meta.json")

    # 加载元数据
    with open(meta_file, 'r') as f:
        meta = json.load(f)

    # 加载NPZ数据
    data = np.load(npz_file)
    target_genes = data['target_genes']
    de_genes = data['de_genes']

    # 构建DataFrame
    corr_df = pd.DataFrame(data['correlation'], index=target_genes, columns=de_genes)
    pval_df = pd.DataFrame(data['pvalue'], index=target_genes, columns=de_genes)

    return corr_df, pval_df


def load_matrices_from_csv_gz(output_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    从CSV.GZ文件加载相关性矩阵

    参数:
        output_dir: 结果输出目录

    返回:
        corr_df: 相关性矩阵DataFrame
        pval_df: P值矩阵DataFrame
    """
    corr_file = os.path.join(output_dir, "correlation_matrix.csv.gz")
    pval_file = os.path.join(output_dir, "pvalue_matrix.csv.gz")

    # 加载CSV.GZ文件
    corr_df = pd.read_csv(corr_file, index_col=0, compression='gzip')
    pval_df = pd.read_csv(pval_file, index_col=0, compression='gzip')

    return corr_df, pval_df


# ========== 快速自检 ==========
if __name__ == "__main__":
    try:
        from . import __version__ as _version
    except Exception:  # 以脚本方式直接运行
        _version = "1.0.0"
    print("=" * 70)
    print("spatial-gene-corr / gene_correlation_ultra v%s" % _version)
    print("=" * 70)
    print("可运行示例: python examples/run_ultra.py")
    print("运行测试:   pytest")
