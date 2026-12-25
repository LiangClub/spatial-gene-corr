"""spatial-gene-corr: spatial transcriptomics gene correlation analysis.

The package exposes the high-level entry points (:func:`gene_correlation_ultra`
and :class:`GeneCorrelationUltra`) plus the Numba kernel and matrix loaders.
"""

from .gene_correlation_ultra import (
    GeneCorrelationUltra,
    compute_correlation_numba,
    gene_correlation_ultra,
    load_matrices_from_csv_gz,
    load_matrices_from_npz,
)

__version__ = "1.0.0"
__author__ = "LiangYu"

__all__ = [
    "GeneCorrelationUltra",
    "compute_correlation_numba",
    "gene_correlation_ultra",
    "load_matrices_from_csv_gz",
    "load_matrices_from_npz",
    "__version__",
]
