"""
Kernel analysis module.

Sparse feature analysis, similarity metrics, and Pareto frontier computation.
"""

from .sparse_features import (
    compute_attention_sparsity,
    extract_sparse_features,
    compute_activation_entropy,
)
from .similarity import (
    compute_kernel_similarity,
    compute_batch_similarity,
)
from .pareto_analyzer import (
    compute_pareto_frontier,
    find_pareto_optimal,
)

__all__ = [
    "compute_attention_sparsity",
    "extract_sparse_features",
    "compute_activation_entropy",
    "compute_kernel_similarity",
    "compute_batch_similarity",
    "compute_pareto_frontier",
    "find_pareto_optimal",
]
