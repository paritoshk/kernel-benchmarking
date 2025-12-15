"""
SAE-inspired sparse feature analysis for attention patterns.

Applies sparsity analysis methodologies inspired by Sparse Autoencoders
to understand attention kernel behavior without using actual SAEs.
"""

import torch
from torch import Tensor
import math


def compute_attention_sparsity(
    attn_weights: Tensor,
    threshold: float = 0.01,
) -> dict:
    """
    Compute SAE-style sparsity metrics for attention weights.

    Inspired by L0 sparsity metric from SAE literature:
    - L0: Count of "active" attention positions (above threshold)
    - L0 ratio: Fraction of active positions
    - Entropy: Information-theoretic sparsity measure

    Args:
        attn_weights: Attention weights of shape (batch, heads, seq, seq) or (batch, seq, seq)
        threshold: Threshold below which attention is considered "inactive"

    Returns:
        dict with sparsity metrics:
            - l0: Mean number of active positions per query
            - l0_ratio: Fraction of active positions (0-1)
            - entropy: Normalized entropy (0=peaked, 1=uniform)
            - max_attention: Maximum attention value
            - gini: Gini coefficient (inequality measure)
    """
    # Flatten to (batch, queries, keys) if needed
    if attn_weights.dim() == 4:
        batch, heads, seq_q, seq_k = attn_weights.shape
        attn = attn_weights.reshape(-1, seq_q, seq_k)
    else:
        attn = attn_weights
        seq_k = attn.shape[-1]

    # L0 sparsity: count positions above threshold
    active_mask = (attn > threshold).float()
    l0_per_query = active_mask.sum(dim=-1)  # (batch*heads, seq_q)
    l0_mean = l0_per_query.mean().item()
    l0_ratio = l0_mean / seq_k

    # Entropy: how spread out is attention?
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    attn_safe = attn.clamp(min=eps)
    entropy = -(attn_safe * attn_safe.log()).sum(dim=-1)  # (batch*heads, seq_q)

    # Normalize by maximum entropy (uniform distribution)
    max_entropy = math.log(seq_k)
    normalized_entropy = (entropy / max_entropy).mean().item()

    # Gini coefficient (measures inequality)
    # 0 = perfect equality (all same), 1 = maximal inequality
    sorted_attn, _ = attn.sort(dim=-1)
    n = seq_k
    index = torch.arange(1, n + 1, device=attn.device).float()
    gini = ((2 * index - n - 1) * sorted_attn).sum(dim=-1) / (
        n * sorted_attn.sum(dim=-1).clamp(min=eps)
    )
    gini_mean = gini.mean().item()

    return {
        "l0": l0_mean,
        "l0_ratio": l0_ratio,
        "entropy": normalized_entropy,
        "max_attention": attn.max().item(),
        "gini": gini_mean,
    }


def extract_sparse_features(
    attn_weights: Tensor,
    k: int = 16,
    method: str = "svd",
) -> dict:
    """
    Extract sparse features from attention patterns using SVD decomposition.

    Inspired by SAE's sparse feature extraction - we decompose attention
    patterns into a small set of interpretable basis patterns.

    Args:
        attn_weights: Attention of shape (batch, heads, seq, seq)
        k: Number of top singular values/features to extract
        method: Decomposition method ("svd" or "topk")

    Returns:
        dict with:
            - features: Top-k feature vectors (singular vectors)
            - importance: Feature importance scores (singular values)
            - explained_variance: Fraction of variance explained by top-k
            - pattern_similarity: Cosine similarity between top patterns
    """
    # Reshape to 2D: (batch*heads*seq, seq)
    if attn_weights.dim() == 4:
        batch, heads, seq_q, seq_k = attn_weights.shape
        attn_flat = attn_weights.reshape(-1, seq_k)
    else:
        attn_flat = attn_weights.reshape(-1, attn_weights.shape[-1])
        seq_k = attn_weights.shape[-1]

    # Center the data
    attn_centered = attn_flat - attn_flat.mean(dim=0, keepdim=True)

    # SVD decomposition
    try:
        U, S, Vh = torch.linalg.svd(attn_centered, full_matrices=False)
    except RuntimeError:
        # Fallback for numerical issues
        return {
            "features": None,
            "importance": None,
            "explained_variance": 0.0,
            "pattern_similarity": 0.0,
        }

    # Top-k features (right singular vectors are the feature directions)
    k = min(k, len(S))
    top_features = Vh[:k]  # (k, seq_k)
    top_importance = S[:k]  # (k,)

    # Explained variance ratio
    total_var = (S**2).sum()
    explained_var = (top_importance**2).sum() / total_var if total_var > 0 else 0.0

    # Compute similarity between top patterns
    if k > 1:
        feature_norm = top_features / (top_features.norm(dim=1, keepdim=True) + 1e-10)
        sim_matrix = feature_norm @ feature_norm.T
        # Average off-diagonal similarity
        mask = ~torch.eye(k, dtype=torch.bool, device=sim_matrix.device)
        pattern_sim = sim_matrix[mask].abs().mean().item()
    else:
        pattern_sim = 0.0

    return {
        "features": top_features.cpu(),
        "importance": top_importance.cpu(),
        "explained_variance": explained_var.item()
        if isinstance(explained_var, Tensor)
        else explained_var,
        "pattern_similarity": pattern_sim,
    }


def compute_activation_entropy(
    activations: Tensor,
    bins: int = 100,
) -> float:
    """
    Compute entropy of activation distribution.

    Higher entropy = more uniform activation distribution.
    Lower entropy = more concentrated/sparse activations.

    Args:
        activations: Any activation tensor
        bins: Number of histogram bins

    Returns:
        Normalized entropy (0-1)
    """
    flat = activations.flatten().float()

    # Compute histogram
    min_val = flat.min()
    max_val = flat.max()

    if max_val - min_val < 1e-10:
        return 0.0  # All values same = zero entropy

    # Normalize to [0, 1]
    normalized = (flat - min_val) / (max_val - min_val + 1e-10)

    # Compute histogram manually for GPU compatibility
    hist = torch.histc(normalized, bins=bins, min=0.0, max=1.0)

    # Convert to probabilities
    probs = hist / hist.sum()

    # Compute entropy
    eps = 1e-10
    entropy = -(probs * (probs + eps).log()).sum()

    # Normalize by max entropy
    max_entropy = math.log(bins)

    return (entropy / max_entropy).item()


def compute_head_importance(
    attn_weights: Tensor,
    method: str = "variance",
) -> Tensor:
    """
    Compute importance score for each attention head.

    Inspired by SAE feature importance analysis.

    Args:
        attn_weights: Shape (batch, heads, seq, seq)
        method: "variance", "entropy", or "max"

    Returns:
        Importance scores per head, shape (heads,)
    """
    batch, heads, seq_q, seq_k = attn_weights.shape

    if method == "variance":
        # Higher variance = more discriminative head
        per_head = attn_weights.var(dim=(0, 2, 3))
    elif method == "entropy":
        # Lower entropy = more focused/important head
        eps = 1e-10
        entropy = -(attn_weights * (attn_weights + eps).log()).sum(dim=-1)
        per_head = 1.0 / (
            entropy.mean(dim=(0, 2)) + eps
        )  # Invert: low entropy = high importance
    elif method == "max":
        # Higher max attention = more confident head
        per_head = attn_weights.max(dim=-1).values.mean(dim=(0, 2))
    else:
        raise ValueError(f"Unknown method: {method}")

    return per_head
