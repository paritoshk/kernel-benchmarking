"""
Kernel output similarity metrics.

Inspired by SAE reconstruction loss metrics - we measure how
similar different kernel implementations are to each other.
"""

from torch import Tensor
from typing import Optional, List, Tuple
import math


def compute_kernel_similarity(
    output1: Tensor,
    output2: Tensor,
    reference: Optional[Tensor] = None,
) -> dict:
    """
    Compute similarity metrics between two kernel outputs.

    Inspired by SAE reconstruction loss (MSE) - measures how well
    one implementation reproduces another's output.

    Args:
        output1: First kernel output
        output2: Second kernel output
        reference: Optional reference output for normalized metrics

    Returns:
        dict with metrics:
            - mse: Mean squared error
            - normalized_mse: MSE / reference variance (if reference given)
            - cosine_similarity: Cosine similarity (1.0 = identical direction)
            - max_abs_error: Maximum absolute difference
            - relative_error: Mean relative error (%)
            - snr_db: Signal-to-noise ratio in dB
    """
    # Flatten for comparison
    flat1 = output1.flatten().float()
    flat2 = output2.flatten().float()

    diff = flat1 - flat2

    # MSE
    mse = (diff**2).mean().item()

    # Normalized MSE (relative to reference variance)
    if reference is not None:
        ref_var = reference.flatten().float().var().item()
        normalized_mse = mse / ref_var if ref_var > 1e-10 else float("inf")
    else:
        # Use output1 as reference
        ref_var = flat1.var().item()
        normalized_mse = mse / ref_var if ref_var > 1e-10 else float("inf")

    # Cosine similarity
    norm1 = flat1.norm()
    norm2 = flat2.norm()
    if norm1 > 1e-10 and norm2 > 1e-10:
        cosine_sim = (flat1 @ flat2 / (norm1 * norm2)).item()
    else:
        cosine_sim = 0.0

    # Maximum absolute error
    max_abs_error = diff.abs().max().item()

    # Relative error (average)
    rel_error = (diff.abs() / (flat1.abs() + 1e-10)).mean().item() * 100

    # Signal-to-noise ratio
    signal_power = (flat1**2).mean().item()
    noise_power = mse
    snr_db = (
        10 * math.log10(signal_power / noise_power)
        if noise_power > 1e-10
        else float("inf")
    )

    return {
        "mse": mse,
        "normalized_mse": normalized_mse,
        "cosine_similarity": cosine_sim,
        "max_abs_error": max_abs_error,
        "relative_error_pct": rel_error,
        "snr_db": snr_db,
    }


def compute_batch_similarity(
    outputs: List[Tuple[str, Tensor]],
    reference_name: str = "standard_pytorch",
) -> dict:
    """
    Compute similarity of multiple implementations against a reference.

    Args:
        outputs: List of (implementation_name, output_tensor) tuples
        reference_name: Name of reference implementation

    Returns:
        dict mapping implementation names to similarity metrics
    """
    # Find reference
    reference = None
    for name, tensor in outputs:
        if name == reference_name:
            reference = tensor
            break

    if reference is None:
        # Use first as reference
        reference_name, reference = outputs[0]

    results = {}
    for name, tensor in outputs:
        if name == reference_name:
            # Perfect similarity with self
            results[name] = {
                "mse": 0.0,
                "normalized_mse": 0.0,
                "cosine_similarity": 1.0,
                "max_abs_error": 0.0,
                "relative_error_pct": 0.0,
                "snr_db": float("inf"),
            }
        else:
            results[name] = compute_kernel_similarity(tensor, reference, reference)

    return results


def compute_attention_pattern_distance(
    attn1: Tensor,
    attn2: Tensor,
    metric: str = "kl",
) -> float:
    """
    Compute distance between attention patterns.

    Useful for comparing how different implementations produce
    similar or different attention distributions.

    Args:
        attn1: Attention weights (batch, heads, seq, seq)
        attn2: Attention weights (batch, heads, seq, seq)
        metric: "kl" (KL divergence), "js" (Jensen-Shannon), or "l2"

    Returns:
        Distance value (lower = more similar)
    """
    eps = 1e-10

    # Ensure proper probability distributions
    attn1 = attn1.clamp(min=eps)
    attn2 = attn2.clamp(min=eps)

    # Normalize along key dimension (should already be normalized for softmax attention)
    attn1 = attn1 / attn1.sum(dim=-1, keepdim=True)
    attn2 = attn2 / attn2.sum(dim=-1, keepdim=True)

    if metric == "kl":
        # KL divergence: KL(attn1 || attn2)
        kl = (attn1 * (attn1.log() - attn2.log())).sum(dim=-1)
        return kl.mean().item()

    elif metric == "js":
        # Jensen-Shannon divergence (symmetric)
        m = 0.5 * (attn1 + attn2)
        kl1 = (attn1 * (attn1.log() - m.log())).sum(dim=-1)
        kl2 = (attn2 * (attn2.log() - m.log())).sum(dim=-1)
        js = 0.5 * (kl1 + kl2)
        return js.mean().item()

    elif metric == "l2":
        # L2 distance
        return ((attn1 - attn2) ** 2).sum(dim=-1).sqrt().mean().item()

    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_numerical_equivalence_score(
    output1: Tensor,
    output2: Tensor,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> dict:
    """
    Compute a score indicating numerical equivalence between outputs.

    Returns a comprehensive assessment of how numerically equivalent
    two implementations are.

    Args:
        output1: First output tensor
        output2: Second output tensor
        rtol: Relative tolerance
        atol: Absolute tolerance

    Returns:
        dict with:
            - is_equivalent: Boolean, True if within tolerance
            - fraction_equivalent: Fraction of elements within tolerance
            - equivalence_score: 0-1 score (1.0 = perfectly equivalent)
    """
    flat1 = output1.flatten().float()
    flat2 = output2.flatten().float()

    diff = (flat1 - flat2).abs()
    threshold = atol + rtol * flat1.abs()

    within_tolerance = diff <= threshold
    fraction_equiv = within_tolerance.float().mean().item()

    # Also compute a soft equivalence score based on how close values are
    # Score approaches 1.0 as diff approaches 0
    relative_diff = diff / (threshold + 1e-10)
    soft_score = (1.0 / (1.0 + relative_diff)).mean().item()

    return {
        "is_equivalent": fraction_equiv > 0.999,
        "fraction_equivalent": fraction_equiv,
        "equivalence_score": soft_score,
    }
