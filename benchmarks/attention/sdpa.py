"""
PyTorch SDPA (Scaled Dot Product Attention) implementation.
Uses F.scaled_dot_product_attention with automatic backend selection.
"""

import torch
import torch.nn.functional as F


def sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """
    SDPA attention using PyTorch's native implementation.

    Automatically selects the best backend:
    - Flash Attention (if available)
    - Memory-efficient attention (xFormers-style)
    - Math implementation (fallback)

    Args:
        query: [batch, num_heads, seq_len, head_dim]
        key: [batch, num_heads, seq_len, head_dim]
        value: [batch, num_heads, seq_len, head_dim]
        scale: Scaling factor (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking

    Returns:
        Attention output: [batch, num_heads, seq_len, head_dim]
    """
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=causal,
        scale=scale,
    )


def sdpa_attention_flash_only(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """SDPA with Flash Attention backend only."""
    with torch.backends.cuda.sdp_kernel(
        enable_flash=True,
        enable_math=False,
        enable_mem_efficient=False,
    ):
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=causal,
            scale=scale,
        )


def sdpa_attention_mem_efficient(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """SDPA with memory-efficient (xFormers-style) backend only."""
    with torch.backends.cuda.sdp_kernel(
        enable_flash=False,
        enable_math=False,
        enable_mem_efficient=True,
    ):
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=causal,
            scale=scale,
        )
