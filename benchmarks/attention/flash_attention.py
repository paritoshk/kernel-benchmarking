"""
Flash Attention 2 implementation using the flash-attn package.
IO-aware tiling with O(N) memory complexity.
"""
import torch

# Try to import flash_attn
try:
    from flash_attn import flash_attn_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    flash_attn_func = None


def flash_attention_2(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """
    Flash Attention 2 implementation.
    
    Note: flash_attn expects input shape [batch, seq_len, num_heads, head_dim]
    but our interface uses [batch, num_heads, seq_len, head_dim]
    
    Args:
        query: [batch, num_heads, seq_len, head_dim]
        key: [batch, num_heads, seq_len, head_dim]
        value: [batch, num_heads, seq_len, head_dim]
        scale: Scaling factor (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking
    
    Returns:
        Attention output: [batch, num_heads, seq_len, head_dim]
    """
    if not FLASH_ATTN_AVAILABLE:
        raise ImportError(
            "flash-attn is not installed. "
            "Install with: pip install flash-attn --no-build-isolation"
        )
    
    # Transpose from [B, H, S, D] to [B, S, H, D] for flash_attn
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    
    # flash_attn_func handles scale internally if not provided
    softmax_scale = scale
    
    output = flash_attn_func(
        query,
        key, 
        value,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    
    # Transpose back to [B, H, S, D]
    return output.transpose(1, 2)


def is_flash_attn_available() -> bool:
    """Check if Flash Attention is available."""
    return FLASH_ATTN_AVAILABLE
