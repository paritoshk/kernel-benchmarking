"""
Standard PyTorch Attention implementation.
Manual Q @ K.T -> softmax -> @ V with O(N²) memory.
"""
import math
import torch
import torch.nn.functional as F


def standard_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """
    Standard attention implementation.
    
    Args:
        query: [batch, num_heads, seq_len, head_dim]
        key: [batch, num_heads, seq_len, head_dim]
        value: [batch, num_heads, seq_len, head_dim]
        scale: Scaling factor (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking
    
    Returns:
        Attention output: [batch, num_heads, seq_len, head_dim]
    """
    if scale is None:
        scale = 1.0 / math.sqrt(query.size(-1))
    
    # Compute attention scores: [batch, num_heads, seq_len, seq_len]
    # This is the O(N²) memory bottleneck
    attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scale
    
    # Apply causal mask if needed
    if causal:
        seq_len = query.size(-2)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool),
            diagonal=1
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))
    
    # Softmax over the key dimension
    attn_weights = F.softmax(attn_weights, dim=-1)
    
    # Apply attention to values
    output = torch.matmul(attn_weights, value)
    
    return output
