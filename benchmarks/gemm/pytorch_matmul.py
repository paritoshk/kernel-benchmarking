"""
PyTorch matmul implementation using cuBLAS backend.
"""
import torch


def pytorch_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """
    Standard PyTorch matrix multiplication.
    Uses cuBLAS for GPU operations.
    
    Args:
        a: Matrix A of shape [M, K] or [batch, M, K]
        b: Matrix B of shape [K, N] or [batch, K, N]
    
    Returns:
        Result C = A @ B of shape [M, N] or [batch, M, N]
    """
    return torch.matmul(a, b)


def pytorch_mm(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """
    torch.mm for 2D matrices only (no batch dimension).
    May have slightly different performance characteristics.
    """
    return torch.mm(a, b)


def pytorch_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """
    torch.bmm for batched matrix multiplication.
    Expects 3D tensors [batch, M, K] @ [batch, K, N].
    """
    return torch.bmm(a, b)
