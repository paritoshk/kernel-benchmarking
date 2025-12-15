"""
torch.compile optimized matmul.
Uses PyTorch's Inductor backend for optimization.
"""

import sys
import torch


# torch.compile is not supported on Python 3.14+
_TORCH_COMPILE_SUPPORTED = sys.version_info < (3, 14)


def _identity_decorator(fn):
    """Identity decorator for when torch.compile is not available."""
    return fn


# Create compiled matmul function with different modes
if _TORCH_COMPILE_SUPPORTED:

    @torch.compile(mode="default")
    def compiled_matmul_default(
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """
        torch.compile with default mode.
        Balances compilation time and runtime performance.
        """
        return torch.matmul(a, b)

    @torch.compile(mode="reduce-overhead")
    def compiled_matmul_reduce_overhead(
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """
        torch.compile with reduce-overhead mode.
        Uses CUDA graphs to minimize kernel launch overhead.
        Good for small matrices with many iterations.
        """
        return torch.matmul(a, b)

    @torch.compile(mode="max-autotune")
    def compiled_matmul_max_autotune(
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """
        torch.compile with max-autotune mode.
        Tries many kernel variants and picks the fastest.
        Longer compilation time but best runtime performance.
        """
        return torch.matmul(a, b)
else:
    # Fallback for Python 3.14+ where torch.compile is not supported
    def compiled_matmul_default(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fallback to regular matmul (torch.compile not supported on Python 3.14+)."""
        return torch.matmul(a, b)

    def compiled_matmul_reduce_overhead(
        a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        """Fallback to regular matmul (torch.compile not supported on Python 3.14+)."""
        return torch.matmul(a, b)

    def compiled_matmul_max_autotune(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fallback to regular matmul (torch.compile not supported on Python 3.14+)."""
        return torch.matmul(a, b)


def torch_compile_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    mode: str = "default",
) -> torch.Tensor:
    """
    Dynamic torch.compile wrapper.

    Args:
        a: Matrix A
        b: Matrix B
        mode: Compilation mode ("default", "reduce-overhead", "max-autotune")

    Returns:
        Result of A @ B
    """
    if mode == "reduce-overhead":
        return compiled_matmul_reduce_overhead(a, b)
    elif mode == "max-autotune":
        return compiled_matmul_max_autotune(a, b)
    else:
        return compiled_matmul_default(a, b)
