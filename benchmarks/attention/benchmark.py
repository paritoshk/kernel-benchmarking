"""
Attention Benchmark - compares different attention implementations.
"""

from typing import Callable
import torch

from ..base import BaseBenchmark
from .standard_pytorch import standard_attention
from .sdpa import sdpa_attention
from .flash_attention import flash_attention_2, is_flash_attn_available
from .triton_flash_attn import triton_flash_attention


def is_triton_available() -> bool:
    """Check if Triton is available."""
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


class AttentionBenchmark(BaseBenchmark):
    """Benchmark for attention mechanism implementations."""

    def __init__(
        self,
        seq_lengths: list[int] | None = None,
        batch_sizes: list[int] | None = None,
        head_dims: list[int] | None = None,
        num_heads: list[int] | None = None,
        dtypes: list[str] | None = None,
        causal: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.seq_lengths = seq_lengths or [512, 1024, 2048, 4096]
        self.batch_sizes = batch_sizes or [1, 4, 8]
        self.head_dims = head_dims or [64, 128]
        self.num_heads_list = num_heads or [8, 16]
        self.dtype_strs = dtypes or ["float16", "bfloat16"]
        self.causal = causal

        self._dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }

    def get_implementations(self) -> dict[str, Callable]:
        """Return available attention implementations."""
        impls = {
            "standard_pytorch": lambda q, k, v: standard_attention(
                q, k, v, causal=self.causal
            ),
            "sdpa": lambda q, k, v: sdpa_attention(q, k, v, causal=self.causal),
        }

        # Add Triton Flash Attention (custom kernel)
        if is_triton_available() and not self.causal:
            impls["triton_flash_attn"] = lambda q, k, v: triton_flash_attention(q, k, v)

        if is_flash_attn_available():
            impls["flash_attention_2"] = lambda q, k, v: flash_attention_2(
                q, k, v, causal=self.causal
            )
        else:
            print("Warning: Flash Attention not available, skipping")

        return impls

    def get_configs(self) -> list[dict]:
        """Generate all config combinations."""
        configs = []

        for dtype_str in self.dtype_strs:
            for batch_size in self.batch_sizes:
                for num_heads in self.num_heads_list:
                    for head_dim in self.head_dims:
                        for seq_len in self.seq_lengths:
                            configs.append(
                                {
                                    "batch_size": batch_size,
                                    "seq_len": seq_len,
                                    "num_heads": num_heads,
                                    "head_dim": head_dim,
                                    "dtype": dtype_str,
                                }
                            )

        return configs

    def setup_inputs(self, config: dict) -> tuple[tuple, dict]:
        """Create Q, K, V tensors for the given config."""
        dtype = self._dtype_map[config["dtype"]]

        # Shape: [batch, num_heads, seq_len, head_dim]
        shape = (
            config["batch_size"],
            config["num_heads"],
            config["seq_len"],
            config["head_dim"],
        )

        # Create random tensors
        query = torch.randn(shape, dtype=dtype, device=self.device)
        key = torch.randn(shape, dtype=dtype, device=self.device)
        value = torch.randn(shape, dtype=dtype, device=self.device)

        return (query, key, value), {}

    def compute_flops(self, config: dict) -> int:
        """
        Compute theoretical FLOPs for attention.

        Attention: Q @ K.T (2*B*H*S*S*D) + softmax (5*B*H*S*S) + attn @ V (2*B*H*S*S*D)
        Total ≈ 4 * B * H * S² * D
        """
        b = config["batch_size"]
        h = config["num_heads"]
        s = config["seq_len"]
        d = config["head_dim"]

        # Q @ K.T: 2 * B * H * S * D * S (matmul FLOPs)
        qk_flops = 2 * b * h * s * d * s

        # Softmax: ~5 ops per element (exp, sum, div, etc.)
        softmax_flops = 5 * b * h * s * s

        # Attn @ V: 2 * B * H * S * S * D
        av_flops = 2 * b * h * s * s * d

        return qk_flops + softmax_flops + av_flops


def run_attention_benchmark(
    quick: bool = False,
    causal: bool = False,
) -> list:
    """Run attention benchmark with default or quick settings."""
    if quick:
        benchmark = AttentionBenchmark(
            seq_lengths=[512, 1024, 2048],
            batch_sizes=[1, 4],
            head_dims=[64],
            num_heads=[8],
            dtypes=["float16"],
            causal=causal,
            warmup_runs=5,
            benchmark_runs=20,
        )
    else:
        benchmark = AttentionBenchmark(causal=causal)

    return benchmark.run_all()
