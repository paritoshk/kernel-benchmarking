"""
GEMM Benchmark - compares different matrix multiplication implementations.
"""
from typing import Callable
import torch

from ..base import BaseBenchmark
from .pytorch_matmul import pytorch_matmul
from .triton_gemm import triton_matmul
from .torch_compile import compiled_matmul_default


class GEMMBenchmark(BaseBenchmark):
    """Benchmark for GEMM implementations."""
    
    def __init__(
        self,
        matrix_sizes: list[list[int]] | None = None,
        batch_sizes: list[int] | None = None,
        dtypes: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        # Default sizes: [M, K, N] for C[M,N] = A[M,K] @ B[K,N]
        self.matrix_sizes = matrix_sizes or [
            [1024, 1024, 1024],
            [2048, 2048, 2048],
            [4096, 4096, 4096],
        ]
        self.batch_sizes = batch_sizes or [1]
        self.dtype_strs = dtypes or ["float16", "bfloat16"]
        
        self._dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        
        # Warm up torch.compile
        self._warmup_compile()
    
    def _warmup_compile(self):
        """Warm up torch.compile to avoid measuring compilation time."""
        print("Warming up torch.compile...")
        dummy_a = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        dummy_b = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        for _ in range(3):
            _ = compiled_matmul_default(dummy_a, dummy_b)
        torch.cuda.synchronize()
        print("torch.compile warmup complete")
    
    def get_implementations(self) -> dict[str, Callable]:
        """Return available GEMM implementations."""
        return {
            "pytorch_matmul": pytorch_matmul,
            "triton_gemm": triton_matmul,
            "torch_compile": compiled_matmul_default,
        }
    
    def get_configs(self) -> list[dict]:
        """Generate all config combinations."""
        configs = []
        
        for dtype_str in self.dtype_strs:
            for batch_size in self.batch_sizes:
                for m, k, n in self.matrix_sizes:
                    configs.append({
                        "M": m,
                        "K": k,
                        "N": n,
                        "batch_size": batch_size,
                        "dtype": dtype_str,
                    })
        
        return configs
    
    def setup_inputs(self, config: dict) -> tuple[tuple, dict]:
        """Create input matrices for the given config."""
        dtype = self._dtype_map[config["dtype"]]
        m, k, n = config["M"], config["K"], config["N"]
        batch = config["batch_size"]
        
        if batch == 1:
            # 2D matrices
            a = torch.randn(m, k, dtype=dtype, device=self.device)
            b = torch.randn(k, n, dtype=dtype, device=self.device)
        else:
            # Batched 3D matrices
            a = torch.randn(batch, m, k, dtype=dtype, device=self.device)
            b = torch.randn(batch, k, n, dtype=dtype, device=self.device)
        
        return (a, b), {}
    
    def compute_flops(self, config: dict) -> int:
        """
        Compute theoretical FLOPs for GEMM.
        
        GEMM: 2 * M * N * K (multiply-add = 2 ops)
        Batched: multiply by batch_size
        """
        m, k, n = config["M"], config["K"], config["N"]
        batch = config["batch_size"]
        
        return 2 * batch * m * n * k


def run_gemm_benchmark(quick: bool = False) -> list:
    """Run GEMM benchmark with default or quick settings."""
    if quick:
        benchmark = GEMMBenchmark(
            matrix_sizes=[
                [1024, 1024, 1024],
                [2048, 2048, 2048],
            ],
            batch_sizes=[1],
            dtypes=["float16"],
            warmup_runs=5,
            benchmark_runs=20,
        )
    else:
        benchmark = GEMMBenchmark()
    
    return benchmark.run_all()
