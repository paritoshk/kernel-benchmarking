"""
Base benchmark infrastructure with CUDA timing and memory profiling.
"""
import time
import json
import csv
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Optional
import statistics

import torch
import pandas as pd


@dataclass
class BenchmarkResult:
    """Results from a single benchmark configuration."""
    implementation: str
    config_name: str
    
    # Timing metrics (milliseconds)
    latency_mean_ms: float
    latency_std_ms: float
    latency_min_ms: float
    latency_max_ms: float
    latency_p50_ms: float
    latency_p99_ms: float
    
    # Throughput metrics
    throughput_tflops: float
    
    # Memory metrics (GB)
    memory_allocated_gb: float
    memory_reserved_gb: float
    
    # Configuration details
    config: dict
    
    # Metadata
    num_runs: int
    warmup_runs: int
    gpu_name: str
    cuda_version: str
    torch_version: str


class BaseBenchmark(ABC):
    """Base class for all benchmarks with CUDA timing utilities."""
    
    def __init__(
        self,
        warmup_runs: int = 10,
        benchmark_runs: int = 100,
        device: str = "cuda",
    ):
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.device = device
        
        # Verify CUDA is available
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        self.gpu_name = torch.cuda.get_device_name(0)
        self.cuda_version = torch.version.cuda or "unknown"
        self.torch_version = torch.__version__
    
    @abstractmethod
    def get_implementations(self) -> dict[str, Callable]:
        """Return dict of implementation_name -> callable."""
        pass
    
    @abstractmethod
    def get_configs(self) -> list[dict]:
        """Return list of configurations to test."""
        pass
    
    @abstractmethod
    def setup_inputs(self, config: dict) -> tuple[tuple, dict]:
        """Create input tensors for the given config. Returns (args, kwargs)."""
        pass
    
    @abstractmethod
    def compute_flops(self, config: dict) -> int:
        """Return theoretical FLOPs for the operation."""
        pass
    
    def time_cuda_kernel(
        self,
        fn: Callable,
        args: tuple,
        kwargs: dict,
        num_runs: int,
    ) -> list[float]:
        """Time a CUDA kernel using CUDA events for accurate GPU timing."""
        torch.cuda.synchronize()
        
        timings = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        for _ in range(num_runs):
            start.record()
            fn(*args, **kwargs)
            end.record()
            
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))  # milliseconds
        
        return timings
    
    def measure_memory(
        self,
        fn: Callable,
        args: tuple,
        kwargs: dict,
    ) -> tuple[float, float]:
        """Measure peak memory usage in GB."""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        
        allocated = torch.cuda.max_memory_allocated() / (1024**3)
        reserved = torch.cuda.max_memory_reserved() / (1024**3)
        
        return allocated, reserved
    
    def run_single_benchmark(
        self,
        impl_name: str,
        impl_fn: Callable,
        config: dict,
    ) -> Optional[BenchmarkResult]:
        """Run benchmark for a single implementation and config."""
        config_name = self._config_to_name(config)
        
        try:
            # Setup inputs
            args, kwargs = self.setup_inputs(config)
            
            # Warmup
            for _ in range(self.warmup_runs):
                impl_fn(*args, **kwargs)
            torch.cuda.synchronize()
            
            # Clear memory stats after warmup
            torch.cuda.empty_cache()
            
            # Measure memory
            mem_allocated, mem_reserved = self.measure_memory(impl_fn, args, kwargs)
            
            # Benchmark timing
            timings = self.time_cuda_kernel(
                impl_fn, args, kwargs, self.benchmark_runs
            )
            
            # Calculate statistics
            flops = self.compute_flops(config)
            mean_time_ms = statistics.mean(timings)
            throughput_tflops = (flops / (mean_time_ms / 1000)) / 1e12
            
            sorted_timings = sorted(timings)
            p50_idx = int(len(sorted_timings) * 0.50)
            p99_idx = int(len(sorted_timings) * 0.99)
            
            return BenchmarkResult(
                implementation=impl_name,
                config_name=config_name,
                latency_mean_ms=mean_time_ms,
                latency_std_ms=statistics.stdev(timings) if len(timings) > 1 else 0.0,
                latency_min_ms=min(timings),
                latency_max_ms=max(timings),
                latency_p50_ms=sorted_timings[p50_idx],
                latency_p99_ms=sorted_timings[p99_idx],
                throughput_tflops=throughput_tflops,
                memory_allocated_gb=mem_allocated,
                memory_reserved_gb=mem_reserved,
                config=config,
                num_runs=self.benchmark_runs,
                warmup_runs=self.warmup_runs,
                gpu_name=self.gpu_name,
                cuda_version=self.cuda_version,
                torch_version=self.torch_version,
            )
            
        except Exception as e:
            print(f"  ERROR: {impl_name} with {config_name}: {e}")
            return None
        finally:
            torch.cuda.empty_cache()
    
    def run_all(self) -> list[BenchmarkResult]:
        """Run all implementations across all configs."""
        results = []
        implementations = self.get_implementations()
        configs = self.get_configs()
        
        total = len(implementations) * len(configs)
        print(f"\n{'='*60}")
        print(f"Running {self.__class__.__name__}")
        print(f"  GPU: {self.gpu_name}")
        print(f"  Implementations: {list(implementations.keys())}")
        print(f"  Configs: {len(configs)}")
        print(f"  Total runs: {total}")
        print(f"{'='*60}\n")
        
        for config in configs:
            config_name = self._config_to_name(config)
            print(f"\nConfig: {config_name}")
            
            for impl_name, impl_fn in implementations.items():
                print(f"  Running {impl_name}...", end=" ", flush=True)
                
                result = self.run_single_benchmark(impl_name, impl_fn, config)
                
                if result:
                    print(f"{result.latency_mean_ms:.3f} ms, {result.throughput_tflops:.2f} TFLOPS")
                    results.append(result)
                else:
                    print("FAILED")
        
        return results
    
    def _config_to_name(self, config: dict) -> str:
        """Convert config dict to a readable name string."""
        parts = [f"{k}={v}" for k, v in config.items()]
        return "_".join(parts)
    
    @staticmethod
    def save_results(
        results: list[BenchmarkResult],
        output_dir: Path,
        name: str,
    ) -> None:
        """Save results to CSV, JSON, and Parquet."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to list of dicts
        data = []
        for r in results:
            d = asdict(r)
            # Flatten config dict
            config = d.pop("config")
            for k, v in config.items():
                d[f"config_{k}"] = v
            data.append(d)
        
        df = pd.DataFrame(data)
        
        # Save formats
        df.to_csv(output_dir / f"{name}.csv", index=False)
        df.to_parquet(output_dir / f"{name}.parquet", index=False)
        
        with open(output_dir / f"{name}.json", "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"\nResults saved to {output_dir}/{name}.[csv|json|parquet]")
