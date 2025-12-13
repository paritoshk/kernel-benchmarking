#!/usr/bin/env python3
"""
Main entry point for running benchmarks.
"""
import argparse
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run kernel benchmarks on H100 GPU"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        choices=["attention", "gemm", "all"],
        default="all",
        help="Which benchmark to run",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmark with fewer configurations",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without running benchmarks",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--causal",
        action="store_true",
        help="Use causal masking for attention benchmarks",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("KernelBench Evaluation Suite")
    print("=" * 60)
    
    if args.dry_run:
        print("\n[DRY RUN] Validating configuration...")
        
        # Test imports
        try:
            from benchmarks.attention import AttentionBenchmark
            from benchmarks.gemm import GEMMBenchmark
            print("  ✓ Benchmark imports successful")
        except ImportError as e:
            print(f"  ✗ Import error: {e}")
            return 1
        
        # Test CUDA
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("  ✗ CUDA not available")
            return 1
        
        print("\n[DRY RUN] Configuration valid!")
        return 0
    
    results = []
    
    # Run attention benchmark
    if args.benchmark in ["attention", "all"]:
        print("\n" + "=" * 60)
        print("Running Attention Benchmarks")
        print("=" * 60)
        
        from benchmarks.attention import AttentionBenchmark
        from benchmarks.base import BaseBenchmark
        
        if args.quick:
            benchmark = AttentionBenchmark(
                seq_lengths=[512, 1024, 2048, 4096],
                batch_sizes=[1, 4],
                head_dims=[64],
                num_heads=[8, 16],
                dtypes=["float16"],
                causal=args.causal,
                warmup_runs=5,
                benchmark_runs=20,
            )
        else:
            benchmark = AttentionBenchmark(
                seq_lengths=[512, 1024, 2048, 4096, 8192],
                batch_sizes=[1, 4, 8],
                head_dims=[64, 128],
                num_heads=[8, 16, 32],
                dtypes=["float16", "bfloat16"],
                causal=args.causal,
            )
        
        attention_results = benchmark.run_all()
        BaseBenchmark.save_results(
            attention_results,
            output_dir / "attention",
            "attention_results"
        )
        results.extend(attention_results)
    
    # Run GEMM benchmark
    if args.benchmark in ["gemm", "all"]:
        print("\n" + "=" * 60)
        print("Running GEMM Benchmarks")
        print("=" * 60)
        
        from benchmarks.gemm import GEMMBenchmark
        from benchmarks.base import BaseBenchmark
        
        if args.quick:
            benchmark = GEMMBenchmark(
                matrix_sizes=[
                    [1024, 1024, 1024],
                    [2048, 2048, 2048],
                    [4096, 4096, 4096],
                ],
                batch_sizes=[1],
                dtypes=["float16"],
                warmup_runs=5,
                benchmark_runs=20,
            )
        else:
            benchmark = GEMMBenchmark(
                matrix_sizes=[
                    [1024, 1024, 1024],
                    [2048, 2048, 2048],
                    [4096, 4096, 4096],
                    [8192, 8192, 8192],
                ],
                batch_sizes=[1, 4],
                dtypes=["float16", "bfloat16"],
            )
        
        gemm_results = benchmark.run_all()
        BaseBenchmark.save_results(
            gemm_results,
            output_dir / "gemm",
            "gemm_results"
        )
        results.extend(gemm_results)
    
    # Summary
    print("\n" + "=" * 60)
    print("Benchmark Complete!")
    print("=" * 60)
    print(f"Total benchmarks run: {len(results)}")
    print(f"Results saved to: {output_dir}/")
    
    return 0


if __name__ == "__main__":
    exit(main())
