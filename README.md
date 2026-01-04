# GPU Kernel Benchmarking Suite

A comprehensive performance evaluation framework comparing attention and GEMM kernel implementations on NVIDIA H100 GPUs.

## Key Results

| Benchmark | Best Implementation | Peak Performance | Speedup |
|-----------|---------------------|------------------|---------|
| **Attention** | SDPA (Flash Attention) | 234 TFLOPS | **7.7x** vs naive |
| **GEMM** | PyTorch (cuBLAS) | 421 TFLOPS | 42.6% H100 peak |

### Attention: SDPA vs Standard PyTorch

| Seq Length | Standard | SDPA | Speedup |
|------------|----------|------|---------|
| 512 | 26 TFLOPS | 84 TFLOPS | 3.2x |
| 1024 | 32 TFLOPS | 144 TFLOPS | 4.4x |
| 2048 | 32 TFLOPS | 209 TFLOPS | 6.5x |
| **4096** | **30 TFLOPS** | **234 TFLOPS** | **7.7x** |

**Memory reduction:** 96% less memory at seq_length=4096 (0.16 GB vs 4.1 GB)

## Visualizations

<p align="center">
  <img src="results/plots/attention_throughput.png" width="45%" alt="Attention Throughput">
  <img src="results/plots/attention_memory.png" width="45%" alt="Attention Memory">
</p>
<p align="center">
  <img src="results/plots/gemm_throughput.png" width="45%" alt="GEMM Throughput">
  <img src="results/plots/summary_comparison.png" width="45%" alt="Summary">
</p>

## Why SDPA Wins

**Same computation, 7.7x faster by keeping data in fast on-chip SRAM.**

| Factor | Standard PyTorch | SDPA (Flash Attention) |
|--------|------------------|------------------------|
| Memory complexity | O(N^2) | O(N) |
| Kernel launches | 3 | 1 (fused) |
| Memory tier | HBM (2 TB/s) | SRAM (33 TB/s) |

Standard attention materializes the full NxN attention matrix in HBM. SDPA uses IO-aware tiling to keep intermediate values in fast SRAM.

## Project Structure

```
kernel-benchmarking/
├── benchmarks/
│   ├── attention/           # Attention implementations
│   │   ├── standard_pytorch.py    # Manual Q@K.T → softmax → @V
│   │   ├── sdpa.py                # F.scaled_dot_product_attention
│   │   ├── flash_attention.py     # Flash Attention 2
│   │   └── triton_flash_attn.py   # Custom Triton implementation
│   ├── gemm/                # GEMM implementations
│   │   ├── pytorch_matmul.py      # torch.matmul (cuBLAS)
│   │   ├── triton_gemm.py         # Custom Triton tiled kernel
│   │   └── torch_compile.py       # Inductor-optimized
│   └── base.py              # Base benchmark class
├── scripts/
│   ├── run_benchmarks.py    # Main CLI entry point
│   └── generate_plots.py    # Visualization generator
├── configs/                 # YAML configuration files
├── results/plots/           # Benchmark visualizations
└── tests/                   # Correctness tests
```

## Quick Start

### Prerequisites
- NVIDIA GPU (H100 recommended, tested on H100 PCIe 80GB)
- CUDA 12.1+
- Python 3.11+

### Installation

```bash
# Clone repository
git clone https://github.com/paritoshk/kernel-benchmarking.git
cd kernel-benchmarking

# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment and install dependencies
uv sync

# Install CUDA-specific dependencies
bash setup_deps.sh
```

### Running Benchmarks

```bash
# Quick benchmark (fewer configurations)
uv run python scripts/run_benchmarks.py --quick

# Full benchmark suite
uv run python scripts/run_benchmarks.py --benchmark all

# Attention only
uv run python scripts/run_benchmarks.py --benchmark attention

# GEMM only
uv run python scripts/run_benchmarks.py --benchmark gemm

# Validate setup (dry run)
uv run python scripts/run_benchmarks.py --dry-run
```

### Generate Visualizations

```bash
uv run python scripts/generate_plots.py
```

## Benchmark Details

### Attention Mechanisms

| Implementation | Description | Memory |
|----------------|-------------|--------|
| `standard_pytorch` | Manual Q@K.T, softmax, @V | O(N^2) |
| `sdpa` | F.scaled_dot_product_attention | O(N) |
| `flash_attention_2` | flash-attn package | O(N) |
| `triton_flash_attn` | Custom Triton kernel | O(N) |

### GEMM Operations

| Implementation | Backend | Notes |
|----------------|---------|-------|
| `pytorch_matmul` | cuBLAS | Highly optimized default |
| `triton_gemm` | Triton | Custom tiled kernel |
| `torch_compile` | Inductor | JIT compilation |

### Metrics Collected

- **Latency**: Mean, P50, P99 (milliseconds)
- **Throughput**: TFLOPS
- **Memory**: Peak allocated/reserved (GB)
- **Efficiency**: % of theoretical GPU peak

## Configuration

Customize benchmark parameters in `configs/`:

```yaml
# configs/attention_config.yaml
seq_lengths: [512, 1024, 2048, 4096, 8192]
batch_sizes: [1, 4, 8]
dtypes: [float16, bfloat16]
warmup_runs: 10
benchmark_runs: 100
```

## KernelBench: LLM-Generated Kernel Evaluation

Evaluated Claude Sonnet 4's ability to generate GPU kernels using the [KernelBench](https://github.com/ScalingIntelligence/KernelBench) framework.

### Results (Level 1 - 99 Problems)

| Backend | Compiled | Correct | Pass Rate |
|---------|----------|---------|-----------|
| **CUDA** | 84 (85%) | 49 (49%) | **49%** |
| **Triton** | 98 (99%) | 32 (32%) | 32% |

### Key Findings

- **Triton compiles better** (99% vs 85%) but produces less correct kernels
- **CUDA wins on correctness** (49% vs 32%) despite more compile failures
- **Error magnitude**: Triton errors are smaller but more frequent

### Why This Matters

| Approach | Performance | Reliability |
|----------|-------------|-------------|
| Expert Manual | 234 TFLOPS | Optimal |
| Library (SDPA/cuBLAS) | 234 TFLOPS | Optimal |
| LLM-Generated (CUDA) | Variable | 49% correct |
| LLM-Generated (Triton) | Variable | 32% correct |

**Conclusion**: LLM-generated kernels aren't production-ready yet, but show promise. Use library implementations (SDPA, cuBLAS) for production workloads.

## Tech Stack

- **Python 3.11+** with uv package management
- **PyTorch 2.x** for neural network operations
- **Triton** for custom GPU kernels
- **Flash Attention 2** for optimized attention
- **Seaborn/Matplotlib** for visualization

## Hardware

Benchmarks run on **NVIDIA H100 PCIe 80GB** (Lambda Labs)
- FP16 Tensor Core Peak: 989.4 TFLOPS
- Memory Bandwidth: 2.0 TB/s

## License

MIT

## Author

[Paritosh Kulkarni](https://github.com/paritoshk)
