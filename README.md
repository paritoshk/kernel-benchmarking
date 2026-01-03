# Kernel Benchmarking Suite

Comprehensive kernel performance evaluation comparing Attention and GEMM implementations on NVIDIA H100 GPU.

## Prerequisites

- **Hardware**: NVIDIA H100 GPU (PCIe or SXM)
- **CUDA**: 12.1+ (tested with 12.9)
- **Python**: 3.11+ (managed via `uv`)
- **OS**: Ubuntu 22.04+ or similar Linux

## Quick Start

```bash
# 1. Clone and enter the project
git clone <repo-url> kernel-benchmarking
cd kernel-benchmarking

# 2. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Create virtual environment and install dependencies
uv sync

# 4. Install CUDA-specific dependencies (flash-attn)
bash setup_deps.sh

# 5. Run benchmarks (quick mode for initial test)
uv run python scripts/run_benchmarks.py --quick

# 6. Generate visualizations
uv run python scripts/generate_plots.py
```

## Project Structure

```
kernel-benchmarking/
├── benchmarks/
│   ├── attention/          # Attention implementations
│   │   ├── standard_pytorch.py   # Manual Q@K.T → softmax → @V
│   │   ├── sdpa.py               # F.scaled_dot_product_attention
│   │   ├── flash_attention.py    # Flash Attention 2
│   │   └── benchmark.py          # Attention benchmark runner
│   ├── gemm/               # GEMM implementations
│   │   ├── pytorch_matmul.py     # torch.matmul (cuBLAS)
│   │   ├── triton_gemm.py        # Custom Triton tiled kernel
│   │   ├── torch_compile.py      # torch.compile optimized
│   │   └── benchmark.py          # GEMM benchmark runner
│   └── base.py             # Base benchmark class
├── configs/                # YAML configuration files
├── scripts/
│   ├── run_benchmarks.py   # Main CLI entry point
│   └── generate_plots.py   # Seaborn visualization
├── results/                # Output directory
└── tests/                  # Correctness tests
```

## Running Benchmarks

### Full Benchmark Suite
```bash
uv run python scripts/run_benchmarks.py --benchmark all
```

### Single Benchmark Category
```bash
# Attention only
uv run python scripts/run_benchmarks.py --benchmark attention

# GEMM only  
uv run python scripts/run_benchmarks.py --benchmark gemm
```

### Quick Mode (faster, fewer configs)
```bash
uv run python scripts/run_benchmarks.py --benchmark all --quick
```

### Validate Setup (dry run)
```bash
uv run python scripts/run_benchmarks.py --dry-run
```

## Output Format

Results are saved in three formats:
- **CSV**: `results/<benchmark>/<name>.csv`
- **JSON**: `results/<benchmark>/<name>.json`
- **Parquet**: `results/<benchmark>/<name>.parquet`

### Metrics Collected

| Metric | Description |
|--------|-------------|
| `latency_mean_ms` | Mean kernel execution time |
| `latency_p50_ms` | Median (50th percentile) latency |
| `latency_p99_ms` | 99th percentile latency |
| `throughput_tflops` | Operations per second (TFLOPS) |
| `memory_allocated_gb` | Peak GPU memory used |
| `memory_reserved_gb` | Total GPU memory reserved |

## Generating Visualizations

```bash
uv run python scripts/generate_plots.py
```

Produces charts in `results/plots/`:
- `attention_throughput.png` - Throughput vs sequence length
- `attention_memory.png` - Memory scaling (O(N²) vs O(N))
- `attention_latency_heatmap.png` - Latency heatmap
- `gemm_throughput.png` - GEMM throughput comparison
- `gemm_efficiency.png` - % of H100 theoretical peak
- `summary_comparison.png` - Overall summary

## Benchmark Implementations

### Attention Mechanisms

| Implementation | Description | Memory Complexity |
|---------------|-------------|-------------------|
| `standard_pytorch` | Manual Q@K.T → softmax → @V | O(N²) |
| `sdpa` | F.scaled_dot_product_attention | O(N) with Flash backend |
| `flash_attention_2` | flash-attn package | O(N) |

### GEMM Operations

| Implementation | Description | Backend |
|---------------|-------------|---------|
| `pytorch_matmul` | torch.matmul | cuBLAS |
| `triton_gemm` | Custom tiled kernel | Triton |
| `torch_compile` | torch.compile optimized | Inductor |

## Configuration

Edit YAML files in `configs/` to customize benchmark parameters:

```yaml
# configs/attention_config.yaml
seq_lengths: [512, 1024, 2048, 4096, 8192]
batch_sizes: [1, 4, 8]
dtypes: [float16, bfloat16]
warmup_runs: 10
benchmark_runs: 100
```

## Troubleshooting

### Flash Attention Not Found
```bash
pip install flash-attn --no-build-isolation
```

### CUDA Out of Memory
- Reduce `seq_lengths` or `batch_sizes` in config
- Use `--quick` mode for smaller configurations

### torch.compile Errors
- Ensure PyTorch 2.2+ is installed
- Try with `TORCH_COMPILE_DEBUG=1` for diagnostics

## KernelBench Integration

This benchmark suite can be used alongside [KernelBench](https://github.com/ScalingIntelligence/KernelBench) for LLM-generated kernel evaluation.

### Setup
```bash
# Clone KernelBench separately
git clone https://github.com/ScalingIntelligence/KernelBench.git ~/KernelBench
cd ~/KernelBench
pip install -e .

# Set API keys for LLM generation
cp .env.example .env
# Edit .env with ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.
```

### Run KernelBench Evaluation
```bash
# Generate LLM solutions for Level 1 problems
cd ~/KernelBench
source .env
python scripts/generate_samples.py \
    run_name=my_run level=1 \
    dataset_src=huggingface backend=triton \
    server_type=anthropic model_name=anthropic/claude-sonnet-4-20250514

# Evaluate generated kernels
python scripts/eval_from_generations.py \
    run_name=my_run level=1 num_gpu_devices=1
```

### Custom Kernels
Our custom implementations can be compared against KernelBench baselines:
- `benchmarks/attention/triton_flash_attn.py` - Custom Triton Flash Attention
- `benchmarks/gemm/triton_gemm.py` - Custom Triton GEMM
