# Benchmark Results

> **Hardware**: NVIDIA H100 PCIe (80GB)  
> **CUDA**: 12.8  
> **PyTorch**: 2.9.1  
> **Date**: December 13, 2025

## Summary

| Benchmark | Best Implementation | Peak TFLOPS | Key Finding |
|-----------|---------------------|-------------|-------------|
| Attention | SDPA | 232 TFLOPS | **7.6x faster** than standard attention |
| GEMM | PyTorch cuBLAS | 421 TFLOPS | **42.6%** of H100 theoretical peak |

---

## Attention Mechanism Benchmarks

### Implementations Tested

| Implementation | Description |
|---------------|-------------|
| **Standard PyTorch** | Manual Q@K.T → softmax → @V with O(N²) memory |
| **SDPA** | F.scaled_dot_product_attention (auto-backend) |

### Throughput Results (FP16)

| Seq Length | Batch | Heads | Standard (TFLOPS) | SDPA (TFLOPS) | Speedup |
|------------|-------|-------|------------------:|---------------:|--------:|
| 512 | 1 | 8 | 8.9 | 19.6 | 2.2x |
| 1024 | 1 | 8 | 31.3 | 53.9 | 1.7x |
| 2048 | 1 | 8 | 29.6 | 106.4 | 3.6x |
| 4096 | 1 | 8 | 29.6 | 156.1 | 5.3x |
| 512 | 4 | 16 | 30.7 | 105.0 | 3.4x |
| 1024 | 4 | 16 | 33.6 | 160.7 | 4.8x |
| 2048 | 4 | 16 | 32.6 | 214.7 | 6.6x |
| **4096** | **4** | **16** | **30.2** | **230.0** | **7.6x** |

### Memory Usage (Seq=4096, Batch=4, Heads=16)

| Implementation | Memory (GB) | Scaling |
|---------------|------------:|---------|
| Standard PyTorch | 1.07 | O(N²) |
| SDPA | 0.07 | O(N) |

### Interpretation

1. **Why SDPA is faster**: Uses Flash Attention backend with IO-aware tiling, minimizing HBM reads/writes
2. **Memory scaling**: Standard attention allocates full NxN attention matrix; SDPA uses constant memory
3. **Speedup increases with sequence length**: At short sequences (512), overhead dominates; at 4096+, algorithmic advantage is clear

---

## GEMM Benchmarks

### Implementations Tested

| Implementation | Description |
|---------------|-------------|
| **PyTorch matmul** | torch.matmul using cuBLAS backend |
| **Triton GEMM** | Custom tiled kernel (BLOCK_SIZE=128) |
| **torch.compile** | Inductor-optimized matmul |

### Throughput Results (FP16)

| Matrix Size | PyTorch (TFLOPS) | Triton (TFLOPS) | torch.compile (TFLOPS) |
|-------------|----------------:|----------------:|------------------------:|
| 1024×1024 | 62.4 | 11.5 | 14.8 |
| 2048×2048 | 317.0 | 188.5 | 122.7 |
| **4096×4096** | **421.2** | **337.2** | **333.7** |

### Efficiency (% of H100 Peak = 989.4 TFLOPS)

| Matrix Size | PyTorch | Triton | torch.compile |
|-------------|--------:|-------:|--------------:|
| 1024×1024 | 6.3% | 1.2% | 1.5% |
| 2048×2048 | 32.0% | 19.1% | 12.4% |
| 4096×4096 | 42.6% | 34.1% | 33.7% |

### Interpretation

1. **cuBLAS dominance**: Highly optimized for standard matrix shapes, achieves 42.6% of peak
2. **Triton closing gap**: At 4096x4096, Triton reaches 80% of cuBLAS performance
3. **torch.compile overhead**: Compilation costs hurt small matrices; competitive at larger sizes
4. **Efficiency scales with size**: Larger matrices better amortize kernel launch overhead

---

## Recommendations

### For Attention Operations

1. **Always use SDPA** - 7.6x faster with automatic Flash Attention backend
2. **Enable SDPA by default**: `torch.backends.cuda.enable_flash_sdp(True)`
3. **Use bfloat16** for training stability with same performance as fp16

### For Matrix Operations

1. **Use PyTorch matmul** (cuBLAS) for standard GEMM
2. **Use Triton** for custom fused operations or non-standard shapes
3. **Apply torch.compile** to full models rather than individual ops

---

## Visualizations

![Attention Throughput](results/plots/attention_throughput.png)

![Attention Memory](results/plots/attention_memory.png)

![GEMM Throughput](results/plots/gemm_throughput.png)

![GEMM Efficiency](results/plots/gemm_efficiency.png)

---

## Reproducing Results

```bash
# Run full benchmark suite
uv run python scripts/run_benchmarks.py --benchmark all

# Generate plots
uv run python scripts/generate_plots.py

# Results saved to results/
```

## Hardware Details

```
GPU: NVIDIA H100 PCIe
Memory: 80 GB HBM3
FP16 Tensor Core Peak: 989.4 TFLOPS
Memory Bandwidth: 2.0 TB/s
```
