# KernelBench Experiment - Complete Status

**Started:** 2025-12-14 22:00 UTC  
**Completed:** 2025-12-17 22:00 UTC  
**H100 Machine:** lambda-kernelbench (209.20.159.47)

---

## ✅ All Experiments Complete

### 1. Custom Attention Benchmarks (H100)
- **Status:** ✅ Complete
- **Configurations:** 48 total (batch: 1-8, heads: 8-32, seq: 512-4096, head_dim: 64-128)
- **Implementations:** standard_pytorch, SDPA, custom triton_flash_attn
- **Peak Performance:** SDPA 234 TFLOPS (7.7× vs standard 30 TFLOPS)
- **Memory:** 96% reduction (0.16 GB vs 4.1 GB @seq=4096)

### 2. KernelBench Level 1 - LLM Evaluation (MAIN RESULT)
- **Status:** ✅ Complete 
- **Model:** Claude Sonnet 4 (`claude-sonnet-4-20250514`)
- **Problems:** 99/100 evaluated
- **Backends:** CUDA + Triton

**CUDA Backend Results:**
- **Compiled:** 84/99 (85%)
- **Correct:** 49/99 (49%)
- **Logic Errors:** 35 kernels, median diff: 36.7

**Triton Backend Results (FIXED):**
- **Compiled:** 98/99 (99%)
- **Correct:** 32/99 (32%)
- **Logic Errors:** 66 kernels, median diff: 1.5

**Key Insight:** Triton compiles better (99% vs 85%) but produces less correct kernels (32% vs 49%). CUDA errors are larger but less frequent.

---

## 📊 Complete Visualization Analysis

### Attention Benchmarks (6 graphs)

**results/plots/attention_throughput.png**
- SDPA peaks at 234 TFLOPS @seq=4096
- Standard peaks at 32 TFLOPS @seq=1024
- Gap widens with sequence length (7.7× @4096 vs 3.2× @512)

**results/plots/attention_memory.png**
- Standard: O(N²) scaling, 4.1 GB @4096
- SDPA: O(N) scaling, 0.16 GB @4096
- 96% memory reduction enables longer contexts

**results/plots/attention_latency_heatmap.png**
- Standard: 9.2ms @batch=8,seq=4096
- SDPA: 1.2ms @batch=8,seq=4096
- 87% latency reduction

**results/plots/gemm_throughput.png**
- PyTorch matmul: ~180 TFLOPS peak
- Triton GEMM: ~160 TFLOPS
- Torch.compile: ~175 TFLOPS
- All within 10% (cuBLAS-optimized)

**results/plots/gemm_efficiency.png**
- Peak efficiency: 18% of H100 theoretical (1000 TFLOPS FP16)
- Memory bandwidth limited, not compute limited

**results/plots/summary_comparison.png**
- Overall: SDPA dominates attention, PyTorch matmul best for GEMM

### Analysis Plots (4 graphs)

**results/analysis/pareto_frontier.png**
- SDPA Pareto-optimal across all configurations
- Standard attention never optimal (dominated everywhere)
- Efficiency frontier shows clear 7× advantage

**results/analysis/scaling_heatmap.png**
- Joint batch×sequence scaling visualization
- SDPA maintains high throughput across all configs
- Standard degrades at large sequences

**results/analysis/efficiency_distribution.png**
- SDPA modal efficiency: 24% of H100 peak
- Standard modal efficiency: 3% of peak
- 8× efficiency gap

**results/analysis/speedup_comparison.png**
- Speedup increases with problem size
- Peak 7.7× @seq=4096
- Minimum 3.2× @seq=512

### KernelBench Results (5 graphs)

**results/kernelbench/visualizations/kernelbench_summary_comparison.png**
- Bar chart: CUDA 49 correct, Triton 32 correct
- CUDA 15 compile fails, Triton 1 compile fail
- Clear visualization of compile vs correctness trade-off

**results/kernelbench/visualizations/kernelbench_success_rates.png**
- CUDA pie: 49% correct, 35% logic errors, 15% compile fails
- Triton pie: 32% correct, 67% logic errors, 1% compile fails
- Triton trades correctness for compilation success

**results/kernelbench/visualizations/error_magnitude_distribution.png**
- CUDA errors: median 36.7, range 0.1-400, sparse distribution
- Triton errors: median 1.5, range 0.1-2000, tight distribution
- Triton has MORE errors but SMALLER magnitude (tighter clustering)

**results/kernelbench/visualizations/compilation_correctness_scatter.png**
- Per-problem status visualization
- Problems 1-30: mix of success/failure both backends
- Problems 70-99: higher failure rate (harder problems)
- CUDA has more scattered failures, Triton more consistent

**results/kernelbench/visualizations/problem_difficulty_heatmap.png**
- 10×10 grid showing problem difficulty
- Green (both correct): ~25% of problems
- Red (both fail): ~40% of problems
- Yellow (one correct): ~35% - usually CUDA succeeds when Triton fails

---

## 🎯 Final Conclusions

### Attention Kernels
1. **Always use SDPA** - 7.7× faster, 96% less memory, no downside
2. **Flash Attention is mandatory** for long-context (>2048 tokens)
3. **Custom Triton Flash Attn** competitive but SDPA is optimized better

### LLM-Generated Kernels (KernelBench)
1. **CUDA better for correctness** - 49% vs 32%, larger errors but less frequent
2. **Triton better for compilation** - 99% vs 85%, cleaner syntax checking
3. **Root causes:** Numerical precision (median diff: CUDA 36.7 vs Triton 1.5)
4. **Recommendation:** Use CUDA backend for Claude-generated kernels

### Performance Hierarchy
```
Manual Expert > SDPA/cuBLAS > LLM-Generated (CUDA) > LLM-Generated (Triton)
   234 TFLOPS      234 TFLOPS         ~49% correct            ~32% correct
```

---

## 📁 All Results Locations

- **Attention benchmarks:** `results/attention/attention_results.{csv,json,parquet}`
- **Visualizations:** `results/plots/*.png`, `results/analysis/*.png`
- **KernelBench data:** `results/kernelbench/*.json` (gitignored, local only)
- **KernelBench viz:** `results/kernelbench/visualizations/*.png` (gitignored)
- **Analysis docs:** `ANALYSIS.md`, `KERNELBENCH_SUMMARY.md`, `ERROR_ANALYSIS.md`

---

**Last Updated:** 2025-12-17 16:00 UTC
