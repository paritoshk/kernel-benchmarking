# KernelBench Level 1 - Complete Evaluation

## Final Results

| Backend | Model | Problems | Compiled | Correct | Pass Rate |
|---------|-------|----------|----------|---------|-----------|
| **CUDA** | Claude Sonnet 4 | 99/100 | 84 (85%) | 49 (49%) | 49% |
| **Triton** | Claude Sonnet 4 | 99/100 | 98 (99%) | 32 (32%) | 32% |

## Key Findings

### Compilation Success
- **Triton Winner:** 99% compile rate vs CUDA's 85%
- **Why:** Triton has cleaner syntax checking, fewer edge cases
- **CUDA failures:** Missing headers (15%), type mismatches, syntax errors

### Correctness (Logic Errors)
- **CUDA Winner:** 49% correct vs Triton's 32%
- **CUDA errors:** 35 failures, median diff 36.7, sparse distribution
- **Triton errors:** 66 failures, median diff 1.5, tight clustering
- **Insight:** Triton compiles more but fails correctness more often

## Error Analysis

### Root Causes (from ERROR_ANALYSIS.md)

**1. Numerical Precision (Most Common)**
- CUDA: Median error magnitude 36.7, range 0.1-400
- Triton: Median error magnitude 1.5, range 0.1-2000
- Triton has tighter error distribution despite more failures

**2. Tensor Indexing Errors**
- Off-by-one errors, wrong stride calculations
- Boundary condition bugs
- More common in Triton (manual SRAM management)

**3. Reduction Operation Bugs**
- Very large differences (\u003e100) indicate reduction bugs
- Triton impacted more: manual tiling/blocking requires careful synchronization
- CUDA benefits from implicit memory management

### Why Triton Has More Logic Errors

1. **Manual Memory Management** - SRAM tiling needs careful bounds checking
2. **Synchronization** - `tl.dot()` and reductions need proper barriers
3. **Type System** - Less forgiving than CUDA's implicit casts
4. **Training Data** - LLMs likely saw less Triton code than CUDA

## Visualization Insights

### error_magnitude_distribution.png
- CUDA: Log-scale distribution shows sparse, large errors
- Triton: Tight clustering around median 1.5, but more of them (66 vs 35)
- Conclusion: Triton fails more but "fails better" (smaller errors)

### compilation_correctness_scatter.png
- Problems 1-30: Mixed success both backends
- Problems 70-99: Higher failure rate (harder problems)
- Pattern: CUDA more scattered, Triton more consistent
- When one backend succeeds alone, it's usually CUDA

### problem_difficulty_heatmap.png
- Green (both correct): ~25% of problems
- Red (both fail): ~40% - fundamentally hard problems
- Yellow (one correct): ~35% - usually CUDA succeeds
- No problems where only Triton succeeds

### kernelbench_success_rates.png
- CUDA: 49% correct, 35% logic errors, 15% compile fails
- Triton: 32% correct, 67% logic errors, 1% compile fails
- Clear trade-off: compilation vs correctness

### kernelbench_summary_comparison.png
- Visual confirmation: CUDA 49 correct beats Triton 32
- CUDA 15 compile fails vs Triton 1
- Triton's high compile rate masks poor correctness

## Recommendations

### For Production Use
1. **Use CUDA backend** for Claude-generated kernels (49% vs 32% correct)
2. **Triton as fallback** only if CUDA compilation fails
3. **Always validate** - neither backend reliable enough for blind deployment

### For Improving LLM Generation
1. **CUDA:** Add error handling templates to reduce compile failures
2. **Triton:** Add numerical validation prompts, emphasize correctness over compilation
3. **Both:** Include test cases in prompts to guide toward correct solutions

### Performance Hierarchy
```
Expert Manual \u003e Library (SDPA/cuBLAS) \u003e LLM-CUDA \u003e LLM-Triton
   Optimal         Optimal              49%          32%
```

## Storage

**Local Results (gitignored):**
- `results/kernelbench/cuda_eval_results.json` - Full CUDA results
- `results/kernelbench/triton_eval_results_fixed.json` - Full Triton results
- `results/kernelbench/ERROR_ANALYSIS.md` - Detailed error breakdown
- `results/kernelbench/visualizations/*.png` - 5 analysis graphs

**Remote (H100):**
- `~/KernelBench/runs/h100_level1_cuda/` - CUDA generated kernels
- `~/KernelBench/runs/h100_level1_full/` - Triton generated kernels

---

**Evaluation Completed:** 2025-12-17 22:00 UTC
**Total Problems:** 99/100 (both backends)
**Total Runtime:** ~6 hours (generation + eval)
